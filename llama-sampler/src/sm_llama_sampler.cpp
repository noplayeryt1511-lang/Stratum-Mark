#include "stratum_mark_llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct sm_sampler_ctx {
    std::vector<uint8_t>         secret;
    stratum_mark_sampler_params  params;
    uint32_t                     threshold;
    float                        delta;
    // ring buffer of the last h accepted tokens
    int32_t                      ring[SM_KGW_MAX_H];
    uint32_t                     ring_pos;
    uint64_t                     n_accepted;
    bool                         enabled;
    stratum_mark_sampler_stats   stats;
    // special tokens (end-of-generation, control): their probability is kept as without
    // the watermark, see sm_apply. Empty until stratum_mark_sampler_set_vocab().
    std::vector<uint8_t>         special;
    std::vector<std::pair<size_t, float>> special_seen;   // scratch: (index in cur_p, original logit)
    std::vector<std::pair<size_t, float>> live;            // scratch: (index, original logit), candidates above the cutoff
    // Loop guard (params.loop_ngram = L > 0): when the last L generated tokens already occurred
    // in this sequence, the model is repeating a span verbatim and the next step is sampled
    // without bias. A repetition loop whose transitions happen to be green would otherwise get
    // +delta on every pass and lock in. Short repeats (phrases, list items) keep the bias.
    // Tokens accepted before the first apply() (the prompt) do not count.
    bool                         generating;
    bool                         in_loop;
    uint64_t                     n_gen;
    std::vector<int32_t>         tail;                      // ring of the last L generated tokens
    std::unordered_set<uint64_t> ngrams;                    // hashes of the generated L-grams
};

uint64_t ctx_hash(const int32_t * ctx, uint32_t h) {
    uint64_t x = 0xcbf29ce484222325ULL;   // FNV-1a over the context token ids
    for (uint32_t i = 0; i < h; i++) {
        for (int b = 0; b < 4; b++) {
            x ^= (uint64_t) (((uint32_t) ctx[i] >> (8 * b)) & 0xff);
            x *= 0x100000001b3ULL;
        }
    }
    return x;
}

void current_ctx(const sm_sampler_ctx * c, int32_t * ctx) {
    const uint32_t h = c->params.kgw.h;
    for (uint32_t i = 0; i < h; i++) {   // chronological order: oldest .. newest
        ctx[i] = c->ring[(c->ring_pos + i) % h];
    }
}

const char * sm_name(const llama_sampler * /*smpl*/) {
    return "stratum-mark";
}

void sm_accept(llama_sampler * smpl, llama_token token) {
    auto * c = (sm_sampler_ctx *) smpl->ctx;
    const uint32_t h = c->params.kgw.h;
    const uint32_t L = c->params.loop_ngram;
    if (c->generating && L > 0) {
        c->tail[c->n_gen % L] = token;
        c->n_gen++;
        c->in_loop = false;
        if (c->n_gen >= L) {
            int32_t g[SM_LOOP_NGRAM_MAX];
            for (uint32_t i = 0; i < L; i++) g[i] = c->tail[(c->n_gen + i) % L];   // oldest .. newest
            c->in_loop = !c->ngrams.insert(ctx_hash(g, L)).second;
        }
    }
    c->ring[c->ring_pos] = token;
    c->ring_pos = (c->ring_pos + 1) % h;
    c->n_accepted++;
}

void sm_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * c = (sm_sampler_ctx *) smpl->ctx;
    const uint32_t h = c->params.kgw.h;
    c->stats.n_apply++;
    c->stats.n_candidates += cur_p->size;
    c->generating = true;
    if (!c->enabled) {
        c->stats.n_disabled++;
        return;
    }
    if (c->n_accepted < h) {
        c->stats.n_no_context++;
        return;
    }
    if (c->in_loop) {
        c->stats.n_loop_unbiased++;   // see sm_sampler_ctx::in_loop
        return;
    }
    int32_t ctx[SM_KGW_MAX_H];
    current_ctx(c, ctx);
    uint8_t sk[16];
    sm_kgw_context_key(c->secret.data(), c->secret.size(), ctx, h, sk);

    // Special tokens never appear in detected text (the detector tokenizes without parsing
    // special tokens), so biasing them adds no signal. It does change behaviour: a red
    // end-of-generation token loses e^delta against every green token and the model stops
    // later or not at all. Instead each special token gets the factor by which the bias
    // scaled the mass of all other tokens, which keeps its probability exactly as without
    // the watermark (up to the skip_margin tail, < e^-skip_margin). Only tokens above the
    // cutoff can be biased, so the mass is summed over those alone; they are collected in
    // the same pass that finds the maximum (against the running maximum, a superset).
    const bool  keep_special = !c->special.empty();
    const bool  use_margin   = c->params.skip_margin > 0.0f;
    const float below        = use_margin ? c->delta + c->params.skip_margin : INFINITY;
    float mx = -INFINITY;
    c->special_seen.clear();
    c->live.clear();
    if (use_margin || keep_special) {
        const size_t nv = c->special.size();
        for (size_t i = 0; i < cur_p->size; i++) {
            const llama_token id = cur_p->data[i].id;
            const float l = cur_p->data[i].logit;
            if (l > mx) mx = l;
            if (!keep_special) continue;
            if (id >= 0 && (size_t) id < nv && c->special[id]) {
                c->special_seen.emplace_back(i, l);
            } else if (l >= mx - below) {
                c->live.emplace_back(i, l);
            }
        }
    }
    const float cutoff = use_margin ? mx - below : -INFINITY;
    double mass_before = 0.0;
    for (const auto & lv : c->live) {
        if (lv.second >= cutoff) mass_before += std::exp((double) (lv.second - mx));
    }

    const uint64_t evaluated = sm_kgw_bias_strided(
        sk, c->threshold, c->delta, cutoff, cur_p->data, cur_p->size, sizeof(llama_token_data),
        offsetof(llama_token_data, id), offsetof(llama_token_data, logit));

    if (!c->special_seen.empty() && mass_before > 0.0) {
        double mass_after = 0.0;
        for (const auto & lv : c->live) {
            if (lv.second >= cutoff) mass_after += std::exp((double) (cur_p->data[lv.first].logit - mx));
        }
        const float shift = (float) std::log(mass_after / mass_before);
        for (const auto & sp : c->special_seen) {
            cur_p->data[sp.first].logit = sp.second + shift;
        }
    }
    c->stats.n_evaluated += evaluated;
    c->stats.n_biased++;
    // logits changed: any previous sort order / selection is invalid
    cur_p->sorted = false;
    cur_p->selected = -1;
}

void sm_reset(llama_sampler * smpl) {
    auto * c = (sm_sampler_ctx *) smpl->ctx;
    c->ring_pos = 0;
    c->n_accepted = 0;
    std::memset(c->ring, 0, sizeof c->ring);
    c->generating = false;
    c->in_loop = false;
    c->n_gen = 0;
    c->ngrams.clear();
}

llama_sampler * sm_clone(const llama_sampler * smpl);

void sm_free(llama_sampler * smpl) {
    delete (sm_sampler_ctx *) smpl->ctx;
}

void sm_copy_state(const llama_sampler * src, llama_sampler * dst) {
    const auto * s = (const sm_sampler_ctx *) src->ctx;
    auto * d = (sm_sampler_ctx *) dst->ctx;
    std::memcpy(d->ring, s->ring, sizeof d->ring);
    d->ring_pos   = s->ring_pos;
    d->n_accepted = s->n_accepted;
    d->enabled    = s->enabled;
    d->generating = s->generating;
    d->in_loop    = s->in_loop;
    d->n_gen      = s->n_gen;
    d->tail       = s->tail;
    d->ngrams     = s->ngrams;
}

llama_sampler_i sm_iface = {
    /* .name              = */ sm_name,
    /* .accept            = */ sm_accept,
    /* .apply             = */ sm_apply,
    /* .reset             = */ sm_reset,
    /* .clone             = */ sm_clone,
    /* .free              = */ sm_free,
    /* .backend_init      = */ nullptr,   // CPU only: keeps the chain (from here on) on the CPU path
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
    /* .backend_reset     = */ nullptr,
    /* .copy_state        = */ sm_copy_state,
};

llama_sampler * sm_clone(const llama_sampler * smpl) {
    const auto * c = (const sm_sampler_ctx *) smpl->ctx;
    auto * n = new sm_sampler_ctx(*c);
    return llama_sampler_init(&sm_iface, n);
}

// ---- Gumbel (distortion-free) sampler --------------------------------------

struct gm_sampler_ctx {
    std::vector<uint8_t>               secret;
    stratum_mark_gumbel_sampler_params params;
    int32_t                            ring[SM_KGW_MAX_H];
    uint32_t                           ring_pos;
    uint64_t                           n_accepted;
    bool                               enabled;
    uint32_t                           seed_cur;
    std::mt19937                       rng;
    // contexts marked so far in this sequence -> bit j set if key j was used
    std::unordered_map<uint64_t, uint8_t> used;
    stratum_mark_sampler_stats         stats;
};

uint32_t gm_rng_seed(uint32_t seed) {
    if (seed != LLAMA_DEFAULT_SEED) return seed;
    static const bool rd_is_prng = std::random_device().entropy() == 0;
    if (rd_is_prng) return (uint32_t) std::chrono::system_clock::now().time_since_epoch().count();
    std::random_device rd;
    return rd();
}

const char * gm_name(const llama_sampler * /*smpl*/) {
    return "stratum-mark-gumbel";
}

void gm_accept(llama_sampler * smpl, llama_token token) {
    auto * c = (gm_sampler_ctx *) smpl->ctx;
    const uint32_t h = c->params.gumbel.h;
    c->ring[c->ring_pos] = token;
    c->ring_pos = (c->ring_pos + 1) % h;
    c->n_accepted++;
}

// p(i) = softmax of the logits the chain left; written into cur_p->data[i].p
void gm_softmax(llama_token_data_array * cur_p) {
    float mx = -INFINITY;
    for (size_t i = 0; i < cur_p->size; i++) mx = std::max(mx, cur_p->data[i].logit);
    double sum = 0.0;
    for (size_t i = 0; i < cur_p->size; i++) {
        const float e = std::exp(cur_p->data[i].logit - mx);
        cur_p->data[i].p = e;
        sum += e;
    }
    for (size_t i = 0; i < cur_p->size; i++) cur_p->data[i].p = (float) (cur_p->data[i].p / sum);
}

void gm_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * c = (gm_sampler_ctx *) smpl->ctx;
    const uint32_t h = c->params.gumbel.h;
    const double alpha = c->params.gumbel.alpha;
    c->stats.n_apply++;
    c->stats.n_candidates += cur_p->size;
    if (cur_p->size == 0) {
        cur_p->selected = -1;
        return;
    }
    gm_softmax(cur_p);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const double r = unif(c->rng);   // one draw per step: routing, or the unmarked sample

    int key = -1;
    uint64_t hc = 0;
    if (!c->enabled) {
        c->stats.n_disabled++;
    } else if (c->n_accepted < h) {
        c->stats.n_no_context++;
    } else {
        int32_t ctx[SM_KGW_MAX_H];
        for (uint32_t i = 0; i < h; i++) ctx[i] = c->ring[(c->ring_pos + i) % h];
        hc = ctx_hash(ctx, h);
        const auto it = c->used.find(hc);
        const uint8_t u = it == c->used.end() ? 0 : it->second;
        if (u == 0) {
            key = r < alpha ? 1 : 0;              // dual-key routing
        } else if (!(u & 1)) {
            key = 0;                              // second occurrence: the key not used yet
        } else if (!(u & 2) && alpha > 0.0) {
            key = 1;
        } else {
            c->stats.n_repeat_plain++;            // seen with every key: a mark would repeat the choice
        }
        if (key >= 0) {
            uint8_t sk[16];
            sm_gumbel_context_key(c->secret.data(), c->secret.size(), (unsigned) key, ctx, h, sk);
            // Gumbel-max: argmax log(u_v) / p_v picks v with probability exactly p_v
            double best = -INFINITY;
            int64_t arg = -1;
            for (size_t i = 0; i < cur_p->size; i++) {
                const float p = cur_p->data[i].p;
                if (!(p > 0.0f)) continue;
                const double v = std::log(sm_gumbel_uniform(sk, cur_p->data[i].id)) / (double) p;
                if (v > best) { best = v; arg = (int64_t) i; }
            }
            c->stats.n_evaluated += cur_p->size;
            if (arg >= 0) {
                c->used[hc] = (uint8_t) (u | (1u << key));
                c->stats.n_biased++;
                c->stats.n_key2 += key == 1;
                cur_p->selected = arg;
                return;
            }
        }
    }
    // unmarked step: inverse-CDF sample; r was not used for routing on this path
    double acc = 0.0;
    const double target = r;
    cur_p->selected = (int64_t) cur_p->size - 1;
    for (size_t i = 0; i < cur_p->size; i++) {
        acc += cur_p->data[i].p;
        if (target < acc) { cur_p->selected = (int64_t) i; break; }
    }
}

void gm_reset(llama_sampler * smpl) {
    auto * c = (gm_sampler_ctx *) smpl->ctx;
    c->ring_pos = 0;
    c->n_accepted = 0;
    std::memset(c->ring, 0, sizeof c->ring);
    c->used.clear();
    c->seed_cur = gm_rng_seed(c->params.seed);
    c->rng.seed(c->seed_cur);
}

llama_sampler * gm_clone(const llama_sampler * smpl);

void gm_free(llama_sampler * smpl) {
    delete (gm_sampler_ctx *) smpl->ctx;
}

void gm_copy_state(const llama_sampler * src, llama_sampler * dst) {
    const auto * s = (const gm_sampler_ctx *) src->ctx;
    auto * d = (gm_sampler_ctx *) dst->ctx;
    std::memcpy(d->ring, s->ring, sizeof d->ring);
    d->ring_pos   = s->ring_pos;
    d->n_accepted = s->n_accepted;
    d->enabled    = s->enabled;
    d->seed_cur   = s->seed_cur;
    d->rng        = s->rng;
    d->used       = s->used;
}

llama_sampler_i gm_iface = {
    /* .name              = */ gm_name,
    /* .accept            = */ gm_accept,
    /* .apply             = */ gm_apply,
    /* .reset             = */ gm_reset,
    /* .clone             = */ gm_clone,
    /* .free              = */ gm_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
    /* .backend_reset     = */ nullptr,
    /* .copy_state        = */ gm_copy_state,
};

llama_sampler * gm_clone(const llama_sampler * smpl) {
    const auto * c = (const gm_sampler_ctx *) smpl->ctx;
    auto * n = new gm_sampler_ctx(*c);
    return llama_sampler_init(&gm_iface, n);
}

} // namespace

extern "C" {

stratum_mark_sampler_params stratum_mark_sampler_default_params(void) {
    stratum_mark_sampler_params p;
    p.kgw = sm_kgw_default_params();
    p.skip_margin = 15.0f;
    p.loop_ngram = 0;
    return p;
}

llama_sampler * stratum_mark_sampler_init(const uint8_t * secret, size_t secret_len,
                                          const stratum_mark_sampler_params * params) {
    stratum_mark_sampler_params p = params ? *params : stratum_mark_sampler_default_params();
    if (sm_kgw_params_validate(&p.kgw) != 0 || !secret || secret_len == 0 || !(p.skip_margin >= 0.0f) ||
        p.loop_ngram > SM_LOOP_NGRAM_MAX) {
        return nullptr;
    }
    auto * c = new sm_sampler_ctx();
    c->secret.assign(secret, secret + secret_len);
    c->params    = p;
    c->threshold = sm_kgw_threshold(p.kgw.gamma);
    c->delta     = (float) p.kgw.delta;
    c->ring_pos  = 0;
    c->n_accepted = 0;
    c->enabled   = true;
    c->generating = false;
    c->in_loop   = false;
    c->n_gen     = 0;
    c->tail.assign(p.loop_ngram, 0);
    std::memset(c->ring, 0, sizeof c->ring);
    std::memset(&c->stats, 0, sizeof c->stats);
    return llama_sampler_init(&sm_iface, c);
}

stratum_mark_gumbel_sampler_params stratum_mark_gumbel_sampler_default_params(void) {
    stratum_mark_gumbel_sampler_params p;
    p.gumbel = sm_gumbel_default_params();
    p.seed = LLAMA_DEFAULT_SEED;
    return p;
}

llama_sampler * stratum_mark_gumbel_sampler_init(const uint8_t * secret, size_t secret_len,
                                                 const stratum_mark_gumbel_sampler_params * params) {
    const stratum_mark_gumbel_sampler_params p = params ? *params : stratum_mark_gumbel_sampler_default_params();
    if (sm_gumbel_params_validate(&p.gumbel) != 0 || !secret || secret_len == 0) return nullptr;
    auto * c = new gm_sampler_ctx();
    c->secret.assign(secret, secret + secret_len);
    c->params = p;
    c->ring_pos = 0;
    c->n_accepted = 0;
    c->enabled = true;
    std::memset(c->ring, 0, sizeof c->ring);
    std::memset(&c->stats, 0, sizeof c->stats);
    c->seed_cur = gm_rng_seed(p.seed);
    c->rng.seed(c->seed_cur);
    return llama_sampler_init(&gm_iface, c);
}

bool stratum_mark_sampler_set_vocab(llama_sampler * smpl, const llama_vocab * vocab) {
    if (!smpl || smpl->iface != &sm_iface || !vocab) return false;   // Gumbel needs no special-token handling
    auto * c = (sm_sampler_ctx *) smpl->ctx;
    const int32_t n = llama_vocab_n_tokens(vocab);
    c->special.assign((size_t) std::max(n, 0), 0);
    for (int32_t t = 0; t < n; t++) {
        if (llama_vocab_is_eog(vocab, t) || llama_vocab_is_control(vocab, t)) {
            c->special[t] = 1;
        }
    }
    return true;
}

bool stratum_mark_sampler_is(const llama_sampler * smpl) {
    return smpl && (smpl->iface == &sm_iface || smpl->iface == &gm_iface);
}

llama_sampler * stratum_mark_sampler_find(llama_sampler * smpl) {
    if (!smpl) return nullptr;
    if (stratum_mark_sampler_is(smpl)) return smpl;
    const char * name = llama_sampler_name(smpl);
    if (!name || std::strcmp(name, "chain") != 0) return nullptr;
    const int n = llama_sampler_chain_n(smpl);
    for (int i = 0; i < n; i++) {
        llama_sampler * s = llama_sampler_chain_get(smpl, i);
        if (stratum_mark_sampler_is(s)) return s;
    }
    return nullptr;
}

void stratum_mark_sampler_set_enabled(llama_sampler * smpl, bool enabled) {
    if (!smpl) return;
    if (smpl->iface == &sm_iface) ((sm_sampler_ctx *) smpl->ctx)->enabled = enabled;
    if (smpl->iface == &gm_iface) ((gm_sampler_ctx *) smpl->ctx)->enabled = enabled;
}

bool stratum_mark_sampler_get_stats(const llama_sampler * smpl, stratum_mark_sampler_stats * out) {
    if (!stratum_mark_sampler_is(smpl) || !out) return false;
    *out = smpl->iface == &sm_iface ? ((const sm_sampler_ctx *) smpl->ctx)->stats
                                    : ((const gm_sampler_ctx *) smpl->ctx)->stats;
    return true;
}

} // extern "C"
