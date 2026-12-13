#include "stratum_mark_llama.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <unordered_map>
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
    // (context, token) pairs already generated in this sequence. The detector counts each pair
    // once, so biasing a pair again adds no signal; it only rewards repetition loops whose
    // transitions happen to be green. Recording starts at the first apply(), so prompt
    // tokens (accepted before generation) do not count.
    bool                         generating;
    std::unordered_map<uint64_t, std::vector<int32_t>> seen;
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
    if (c->generating && c->n_accepted >= h && !c->params.bias_repeats) {
        int32_t ctx[SM_KGW_MAX_H];
        current_ctx(c, ctx);
        auto & v = c->seen[ctx_hash(ctx, h)];
        if (std::find(v.begin(), v.end(), token) == v.end()) {
            v.push_back(token);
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
    int32_t ctx[SM_KGW_MAX_H];
    current_ctx(c, ctx);
    uint8_t sk[16];
    sm_kgw_context_key(c->secret.data(), c->secret.size(), ctx, h, sk);

    const bool keep_special = !c->special.empty();
    float mx = -INFINITY;
    if (c->params.skip_margin > 0.0f || keep_special) {
        for (size_t i = 0; i < cur_p->size; i++) {
            mx = std::max(mx, cur_p->data[i].logit);
        }
    }
    const float cutoff = c->params.skip_margin > 0.0f ? mx - c->delta - c->params.skip_margin : -INFINITY;

    // Special tokens never appear in detected text (the detector tokenizes without parsing
    // special tokens), so biasing them adds no signal. It does change behaviour: a red
    // end-of-generation token loses e^delta against every green token and the model stops
    // later or not at all. Instead each special token gets the factor by which the bias
    // scaled the mass of all other tokens, which keeps its probability exactly as without
    // the watermark (up to the skip_margin tail, < e^-skip_margin).
    double mass_before = 0.0;
    c->special_seen.clear();
    if (keep_special) {
        const size_t nv = c->special.size();
        for (size_t i = 0; i < cur_p->size; i++) {
            const llama_token id = cur_p->data[i].id;
            const float l = cur_p->data[i].logit;
            if (id >= 0 && (size_t) id < nv && c->special[id]) {
                c->special_seen.emplace_back(i, l);
            } else if (l >= cutoff) {
                mass_before += std::exp((double) (l - mx));
            }
        }
    }

    const uint64_t evaluated = sm_kgw_bias_strided(
        sk, c->threshold, c->delta, cutoff, cur_p->data, cur_p->size, sizeof(llama_token_data),
        offsetof(llama_token_data, id), offsetof(llama_token_data, logit));

    // undo the bias for pairs this sequence already produced (see sm_sampler_ctx::seen)
    const auto it = c->seen.find(ctx_hash(ctx, h));
    if (it != c->seen.end()) {
        for (const int32_t tok : it->second) {
            if (!sm_kgw_is_green(sk, tok, c->threshold)) continue;
            size_t idx = cur_p->size;
            if (tok >= 0 && (size_t) tok < cur_p->size && cur_p->data[tok].id == tok) {
                idx = (size_t) tok;   // usual layout: full vocabulary in id order
            } else {
                for (size_t i = 0; i < cur_p->size; i++) {
                    if (cur_p->data[i].id == tok) { idx = i; break; }
                }
            }
            if (idx == cur_p->size) continue;
            float & l = cur_p->data[idx].logit;
            if (l - c->delta >= cutoff) {   // it was biased: original logit was above the cutoff
                l -= c->delta;
                c->stats.n_repeat_unbiased++;
            }
        }
    }

    if (!c->special_seen.empty() && mass_before > 0.0) {
        double mass_after = 0.0;
        size_t k = 0;   // special_seen is in index order
        for (size_t i = 0; i < cur_p->size; i++) {
            if (k < c->special_seen.size() && c->special_seen[k].first == i) {
                k++;
                continue;
            }
            const float l = cur_p->data[i].logit;
            if (l >= cutoff) {
                mass_after += std::exp((double) (l - mx));
            }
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
    c->seen.clear();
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
    d->seen       = s->seen;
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

} // namespace

extern "C" {

stratum_mark_sampler_params stratum_mark_sampler_default_params(void) {
    stratum_mark_sampler_params p;
    p.kgw = sm_kgw_default_params();
    p.skip_margin = 15.0f;
    p.bias_repeats = false;
    return p;
}

llama_sampler * stratum_mark_sampler_init(const uint8_t * secret, size_t secret_len,
                                          const stratum_mark_sampler_params * params) {
    stratum_mark_sampler_params p = params ? *params : stratum_mark_sampler_default_params();
    if (sm_kgw_params_validate(&p.kgw) != 0 || !secret || secret_len == 0 || !(p.skip_margin >= 0.0f)) {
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
    std::memset(c->ring, 0, sizeof c->ring);
    std::memset(&c->stats, 0, sizeof c->stats);
    return llama_sampler_init(&sm_iface, c);
}

bool stratum_mark_sampler_set_vocab(llama_sampler * smpl, const llama_vocab * vocab) {
    if (!stratum_mark_sampler_is(smpl) || !vocab) return false;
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
    return smpl && smpl->iface == &sm_iface;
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
    if (stratum_mark_sampler_is(smpl)) {
        ((sm_sampler_ctx *) smpl->ctx)->enabled = enabled;
    }
}

bool stratum_mark_sampler_get_stats(const llama_sampler * smpl, stratum_mark_sampler_stats * out) {
    if (!stratum_mark_sampler_is(smpl) || !out) return false;
    *out = ((const sm_sampler_ctx *) smpl->ctx)->stats;
    return true;
}

} // extern "C"
