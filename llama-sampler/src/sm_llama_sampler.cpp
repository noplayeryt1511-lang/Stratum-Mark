#include "stratum_mark_llama.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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
};

const char * sm_name(const llama_sampler * /*smpl*/) {
    return "stratum-mark";
}

void sm_accept(llama_sampler * smpl, llama_token token) {
    auto * c = (sm_sampler_ctx *) smpl->ctx;
    const uint32_t h = c->params.kgw.h;
    c->ring[c->ring_pos] = token;
    c->ring_pos = (c->ring_pos + 1) % h;
    c->n_accepted++;
}

void sm_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * c = (sm_sampler_ctx *) smpl->ctx;
    const uint32_t h = c->params.kgw.h;
    c->stats.n_apply++;
    c->stats.n_candidates += cur_p->size;
    if (!c->enabled) {
        c->stats.n_disabled++;
        return;
    }
    if (c->n_accepted < h) {
        c->stats.n_no_context++;
        return;
    }
    // context in chronological order: oldest .. newest
    int32_t ctx[SM_KGW_MAX_H];
    for (uint32_t i = 0; i < h; i++) {
        ctx[i] = c->ring[(c->ring_pos + i) % h];
    }
    uint8_t sk[16];
    sm_kgw_context_key(c->secret.data(), c->secret.size(), ctx, h, sk);

    float cutoff = -INFINITY;
    if (c->params.skip_margin > 0.0f) {
        float mx = -INFINITY;
        for (size_t i = 0; i < cur_p->size; i++) {
            mx = std::max(mx, cur_p->data[i].logit);
        }
        cutoff = mx - c->delta - c->params.skip_margin;
    }
    uint64_t evaluated = 0;
    for (size_t i = 0; i < cur_p->size; i++) {
        llama_token_data & d = cur_p->data[i];
        if (!(d.logit >= cutoff)) {   // also skips -inf / NaN
            continue;
        }
        evaluated++;
        if (sm_kgw_is_green(sk, d.id, c->threshold)) {
            d.logit += c->delta;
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
    p.skip_margin = 25.0f;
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
    std::memset(c->ring, 0, sizeof c->ring);
    std::memset(&c->stats, 0, sizeof c->stats);
    return llama_sampler_init(&sm_iface, c);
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
