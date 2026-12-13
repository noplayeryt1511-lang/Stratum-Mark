#include "stratum_mark/sm_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const uint8_t KGW_DOMAIN[6] = {'S', 'M', 'K', 'G', 'W', '1'};

sm_kgw_params sm_kgw_default_params(void) {
    sm_kgw_params p = {0.25, 2.0, 1};
    return p;
}

int sm_kgw_params_validate(const sm_kgw_params *p) {
    if (!p) return -1;
    if (!(p->gamma > 0.0 && p->gamma < 1.0)) return -2;
    if (!(p->delta >= 0.0) || !isfinite(p->delta)) return -3;
    if (p->h < 1 || p->h > SM_KGW_MAX_H) return -4;
    return 0;
}

uint32_t sm_kgw_threshold(double gamma) {
    if (gamma <= 0.0) return 0;
    if (gamma >= 1.0) return UINT32_MAX;
    /* gamma * 2^32 is exact in binary floating point; floor matches Python int() */
    return (uint32_t)floor(gamma * 4294967296.0);
}

static void put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

void sm_kgw_context_key(const uint8_t *secret, size_t secret_len,
                        const int32_t *ctx, uint32_t h, uint8_t sip_key[16]) {
    uint8_t msg[sizeof KGW_DOMAIN + 4 + 4 * SM_KGW_MAX_H];
    if (h > SM_KGW_MAX_H) h = SM_KGW_MAX_H;
    size_t n = 0;
    memcpy(msg, KGW_DOMAIN, sizeof KGW_DOMAIN);
    n += sizeof KGW_DOMAIN;
    put_u32le(msg + n, h);
    n += 4;
    for (uint32_t i = 0; i < h; i++, n += 4) put_u32le(msg + n, (uint32_t)ctx[i]);
    uint8_t mac[32];
    sm_hmac_sha256(secret, secret_len, msg, n, mac);
    memcpy(sip_key, mac, 16);
}

/* SipHash-2-4 specialised for a 4-byte little-endian message (hot path). */
#define ROTL64(x, b) (uint64_t)(((x) << (b)) | ((x) >> (64 - (b))))
#define SIPROUND                                                      \
    do {                                                              \
        v0 += v1; v1 = ROTL64(v1, 13); v1 ^= v0; v0 = ROTL64(v0, 32); \
        v2 += v3; v3 = ROTL64(v3, 16); v3 ^= v2;                      \
        v0 += v3; v3 = ROTL64(v3, 21); v3 ^= v0;                      \
        v2 += v1; v1 = ROTL64(v1, 17); v1 ^= v2; v2 = ROTL64(v2, 32); \
    } while (0)

static inline uint64_t sip24_u32(uint64_t k0, uint64_t k1, uint32_t m) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    uint64_t b = ((uint64_t)4 << 56) | (uint64_t)m;
    v3 ^= b;
    SIPROUND; SIPROUND;
    v0 ^= b;
    v2 ^= 0xff;
    SIPROUND; SIPROUND; SIPROUND; SIPROUND;
    return v0 ^ v1 ^ v2 ^ v3;
}

static void split_key(const uint8_t key[16], uint64_t *k0, uint64_t *k1) {
    uint64_t a = 0, b = 0;
    for (int i = 7; i >= 0; i--) {
        a = (a << 8) | key[i];
        b = (b << 8) | key[8 + i];
    }
    *k0 = a;
    *k1 = b;
}

uint64_t sm_siphash24_u32(const uint8_t key[16], uint32_t m) {
    uint64_t k0, k1;
    split_key(key, &k0, &k1);
    return sip24_u32(k0, k1, m);
}

int sm_kgw_is_green(const uint8_t sip_key[16], int32_t token, uint32_t threshold) {
    uint64_t k0, k1;
    split_key(sip_key, &k0, &k1);
    return (uint32_t)(sip24_u32(k0, k1, (uint32_t)token) >> 32) < threshold;
}

void sm_kgw_green_mask(const uint8_t sip_key[16], uint32_t threshold,
                       int32_t n_vocab, uint8_t *mask) {
    uint64_t k0, k1;
    split_key(sip_key, &k0, &k1);
    for (int32_t v = 0; v < n_vocab; v++) {
        mask[v] = (uint32_t)(sip24_u32(k0, k1, (uint32_t)v) >> 32) < threshold;
    }
}

size_t sm_kgw_bias_strided(const uint8_t sip_key[16], uint32_t threshold, float delta, float cutoff,
                           void *base, size_t n, size_t stride, size_t id_off, size_t logit_off) {
    uint64_t k0, k1;
    split_key(sip_key, &k0, &k1);
    uint8_t *p = (uint8_t *)base;
    size_t evaluated = 0;
    for (size_t i = 0; i < n; i++, p += stride) {
        float lg;
        memcpy(&lg, p + logit_off, sizeof lg);
        if (!(lg >= cutoff)) continue; /* also skips -inf and NaN */
        int32_t id;
        memcpy(&id, p + id_off, sizeof id);
        evaluated++;
        if ((uint32_t)(sip24_u32(k0, k1, (uint32_t)id) >> 32) < threshold) {
            lg += delta;
            memcpy(p + logit_off, &lg, sizeof lg);
        }
    }
    return evaluated;
}

double sm_p_value_from_z(double z) {
    return 0.5 * erfc(z / sqrt(2.0));
}

/* ---- scoring ----------------------------------------------------------- */

/* fixed-size records keep the comparator free of global state (thread-safe) */
typedef struct { uint32_t w[SM_KGW_MAX_H + 1]; } kgw_rec;

static int cmp_rec(const void *a, const void *b) {
    return memcmp(a, b, sizeof(kgw_rec));
}

int sm_kgw_score(const uint8_t *secret, size_t secret_len,
                 const sm_kgw_params *p,
                 const int32_t *tokens, size_t n_tokens, sm_score *out) {
    if (!out || sm_kgw_params_validate(p) != 0) return -1;
    if (n_tokens > 0 && !tokens) return -1;
    memset(out, 0, sizeof *out);
    out->n_tokens = (uint32_t)n_tokens;
    const uint32_t h = p->h;
    if (n_tokens <= h) {
        out->p_value = 1.0;
        return 0;
    }
    const size_t n_pos = n_tokens - h;
    kgw_rec *recs = (kgw_rec *)calloc(n_pos, sizeof(kgw_rec));
    if (!recs) return -2;
    for (size_t i = 0; i < n_pos; i++) {
        for (uint32_t j = 0; j <= h; j++) recs[i].w[j] = (uint32_t)tokens[i + j];
    }
    qsort(recs, n_pos, sizeof(kgw_rec), cmp_rec);

    const uint32_t thr = sm_kgw_threshold(p->gamma);
    uint32_t scored = 0, green = 0;
    for (size_t i = 0; i < n_pos; i++) {
        if (i > 0 && memcmp(&recs[i], &recs[i - 1], sizeof(kgw_rec)) == 0) continue;
        uint8_t sk[16];
        int32_t ctx[SM_KGW_MAX_H];
        for (uint32_t j = 0; j < h; j++) ctx[j] = (int32_t)recs[i].w[j];
        sm_kgw_context_key(secret, secret_len, ctx, h, sk);
        scored++;
        green += (uint32_t)sm_kgw_is_green(sk, (int32_t)recs[i].w[h], thr);
    }
    free(recs);

    const double g = p->gamma, T = (double)scored;
    out->n_scored = scored;
    out->n_green = green;
    out->z = scored ? (green - g * T) / sqrt(T * g * (1.0 - g)) : 0.0;
    out->p_value = sm_p_value_from_z(out->z);
    return 0;
}

const char *sm_verdict(const sm_score *s, double z_threshold) {
    if (!s || s->n_scored < SM_MIN_SCORED_TOKENS) return "insufficient";
    return s->z >= z_threshold ? "watermarked" : "not_watermarked";
}
