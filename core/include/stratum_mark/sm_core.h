/*
 * Stratum Mark core: seeding, green-list membership and scoring.
 *
 * Shared by the llama.cpp sampler (generation side) and the detectors
 * (C and the Python port in detector-py, which must stay bit-identical;
 * see core/testvectors/).
 *
 * Scheme "kgw", version 1 (after Kirchenbauer et al. 2023):
 *
 *   ctx_seed  = HMAC-SHA256(secret_key,
 *                           "SMKGW1" || u32le(h) || u32le(t[i-h]) .. u32le(t[i-1]))
 *   sip_key   = ctx_seed[0..16)
 *   green(v)  = (SipHash-2-4(sip_key, u32le(v)) >> 32) < floor(gamma * 2^32)
 *
 * The green list depends only on the previous h token ids and the key, never on
 * logits, so it is identical across quantisation levels and devices.
 * Membership is a per-token PRF rather than an explicit permutation: each
 * vocabulary entry is green with probability gamma, independently. Under H0
 * (text not generated with this key) every scored token is green with
 * probability gamma, which is exactly what the z-test needs, and detection
 * costs O(1) per token without knowing the vocabulary size.
 */
#ifndef STRATUM_MARK_SM_CORE_H
#define STRATUM_MARK_SM_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM_SCHEME_KGW          "kgw"
#define SM_KGW_VERSION         1
#define SM_KGW_MAX_H           16
#define SM_MIN_SCORED_TOKENS   50   /* below this the verdict is "insufficient" */
#define SM_DEFAULT_Z_THRESHOLD 4.0

/* ---- primitives -------------------------------------------------------- */

void     sm_sha256(const uint8_t *msg, size_t len, uint8_t out[32]);
void     sm_hmac_sha256(const uint8_t *key, size_t key_len,
                        const uint8_t *msg, size_t msg_len, uint8_t out[32]);
uint64_t sm_siphash24(const uint8_t key[16], const uint8_t *msg, size_t len);

/* ---- KGW --------------------------------------------------------------- */

typedef struct sm_kgw_params {
    double   gamma;  /* green fraction, (0,1), default 0.25 */
    double   delta;  /* logit bias for green tokens, default 2.0 */
    uint32_t h;      /* context width in tokens, 1..SM_KGW_MAX_H, default 1 */
} sm_kgw_params;

sm_kgw_params sm_kgw_default_params(void);

/* 0 if the parameters are usable, negative otherwise. */
int sm_kgw_params_validate(const sm_kgw_params *p);

/* floor(gamma * 2^32), the comparison threshold for the top 32 hash bits. */
uint32_t sm_kgw_threshold(double gamma);

/* Derives the per-position SipHash key from the h previous tokens. */
void sm_kgw_context_key(const uint8_t *secret, size_t secret_len,
                        const int32_t *ctx, uint32_t h, uint8_t sip_key[16]);

/* 1 if token is green under sip_key, else 0. */
int sm_kgw_is_green(const uint8_t sip_key[16], int32_t token, uint32_t threshold);

/* Fills mask[0..n_vocab) with 0/1 green flags. */
void sm_kgw_green_mask(const uint8_t sip_key[16], uint32_t threshold,
                       int32_t n_vocab, uint8_t *mask);

/*
 * Hot path for samplers: for n records of `stride` bytes starting at base, with
 * an int32 token id at offset id_off and a float logit at offset logit_off,
 * adds delta to the logit of every green token whose logit is >= cutoff
 * (use -INFINITY to process all). Returns the number of evaluated records.
 */
size_t sm_kgw_bias_strided(const uint8_t sip_key[16], uint32_t threshold, float delta, float cutoff,
                           void *base, size_t n, size_t stride, size_t id_off, size_t logit_off);

typedef struct sm_score {
    uint32_t n_tokens;    /* tokens given */
    uint32_t n_scored;    /* unique (context, token) pairs scored */
    uint32_t n_green;     /* green among scored */
    double   z;           /* (G - gamma T) / sqrt(T gamma (1-gamma)) */
    double   p_value;     /* one-sided, normal approximation */
} sm_score;

/*
 * Scores a token sequence. Positions 0..h-1 have no full context and are
 * skipped; repeated (context, token) pairs are counted once.
 * Returns 0 on success, negative on invalid input / allocation failure.
 */
int sm_kgw_score(const uint8_t *secret, size_t secret_len,
                 const sm_kgw_params *p,
                 const int32_t *tokens, size_t n_tokens, sm_score *out);

/* z -> one-sided p-value, P(Z >= z). */
double sm_p_value_from_z(double z);

/* Verdict strings: "watermarked", "not_watermarked", "insufficient". */
const char *sm_verdict(const sm_score *s, double z_threshold);


/* ---- Gumbel (distortion-free) ------------------------------------------ */
/*
 * Scheme "gumbel", version 1 (Gumbel-max sampling after Aaronson 2023, with the
 * dual-key routing of Meta's TextSeal, 2026; implemented from the papers):
 *
 *   ctx_seed(j) = HMAC-SHA256(secret_key,
 *                   "SMGMB1" || u8(j) || u32le(h) || u32le(t[i-h]) .. u32le(t[i-1]))   j = 0, 1
 *   sip_key(j)  = ctx_seed(j)[0..16)
 *   u_j(v)      = ((SipHash-2-4(sip_key(j), u32le(v)) >> 12) + 0.5) * 2^-52      in (0, 1)
 *
 * Generation: at each step key j = 1 is chosen with probability alpha, else j = 0,
 * and the token is argmax_v log(u_j(v)) / p(v), where p is the final sampling
 * distribution (after temperature, top-k, top-p). Each token keeps exactly its
 * probability p(v): the text distribution is unchanged.
 * Detection: s(i) = (1 - alpha) * -ln(1 - u_0(t_i)) + alpha * -ln(1 - u_1(t_i)) over
 * unique (context, token) pairs; S = sum_i w(i) s(i), w = 1 without a model.
 * Under H0, S is a sum of independent exponentials with scales w(1 - alpha) and
 * w alpha; its tail comes from the saddlepoint (Lugannani-Rice) approximation of
 * that exact distribution. The p-value is reported with the equivalent normal z
 * (P(Z >= z) = p), so verdicts use the same z threshold as KGW.
 * Weights (optional): a model that gives the probability p(i) of each token
 * (ideally the generating model, or a smaller one of its family) lets low-entropy
 * tokens, which carry almost no mark, count less. The weight is the expected
 * excess score of a marked token, E[s | p] - 1 = digamma(1 + 1/p) + gamma_E - 1,
 * the locally most powerful linear weight. The weights depend on the text only,
 * never on the key, so the H0 distribution above stays exact.
 */
#define SM_SCHEME_GUMBEL      "gumbel"
#define SM_GUMBEL_VERSION     1

typedef struct sm_gumbel_params {
    double   alpha;  /* probability of the second key, [0, 0.5], default 0.1 */
    uint32_t h;      /* context width in tokens, 1..SM_KGW_MAX_H, default 3 */
} sm_gumbel_params;

sm_gumbel_params sm_gumbel_default_params(void);
int sm_gumbel_params_validate(const sm_gumbel_params *p);

/* Per-position SipHash key for key index j (0 or 1). */
void sm_gumbel_context_key(const uint8_t *secret, size_t secret_len, unsigned j,
                           const int32_t *ctx, uint32_t h, uint8_t sip_key[16]);

/* u_j(token) in (0, 1). */
double sm_gumbel_uniform(const uint8_t sip_key[16], int32_t token);

typedef struct sm_gumbel_score {
    uint32_t n_tokens;    /* tokens given */
    uint32_t n_scored;    /* unique (context, token) pairs scored */
    double   score;       /* sum of s(i); expectation n_scored without watermark */
    double   z;           /* equivalent normal score: P(Z >= z) = p_value */
    double   p_value;     /* one-sided, Gamma approximation */
    double   log10_p;     /* log10(p_value), finite where p_value underflows */
} sm_gumbel_score;

int sm_gumbel_score_tokens(const uint8_t *secret, size_t secret_len,
                           const sm_gumbel_params *p,
                           const int32_t *tokens, size_t n_tokens, sm_gumbel_score *out);

/* As sm_gumbel_score_tokens, with weights[i] per token position (0 = not scored;
   see sm_gumbel_token_weight). token_scores (optional, n_tokens entries) receives
   s(i) per position, -1 where not scored. */
int sm_gumbel_score_weighted(const uint8_t *secret, size_t secret_len,
                             const sm_gumbel_params *p,
                             const int32_t *tokens, const double *weights, size_t n_tokens,
                             sm_gumbel_score *out, double *token_scores);

#define SM_GUMBEL_WEIGHT_CAP   3.0
#define SM_GUMBEL_WEIGHT_FLOOR 0.05

/* Detection weight of a token the model gives probability p (at temperature 1). */
double sm_gumbel_token_weight(double p);

/* ln P(sum_i w_i ((1 - alpha) E_i + alpha E'_i) >= x), E iid Exp(1); weights NULL = n ones. */
double sm_gumbel_log_sf(double alpha, const double *weights, size_t n, double x);

/* ln Q(a, x), the regularized upper incomplete gamma function. */
double sm_log_gamma_q(double a, double x);

/* z with P(Z >= z) = exp(log_p), for log_p <= 0. */
double sm_z_from_log_p(double log_p);

/* 64-bit SipHash-2-4 of a single u32le message (the per-token PRF). */
uint64_t sm_siphash24_u32(const uint8_t key[16], uint32_t m);

#ifdef __cplusplus
}
#endif

#endif
