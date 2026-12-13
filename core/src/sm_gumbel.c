#include "stratum_mark/sm_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const uint8_t GUMBEL_DOMAIN[6] = {'S', 'M', 'G', 'M', 'B', '1'};

sm_gumbel_params sm_gumbel_default_params(void) {
    sm_gumbel_params p = {0.1, 3};
    return p;
}

int sm_gumbel_params_validate(const sm_gumbel_params *p) {
    if (!p) return -1;
    if (!(p->alpha >= 0.0 && p->alpha <= 0.5)) return -2;
    if (p->h < 1 || p->h > SM_KGW_MAX_H) return -4;
    return 0;
}

static void put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

void sm_gumbel_context_key(const uint8_t *secret, size_t secret_len, unsigned j,
                           const int32_t *ctx, uint32_t h, uint8_t sip_key[16]) {
    uint8_t msg[sizeof GUMBEL_DOMAIN + 1 + 4 + 4 * SM_KGW_MAX_H];
    if (h > SM_KGW_MAX_H) h = SM_KGW_MAX_H;
    size_t n = 0;
    memcpy(msg, GUMBEL_DOMAIN, sizeof GUMBEL_DOMAIN);
    n += sizeof GUMBEL_DOMAIN;
    msg[n++] = (uint8_t)(j & 1u);
    put_u32le(msg + n, h);
    n += 4;
    for (uint32_t i = 0; i < h; i++, n += 4) put_u32le(msg + n, (uint32_t)ctx[i]);
    uint8_t mac[32];
    sm_hmac_sha256(secret, secret_len, msg, n, mac);
    memcpy(sip_key, mac, 16);
}

double sm_gumbel_uniform(const uint8_t sip_key[16], int32_t token) {
    /* 52 bits + 0.5: exact in a double, never 0 or 1, and 1 - u is exact too */
    const uint64_t m = sm_siphash24_u32(sip_key, (uint32_t)token) >> 12;
    return ((double)m + 0.5) * 0x1p-52;
}

/* ---- statistics -------------------------------------------------------- */

double sm_log_gamma_q(double a, double x) {
    if (!(a > 0.0) || isnan(x)) return NAN;
    if (x <= 0.0) return 0.0;
    if (isinf(x)) return -INFINITY;
    const double lpre = -x + a * log(x) - lgamma(a);   /* ln(x^a e^-x / Gamma(a)) */
    const double eps = 1e-15;
    if (x < a + 1.0) {
        /* series for P(a, x); Q = 1 - P is not small here */
        double ap = a, del = 1.0 / a, sum = del;
        for (int i = 0; i < 1000000; i++) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (fabs(del) < fabs(sum) * eps) break;
        }
        const double P = exp(lpre) * sum;
        return P >= 1.0 ? -INFINITY : log1p(-P);
    }
    /* continued fraction for Q(a, x), modified Lentz */
    const double tiny = 1e-300;
    double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, f = d;
    for (int i = 1; i < 1000000; i++) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (fabs(d) < tiny) d = tiny;
        c = b + an / c;
        if (fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double dl = d * c;
        f *= dl;
        if (fabs(dl - 1.0) < eps) break;
    }
    return lpre + log(f);
}

/* ln P(Z >= z) for a standard normal Z */
static double log_norm_sf(double z) {
    if (z < 37.0) return log(0.5 * erfc(z / sqrt(2.0)));
    /* asymptotic expansion, erfc underflows here */
    const double z2 = z * z;
    return -0.5 * z2 - log(z) - 0.5 * log(2.0 * M_PI) + log1p(-1.0 / z2 + 3.0 / (z2 * z2));
}

double sm_z_from_log_p(double log_p) {
    if (isnan(log_p)) return NAN;
    if (log_p >= 0.0) return -INFINITY;
    if (isinf(log_p)) return INFINITY;
    /* Newton on ln P(Z >= z) = log_p, monotone and concave in z */
    double z = log_p < log(0.5) ? sqrt(-2.0 * log_p) : -sqrt(-2.0 * log1p(-exp(log_p)));
    for (int i = 0; i < 100; i++) {
        const double ls = log_norm_sf(z);
        /* d/dz ln Q(z) = -phi(z) / Q(z) */
        const double dls = -exp(-0.5 * z * z - 0.5 * log(2.0 * M_PI) - ls);
        const double step = (ls - log_p) / dls;
        z -= step;
        if (fabs(step) < 1e-12 * (1.0 + fabs(z))) break;
    }
    return z;
}


/* ---- tail of a weighted sum of exponentials (Lugannani-Rice) ----------- */
/*
 * Under H0, s(i) = (1 - alpha) E + alpha E' with E, E' ~ Exp(1), so the score
 * sum_i w(i) s(i) is a sum of exponentials with scales w(i)(1 - alpha) and
 * w(i) alpha. Its cumulant generating function is exact:
 *   K(t) = -sum_j ln(1 - b_j t),  t < 1 / max b_j
 * and the Lugannani-Rice saddlepoint formula gives the right tail with small
 * relative error far into it, where a moment-matched Gamma is too liberal
 * once the weights differ.
 */
typedef struct { const double *w; size_t n; double a; } sp_sum;

static void sp_cgf(const sp_sum *s, double t, double *K, double *K1, double *K2) {
    double k = 0.0, k1 = 0.0, k2 = 0.0;
    const size_t m = s->w ? s->n : 1;
    for (size_t i = 0; i < m; i++) {
        const double w = s->w ? s->w[i] : 1.0;
        const double b[2] = {w * (1.0 - s->a), w * s->a};
        for (int j = 0; j < 2; j++) {
            if (!(b[j] > 0.0)) continue;
            const double q = 1.0 - b[j] * t;
            k += -log(q);
            k1 += b[j] / q;
            k2 += (b[j] / q) * (b[j] / q);
        }
    }
    if (!s->w) { k *= (double)s->n; k1 *= (double)s->n; k2 *= (double)s->n; }
    *K = k; *K1 = k1; *K2 = k2;
}

double sm_gumbel_log_sf(double alpha, const double *weights, size_t n, double x) {
    sp_sum s = {weights, n, alpha};
    double K, mean, var;
    sp_cgf(&s, 0.0, &K, &mean, &var);
    if (!(mean > 0.0)) return 0.0;
    if (!(x > 0.0)) return 0.0;
    double bmax = 0.0;
    const size_t m = weights ? n : 1;
    for (size_t i = 0; i < m; i++) {
        const double w = weights ? weights[i] : 1.0;
        const double b = w * (alpha > 0.5 ? alpha : 1.0 - alpha);
        if (b > bmax) bmax = b;
    }
    /* K'(t) = x on (lo, 1/bmax): K' is increasing */
    double hi = 1.0 / bmax, lo = -1.0, t = 0.0, K1, K2;
    for (int i = 0; i < 200; i++) {
        sp_cgf(&s, lo, &K, &K1, &K2);
        if (K1 <= x) break;
        lo *= 2.0;
    }
    for (int i = 0; i < 300; i++) {
        sp_cgf(&s, t, &K, &K1, &K2);
        const double f = K1 - x;
        if (fabs(f) <= 1e-13 * x) break;
        if (f > 0.0) hi = t; else lo = t;
        double tn = t - f / K2;
        if (!(tn > lo && tn < hi)) tn = 0.5 * (lo + hi);
        if (tn == t) break;
        t = tn;
    }
    sp_cgf(&s, t, &K, &K1, &K2);
    const double w2 = 2.0 * (t * x - K);
    const double w = copysign(sqrt(w2 > 0.0 ? w2 : 0.0), t), u = t * sqrt(K2);
    if (fabs(w) < 1e-3 || fabs(u) < 1e-8) {
        /* at the mean the formula is 0/0: Edgeworth with the exact skewness instead */
        double k3 = 0.0;
        for (size_t i = 0; i < m; i++) {
            const double ww = weights ? weights[i] : 1.0;
            k3 += 2.0 * (pow(ww * (1.0 - alpha), 3) + pow(ww * alpha, 3));
        }
        if (!weights) k3 *= (double)n;
        const double zn = (x - mean) / sqrt(var), g1 = k3 / pow(var, 1.5);
        const double P = exp(log_norm_sf(zn)) + exp(-0.5 * zn * zn) / sqrt(2.0 * M_PI) * g1 / 6.0 * (zn * zn - 1.0);
        return log(P);
    }
    const double lq = log_norm_sf(w);
    const double ratio = exp(-0.5 * w * w - 0.5 * log(2.0 * M_PI) - lq) * (1.0 / u - 1.0 / w);
    return ratio > -1.0 ? lq + log1p(ratio) : lq;
}

/* ---- scoring ----------------------------------------------------------- */

typedef struct { uint32_t w[SM_KGW_MAX_H + 1]; uint32_t pos; } gmb_rec;

static int cmp_rec(const void *a, const void *b) {
    const int c = memcmp(((const gmb_rec *)a)->w, ((const gmb_rec *)b)->w, sizeof(((gmb_rec *)0)->w));
    if (c) return c;
    const uint32_t pa = ((const gmb_rec *)a)->pos, pb = ((const gmb_rec *)b)->pos;
    return (pa > pb) - (pa < pb);   /* first occurrence first */
}

int sm_gumbel_score_weighted(const uint8_t *secret, size_t secret_len,
                             const sm_gumbel_params *p,
                             const int32_t *tokens, const double *weights, size_t n_tokens,
                             sm_gumbel_score *out, double *token_scores) {
    if (!out || sm_gumbel_params_validate(p) != 0) return -1;
    if (n_tokens > 0 && !tokens) return -1;
    memset(out, 0, sizeof *out);
    out->n_tokens = (uint32_t)n_tokens;
    out->p_value = 1.0;
    if (token_scores) for (size_t i = 0; i < n_tokens; i++) token_scores[i] = -1.0;
    const uint32_t h = p->h;
    if (n_tokens <= h) return 0;
    const size_t n_pos = n_tokens - h;
    gmb_rec *recs = (gmb_rec *)calloc(n_pos, sizeof(gmb_rec));
    double *ws = weights ? (double *)malloc(n_pos * sizeof(double)) : NULL;
    if (!recs || (weights && !ws)) { free(recs); free(ws); return -2; }
    for (size_t i = 0; i < n_pos; i++) {
        for (uint32_t j = 0; j <= h; j++) recs[i].w[j] = (uint32_t)tokens[i + j];
        recs[i].pos = (uint32_t)(i + h);
    }
    qsort(recs, n_pos, sizeof(gmb_rec), cmp_rec);

    const double a = p->alpha;
    uint32_t scored = 0;
    double S = 0.0;
    for (size_t i = 0; i < n_pos; i++) {
        if (i > 0 && memcmp(recs[i].w, recs[i - 1].w, sizeof recs[i].w) == 0) continue;
        int32_t ctx[SM_KGW_MAX_H];
        for (uint32_t j = 0; j < h; j++) ctx[j] = (int32_t)recs[i].w[j];
        const int32_t tok = (int32_t)recs[i].w[h];
        uint8_t sk[16];
        sm_gumbel_context_key(secret, secret_len, 0, ctx, h, sk);
        double s = (1.0 - a) * -log1p(-sm_gumbel_uniform(sk, tok));
        if (a > 0.0) {
            sm_gumbel_context_key(secret, secret_len, 1, ctx, h, sk);
            s += a * -log1p(-sm_gumbel_uniform(sk, tok));
        }
        const double w = weights ? weights[recs[i].pos] : 1.0;
        if (token_scores) token_scores[recs[i].pos] = s;
        if (weights) {
            if (!(w > 0.0)) continue;   /* weight 0: not scored */
            ws[scored] = w;
        }
        S += w * s;
        scored++;
    }
    free(recs);

    out->n_scored = scored;
    out->score = S;
    if (scored == 0) { free(ws); return 0; }
    const double lq = sm_gumbel_log_sf(a, ws, scored, S);
    free(ws);
    out->p_value = exp(lq);
    out->log10_p = lq / log(10.0);
    out->z = sm_z_from_log_p(lq);
    return 0;
}

int sm_gumbel_score_tokens(const uint8_t *secret, size_t secret_len,
                           const sm_gumbel_params *p,
                           const int32_t *tokens, size_t n_tokens, sm_gumbel_score *out) {
    return sm_gumbel_score_weighted(secret, secret_len, p, tokens, NULL, n_tokens, out, NULL);
}

/* digamma for x > 0: recurrence up to 6, then the asymptotic series */
static double digamma(double x) {
    double r = 0.0;
    while (x < 6.0) { r -= 1.0 / x; x += 1.0; }
    const double f = 1.0 / (x * x);
    return r + log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
}

double sm_gumbel_token_weight(double p) {
    if (!(p > 0.0)) p = 1e-12;
    if (p > 1.0) p = 1.0;
    /* E[-ln(1 - u)] - 1 for the token Gumbel-max picks with probability p: u = W^p, W ~ U(0,1) */
    double m = digamma(1.0 + 1.0 / p) + 0.57721566490153286 - 1.0;
    if (m > SM_GUMBEL_WEIGHT_CAP) m = SM_GUMBEL_WEIGHT_CAP;
    if (m < 0.0) m = 0.0;
    return m + SM_GUMBEL_WEIGHT_FLOOR;
}
