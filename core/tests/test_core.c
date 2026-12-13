#include "stratum_mark/sm_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures = 0;
#define CHECK(cond, ...)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            failures++;                                       \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                     \
            fputc('\n', stderr);                              \
        }                                                     \
    } while (0)

static void tohex(const uint8_t *p, size_t n, char *out) {
    for (size_t i = 0; i < n; i++) sprintf(out + 2 * i, "%02x", p[i]);
}

static void test_sha256(void) {
    uint8_t d[32];
    char hx[65];
    sm_sha256((const uint8_t *)"abc", 3, d);
    tohex(d, 32, hx);
    CHECK(!strcmp(hx, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), "sha256(abc)=%s", hx);
    sm_sha256((const uint8_t *)"", 0, d);
    tohex(d, 32, hx);
    CHECK(!strcmp(hx, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"), "sha256('')=%s", hx);
    const char *m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    sm_sha256((const uint8_t *)m, strlen(m), d);
    tohex(d, 32, hx);
    CHECK(!strcmp(hx, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"), "sha256(448bit)=%s", hx);
}

static void test_hmac(void) {
    /* RFC 4231 test cases 1, 2 and 6 (key longer than block size) */
    uint8_t k1[20];
    memset(k1, 0x0b, 20);
    uint8_t d[32];
    char hx[65];
    sm_hmac_sha256(k1, 20, (const uint8_t *)"Hi There", 8, d);
    tohex(d, 32, hx);
    CHECK(!strcmp(hx, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"), "hmac tc1=%s", hx);
    const char *m2 = "what do ya want for nothing?";
    sm_hmac_sha256((const uint8_t *)"Jefe", 4, (const uint8_t *)m2, strlen(m2), d);
    tohex(d, 32, hx);
    CHECK(!strcmp(hx, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"), "hmac tc2=%s", hx);
    uint8_t k6[131];
    memset(k6, 0xaa, sizeof k6);
    const char *m6 = "Test Using Larger Than Block-Size Key - Hash Key First";
    sm_hmac_sha256(k6, sizeof k6, (const uint8_t *)m6, strlen(m6), d);
    tohex(d, 32, hx);
    CHECK(!strcmp(hx, "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"), "hmac tc6=%s", hx);
}

static void test_siphash(void) {
    /* reference vectors from the SipHash paper / reference implementation */
    uint8_t key[16], msg[64];
    for (int i = 0; i < 16; i++) key[i] = (uint8_t)i;
    for (int i = 0; i < 64; i++) msg[i] = (uint8_t)i;
    CHECK(sm_siphash24(key, msg, 0) == 0x726fdb47dd0e0e31ULL, "siphash empty");
    CHECK(sm_siphash24(key, msg, 15) == 0xa129ca6149be45e5ULL, "siphash 15 bytes");
}

static void test_fast_path_matches_generic(void) {
    uint8_t sk[16];
    int32_t ctx[1] = {42};
    sm_kgw_context_key((const uint8_t *)"k", 1, ctx, 1, sk);
    const uint32_t thr = sm_kgw_threshold(0.25);
    for (int32_t v = 0; v < 5000; v++) {
        uint8_t m[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
        int generic = (uint32_t)(sm_siphash24(sk, m, 4) >> 32) < thr;
        CHECK(generic == sm_kgw_is_green(sk, v, thr), "fast path mismatch at %d", v);
    }
}

static void test_green_fraction(void) {
    const int32_t V = 152064;
    uint8_t *mask = malloc((size_t)V);
    const double gammas[] = {0.1, 0.25, 0.5};
    for (int gi = 0; gi < 3; gi++) {
        uint8_t sk[16];
        int32_t ctx[1] = {gi * 1000 + 7};
        sm_kgw_context_key((const uint8_t *)"secret", 6, ctx, 1, sk);
        sm_kgw_green_mask(sk, sm_kgw_threshold(gammas[gi]), V, mask);
        long g = 0;
        for (int32_t v = 0; v < V; v++) g += mask[v];
        double frac = (double)g / V;
        double sd = sqrt(gammas[gi] * (1 - gammas[gi]) / V);
        CHECK(fabs(frac - gammas[gi]) < 5 * sd, "green fraction %.4f vs gamma %.2f", frac, gammas[gi]);
    }
    free(mask);
}

static void test_context_sensitivity(void) {
    /* different contexts / keys must give different lists */
    uint8_t a[16], b[16], c[16];
    int32_t c1[2] = {1, 2}, c2[2] = {2, 1};
    sm_kgw_context_key((const uint8_t *)"k", 1, c1, 2, a);
    sm_kgw_context_key((const uint8_t *)"k", 1, c2, 2, b);
    sm_kgw_context_key((const uint8_t *)"K", 1, c1, 2, c);
    CHECK(memcmp(a, b, 16) != 0, "context order must matter");
    CHECK(memcmp(a, c, 16) != 0, "key must matter");
    /* h is part of the message: ctx {1} with h=1 differs from prefix of h=2 */
    uint8_t d[16];
    sm_kgw_context_key((const uint8_t *)"k", 1, c1, 1, d);
    CHECK(memcmp(a, d, 16) != 0, "h must be domain-separated");
}

static uint32_t rng(uint64_t *s) {
    *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(*s >> 33);
}

/* simulate generation: pick a green token with probability ~boost */
static void test_score_power_and_null(void) {
    const uint8_t *key = (const uint8_t *)"0123456789abcdef0123456789abcdef";
    sm_kgw_params p = sm_kgw_default_params();
    const uint32_t thr = sm_kgw_threshold(p.gamma);
    const size_t N = 200;
    int32_t toks[200];
    uint64_t s = 99;

    /* null: uniform random tokens -> z should be small on average */
    double zsum = 0;
    int fp = 0;
    for (int trial = 0; trial < 200; trial++) {
        for (size_t i = 0; i < N; i++) toks[i] = (int32_t)(rng(&s) % 32000);
        sm_score sc;
        CHECK(sm_kgw_score(key, 32, &p, toks, N, &sc) == 0, "score failed");
        zsum += sc.z;
        if (sc.z >= 4.0) fp++;
    }
    CHECK(fabs(zsum / 200) < 0.35, "null mean z %.3f", zsum / 200);
    CHECK(fp == 0, "false positives under null: %d", fp);

    /* watermarked: 70%% green (gamma=0.25) -> very large z */
    toks[0] = 17;
    for (size_t i = 1; i < N; i++) {
        uint8_t sk[16];
        sm_kgw_context_key(key, 32, &toks[i - 1], 1, sk);
        int want_green = (rng(&s) % 100) < 70;
        int32_t t;
        do { t = (int32_t)(rng(&s) % 32000); } while (sm_kgw_is_green(sk, t, thr) != want_green);
        toks[i] = t;
    }
    sm_score sc;
    sm_kgw_score(key, 32, &p, toks, N, &sc);
    CHECK(sc.z > 10.0, "watermarked z %.2f", sc.z);
    CHECK(!strcmp(sm_verdict(&sc, 4.0), "watermarked"), "verdict %s", sm_verdict(&sc, 4.0));

    /* wrong key -> no detection */
    sm_kgw_score((const uint8_t *)"another key", 11, &p, toks, N, &sc);
    CHECK(sc.z < 4.0, "wrong key z %.2f", sc.z);
}

static void test_dedup(void) {
    const uint8_t *key = (const uint8_t *)"k";
    sm_kgw_params p = sm_kgw_default_params();
    int32_t toks[400];
    for (int i = 0; i < 400; i++) toks[i] = (i % 2) ? 5 : 9; /* 9 5 9 5 ... */
    sm_score sc;
    sm_kgw_score(key, 1, &p, toks, 400, &sc);
    CHECK(sc.n_scored == 2, "dedup n_scored=%u", sc.n_scored);
    CHECK(sc.n_tokens == 400, "n_tokens");
    CHECK(!strcmp(sm_verdict(&sc, 4.0), "insufficient"), "repetitive text must be insufficient");
    /* too short */
    sm_kgw_score(key, 1, &p, toks, 1, &sc);
    CHECK(sc.n_scored == 0 && sc.p_value == 1.0, "short");
}

static void test_params(void) {
    sm_kgw_params p = sm_kgw_default_params();
    CHECK(sm_kgw_params_validate(&p) == 0, "defaults valid");
    p.gamma = 1.0;
    CHECK(sm_kgw_params_validate(&p) != 0, "gamma=1 invalid");
    p = sm_kgw_default_params();
    p.h = 0;
    CHECK(sm_kgw_params_validate(&p) != 0, "h=0 invalid");
    CHECK(sm_kgw_threshold(0.25) == 1073741824u, "threshold 0.25");
    CHECK(sm_kgw_threshold(0.5) == 2147483648u, "threshold 0.5");
    CHECK(fabs(sm_p_value_from_z(4.0) - 3.167124183311992e-05) < 1e-12, "p(4)");
}


/* Q(a, x) for integer a: e^-x * sum_{k<a} x^k / k!, in log space */
static double log_q_int(int a, double x) {
    double m = -INFINITY, t[4096];
    for (int k = 0; k < a; k++) {
        t[k] = k * log(x) - lgamma(k + 1.0);
        if (t[k] > m) m = t[k];
    }
    double s = 0.0;
    for (int k = 0; k < a; k++) s += exp(t[k] - m);
    return -x + m + log(s);
}

static void test_gamma_and_z(void) {
    const int as[] = {1, 3, 10, 50, 500, 2000};
    const double xs[] = {0.1, 1.0, 5.0, 20.0, 60.0, 450.0, 520.0, 620.0, 1900.0, 2300.0};
    for (size_t i = 0; i < sizeof as / sizeof as[0]; i++) {
        for (size_t j = 0; j < sizeof xs / sizeof xs[0]; j++) {
            const double want = log_q_int(as[i], xs[j]), got = sm_log_gamma_q(as[i], xs[j]);
            CHECK(fabs(got - want) <= 1e-9 * (1.0 + fabs(want)), "log Q(%d, %g) = %.15g, want %.15g", as[i], xs[j], got, want);
        }
    }
    CHECK(sm_log_gamma_q(4.0, 0.0) == 0.0, "Q(a, 0) = 1");
    CHECK(fabs(sm_z_from_log_p(log(0.5))) < 1e-12, "z(0.5) = 0");
    CHECK(fabs(sm_z_from_log_p(log(sm_p_value_from_z(4.0))) - 4.0) < 1e-9, "z(p(4)) = 4");
    CHECK(fabs(sm_z_from_log_p(log(sm_p_value_from_z(-2.5))) + 2.5) < 1e-9, "z(p(-2.5)) = -2.5");
    CHECK(fabs(sm_z_from_log_p(log(sm_p_value_from_z(30.0))) - 30.0) < 1e-8, "z(p(30)) = 30");
    /* beyond double range of p: ln P(Z >= 50) ~ -1254.8 */
    const double z50 = sm_z_from_log_p(-0.5 * 2500.0 - log(50.0) - 0.5 * log(2.0 * M_PI) + log1p(-1.0 / 2500.0 + 3.0 / 6250000.0));
    CHECK(fabs(z50 - 50.0) < 1e-6, "z far tail = %g", z50);
}

static uint64_t xs64(uint64_t *s) {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
    return *s;
}

/* Gumbel-max over a random distribution on V tokens, with dual-key routing */
static void gumbel_generate(const uint8_t *secret, size_t sl, const sm_gumbel_params *p,
                            int32_t *toks, size_t n, uint64_t seed) {
    enum { V = 64 };
    uint64_t s = seed | 1;
    for (uint32_t i = 0; i < p->h; i++) toks[i] = (int32_t)(xs64(&s) % 1000);
    for (size_t i = p->h; i < n; i++) {
        double w[V], sum = 0.0;
        for (int v = 0; v < V; v++) { w[v] = 1.0 / (1.0 + v); sum += w[v]; }   /* Zipf-like */
        const unsigned j = ((xs64(&s) >> 11) * 0x1p-53) < p->alpha ? 1u : 0u;
        uint8_t sk[16];
        sm_gumbel_context_key(secret, sl, j, toks + i - p->h, p->h, sk);
        double best = -INFINITY;
        int32_t arg = 0;
        for (int v = 0; v < V; v++) {
            const int32_t id = (int32_t)(7 * v + 11);
            const double r = log(sm_gumbel_uniform(sk, id)) / (w[v] / sum);
            if (r > best) { best = r; arg = id; }
        }
        toks[i] = arg;
    }
}

static void test_gumbel(void) {
    const uint8_t secret[] = "gumbel-test-secret-0123456789ab";
    sm_gumbel_params p = sm_gumbel_default_params();
    CHECK(sm_gumbel_params_validate(&p) == 0, "defaults valid");
    sm_gumbel_params bad = p;
    bad.alpha = 0.6;
    CHECK(sm_gumbel_params_validate(&bad) != 0, "alpha > 0.5 rejected");
    bad = p;
    bad.h = 0;
    CHECK(sm_gumbel_params_validate(&bad) != 0, "h = 0 rejected");

    /* key index and context change the PRF */
    const int32_t ctx[3] = {1, 2, 3}, ctx2[3] = {1, 2, 4};
    uint8_t k0[16], k1[16], k2[16];
    sm_gumbel_context_key(secret, sizeof secret, 0, ctx, 3, k0);
    sm_gumbel_context_key(secret, sizeof secret, 1, ctx, 3, k1);
    sm_gumbel_context_key(secret, sizeof secret, 0, ctx2, 3, k2);
    CHECK(memcmp(k0, k1, 16) && memcmp(k0, k2, 16), "keys differ by index and context");
    double mean = 0.0;
    for (int t = 0; t < 20000; t++) {
        const double u = sm_gumbel_uniform(k0, t);
        CHECK(u > 0.0 && u < 1.0, "u in (0,1)");
        mean += u;
    }
    mean /= 20000;
    CHECK(fabs(mean - 0.5) < 0.01, "mean u = %g", mean);

    /* power: 200 generated tokens are detected; null: random text is not */
    enum { N = 200 };
    int32_t toks[N];
    const double alphas[] = {0.0, 0.1, 0.5};
    for (size_t a = 0; a < 3; a++) {
        p.alpha = alphas[a];
        int detected = 0;
        for (int r = 0; r < 20; r++) {
            gumbel_generate(secret, sizeof secret, &p, toks, N, 1000 + r);
            sm_gumbel_score sc;
            CHECK(sm_gumbel_score_tokens(secret, sizeof secret, &p, toks, N, &sc) == 0, "score ok");
            detected += sc.z >= 4.0;
        }
        CHECK(detected >= 19, "alpha %g: %d/20 detected", p.alpha, detected);
    }
    p = sm_gumbel_default_params();
    uint64_t s = 99;
    int fp = 0;
    double zsum = 0.0, z2 = 0.0;
    const int trials = 4000;
    for (int r = 0; r < trials; r++) {
        for (int i = 0; i < N; i++) toks[i] = (int32_t)(xs64(&s) % 5000);
        sm_gumbel_score sc;
        sm_gumbel_score_tokens(secret, sizeof secret, &p, toks, N, &sc);
        fp += sc.z >= 4.0;
        zsum += sc.z;
        z2 += sc.z * sc.z;
    }
    const double zm = zsum / trials, zsd = sqrt(z2 / trials - zm * zm);
    CHECK(fp <= 2, "null false positives %d/%d", fp, trials);
    CHECK(fabs(zm) < 0.08 && fabs(zsd - 1.0) < 0.06, "null z mean %g sd %g", zm, zsd);

    /* repeated (context, token) pairs count once */
    for (int i = 0; i < N; i++) toks[i] = i % 4;
    sm_gumbel_score sc;
    sm_gumbel_score_tokens(secret, sizeof secret, &p, toks, N, &sc);
    CHECK(sc.n_scored == 4, "dedup: %u scored", sc.n_scored);
}

static void test_saddlepoint(void) {
    /* alpha 0, n equal weights: exactly Gamma(n, w). Lugannani-Rice error is O(1/n) relative */
    const int ns[] = {50, 200, 1000};
    for (size_t i = 0; i < 3; i++) {
        const int n = ns[i];
        for (double zz = -2.0; zz <= 12.0; zz += 1.0) {
            const double x = n + zz * sqrt((double)n);
            const double want = log_q_int(n, x);
            const double got = sm_gumbel_log_sf(0.0, NULL, (size_t)n, x);
            CHECK(fabs(got - want) <= 0.01 * fabs(want) + 2e-3, "sp n=%d x=%g: %.6g vs %.6g", n, x, got, want);
            double w2[1000];
            for (int k = 0; k < n; k++) w2[k] = 2.0;
            const double gw = sm_gumbel_log_sf(0.0, w2, (size_t)n, 2.0 * x);
            CHECK(fabs(gw - got) < 1e-9 * (1.0 + fabs(got)), "scaled weights");
        }
    }
    /* weighted score: weights 0 drop positions, weights 1 equal the unweighted score */
    const uint8_t secret[] = "sp-secret";
    sm_gumbel_params p = sm_gumbel_default_params();
    int32_t toks[300];
    double w1[300], ts[300];
    uint64_t st = 5;
    for (int i = 0; i < 300; i++) { toks[i] = (int32_t)(xs64(&st) % 3000); w1[i] = 1.0; }
    sm_gumbel_score a, b;
    sm_gumbel_score_tokens(secret, sizeof secret, &p, toks, 300, &a);
    sm_gumbel_score_weighted(secret, sizeof secret, &p, toks, w1, 300, &b, ts);
    CHECK(a.n_scored == b.n_scored && fabs(a.z - b.z) < 1e-9, "weights 1 = unweighted");
    CHECK(ts[0] == -1.0 && ts[p.h] >= 0.0, "token scores");
    for (int i = 0; i < 300; i += 2) w1[i] = 0.0;
    sm_gumbel_score_weighted(secret, sizeof secret, &p, toks, w1, 300, &b, NULL);
    CHECK(b.n_scored < a.n_scored && b.n_scored > a.n_scored / 3, "weight 0 drops: %u", b.n_scored);
    /* weights: monotone in surprise, floor and cap */
    CHECK(fabs(sm_gumbel_token_weight(1.0) - SM_GUMBEL_WEIGHT_FLOOR) < 1e-9, "w(1) = floor");
    CHECK(sm_gumbel_token_weight(0.5) < sm_gumbel_token_weight(0.1), "monotone");
    CHECK(fabs(sm_gumbel_token_weight(1e-9) - SM_GUMBEL_WEIGHT_CAP - SM_GUMBEL_WEIGHT_FLOOR) < 1e-9, "cap");
    /* p = 0.5: E[-ln(1 - W^0.5)] = digamma(3) + gamma = 1.5 -> weight 0.5 + floor */
    CHECK(fabs(sm_gumbel_token_weight(0.5) - 0.5 - SM_GUMBEL_WEIGHT_FLOOR) < 1e-9, "w(0.5)");
}

static void bench_mask(void) {
    const int32_t V = 152064;
    uint8_t *mask = malloc((size_t)V);
    uint8_t sk[16] = {1, 2, 3};
    const int reps = 200;
    clock_t t0 = clock();
    for (int r = 0; r < reps; r++) {
        sk[0] = (uint8_t)r;
        sm_kgw_green_mask(sk, sm_kgw_threshold(0.25), V, mask);
    }
    double ms = 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC / reps;
    printf("green mask over %d tokens: %.3f ms\n", V, ms);
    free(mask);
}

int main(void) {
    test_sha256();
    test_hmac();
    test_siphash();
    test_fast_path_matches_generic();
    test_green_fraction();
    test_context_sensitivity();
    test_score_power_and_null();
    test_dedup();
    test_params();
    test_gamma_and_z();
    test_gumbel();
    test_saddlepoint();
    bench_mask();
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("all core tests passed\n");
    return 0;
}
