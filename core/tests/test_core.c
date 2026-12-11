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
    bench_mask();
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("all core tests passed\n");
    return 0;
}
