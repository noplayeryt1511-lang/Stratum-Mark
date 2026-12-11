/*
 * Emits the KGW v1 test vectors (JSON) from the C reference implementation.
 * The committed output lives in core/testvectors/kgw_v1.json and is checked by
 * both the C tests and the Python port.  Regenerate only on an intentional
 * scheme change (which also requires a version bump).
 */
#include "stratum_mark/sm_core.h"

#include <stdio.h>
#include <string.h>

static void hex(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) printf("%02x", p[i]);
}

/* deterministic token stream: xorshift32 */
static uint32_t xs(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *s = x;
}

static const char *KEYS[] = {
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
    "7374726174756d2d6d61726b2d746573742d6b6579",
};

static size_t unhex(const char *s, uint8_t *out) {
    size_t n = strlen(s) / 2;
    for (size_t i = 0; i < n; i++) sscanf(s + 2 * i, "%2hhx", &out[i]);
    return n;
}

int main(void) {
    printf("{\n  \"scheme\": \"kgw\",\n  \"version\": %d,\n", SM_KGW_VERSION);

    /* context keys + green masks */
    printf("  \"context_keys\": [\n");
    const double gammas[] = {0.25, 0.5, 0.1};
    const uint32_t hs[] = {1, 2, 4};
    int first = 1;
    for (size_t ki = 0; ki < 2; ki++) {
        uint8_t key[64];
        size_t kl = unhex(KEYS[ki], key);
        for (size_t hi = 0; hi < 3; hi++) {
            for (int c = 0; c < 3; c++) {
                int32_t ctx[SM_KGW_MAX_H];
                uint32_t st = 0x9e3779b9u ^ (uint32_t)(ki * 131 + hi * 17 + c);
                for (uint32_t j = 0; j < hs[hi]; j++) ctx[j] = (int32_t)(xs(&st) % 152064);
                if (c == 0) ctx[0] = 0; /* edge: token 0 */
                uint8_t sk[16];
                sm_kgw_context_key(key, kl, ctx, hs[hi], sk);
                double g = gammas[(hi + c) % 3];
                uint32_t thr = sm_kgw_threshold(g);
                /* green mask over the first 256 ids + a few large ids */
                uint8_t mask[256];
                sm_kgw_green_mask(sk, thr, 256, mask);
                printf("%s    {\"key\": \"%s\", \"h\": %u, \"ctx\": [", first ? "" : ",\n", KEYS[ki], hs[hi]);
                first = 0;
                for (uint32_t j = 0; j < hs[hi]; j++) printf("%s%d", j ? ", " : "", ctx[j]);
                printf("], \"sip_key\": \"");
                hex(sk, 16);
                printf("\", \"gamma\": %.17g, \"threshold\": %u, \"green_first256\": \"", g, thr);
                for (int v = 0; v < 256; v++) putchar(mask[v] ? '1' : '0');
                printf("\", \"green_large\": {");
                const int32_t large[] = {32000, 65535, 65536, 128255, 151935, 262143};
                for (int j = 0; j < 6; j++) {
                    printf("%s\"%d\": %d", j ? ", " : "", large[j], sm_kgw_is_green(sk, large[j], thr));
                }
                printf("}}");
            }
        }
    }
    printf("\n  ],\n");

    /* scoring of token sequences, incl. repetition */
    printf("  \"scores\": [\n");
    first = 1;
    for (size_t ki = 0; ki < 2; ki++) {
        uint8_t key[64];
        size_t kl = unhex(KEYS[ki], key);
        for (int si = 0; si < 4; si++) {
            int32_t toks[300];
            size_t n = (size_t)(si == 3 ? 3 : 60 + 80 * si);
            uint32_t st = 12345u + (uint32_t)(si * 7 + ki);
            for (size_t i = 0; i < n; i++) toks[i] = (int32_t)(xs(&st) % 32000);
            if (si == 1) { /* heavy repetition: periodic sequence */
                for (size_t i = 10; i < n; i++) toks[i] = toks[i % 10];
            }
            sm_kgw_params p = sm_kgw_default_params();
            p.h = (uint32_t)(1 + (si % 3));
            p.gamma = si == 2 ? 0.5 : 0.25;
            sm_score s;
            sm_kgw_score(key, kl, &p, toks, n, &s);
            printf("%s    {\"key\": \"%s\", \"gamma\": %.17g, \"h\": %u, \"tokens\": [",
                   first ? "" : ",\n", KEYS[ki], p.gamma, p.h);
            first = 0;
            for (size_t i = 0; i < n; i++) printf("%s%d", i ? "," : "", toks[i]);
            printf("], \"n_scored\": %u, \"n_green\": %u, \"z\": %.17g}", s.n_scored, s.n_green, s.z);
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
