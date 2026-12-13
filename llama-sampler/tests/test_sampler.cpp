// Model-free tests of the llama.cpp watermark sampler (synthetic logits) and
// of the tokenizer shim (vocab-only GGUF from llama.cpp/models).
#include "stratum_mark_llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                           \
    do {                                                           \
        if (!(cond)) {                                             \
            failures++;                                            \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                     \
            std::fputc('\n', stderr);                              \
        }                                                          \
    } while (0)

static const uint8_t KEY[32] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
static const int32_t V = 32000;

// random "language model": fixed random logits per step (temperature-1 Gaussian)
static std::vector<int32_t> generate(llama_sampler * chain, int n, uint32_t seed, int32_t prompt_tok) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<llama_token_data> cur(V);
    std::vector<int32_t> out;
    llama_sampler_accept(chain, prompt_tok);   // prompt context
    out.push_back(prompt_tok);
    for (int i = 0; i < n; i++) {
        for (int32_t v = 0; v < V; v++) cur[v] = {v, nd(rng), 0.0f};
        llama_token_data_array arr = {cur.data(), cur.size(), -1, false};
        llama_sampler_apply(chain, &arr);
        const llama_token t = arr.data[arr.selected].id;
        llama_sampler_accept(chain, t);
        out.push_back(t);
    }
    return out;
}

static llama_sampler * make_chain(bool watermark, uint32_t seed, stratum_mark_sampler_params p) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (watermark) llama_sampler_chain_add(chain, stratum_mark_sampler_init(KEY, sizeof KEY, &p));
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    return chain;
}

static sm_score score(const std::vector<int32_t> & toks, const sm_kgw_params & kp) {
    sm_score s;
    sm_kgw_score(KEY, sizeof KEY, &kp, toks.data(), toks.size(), &s);
    return s;
}

static void test_detect_and_null() {
    for (uint32_t h : {1u, 2u, 4u}) {
        stratum_mark_sampler_params p = stratum_mark_sampler_default_params();
        p.kgw.h = h;
        llama_sampler * wm = make_chain(true, 7, p);
        auto toks = generate(wm, 200, 100 + h, 11);
        sm_score s = score(toks, p.kgw);
        std::printf("h=%u watermarked: scored=%u green=%u z=%.2f\n", h, s.n_scored, s.n_green, s.z);
        CHECK(s.z > 6.0, "watermarked z too low (h=%u): %.2f", h, s.z);

        stratum_mark_sampler_stats st;
        CHECK(stratum_mark_sampler_get_stats(stratum_mark_sampler_find(wm), &st), "stats");
        CHECK(st.n_apply == 200, "n_apply %llu", (unsigned long long) st.n_apply);
        // with one prompt token, the first h-1 generated positions lack context
        CHECK(st.n_no_context == h - 1, "n_no_context %llu (h=%u)", (unsigned long long) st.n_no_context, h);
        llama_sampler_free(wm);

        llama_sampler * plain = make_chain(false, 7, p);
        auto toks0 = generate(plain, 200, 100 + h, 11);
        sm_score s0 = score(toks0, p.kgw);
        std::printf("h=%u plain:       scored=%u green=%u z=%.2f\n", h, s0.n_scored, s0.n_green, s0.z);
        CHECK(s0.z < 4.0, "unwatermarked text detected (h=%u): %.2f", h, s0.z);
        llama_sampler_free(plain);
    }
}

static void test_disabled_and_clone() {
    stratum_mark_sampler_params p = stratum_mark_sampler_default_params();
    llama_sampler * wm = make_chain(true, 3, p);
    stratum_mark_sampler_set_enabled(stratum_mark_sampler_find(wm), false);
    auto toks = generate(wm, 200, 5, 11);
    CHECK(score(toks, p.kgw).z < 4.0, "disabled sampler must not mark");

    // clone after some accepted tokens -> identical continuation
    llama_sampler * a = make_chain(true, 9, p);
    llama_sampler_accept(a, 123);
    llama_sampler_accept(a, 456);
    llama_sampler * b = llama_sampler_clone(a);
    std::vector<llama_token_data> c1(V), c2(V);
    for (int32_t v = 0; v < V; v++) c1[v] = c2[v] = {v, 0.0f, 0.0f};
    llama_token_data_array a1 = {c1.data(), c1.size(), -1, false};
    llama_token_data_array a2 = {c2.data(), c2.size(), -1, false};
    llama_sampler_apply(a, &a1);
    llama_sampler_apply(b, &a2);
    CHECK(a1.data[a1.selected].id == a2.data[a2.selected].id, "clone diverged");
    llama_sampler_free(a);
    llama_sampler_free(b);
    llama_sampler_free(wm);
}

static void test_bias_exact() {
    // without skip margin, exactly the green tokens get +delta
    stratum_mark_sampler_params p = stratum_mark_sampler_default_params();
    p.skip_margin = 0.0f;
    llama_sampler * s = stratum_mark_sampler_init(KEY, sizeof KEY, &p);
    llama_sampler_accept(s, 42);
    std::vector<llama_token_data> cur(V);
    for (int32_t v = 0; v < V; v++) cur[v] = {v, -3.0f, 0.0f};
    cur[5].logit = -INFINITY;
    llama_token_data_array arr = {cur.data(), cur.size(), -1, true};
    llama_sampler_apply(s, &arr);
    uint8_t sk[16];
    int32_t ctx[1] = {42};
    sm_kgw_context_key(KEY, sizeof KEY, ctx, 1, sk);
    const uint32_t thr = sm_kgw_threshold(p.kgw.gamma);
    int bad = 0;
    for (int32_t v = 0; v < V; v++) {
        if (v == 5) {
            if (!std::isinf(cur[v].logit)) bad++;
            continue;
        }
        const float want = sm_kgw_is_green(sk, v, thr) ? -1.0f : -3.0f;
        if (cur[v].logit != want) bad++;
    }
    CHECK(bad == 0, "%d tokens with wrong bias", bad);
    CHECK(!arr.sorted, "sorted flag must be cleared");
    // skip margin: far-below tokens are left alone, near-max ones are biased
    p.skip_margin = 10.0f;
    llama_sampler * s2 = stratum_mark_sampler_init(KEY, sizeof KEY, &p);
    llama_sampler_accept(s2, 42);
    for (int32_t v = 0; v < V; v++) cur[v] = {v, v < 100 ? 0.0f : -100.0f, 0.0f};
    llama_token_data_array arr2 = {cur.data(), cur.size(), -1, false};
    llama_sampler_apply(s2, &arr2);
    stratum_mark_sampler_stats st;
    stratum_mark_sampler_get_stats(s2, &st);
    CHECK(st.n_evaluated == 100, "evaluated %llu", (unsigned long long) st.n_evaluated);
    for (int32_t v = 0; v < 100; v++) {
        const float want = sm_kgw_is_green(sk, v, thr) ? 2.0f : 0.0f;
        if (cur[v].logit != want) bad++;
    }
    CHECK(bad == 0, "skip-margin bias wrong");
    CHECK(stratum_mark_sampler_init(KEY, 0, &p) == nullptr, "empty key rejected");
    llama_sampler_free(s);
    llama_sampler_free(s2);
}

static void test_tokenizer(const char * path) {
    smt_vocab * v = smt_vocab_load(path);
    CHECK(v != nullptr, "load %s", path);
    if (!v) return;
    const std::string text = "Hello world! Stratum Mark watermarks text on-device.";
    std::vector<int32_t> toks(256);
    int32_t n = smt_tokenize(v, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), false, false);
    CHECK(n > 5 && n < 40, "n tokens %d", n);
    std::vector<char> buf(1024);
    int32_t m = smt_detokenize(v, toks.data(), n, buf.data(), (int32_t) buf.size(), false, false);
    CHECK(m == (int32_t) text.size() && std::memcmp(buf.data(), text.data(), text.size()) == 0, "roundtrip");
    CHECK(smt_vocab_n_tokens(v) > 1000, "n_vocab");
    char meta[256];
    CHECK(smt_meta(v, "general.architecture", meta, sizeof meta) > 0, "meta arch");
    std::printf("tokenizer ok: %d tokens, arch=%s, n_vocab=%d\n", n, meta, smt_vocab_n_tokens(v));
    smt_vocab_free(v);
}

// A (context, token) pair that was already generated is not biased again; prompt pairs do not count.
// Loop guard: once the last loop_ngram generated tokens repeat verbatim, the next step is unbiased.
static void test_loop_guard() {
    stratum_mark_sampler_params p = stratum_mark_sampler_default_params();
    p.skip_margin = 0.0f;
    p.loop_ngram = 4;
    const uint32_t thr = sm_kgw_threshold(p.kgw.gamma);
    auto biased = [&](llama_sampler * s) {   // is the step biased? (green token under the current context)
        std::vector<llama_token_data> cur(V);
        for (int32_t v = 0; v < V; v++) cur[v] = {v, 0.0f, 0.0f};
        llama_token_data_array arr = {cur.data(), cur.size(), -1, false};
        llama_sampler_apply(s, &arr);
        for (int32_t v = 0; v < V; v++) if (cur[v].logit != 0.0f) return true;
        return false;
    };
    (void) thr;
    llama_sampler * s = stratum_mark_sampler_init(KEY, sizeof KEY, &p);
    const int32_t span[4] = {11, 12, 13, 14};
    for (int32_t t : span) llama_sampler_accept(s, t);   // prompt containing the span: does not count
    CHECK(biased(s), "first generation step must be biased");
    for (int32_t t : span) { llama_sampler_accept(s, t); CHECK(biased(s), "first pass through the span is biased"); }
    llama_sampler_accept(s, 11);
    llama_sampler_accept(s, 12);
    llama_sampler_accept(s, 13);
    CHECK(biased(s), "a repeat shorter than loop_ngram keeps the bias");
    llama_sampler_accept(s, 14);                         // 11 12 13 14 again: verbatim repeat
    CHECK(!biased(s), "verbatim repeat of loop_ngram tokens must leave the step unbiased");
    stratum_mark_sampler_stats st;
    stratum_mark_sampler_get_stats(s, &st);
    CHECK(st.n_loop_unbiased == 1, "n_loop_unbiased %llu", (unsigned long long) st.n_loop_unbiased);
    llama_sampler * cl = llama_sampler_clone(s);         // clones carry the history
    CHECK(!biased(cl), "clone lost the loop state");
    llama_sampler_accept(s, 99);                         // the model leaves the loop
    CHECK(biased(s), "leaving the loop restores the bias");
    llama_sampler_reset(s);                              // new sequence: history cleared
    for (int32_t t : span) llama_sampler_accept(s, t);
    CHECK(biased(s), "reset must clear the history");
    for (int32_t t : span) llama_sampler_accept(s, t);
    CHECK(biased(s), "after reset the prompt span must not count");
    llama_sampler_free(cl);
    llama_sampler_free(s);

    p.loop_ngram = 0;                                    // paper behaviour
    llama_sampler * q = stratum_mark_sampler_init(KEY, sizeof KEY, &p);
    biased(q);
    for (int r = 0; r < 3; r++) for (int32_t t : span) llama_sampler_accept(q, t);
    CHECK(biased(q), "loop_ngram = 0 must always bias");
    llama_sampler_free(q);
    p.loop_ngram = SM_LOOP_NGRAM_MAX + 1;
    CHECK(stratum_mark_sampler_init(KEY, sizeof KEY, &p) == nullptr, "loop_ngram above the maximum must be rejected");
}

static double softmax_p(const std::vector<llama_token_data> & cur, llama_token id) {
    float mx = -INFINITY;
    for (const auto & d : cur) mx = std::max(mx, d.logit);
    double z = 0.0, pi = 0.0;
    for (const auto & d : cur) {
        const double e = std::exp((double) (d.logit - mx));
        z += e;
        if (d.id == id) pi = e;
    }
    return pi / z;
}

// End-of-generation and control tokens keep the probability they would have without the watermark.
static void test_special_tokens(const char * path) {
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(path, mp);
    CHECK(model != nullptr, "load %s", path);
    if (!model) return;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t nv = llama_vocab_n_tokens(vocab);
    const llama_token eos = llama_vocab_eos(vocab);
    CHECK(eos >= 0 && llama_vocab_is_eog(vocab, eos), "eos");

    stratum_mark_sampler_params p = stratum_mark_sampler_default_params();
    const uint32_t thr = sm_kgw_threshold(p.kgw.gamma);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    int checked = 0;
    for (int32_t prev = 100; prev < 400 && checked < 40; prev++) {
        uint8_t sk[16];
        int32_t ctx[1] = {prev};
        sm_kgw_context_key(KEY, sizeof KEY, ctx, 1, sk);
        const bool eos_green = sm_kgw_is_green(sk, eos, thr);
        std::vector<llama_token_data> base(nv);
        for (int32_t v = 0; v < nv; v++) base[v] = {v, nd(rng), 0.0f};
        base[eos].logit = 6.0f;   // the model wants to stop with some probability
        const double p0 = softmax_p(base, eos);

        for (int keep = 0; keep < 2; keep++) {
            llama_sampler * s = stratum_mark_sampler_init(KEY, sizeof KEY, &p);
            if (keep) CHECK(stratum_mark_sampler_set_vocab(s, vocab), "set_vocab");
            llama_sampler_accept(s, prev);
            std::vector<llama_token_data> cur = base;
            llama_token_data_array arr = {cur.data(), cur.size(), -1, false};
            llama_sampler_apply(s, &arr);
            const double p1 = softmax_p(cur, eos);
            if (keep) {
                CHECK(std::fabs(p1 / p0 - 1.0) < 1e-4, "eos prob changed: %.6f -> %.6f", p0, p1);
                // normal tokens are still biased exactly as before
                int bad = 0;
                float mx = -INFINITY;
                for (const auto & d : base) mx = std::max(mx, d.logit);
                for (int32_t v = 0; v < 2000; v++) {
                    if (v == eos || llama_vocab_is_control(vocab, v)) continue;
                    const float want = base[v].logit + (sm_kgw_is_green(sk, v, thr) ? p.kgw.delta : 0.0f);
                    if (base[v].logit >= mx - p.kgw.delta - p.skip_margin && cur[v].logit != want) bad++;
                }
                CHECK(bad == 0, "%d text tokens with wrong bias", bad);
            } else if (!eos_green) {
                CHECK(p1 < p0 * 0.6, "red eos should lose probability without set_vocab: %.4f -> %.4f", p0, p1);
            }
            llama_sampler_free(s);
        }
        checked++;
    }
    CHECK(!stratum_mark_sampler_set_vocab(nullptr, vocab), "set_vocab on null");
    std::printf("special tokens ok: %d contexts, eos=%d\n", checked, eos);
    llama_model_free(model);
}


static llama_sampler * make_gumbel_chain(uint32_t seed, sm_gumbel_params gp) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
    stratum_mark_gumbel_sampler_params p = stratum_mark_gumbel_sampler_default_params();
    p.gumbel = gp;
    p.seed = seed;
    llama_sampler_chain_add(chain, stratum_mark_gumbel_sampler_init(KEY, sizeof KEY, &p));
    return chain;
}

static sm_gumbel_score gscore(const std::vector<int32_t> & toks, const sm_gumbel_params & gp) {
    sm_gumbel_score s;
    sm_gumbel_score_tokens(KEY, sizeof KEY, &gp, toks.data(), toks.size(), &s);
    return s;
}

static void test_gumbel_detect_and_diversity() {
    for (double alpha : {0.0, 0.1, 0.5}) {
        sm_gumbel_params gp = sm_gumbel_default_params();
        gp.alpha = alpha;
        for (uint32_t r = 0; r < 3; r++) {
            llama_sampler * c = make_gumbel_chain(7 + r, gp);
            const auto toks = generate(c, 200, 100 + r, 5);
            const auto s = gscore(toks, gp);
            CHECK(s.z > 5.0, "gumbel alpha %.1f: z = %.2f", alpha, s.z);
            stratum_mark_sampler_stats st;
            CHECK(stratum_mark_sampler_get_stats(stratum_mark_sampler_find(c), &st) && st.n_biased >= 195,
                  "marked steps %llu", (unsigned long long) st.n_biased);
            llama_sampler_free(c);
            // same text under another key: not detected
            sm_gumbel_score o;
            const uint8_t other[16] = {9};
            sm_gumbel_score_tokens(other, sizeof other, &gp, toks.data(), toks.size(), &o);
            CHECK(o.z < 4.0, "wrong key z = %.2f", o.z);
        }
    }
    // diversity: same logits stream, different seeds. alpha 0 repeats the text exactly; alpha > 0 does not
    for (double alpha : {0.0, 0.1}) {
        sm_gumbel_params gp = sm_gumbel_default_params();
        gp.alpha = alpha;
        llama_sampler * a = make_gumbel_chain(1, gp), * b = make_gumbel_chain(2, gp);
        for (llama_token t : {3, 4}) {   // full context from the first step on
            llama_sampler_accept(a, t);
            llama_sampler_accept(b, t);
        }
        const auto ta = generate(a, 100, 42, 5), tb = generate(b, 100, 42, 5);
        CHECK((ta == tb) == (alpha == 0.0), "alpha %.1f: identical = %d", alpha, (int) (ta == tb));
        llama_sampler_free(a);
        llama_sampler_free(b);
    }
}

// distortion-free: over fresh contexts the chosen token follows p exactly
static void test_gumbel_unbiased() {
    sm_gumbel_params gp = sm_gumbel_default_params();
    stratum_mark_gumbel_sampler_params p = stratum_mark_gumbel_sampler_default_params();
    p.gumbel = gp;
    p.seed = 3;
    llama_sampler * s = stratum_mark_gumbel_sampler_init(KEY, sizeof KEY, &p);
    const float logits[4] = {0.0f, std::log(2.0f), std::log(3.0f), std::log(4.0f)};   // p = .1 .2 .3 .4
    int count[4] = {0, 0, 0, 0};
    const int n = 40000;
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 3; k++) llama_sampler_accept(s, 100000 + i * 3 + k);   // a context never seen before
        llama_token_data d[4];
        for (int v = 0; v < 4; v++) d[v] = {v, logits[v], 0.0f};
        llama_token_data_array arr = {d, 4, -1, false};
        llama_sampler_apply(s, &arr);
        count[arr.data[arr.selected].id]++;
    }
    for (int v = 0; v < 4; v++) {
        const double f = (double) count[v] / n, want = 0.1 * (v + 1);
        CHECK(std::fabs(f - want) < 4.0 * std::sqrt(want * (1 - want) / n), "token %d: %.4f vs %.1f", v, f, want);
    }
    stratum_mark_sampler_stats st;
    stratum_mark_sampler_get_stats(s, &st);
    const double k2 = (double) st.n_key2 / n;
    CHECK(std::fabs(k2 - gp.alpha) < 0.01, "second key share %.4f", k2);

    // repeats: first key routed, second occurrence the other key, then unmarked
    llama_sampler_reset(s);
    std::memset(&st, 0, sizeof st);
    stratum_mark_sampler_stats st0;
    stratum_mark_sampler_get_stats(s, &st0);
    for (int rep = 0; rep < 4; rep++) {
        for (int k = 0; k < 3; k++) llama_sampler_accept(s, 7 + k);
        llama_token_data d[4];
        for (int v = 0; v < 4; v++) d[v] = {v, logits[v], 0.0f};
        llama_token_data_array arr = {d, 4, -1, false};
        llama_sampler_apply(s, &arr);
    }
    stratum_mark_sampler_get_stats(s, &st);
    CHECK(st.n_biased - st0.n_biased == 2 && st.n_repeat_plain - st0.n_repeat_plain == 2,
          "repeats: %llu marked, %llu plain", (unsigned long long) (st.n_biased - st0.n_biased),
          (unsigned long long) (st.n_repeat_plain - st0.n_repeat_plain));
    llama_sampler_free(s);
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--vocab") == 0) {
        test_tokenizer(argv[2]);
        test_special_tokens(argv[2]);
    } else {
        test_bias_exact();
        test_loop_guard();
        test_disabled_and_clone();
        test_detect_and_null();
        test_gumbel_unbiased();
        test_gumbel_detect_and_diversity();
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
