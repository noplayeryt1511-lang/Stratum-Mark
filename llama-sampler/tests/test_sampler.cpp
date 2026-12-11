// Model-free tests of the llama.cpp watermark sampler (synthetic logits) and
// of the tokenizer shim (vocab-only GGUF from llama.cpp/models).
#include "stratum_mark_llama.h"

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

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--vocab") == 0) {
        test_tokenizer(argv[2]);
    } else {
        test_bias_exact();
        test_disabled_and_clone();
        test_detect_and_null();
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
