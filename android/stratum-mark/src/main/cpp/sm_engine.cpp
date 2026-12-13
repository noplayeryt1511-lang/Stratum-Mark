#include "sm_engine.h"

#include "arpl_isa_detect.h"
#include "ggml-backend.h"
#include "llama.h"
#include "stratum_mark_llama.h"

#include <android/log.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#define TAG "StratumMark"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

struct sm_engine {
    llama_model       *model = nullptr;
    llama_context     *ctx   = nullptr;
    const llama_vocab *vocab = nullptr;
    llama_sampler     *chain = nullptr;
    llama_batch_ext   *batch = nullptr;
    int                n_ctx = 0;
    std::vector<uint8_t> secret;
    sm_kgw_params      kp{};
    bool               gumbel = false;
    sm_gumbel_params   gmp{};
    sm_gen_params      gp{};
    llama_pos          pos = 0;
    int                n_gen = 0;
    bool               done = true;
    sm_gen_stats       stats{};
    char               pending[8] = {};
    int                n_pending = 0;
    char               desc[128] = {};
};

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void wipe(std::vector<uint8_t> &v) {
    volatile uint8_t *p = v.data();
    for (size_t i = 0; i < v.size(); i++) p[i] = 0;
    v.clear();
}

static void sm_llama_log(ggml_log_level level, const char *text, void *) {
    int prio = ANDROID_LOG_INFO;
    if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    if (level >= GGML_LOG_LEVEL_WARN) __android_log_write(prio, "llama.cpp", text);
}

void sm_engine_global_init(const char *native_lib_dir) {
    static std::once_flag flag;
    std::call_once(flag, [&] {
        llama_log_set(sm_llama_log, nullptr);
        if (native_lib_dir && *native_lib_dir) {
            ggml_backend_load_all_from_path(native_lib_dir);
        } else {
            ggml_backend_load_all();
        }
        llama_backend_init();
    });
}

/* ---- device info (ARPLApp arpl_detect_device / arpl_optimal_threads) -------------- */

sm_device_info sm_detect_device(void) {
    sm_device_info d;
    std::memset(&d, 0, sizeof d);
    d.has_sdot = arpl_isa_has_sdot();
    d.has_i8mm = arpl_isa_has_i8mm();
    d.has_fp16 = arpl_isa_has_fp16();
    d.has_bf16 = arpl_isa_has_bf16();
    d.has_sme2 = arpl_isa_has_sme2();
    d.n_cores = arpl_cpu_count_by_freq(&d.big_cores, &d.mid_cores, &d.little_cores);
    for (int i = 0; i < d.n_cores; i++) d.big_mhz = std::max(d.big_mhz, arpl_cpu_max_mhz(i));
    char prop[PROP_VALUE_MAX] = {};
    if (__system_property_get("ro.soc.model", prop) > 0 || __system_property_get("ro.board.platform", prop) > 0) {
        std::strncpy(d.soc, prop, sizeof d.soc - 1);
    }
    // ARPL heuristic: 8 threads with I8MM (8 Elite), 4 with dotprod only (big cluster), else 6
    d.default_threads = d.has_i8mm ? 8 : (d.has_sdot ? 4 : 6);
    if (d.n_cores > 0) d.default_threads = std::min(d.default_threads, d.n_cores);
    return d;
}

/* ---- UTF-8 buffering (from ARPLApp arpl_engine.cpp) ------------------------------- */

static int utf8_complete_prefix(const char *s, int n) {
    int i = n, cont = 0;
    while (i > 0) {
        const unsigned char c = (unsigned char) s[i - 1];
        if ((c & 0xC0) == 0x80) {
            if (++cont > 3) return n;
            i--;
            continue;
        }
        int need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return (cont + 1 < need) ? i - 1 : n;
    }
    return n;
}

static void emit_piece(sm_engine *e, const char *piece, int plen, char *out, int out_len) {
    char buf[600];
    int total = e->n_pending;
    std::memcpy(buf, e->pending, (size_t) e->n_pending);
    const int copy = std::min(plen, (int) sizeof(buf) - total);
    std::memcpy(buf + total, piece, (size_t) copy);
    total += copy;
    const int complete = utf8_complete_prefix(buf, total);
    const int n_out = std::min(complete, out_len - 1);
    std::memcpy(out, buf, (size_t) n_out);
    out[n_out] = '\0';
    e->n_pending = std::min(total - complete, (int) sizeof(e->pending) - 1);
    std::memcpy(e->pending, buf + complete, (size_t) e->n_pending);
}

/* ---- engine ---------------------------------------------------------------------- */

sm_engine *sm_engine_create(const char *model_path, int n_threads, int n_ctx) {
    sm_engine_global_init(nullptr);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        LOGE("failed to load %s", model_path);
        return nullptr;
    }
    if (n_threads <= 0) n_threads = sm_detect_device().default_threads;
    if (n_ctx <= 0) n_ctx = 4096;
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = (uint32_t) n_ctx;
    cp.n_ubatch = 512;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = false;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        return nullptr;
    }
    auto *e = new sm_engine();
    e->model = model;
    e->ctx = ctx;
    e->vocab = llama_model_get_vocab(model);
    e->batch = llama_batch_ext_init(ctx);
    e->n_ctx = n_ctx;
    llama_model_desc(model, e->desc, sizeof e->desc);
    LOGI("loaded %s (%s), %d threads, n_ctx %d", model_path, e->desc, n_threads, n_ctx);
    return e;
}

void sm_engine_free(sm_engine *e) {
    if (!e) return;
    wipe(e->secret);
    if (e->chain) llama_sampler_free(e->chain);
    if (e->batch) llama_batch_ext_free(e->batch);
    if (e->ctx) llama_free(e->ctx);
    if (e->model) llama_model_free(e->model);
    delete e;
}

int sm_engine_set_key(sm_engine *e, const uint8_t *secret, size_t len, const sm_kgw_params *p) {
    if (!e || !secret || len < 16 || sm_kgw_params_validate(p) != 0) return -1;
    wipe(e->secret);
    e->secret.assign(secret, secret + len);
    e->kp = *p;
    e->gumbel = false;
    return 0;
}

int sm_engine_set_key_gumbel(sm_engine *e, const uint8_t *secret, size_t len, const sm_gumbel_params *p) {
    if (!e || !secret || len < 16 || sm_gumbel_params_validate(p) != 0) return -1;
    wipe(e->secret);
    e->secret.assign(secret, secret + len);
    e->gmp = *p;
    e->gumbel = true;
    return 0;
}

void sm_engine_clear_key(sm_engine *e) {
    if (e) wipe(e->secret);
}

sm_gen_params sm_gen_default_params(void) {
    sm_gen_params g;
    g.max_tokens = 256;
    g.temp = 0.7f;
    g.top_k = 40;
    g.top_p = 0.95f;
    g.seed = 1234;
    g.chat = true;
    return g;
}

static std::string apply_chat(const llama_model *model, const std::string &user) {
    const char *tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) return user;
    llama_chat_message msg = {"user", user.c_str()};
    std::vector<char> buf(user.size() * 2 + 1024);
    int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
    if (n < 0) return user;
    if (n > (int) buf.size()) {
        buf.resize(n);
        n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
    }
    return std::string(buf.data(), n);
}

static void batch_fill(llama_batch_ext *b, const llama_token *toks, int n, llama_pos pos0) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; i++) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        const llama_pos pos = pos0 + i;
        llama_batch_ext_set_pos(b, idx, &pos);
    }
    llama_batch_ext_set_output_logits(b, n - 1, true);
}

int sm_engine_start(sm_engine *e, const char *prompt, const sm_gen_params *gp) {
    if (!e || !prompt) return -1;
    e->gp = gp ? *gp : sm_gen_default_params();
    if (e->chain) {
        llama_sampler_free(e->chain);
        e->chain = nullptr;
    }
    std::memset(&e->stats, 0, sizeof e->stats);
    e->n_pending = 0;
    e->n_gen = 0;
    e->done = false;

    auto cp = llama_sampler_chain_default_params();
    cp.no_perf = false;
    e->chain = llama_sampler_chain_init(cp);
    if (!e->secret.empty() && !e->gumbel) {
        stratum_mark_sampler_params wp = stratum_mark_sampler_default_params();
        wp.kgw = e->kp;
        llama_sampler *wm = stratum_mark_sampler_init(e->secret.data(), e->secret.size(), &wp);
        if (!wm) return -2;
        stratum_mark_sampler_set_vocab(wm, e->vocab);
        llama_sampler_chain_add(e->chain, wm);
        e->stats.watermarked = true;
    }
    if (e->gp.temp <= 0.0f) {
        llama_sampler_chain_add(e->chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(e->chain, llama_sampler_init_top_k(e->gp.top_k));
        llama_sampler_chain_add(e->chain, llama_sampler_init_top_p(e->gp.top_p, 1));
        llama_sampler_chain_add(e->chain, llama_sampler_init_temp(e->gp.temp));
        if (!e->secret.empty() && e->gumbel) {
            stratum_mark_gumbel_sampler_params wp = stratum_mark_gumbel_sampler_default_params();
            wp.gumbel = e->gmp;
            wp.seed = e->gp.seed;
            llama_sampler *wm = stratum_mark_gumbel_sampler_init(e->secret.data(), e->secret.size(), &wp);
            if (!wm) return -2;
            llama_sampler_chain_add(e->chain, wm);   // selects the token, in place of dist
            e->stats.watermarked = true;
        } else {
            llama_sampler_chain_add(e->chain, llama_sampler_init_dist(e->gp.seed));
        }
    }

    const std::string full = e->gp.chat ? apply_chat(e->model, prompt) : std::string(prompt);
    int n = -llama_tokenize(e->vocab, full.c_str(), (int32_t) full.size(), nullptr, 0, true, true);
    if (n <= 0 || n + e->gp.max_tokens > e->n_ctx) return -3;
    std::vector<llama_token> toks(n);
    llama_tokenize(e->vocab, full.c_str(), (int32_t) full.size(), toks.data(), n, true, true);
    for (llama_token t : toks) llama_sampler_accept(e->chain, t);  // watermark context

    llama_memory_clear(llama_get_memory(e->ctx), true);
    const double t0 = now_ms();
    batch_fill(e->batch, toks.data(), n, 0);
    if (llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch) != 0) return -4;
    e->stats.prompt_ms = now_ms() - t0;
    e->stats.n_prompt = n;
    e->pos = n;
    llama_perf_sampler_reset(e->chain);
    return n;
}

int sm_engine_next(sm_engine *e, char *out, int out_len) {
    if (!e || !out || out_len < 8) return -1;
    out[0] = '\0';
    if (e->done) return 1;
    const double t0 = now_ms();
    const llama_token t = llama_sampler_sample(e->chain, e->ctx, -1);
    if (llama_vocab_is_eog(e->vocab, t) || e->n_gen >= e->gp.max_tokens || e->pos + 1 >= e->n_ctx) {
        e->done = true;
        e->stats.gen_ms += now_ms() - t0;
        return 1;
    }
    char piece[256];
    int plen = llama_token_to_piece(e->vocab, t, piece, sizeof piece, 0, false);
    if (plen < 0) plen = 0;
    emit_piece(e, piece, plen, out, out_len);
    batch_fill(e->batch, &t, 1, e->pos++);
    const int rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
    e->n_gen++;
    e->stats.gen_ms += now_ms() - t0;
    e->stats.n_gen = e->n_gen;
    if (rc != 0) {
        e->done = true;
        return -1;
    }
    return 0;
}

void sm_engine_stats(const sm_engine *e, sm_gen_stats *out) {
    if (!e || !out) return;
    *out = e->stats;
    if (e->chain) {
        out->sample_ms = llama_perf_sampler(e->chain).t_sample_ms;
        stratum_mark_sampler_stats st;
        if (stratum_mark_sampler_get_stats(stratum_mark_sampler_find(e->chain), &st)) {
            out->n_biased = st.n_biased;
            out->n_evaluated = st.n_evaluated;
        }
    }
}

int sm_engine_tokenize(const sm_engine *e, const char *text, int32_t *out, int max_out) {
    return llama_tokenize(e->vocab, text, (int32_t) std::strlen(text), out, max_out, false, false);
}

const char *sm_engine_model_desc(const sm_engine *e) {
    return e ? e->desc : "";
}
