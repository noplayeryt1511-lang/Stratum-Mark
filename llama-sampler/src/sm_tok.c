/* Tokenizer shim: loads only the vocabulary of a GGUF file (no weights). */
#include "stratum_mark_llama.h"

#include <stdlib.h>

struct smt_vocab {
    struct llama_model       * model;
    const struct llama_vocab * vocab;
};

static void smt_quiet_log(enum ggml_log_level level, const char * text, void * ud) {
    (void) level; (void) text; (void) ud;
}

smt_vocab * smt_vocab_load(const char * gguf_path) {
    static int backend_ready = 0;
    if (!backend_ready) {
        llama_log_set(smt_quiet_log, NULL);
        ggml_backend_load_all();   /* no-op for static backends */
        llama_backend_init();
        backend_ready = 1;
    }
    if (!gguf_path) return NULL;
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    struct llama_model * m = llama_model_load_from_file(gguf_path, mp);
    if (!m) return NULL;
    smt_vocab * v = (smt_vocab *) calloc(1, sizeof *v);
    if (!v) {
        llama_model_free(m);
        return NULL;
    }
    v->model = m;
    v->vocab = llama_model_get_vocab(m);
    return v;
}

void smt_vocab_free(smt_vocab * v) {
    if (!v) return;
    llama_model_free(v->model);
    free(v);
}

int32_t smt_vocab_n_tokens(const smt_vocab * v) {
    return llama_vocab_n_tokens(v->vocab);
}

int32_t smt_tokenize(const smt_vocab * v, const char * text, int32_t text_len,
                     int32_t * out, int32_t n_max, bool add_special, bool parse_special) {
    return llama_tokenize(v->vocab, text, text_len, out, n_max, add_special, parse_special);
}

int32_t smt_detokenize(const smt_vocab * v, const int32_t * tokens, int32_t n,
                       char * out, int32_t out_max, bool remove_special, bool unparse_special) {
    return llama_detokenize(v->vocab, tokens, n, out, out_max, remove_special, unparse_special);
}

int32_t smt_meta(const smt_vocab * v, const char * key, char * buf, size_t buf_size) {
    return llama_model_meta_val_str(v->model, key, buf, buf_size);
}

bool smt_is_control(const smt_vocab * v, int32_t token) {
    return llama_vocab_is_control(v->vocab, token);
}

/* ---- token probabilities for weighted (gumbel) detection --------------- */

#include <math.h>

struct smt_lm {
    struct llama_model       * model;
    struct llama_context     * ctx;
    struct llama_batch_ext   * batch;
    const struct llama_vocab * vocab;
    int32_t                    n_ctx;
};

smt_lm * smt_lm_load(const char * gguf_path, int32_t n_ctx, int32_t n_threads) {
    smt_vocab_free(smt_vocab_load(NULL));   /* backend init + quiet log, once */
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * m = llama_model_load_from_file(gguf_path, mp);
    if (!m) return NULL;
    struct llama_context_params cp = llama_context_default_params();
    if (n_ctx < 64) n_ctx = 2048;
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = (uint32_t) n_ctx;
    cp.n_ubatch = n_ctx < 512 ? (uint32_t) n_ctx : 512;
    if (n_threads > 0) { cp.n_threads = n_threads; cp.n_threads_batch = n_threads; }
    struct llama_context * c = llama_init_from_model(m, cp);
    if (!c) { llama_model_free(m); return NULL; }
    smt_lm * lm = (smt_lm *) calloc(1, sizeof *lm);
    if (!lm) { llama_free(c); llama_model_free(m); return NULL; }
    lm->model = m;
    lm->ctx = c;
    lm->batch = llama_batch_ext_init(c);
    lm->vocab = llama_model_get_vocab(m);
    lm->n_ctx = n_ctx;
    return lm;
}

void smt_lm_free(smt_lm * lm) {
    if (!lm) return;
    if (lm->batch) llama_batch_ext_free(lm->batch);
    llama_free(lm->ctx);
    llama_model_free(lm->model);
    free(lm);
}

/* out_p[i] = model probability (temperature 1) of tokens[i] given BOS and tokens[0..i).
   Texts longer than the context are scored in windows that restart at BOS. */
int32_t smt_lm_token_probs(smt_lm * lm, const int32_t * tokens, int32_t n, float * out_p) {
    if (!lm || n < 0 || (n > 0 && (!tokens || !out_p))) return -1;
    const int32_t n_vocab = llama_vocab_n_tokens(lm->vocab);
    llama_token bos = llama_vocab_bos(lm->vocab);
    if (bos < 0) bos = llama_vocab_eos(lm->vocab);
    const int32_t win = lm->n_ctx - 1;
    for (int32_t start = 0; start < n; start += win) {
        const int32_t m = n - start < win ? n - start : win;
        llama_memory_clear(llama_get_memory(lm->ctx), true);
        llama_batch_ext_clear(lm->batch);
        for (int32_t i = 0; i < m; i++) {   /* BOS, t[start] .. t[start+m-2]: logits predict t[start..start+m) */
            const llama_token t = i == 0 ? bos : tokens[start + i - 1];
            const int32_t idx = llama_batch_ext_add_token(lm->batch, 0, t);
            const llama_pos pos = i;
            llama_batch_ext_set_pos(lm->batch, idx, &pos);
            llama_batch_ext_set_output_logits(lm->batch, idx, true);
        }
        if (llama_process(lm->ctx, LLAMA_PROCESS_TYPE_DECODE, lm->batch)) return -2;
        for (int32_t i = 0; i < m; i++) {
            const float * lg = llama_get_logits_ith(lm->ctx, i);
            float mx = -INFINITY;
            for (int32_t v = 0; v < n_vocab; v++) if (lg[v] > mx) mx = lg[v];
            double se = 0.0;
            for (int32_t v = 0; v < n_vocab; v++) se += exp((double) lg[v] - mx);
            const int32_t t = tokens[start + i];
            out_p[start + i] = (t >= 0 && t < n_vocab) ? (float) (exp((double) lg[t] - mx) / se) : 0.0f;
        }
    }
    return n;
}
