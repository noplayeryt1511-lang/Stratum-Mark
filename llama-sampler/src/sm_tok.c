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
        llama_backend_init();
        backend_ready = 1;
    }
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
