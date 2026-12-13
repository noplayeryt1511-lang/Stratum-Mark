/*
 * Stratum Mark integration for llama.cpp.
 *
 *  - stratum_mark_sampler_init(): a llama_sampler (Chain API) that adds delta
 *    to the logits of green-list tokens. Put it FIRST in the chain, before
 *    top-k / top-p / temperature / dist.
 *    The sampler derives its context from llama_sampler_accept(): feed the
 *    prompt tokens through llama_sampler_accept() (llama-server and
 *    common_sampler already do), otherwise the first h generated tokens are
 *    not biased.
 *  - smt_*: a tiny tokenizer shim over a vocab_only model load, used by the
 *    Python detector via ctypes.
 */
#ifndef STRATUM_MARK_LLAMA_H
#define STRATUM_MARK_LLAMA_H

#include "llama.h"
#include "stratum_mark/sm_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define SM_API __declspec(dllexport)
#else
#  define SM_API __attribute__((visibility("default")))
#endif

typedef struct stratum_mark_sampler_params {
    sm_kgw_params kgw;
    /* Tokens whose logit is below (max_logit - delta - skip_margin) cannot
       become relevant after biasing (relative probability < e^-skip_margin at
       temperature 1, default 15 -> < 3.1e-7), so their membership is not computed. 0 disables the
       shortcut. Detection is unaffected: membership is defined for all tokens. */
    float skip_margin;
    /* false (default): when a context comes back that already led to a generated token in
       this sequence, that step is sampled without bias (the model's own distribution). Biasing
       it again rewards repetition loops whose transitions are green; the detector counts each
       (context, token) pair once, so repeats add little signal. true restores the paper's
       behaviour (bias every step), for comparison. */
    bool bias_repeats;
} stratum_mark_sampler_params;

typedef struct stratum_mark_sampler_stats {
    uint64_t n_apply;        /* apply() calls */
    uint64_t n_biased;       /* apply() calls with full context (bias applied) */
    uint64_t n_no_context;   /* apply() calls before h tokens were accepted */
    uint64_t n_disabled;     /* apply() calls while disabled */
    uint64_t n_evaluated;    /* green-membership evaluations */
    uint64_t n_candidates;   /* candidates seen */
    uint64_t n_repeat_unbiased; /* steps left unbiased because their context already occurred
                                   in this sequence (bias_repeats = false) */
} stratum_mark_sampler_stats;

SM_API stratum_mark_sampler_params stratum_mark_sampler_default_params(void);

/* secret is copied. Returns NULL on invalid parameters. */
SM_API struct llama_sampler * stratum_mark_sampler_init(
        const uint8_t * secret, size_t secret_len,
        const stratum_mark_sampler_params * params);

/* Tell the sampler which tokens are special (end-of-generation and control tokens).
   Their probability is then left as it would be without the watermark: they never
   appear in detected text, and biasing them would make the model stop later and
   start tool calls less often. Call it once after init; recommended for every
   integration. Detection is unchanged. Returns false if smpl is not ours. */
SM_API bool stratum_mark_sampler_set_vocab(struct llama_sampler * smpl, const struct llama_vocab * vocab);

/* true if smpl is a Stratum Mark sampler */
SM_API bool stratum_mark_sampler_is(const struct llama_sampler * smpl);

/* Finds the Stratum Mark sampler in a chain (or returns smpl itself). NULL if absent. */
SM_API struct llama_sampler * stratum_mark_sampler_find(struct llama_sampler * smpl);

/* Disable/enable biasing (e.g. while a grammar constrains output). Context
   tracking continues while disabled. */
SM_API void stratum_mark_sampler_set_enabled(struct llama_sampler * smpl, bool enabled);

SM_API bool stratum_mark_sampler_get_stats(const struct llama_sampler * smpl,
                                           stratum_mark_sampler_stats * out);

/* ---- tokenizer shim (for detectors) ------------------------------------ */

typedef struct smt_vocab smt_vocab;

SM_API smt_vocab * smt_vocab_load(const char * gguf_path);
SM_API void        smt_vocab_free(smt_vocab * v);
SM_API int32_t     smt_vocab_n_tokens(const smt_vocab * v);
/* returns number of tokens, or -(needed) if n_max is too small */
SM_API int32_t     smt_tokenize(const smt_vocab * v, const char * text, int32_t text_len,
                                int32_t * out, int32_t n_max, bool add_special, bool parse_special);
/* returns bytes written, or -(needed) */
SM_API int32_t     smt_detokenize(const smt_vocab * v, const int32_t * tokens, int32_t n,
                                  char * out, int32_t out_max, bool remove_special, bool unparse_special);
/* GGUF metadata value as string; returns length or -1 */
SM_API int32_t     smt_meta(const smt_vocab * v, const char * key, char * buf, size_t buf_size);
SM_API bool        smt_is_control(const smt_vocab * v, int32_t token);

#ifdef __cplusplus
}
#endif

#endif
