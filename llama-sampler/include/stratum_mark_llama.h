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

#define SM_LOOP_NGRAM_MAX 64

typedef struct stratum_mark_sampler_params {
    sm_kgw_params kgw;
    /* Tokens whose logit is below (max_logit - delta - skip_margin) cannot
       become relevant after biasing (relative probability < e^-skip_margin at
       temperature 1, default 15 -> < 3.1e-7), so their membership is not computed. 0 disables the
       shortcut. Detection is unaffected: membership is defined for all tokens. */
    float skip_margin;
    /* Loop guard: when the last loop_ngram generated tokens already occurred verbatim in this
       sequence, the next step is sampled without bias. A repetition loop whose transitions are
       green would otherwise get +delta on every pass and lock in; the detector counts each
       (context, token) pair once, so the loop adds no signal anyway. Default 0 (off, the paper's
       behaviour): measured, it did not reduce loops. At most SM_LOOP_NGRAM_MAX. */
    uint32_t loop_ngram;
} stratum_mark_sampler_params;

typedef struct stratum_mark_sampler_stats {
    uint64_t n_apply;        /* apply() calls */
    uint64_t n_biased;       /* apply() calls with full context (bias applied) */
    uint64_t n_no_context;   /* apply() calls before h tokens were accepted */
    uint64_t n_disabled;     /* apply() calls while disabled */
    uint64_t n_evaluated;    /* green-membership evaluations */
    uint64_t n_candidates;   /* candidates seen */
    uint64_t n_loop_unbiased;   /* steps left unbiased by the loop guard (loop_ngram) */
    /* gumbel sampler only */
    uint64_t n_key2;            /* marked steps that used the second key */
    uint64_t n_repeat_plain;    /* steps sampled without mark: context seen with both keys before */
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

/* true if smpl is a Stratum Mark sampler (KGW or Gumbel) */
SM_API bool stratum_mark_sampler_is(const struct llama_sampler * smpl);

/* Finds the Stratum Mark sampler in a chain (or returns smpl itself). NULL if absent. */
SM_API struct llama_sampler * stratum_mark_sampler_find(struct llama_sampler * smpl);

/* Disable/enable biasing (e.g. while a grammar constrains output). Context
   tracking continues while disabled. */
SM_API void stratum_mark_sampler_set_enabled(struct llama_sampler * smpl, bool enabled);

SM_API bool stratum_mark_sampler_get_stats(const struct llama_sampler * smpl,
                                           stratum_mark_sampler_stats * out);

/* ---- Gumbel (distortion-free) sampler ------------------------------------
 * Scheme "gumbel" v1 (see sm_core.h). Unlike the KGW sampler this one SELECTS the
 * token: put it LAST in the chain, in place of llama_sampler_init_dist(), after
 * top-k / top-p / min-p / temperature. Every token keeps exactly the probability
 * the chain gave it, so text quality is unchanged. Feed the prompt through
 * llama_sampler_accept() as for the KGW sampler.
 * A context that recurs in the same answer is marked with the other key the
 * second time and sampled normally after that, so repeats stay distortion-free.
 * Greedy decoding (temperature 0) has no randomness to carry a mark: use a KGW
 * key for such deployments. */

typedef struct stratum_mark_gumbel_sampler_params {
    sm_gumbel_params gumbel;
    uint32_t         seed;   /* routing and unmarked steps; LLAMA_DEFAULT_SEED = random */
} stratum_mark_gumbel_sampler_params;

SM_API stratum_mark_gumbel_sampler_params stratum_mark_gumbel_sampler_default_params(void);

/* secret is copied. Returns NULL on invalid parameters. */
SM_API struct llama_sampler * stratum_mark_gumbel_sampler_init(
        const uint8_t * secret, size_t secret_len,
        const stratum_mark_gumbel_sampler_params * params);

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

/* Full model load (CPU) for weighted gumbel detection: per-token probabilities. */
typedef struct smt_lm smt_lm;

SM_API smt_lm *    smt_lm_load(const char * gguf_path, int32_t n_ctx, int32_t n_threads);
SM_API void        smt_lm_free(smt_lm * lm);
/* out_p[i] = P(tokens[i] | BOS, tokens[0..i)) at temperature 1; returns n or < 0 on error */
SM_API int32_t     smt_lm_token_probs(smt_lm * lm, const int32_t * tokens, int32_t n, float * out_p);

#ifdef __cplusplus
}
#endif

#endif
