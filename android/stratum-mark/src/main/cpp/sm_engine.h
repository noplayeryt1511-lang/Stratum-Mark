/*
 * Stratum Mark on-device engine: llama.cpp generation with the watermark sampler (gumbel or KGW).
 * One sm_engine must only be used from one thread at a time (the Kotlin side serializes calls).
 * Structure, UTF-8 buffering and device detection come from ARPLApp (arpl_engine.*), rewritten
 * for the current llama.cpp batch API (llama_batch_ext / llama_process).
 */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "stratum_mark/sm_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sm_engine sm_engine;

typedef struct {
    int      max_tokens;   /* default 256 */
    float    temp;         /* default 0.7; <= 0 greedy */
    int      top_k;        /* default 40 */
    float    top_p;        /* default 0.95 */
    uint32_t seed;         /* default 1234 */
    bool     chat;         /* apply the model's chat template, default true */
} sm_gen_params;

typedef struct {
    int      n_prompt;
    int      n_gen;
    double   prompt_ms;
    double   gen_ms;
    double   sample_ms;
    bool     watermarked;
    uint64_t n_biased;
    uint64_t n_evaluated;
} sm_gen_stats;

typedef struct {
    char soc[64];
    int  n_cores, big_cores, mid_cores, little_cores, big_mhz;
    bool has_sdot, has_i8mm, has_fp16, has_bf16, has_sme2;
    int  default_threads;
} sm_device_info;

/* Loads all ggml CPU backend variants from native_lib_dir (may be NULL) and initializes llama. */
void           sm_engine_global_init(const char *native_lib_dir);
sm_device_info sm_detect_device(void);

sm_engine *sm_engine_create(const char *model_path, int n_threads, int n_ctx);
void       sm_engine_free(sm_engine *e);

/* Key material is copied into the engine and wiped on clear/free. 0 on success. */
int  sm_engine_set_key(sm_engine *e, const uint8_t *secret, size_t len, const sm_kgw_params *p);
/* Gumbel key: distortion-free; greedy decoding (temp <= 0) stays unmarked. */
int  sm_engine_set_key_gumbel(sm_engine *e, const uint8_t *secret, size_t len, const sm_gumbel_params *p);
void sm_engine_clear_key(sm_engine *e);

sm_gen_params sm_gen_default_params(void);
/* Resets the context, prefills the prompt. Returns the number of prompt tokens or < 0. */
int  sm_engine_start(sm_engine *e, const char *prompt, const sm_gen_params *gp);
/* Samples the next token into out (complete UTF-8 only). 0 = token, 1 = done, -1 = error. */
int  sm_engine_next(sm_engine *e, char *out, int out_len);
void sm_engine_stats(const sm_engine *e, sm_gen_stats *out);

/* Tokenizes with the loaded model's vocabulary (no BOS, no special parsing). Returns n or -needed. */
int  sm_engine_tokenize(const sm_engine *e, const char *text, int32_t *out, int max_out);
const char *sm_engine_model_desc(const sm_engine *e);

#ifdef __cplusplus
}
#endif
