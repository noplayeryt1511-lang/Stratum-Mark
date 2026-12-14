# llama-sampler: watermark samplers for llama.cpp

Two `llama_sampler`s for the llama.cpp Chain API (`llama_sampler_i`), one per scheme:

- `stratum-mark-gumbel` (scheme `gumbel`, default for new keys): distortion-free. It replaces `dist`
  at the end of the chain and picks the token by keyed Gumbel-max.
- `stratum-mark` (scheme `kgw`): adds `delta` to the logits of green-list tokens.

Tested against llama.cpp `305f2a1`, which `third_party/llama.cpp` pins. How the schemes work:
[docs/architecture.md](../docs/architecture.md).

## Use from C/C++: gumbel

```c
#include "stratum_mark_llama.h"

stratum_mark_gumbel_sampler_params gp = stratum_mark_gumbel_sampler_default_params(); // alpha .1, h 3
gp.seed = seed;  // RNG for key routing and for repeated contexts
llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
llama_sampler_chain_add(chain, llama_sampler_init_temp(0.7f));
llama_sampler_chain_add(chain, stratum_mark_gumbel_sampler_init(secret, secret_len, &gp)); // LAST, instead of dist

for (llama_token t : prompt_tokens) llama_sampler_accept(chain, t); // context for the first tokens
```

- **Order:** last in the chain, in place of `llama_sampler_init_dist`. It selects from whatever
  distribution the samplers before it leave, so top-k, top-p, min-p, temperature, penalties and grammar
  all work as usual and are not distorted.
- **Not markable:** greedy (temperature 0), mirostat and adaptive-p select the token themselves. With
  those the output stays unmarked; the llama-server patch logs a warning.
- **Stats:** `stratum_mark_sampler_get_stats` reports marked steps, steps on the second key
  (`n_key2`, about alpha) and repeated contexts sampled unmarked (`n_repeat_plain`).

## Use from C/C++: kgw

```c
#include "stratum_mark_llama.h"

stratum_mark_sampler_params wp = stratum_mark_sampler_default_params(); // gamma .25, delta 2, h 1
llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
llama_sampler_chain_add(chain, stratum_mark_sampler_init(secret, secret_len, &wp)); // FIRST
llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
llama_sampler_chain_add(chain, llama_sampler_init_temp(0.7f));
llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));

for (llama_token t : prompt_tokens) llama_sampler_accept(chain, t); // context for the first tokens
// ... llama_sampler_sample(chain, ctx, -1) as usual (it calls accept itself)
```

Things to know:

- **Order:** put the watermark first. A logit-bias sampler may go in front of it, because -inf stays -inf.
  KGW biases logits before top-k/top-p/temperature.
- **Context:** the sampler takes the previous `h` tokens from `accept()`. `llama-server` and
  `common_sampler` already pass the prompt in this way (`common_sampler_accept(.., false)`). Without the
  prompt, the first `h` generated tokens are left unbiased, which the `n_no_context` counter shows.
- **Backend sampling:** the sampler runs on the CPU only (`backend_init == NULL`). The chain then runs
  on the CPU from the watermark onward. The patch turns `backend_sampling` off when a watermark is active.
- **`skip_margin` (default 15):** green membership is evaluated only for tokens with
  `logit >= max - delta - 15`. A token below that has at most e^-15 ≈ 3·10^-7 of the top token's
  probability, with or without the bias. The output distribution barely changes, and detection does not
  change at all, because membership is defined for every token. `0` turns the shortcut off.
  Desktop, Qwen2.5-0.5B Q4_0: 2.4 ms/token at margin 0, 0.7 ms/token at margin 15, against 0.16 ms
  sampling without a watermark.

## llama-server / llama-cli (patch)

`patches/0001-common-server-stratum-mark-watermark-sampler.patch` (about 90 lines, guarded by `LLAMA_STRATUM_MARK=OFF`):

```sh
cd llama.cpp && git apply /path/to/stratum-mark/llama-sampler/patches/0001-*.patch
cmake -B build -DLLAMA_STRATUM_MARK=ON -DSTRATUM_MARK_DIR=/path/to/stratum-mark
cmake --build build --target llama-server
./build/bin/llama-server -m model.gguf --watermark-key key.json [--watermark-grammar]
```

- `--watermark-key FILE` loads a key file written by `stratum-mark keygen` (scheme `gumbel` v1 or
  `kgw` v1). Every completion is marked.
- `generation_settings.watermark` in `/completion` responses reports `scheme`, `version`, `key_id`,
  the parameters and `active`.
- **Grammar / JSON schema / `response_format`:** these requests stay **unmarked** by default
  (`active: false`). Constrained output has little entropy, so the mark is weak. KGW also moves
  probability toward green tokens that the grammar may have restricted (Gumbel does not distort the
  distribution, but the signal is just as weak). Use `--watermark-grammar` to mark
  them anyway: it works, but z-scores are lower (JSON test: z 3.9 at 63 scored tokens).
- **Speculative decoding:** works without changes. In both verification paths
  (`common_sampler_sample_and_accept_n` and `_rejection`), every token is either sampled from the
  watermarked target chain or accepted against its distribution. `accept()` runs before the next position
  is sampled, so the context is always correct. The draft model samples without a watermark, which lowers
  acceptance slightly. Marking the draft as well is a possible optimisation. With a gumbel key: 3/3 answers detected (z 5.7–7.6),
  draft acceptance 41–55 % (Qwen2.5-1.5B target, Qwen2.5-0.5B draft).

For upstream: the patch touches only `common/` and `tools/server/server-task.cpp`. The sampler itself
is a separate translation unit with no dependencies (core C + 1 C++ file). For an upstream PR you would
move it to `src/llama-sampler.cpp` as `llama_sampler_init_watermark_kgw()`. That needs a decision from
the maintainers on vendoring SHA-256/SipHash (see ggml-org/llama.cpp#27688).

## sm-generate

Desktop tool for tests and benchmarks:

```sh
build/llama-sampler/sm-generate -m model.gguf --key-file key.json --prompts bench/prompts/prompts_en.jsonl -n 256 --out wm.jsonl
build/llama-sampler/sm-generate -m model.gguf --no-watermark  --prompts ... --out plain.jsonl
build/llama-sampler/sm-generate -m oracle.gguf --ppl wm.jsonl --out ppl.jsonl   # perplexity of the output
build/llama-sampler/sm-generate -m model.gguf --token-probs texts.jsonl --out probs.jsonl # p at T=1, for weighted detection
```

The scheme comes from the key file; `--alpha` overrides alpha for a gumbel key.

## Results, kgw (phase 3, desktop, Qwen2.5-0.5B-Instruct Q4_0, temp 0.7, top-k 40, top-p 0.95, up to 200 tokens)

| | detected | z (min / median / max) |
|---|---|---|
| marked (sm-generate, 32 prompts) | 29/32 | 2.7 / 7.0 / 9.2 |
| unmarked (same prompts) | 0/32 | -2.6 / -0.3 / 2.1 |
| llama-server, free text (8) | 8/8 | 5.4 – 8.0 |
| llama-server + speculative (draft-simple, 3) | 3/3 | 4.8 – 7.6 |
| llama-server, JSON mode (default: unmarked) | 0/1 | 1.8 |

The detector only got the text: GGUF tokenizer → token IDs → z-score.
