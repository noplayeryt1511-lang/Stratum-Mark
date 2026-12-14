# Stratum Mark

**EU AI Act Art. 50(2) text watermarking for llama.cpp, llama-server and Ollama – mark, detect, prove.**

[![build](https://github.com/noplayeryt1511-lang/Stratum-Mark/actions/workflows/build.yml/badge.svg)](https://github.com/noplayeryt1511-lang/Stratum-Mark/actions/workflows/build.yml)
[![tests](https://github.com/noplayeryt1511-lang/Stratum-Mark/actions/workflows/tests.yml/badge.svg)](https://github.com/noplayeryt1511-lang/Stratum-Mark/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-to%20be%20decided-lightgrey)](#license)

Since 2 August 2026, Art. 50(2) of the EU AI Act requires providers of generative AI systems to mark
generated text in a machine-readable, detectable way. vLLM and Hugging Face transformers already ship
watermarking. llama.cpp, the engine behind most self-hosted LLMs, had nothing
([ggml-org/llama.cpp#27688](https://github.com/ggml-org/llama.cpp/issues/27688)), and Stratum Mark closes
that gap.

| Integration | Status |
|---|---|
| llama.cpp sampler chain (`llama_sampler`) | ✅ available |
| llama-server (patch + Docker image, OpenAI-compatible API) | ✅ available |
| Ollama 0.40 (GGUF models, drop-in Docker image) | ✅ available ([how](#ollama)) |
| Detection CLI, evidence reports, deployment probe | ✅ available |

> Technical tool, not legal advice.

## 5-minute quickstart

You need Docker and about 1 GB of disk space. Every command runs as your own user, so the files stay yours.

```sh
mkdir stratum-demo && cd stratum-demo
IMG=ghcr.io/noplayeryt1511-lang/stratum-mark-server:latest
RUN="docker run --rm --user $(id -u):$(id -g) -v $PWD:/work"

# 1. Create a watermark key (keep it secret: whoever holds it can detect and forge)
$RUN $IMG stratum-mark keygen --out /work/key.json --key-id demo

# 2. Get a model (any GGUF chat model works)
curl -L -o model.gguf \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf

# 3. Start llama-server with the watermark (OpenAI-compatible API on :8080)
docker run -d --name stratum --user $(id -u):$(id -g) -p 8080:8080 -v $PWD:/work:ro \
  $IMG -m /work/model.gguf --watermark-key /work/key.json

# 4. Generate text (wait a few seconds for the model to load)
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain how a heat pump works, in about 300 words."}]}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' > answer.txt

# 5. Detect (--weighted also reads the model's probabilities: higher z, a few seconds longer)
$RUN $IMG stratum-mark detect --key-file /work/key.json --model-gguf /work/model.gguf --text /work/answer.txt
```

Output of exactly these steps (Qwen2.5-1.5B-Instruct Q4_K_M, CPU):

```
verdict:          WATERMARKED
                  Watermark detected: the token scores are far above chance for this key.
z-score:          7.971  (threshold 4)
p-value:          7.889e-16
false-pos. rate:  3.167e-05 at z >= 4
tokens:           476 total, 434 scored, unweighted
key:              demo (gumbel v1, alpha=0.1, h=3)
```

With `--weighted` the same answer gives z = 11.3. Without the key, or for text that was not generated
with it, the verdict is `NOT_WATERMARKED` (same prompt from a server without the key: z = 0.9, weighted
−0.7). Below 50 scored tokens it is `INSUFFICIENT`. Streaming responses are marked the same way.

The watermark does not change what the model writes on average: each token is still drawn with the
model's own probability, only the randomness comes from the key. One consequence: `temperature: 0`
(greedy) and mirostat leave no randomness to key, so those answers stay unmarked; the server logs a
warning. If you need them marked, use `keygen --scheme kgw` (see [schemes](#two-schemes)).

The image is not published yet? Build it yourself (about 15 minutes):
`git clone --recursive https://github.com/noplayeryt1511-lang/Stratum-Mark && cd Stratum-Mark &&
docker build -f server/Dockerfile -t stratum-mark-server .`, then use `IMG=stratum-mark-server`.

### Options

| Flag / environment variable | Meaning |
|---|---|
| `--watermark-key FILE` / `LLAMA_ARG_WATERMARK_KEY` | Key file. Every completion is watermarked. |
| `--watermark-grammar` / `LLAMA_ARG_WATERMARK_GRAMMAR=1` | Also mark grammar- and JSON-schema-constrained output (off by default: forced tokens carry little signal). |
| all other llama-server options | unchanged, e.g. `-c 8192`, `-ngl 99`, `--spec-type draft-simple -md draft.gguf` |

Each response reports the watermark in `generation_settings.watermark` (scheme, version, key id,
parameters, active). Speculative decoding keeps the mark.

## Ollama

Ollama runs every GGUF model through a llama-server subprocess. The `stratum-mark-ollama` image is the
official `ollama/ollama` image with that llama-server rebuilt from the same sources plus the watermark
patch. It uses the same port and the same volume, and your models stay where they are.

```sh
IMG=ghcr.io/noplayeryt1511-lang/stratum-mark-ollama:latest
docker run --rm --entrypoint stratum-mark -v $PWD:/w $IMG keygen --out /w/key.json --key-id prod-1
docker run -d --name ollama -p 11434:11434 -v ollama:/root/.ollama \
  -v $PWD/key.json:/keys/key.json:ro -e LLAMA_ARG_WATERMARK_KEY=/keys/key.json $IMG
docker exec ollama ollama pull qwen2.5:1.5b
# ... use Ollama as usual, then:
docker exec -i ollama stratum-mark detect --key-file /keys/key.json --ollama-model qwen2.5:1.5b --text - < answer.txt
```

Measured with Ollama 0.40.22 and `qwen2.5:1.5b` from the Ollama registry: `/api/generate`, streamed
`/api/chat`, `/v1/chat/completions` and chat with `tools` are all marked (z 8.5–11.7). Over 24 prompts
(English and German), 24 of 24 answers were detected and 0 of 24 unmarked answers were flagged
([report](evidence/examples/probe_ollama_qwen2.5-1.5b_en.pdf)). `format: json` stays unmarked unless
`LLAMA_ARG_WATERMARK_GRAMMAR=1` is set.
Details, limits and how to build it: [ollama/README.md](ollama/README.md).

## Benchmark results

### Two schemes

New keys use **Gumbel** (distortion-free). **KGW**, the earlier default, stays fully supported. Measured
on the same 32 prompts, 4 models (Q4_K_M), up to 512 tokens, temperature 0.7, top-k 40, top-p 0.95,
threshold z ≥ 4 ([tables](bench/results/schemes_desktop.md) · [raw data](bench/results/raw/desktop-schemes)):

| summed over 4 models | KGW (δ 2) | Gumbel, key only | Gumbel, `--weighted` |
|---|---|---|---|
| detected at 128 tokens | 68/128 | 57/128 | **78/128** |
| detected at 256 tokens | 93/128 | 83/128 | **110/128** |
| detected at 512 tokens | 99/113 | 98/116 | **112/116** |
| 10 % / 25 % of tokens replaced (512) | **86 / 62 of 113** | 67 / 14 of 116 | 75 / 11 of 116 |
| perplexity vs. unmarked (oracle Qwen2.5-1.5B) | +0.03 to +0.94 | −0.16 to +0.04 (noise) | same text |
| sampling time per token | 0.68–1.14 ms | 0.12–0.24 ms (= unmarked) | same text |
| false positives, unmarked text | 0/128, 0/12,800 random keys | 0/128, 0/12,800 | 0/128, 2/12,800 |

- **Gumbel does not change the text distribution**, so there is no quality cost and nothing to tune per
  model (KGW needs δ ≈ 3 for confident models such as Gemma). Weighted detection beats KGW on every model.
- **KGW is more robust to edits.** With a quarter of the tokens replaced, KGW still finds about half of
  the texts, Gumbel almost none. Choose KGW if edited text matters more than text quality.
- The 2 weighted hits among 12,800 random-key tests are chance: 96,000 further tests gave 1 hit at
  z ≥ 4 where 3 were expected. Context length h = 3 was chosen by measurement
  ([h sweep](bench/results/raw/desktop-schemes/h-sweep.md)).
- Design and sources (Aaronson's Gumbel-max, dual keys as in Meta's TextSeal, saddlepoint p-value,
  derived token weights): [docs/architecture.md](docs/architecture.md#scheme-gumbel-v1-default).

### KGW across quantizations

Desktop (4-core x86, CPU only); 4 models × 4 quantizations; 32 prompts, up to 512 tokens; temperature 0.7,
top-k 40, top-p 0.95; γ 0.25, δ 2, h 1, threshold z ≥ 4. Detection runs on re-tokenized text, as a real
detector sees it. All numbers are measured.
[Full write-up](docs/benchmark-desktop.md) · [tables](bench/results/report_desktop.md) · [raw data](bench/results/raw/desktop).

| | Qwen2.5-0.5B | Qwen2.5-1.5B | Llama-3.2-1B | Gemma-3-1B |
|---|---|---|---|---|
| detected at 128 tokens | 78–91 % | 66–84 % | 38–47 % | 6–9 % |
| detected at 256 tokens | 91–97 % | 91–97 % | 69–81 % | 22–34 % (δ 3: 15/16) |
| detected at 512 tokens | 93–100 % | 96–100 % | 84–94 % | 59–77 % |
| median z at 256 tokens, range over quants | 7.9–8.3 | 7.2–8.2 | 4.5–5.3 | 2.9–3.5 |
| extra time per token | 1.9–5.1 % | 0.8–2.5 % | 1.3–1.9 % | 1.7–4.9 % |

Ranges are over Q4_0, Q4_K_M, Q8_0 and F16 (Gemma: BF16). Measured with the final sampler (end and
control tokens protected); extra time is the sampling time the watermark adds, 0.56–1.07 ms per token.

- **False positives:** 0 of 2,500 unmarked outputs flagged with the right key. With 100 random keys per
  text: 12 of 147,600 tests at ≥ 128 tokens (8·10⁻⁵; theory 3.2·10⁻⁵, the normal approximation is
  slightly optimistic in the far tail).
- **Quantization does not matter.** The green list depends only on the key and the token ids. Q4_0 and
  F16 give the same z within the spread between prompts.
- **Robustness (512 tokens, all models):** 87 % detected unedited, 77 % with 10 %, 54 % with 25 % and 7 %
  with 50 % of tokens replaced.
- **δ depends on the model.** Confident models such as Gemma-3-1B need δ ≈ 3
  ([delta sweep](bench/results/raw/desktop-sweeps/gemma-3-1b-it-Q4_0-delta/README.md)).
- **Repetition loops at low temperature.** A KGW bias can lock a model into a loop whose transitions happen
  to be green: at temperature 0.3, 6 of 32 marked answers looped against 1 of 32 unmarked. At 0.7 it is 2 vs 1.
  Three counter-measures were measured; the one that removes the loops distorts the text, so none is on by
  default. Use temperature ≥ 0.7 or a repeat penalty. End and control tokens keep their probability, so all
  answers still end by themselves ([measurement](bench/results/raw/desktop-sweeps/qwen2.5-1.5b-Q4_K_M-repeats/README.md)).

![Detection rate by length, per model and quantization](bench/results/tpr_by_length_desktop.png)

![Median z-score at 256 tokens: watermarked vs unmarked, per quantization](bench/results/z_by_quant_desktop.png)

## How it works

Two schemes, both written from their papers. **Gumbel** (default):

1. At every position, an HMAC of the secret key and the previous 3 token ids gives every token v a
   pseudo-random number u(v) between 0 and 1.
2. The last sampler in the chain picks the token with the largest log(u(v)) / p(v), where p is the
   distribution left after top-k / top-p / temperature. Over keys, this picks each token with exactly its
   probability p(v), so the text is distributed as without a watermark. In 10 % of steps a second key is
   used, and a context that repeats is marked at most twice, so answers stay varied.
3. For detection, the text is re-tokenized and the u of each chosen token is looked up: watermarked text
   has suspiciously large values. The sum is turned into an exact-tail p-value and z; z ≥ 4 means
   watermarked (false-positive rate 3.2·10⁻⁵). `--weighted` counts uncertain tokens more, using the model.

**KGW** (Kirchenbauer et al., *A Watermark for Large Language Models*, ICML 2023) marks a pseudo-random
γ = 25 % "green" share of the vocabulary at every position, adds δ = 2 to their logits, and counts green
tokens with a z-test. It changes the text slightly and survives edits better; `keygen --scheme kgw`.

Every key, result and report carries `scheme`, `version` and `key_id`, so further schemes can be added
without breaking old evidence. Details, deviations from the paper and the threat model:
[docs/architecture.md](docs/architecture.md).

```mermaid
flowchart LR
    key["key.json<br/>(secret, scheme, params)"] --> srv["llama-server<br/>+ stratum-mark sampler"]
    srv -->|watermarked text| user["users / apps"]
    user -->|any text| det["stratum-mark detect<br/>CLI or API"]
    key --> det
    det --> ev["evidence report<br/>JSON + PDF"]
```

## Limits

- **Short texts.** Below 50 scored tokens the detector answers `INSUFFICIENT` instead of guessing. Reliable
  detection needs a few hundred tokens (see the table above).
- **Paraphrasing.** Light edits keep the mark. Rewriting by another model removes it, and so does replacing
  half of the tokens (KGW) or a quarter of them (Gumbel). Neither scheme is built to survive deliberate removal.
- **Greedy decoding.** Gumbel keys cannot mark `temperature: 0` or mirostat output (it stays unmarked, with a
  warning). KGW keys can.
- **Low-entropy output.** Code, tables, JSON and very confident models leave little room to steer, so the
  mark gets weaker there. Grammar-constrained output is unmarked by default.
- **Key custody.** Whoever holds the key can detect and also forge. Keep keys with the operator.
- **"As far as technically feasible."** Art. 50(2) requires marking as far as technically feasible.
  Stratum Mark marks and documents what is measured, including these limits. Whether a deployment meets
  the obligation is a legal assessment.

## Hosted detection & compliance evidence

Self-hosting is free and complete: the sampler, the image, the detection CLI and the report generator
are all in this repository. For teams that want auditors and partners to verify text without handing them
the key, or need documented measurements for their own model and setup, we are preparing:

- **Hosted detection API** (EU-hosted, keys encrypted at rest, texts neither stored nor logged), see `api/`
- **Compliance evidence** for your model and quantization: measured detection and false-positive rates as
  a hash-sealed JSON + PDF report, see the samples
  ([de](evidence/examples/beispiel_qwen2.5-1.5b_q4_k_m.pdf), [en](evidence/examples/example_qwen2.5-1.5b_q4_k_m.pdf))

You can produce such a report for your own deployment today. `stratum-mark-evidence probe` sends 24 fixed
prompts to your llama-server or Ollama endpoint, detects the mark in every answer and writes the report.
The answers are not stored. With `--min-rate`, the same command works as a monitoring check that fails when
a deployment stops marking. See [evidence/README.md](evidence/README.md).

→ **[stratum-mark landing page & waitlist](https://noplayeryt1511-lang.github.io/Stratum-Mark/)**

## Build from source

```sh
git clone --recursive https://github.com/noplayeryt1511-lang/Stratum-Mark && cd Stratum-Mark
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON && cmake --build build -j
(cd build && ctest)
pip install -e detector-py -e evidence -e api && pytest detector-py/tests evidence/tests api/tests
```

| Directory | Contents |
|---|---|
| `core/` | Gumbel and KGW in plain C: own SHA-256, HMAC, SipHash; test vectors shared with Python |
| `llama-sampler/` | `llama_sampler` for the chain API, llama-server patch, `sm-generate` ([README](llama-sampler/README.md)) |
| `server/` | Docker image: patched llama-server + `stratum-mark` CLI |
| `ollama/` | Docker image: Ollama with the watermark in its llama-server runner ([README](ollama/README.md)) |
| `detector-py/` | `stratum-mark` CLI and Python library (bit-identical to the C core) |
| `api/` | Detection API (FastAPI, XChaCha20-Poly1305 sealed keys, Docker) |
| `evidence/` | Evidence reports, JSON + PDF; `probe` for a running deployment ([README](evidence/README.md)) |
| `bench/` | Benchmark harness, results and plots |
| `android/` | On-device AAR and demo app (paused) |
| `docs/` | Architecture, benchmark write-up, landing page (`docs/site/`) |

## License

To be decided. Until a license file is added, all rights are reserved.

---

*Technical tool, not legal advice. Stratum Mark documents the technical marking and detectability of
AI-generated text; it does not assess legal compliance.*
