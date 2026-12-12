# Stratum Mark

Text watermarking and detection for **llama.cpp / GGUF and on-device LLMs on Android**, built for the
labelling duty in EU AI Act Art. 50(2) (machine-readable marking of AI-generated text).

vLLM and Hugging Face transformers already ship watermarking. llama.cpp and mobile inference do not
(see ggml-org/llama.cpp#27688). Stratum Mark adds it there:

- `core/`: the scheme in plain C (own SHA-256, HMAC, SipHash), with test vectors shared by C and Python
- `llama-sampler/`: a `llama_sampler` for the llama.cpp chain API, and a patch for `llama-server`
- `detector-py/`: `stratum-mark detect`, Python, bit-identical to the C core
- `android/`: AAR with `StratumMark.generate()` / `detect()`, keys in the Android Keystore, Compose demo
- `api/`: hosted detection (FastAPI, keys sealed at rest, no plaintext logging), Docker image
- `evidence/`: compliance report as JSON + PDF
- `bench/`: TPR, FPR, perplexity, speed and robustness across models, quantizations and devices

> Technical tool, not legal advice.

**Scheme V1 is KGW** (Kirchenbauer et al. 2023), implemented from the paper. Defaults: γ = 0.25,
δ = 2.0, h = 1, threshold z ≥ 4. The green list depends only on the previous token ids and the key, so
detection does not depend on the quantization the text was generated with. Every key, result and report
carries `scheme`, `version` and `key_id`. Details: [docs/architecture.md](docs/architecture.md).

## Quickstart (desktop)

```sh
git clone --recursive <this repo> && cd Stratum-Mark
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build -j
(cd build && ctest)                       # core + sampler tests

pip install -e detector-py
stratum-mark keygen --out my_key.json --key-id prod-2026-01

# generate with a watermark (any GGUF chat model)
echo '{"id":"a","prompt":"Explain how a heat pump works."}' > p.jsonl
build/llama-sampler/sm-generate -m model.gguf --key-file my_key.json --prompts p.jsonl -n 300 --out out.jsonl
python3 -c "import json;print(json.loads(open('out.jsonl').readline())['text'])" > answer.txt

# detect (only the GGUF vocabulary is loaded, not the weights)
stratum-mark detect --key-file my_key.json --model-gguf model.gguf --text answer.txt
```

Output (a real bench sample, Qwen2.5-0.5B Q4_K_M):

```
verdict:          WATERMARKED
                  Watermark detected: the green-token rate is far above chance for this key.
z-score:          12.905  (threshold 4)
p-value:          2.111e-38  (exact binomial 3.440e-32)
false-pos. rate:  3.167e-05 at z >= 4
tokens:           326 total, 248 scored, 150 green (60.5%, expected 25% without watermark)
key:              bench-public-v1 (kgw v1, gamma=0.25, delta=2.0, h=1)
```

`--json` prints the same as JSON.

Below 50 scored tokens the verdict is `insufficient` ("nicht aussagekräftig"): the text is too short for
a reliable statement.

### llama-server

```sh
cd third_party/llama.cpp && git apply ../../llama-sampler/patches/0001-*.patch
cmake -B build -DLLAMA_STRATUM_MARK=ON -DSTRATUM_MARK_DIR=$PWD/../..
cmake --build build -j --target llama-server
./build/bin/llama-server -m model.gguf --watermark-key ../../my_key.json
```

Grammar-constrained output (JSON schema, `response_format`) stays unmarked unless you pass
`--watermark-grammar`. Speculative decoding keeps the mark. See
[llama-sampler/README.md](llama-sampler/README.md).

### Android

```kotlin
val sm = StratumMark(context)
sm.loadModel("/sdcard/Download/qwen2.5-1.5b-instruct-q4_k_m.gguf")
val key = sm.keys.generate()                 // secret wrapped by a non-exportable Keystore key
val out = sm.generate("Write a short product description.", key.keyId)
val res = sm.detect(out.text)                // tries all stored keys (Bonferroni-corrected)
```

Build: `cd android && gradle :stratum-mark:assembleRelease :demo:assembleDebug` (SDK 35, NDK r27c).
The AAR carries all seven ggml CPU variants (armv8.0 … armv9.2) and picks the best one at runtime. Phones
without I8MM (e.g. Dimensity 7300) therefore do not crash, and Snapdragon 8 Elite gets the fast kernels.

### Detection API

```sh
docker build -f api/Dockerfile -t stratum-mark-api .
docker run -p 8080:8080 -e SM_MASTER_KEY=$(python3 -c "import os,base64;print(base64.b64encode(os.urandom(32)).decode())") \
  -v $PWD/data:/data -v $PWD/tokenizers:/tokenizers:ro stratum-mark-api
docker exec <container> stratum-mark-api-admin create-tenant acme      # prints the API key once

curl -H "Authorization: Bearer smk_live_…" -X POST localhost:8080/v1/keys -d '{"key_id":"prod"}' -H 'content-type: application/json'
curl -H "Authorization: Bearer smk_live_…" -X POST localhost:8080/v1/detect \
     -H 'content-type: application/json' -d '{"text":"…","tokenizer":"qwen2.5-1.5b-instruct-q4_k_m"}'
```

Tokenizers are the GGUF files in the mounted `/tokenizers` directory. The name is the file name without
`.gguf`; `GET /v1/tokenizers` lists them. Only the vocabulary is loaded, so a small quant is enough.

Watermark secrets are sealed with XChaCha20-Poly1305 under the master key (SQLite; a KMS can take its
place later). Customer texts are never logged or stored; the audit table keeps only an HMAC of the text.

### Evidence report

```sh
pip install -e evidence
stratum-mark-evidence --key-file my_key.json --model-gguf model.gguf \
  --marked bench/results/raw/desktop/qwen2.5-1.5b/Q4_K_M/wm.jsonl \
  --control bench/results/raw/desktop/qwen2.5-1.5b/Q4_K_M/plain.jsonl \
  --operator "ACME GmbH" --system "Support assistant" --lang de --out report
# -> report.json (hashed) + report.pdf; check later with --verify report.json
```

Samples from the benchmark data: [German](evidence/examples/beispiel_qwen2.5-1.5b_q4_k_m.pdf),
[English](evidence/examples/example_qwen2.5-1.5b_q4_k_m.pdf).

## Architecture

```mermaid
flowchart LR
    core["core/ (C)<br/>HMAC · SipHash · KGW"] --> sampler["llama-sampler<br/>llama_sampler + server patch"]
    core --> aar["android/ AAR<br/>JNI · Keystore"]
    core -. "shared test vectors" .-> py["detector-py<br/>stratum-mark detect"]
    sampler --> aar
    py --> api["api/<br/>/v1/detect · /v1/keys"]
    py --> ev["evidence/<br/>JSON + PDF"]
    sampler --> bench["bench/"]
```

Generation biases the logits of the green tokens by δ inside the llama.cpp sampler chain, before
top-k/top-p/temperature. Detection re-tokenizes the text with the model's vocabulary and runs a z-test
on the share of green tokens. More in [docs/architecture.md](docs/architecture.md).

## Benchmark results

Desktop, 4 models × 4 quantizations × 32 prompts, up to 512 tokens. Sampling: temp 0.7, top-k 40,
top-p 0.95. γ 0.25, δ 2, h 1, z ≥ 4. Detection runs on re-tokenized text. Full write-up:
[docs/benchmark-desktop.md](docs/benchmark-desktop.md); tables and CSVs:
[bench/results/](bench/results/report_desktop.md).

| | Qwen2.5-0.5B | Qwen2.5-1.5B | Llama-3.2-1B | Gemma-3-1B |
|---|---|---|---|---|
| detected at 256 tokens | 91–97 % | 91–97 % | 69–81 % | 22–34 % (δ 3: 15/16) |
| detected at 512 tokens | 93–100 % | 96–100 % | 84–94 % | 59–78 % |
| median z at 256, over quants | 7.9–8.3 | 7.2–8.2 | 4.5–5.3 | 2.9–3.5 |
| sampler overhead per token | 1.1–3.6 % | 0.4–1.2 % | 0.6–1.2 % | 0.9–2.9 % |

- **False positives:** 0 of 2,500 unmarked outputs with the right key. With 100 random keys per text,
  9 of 147,600 tests at ≥ 128 tokens (6·10⁻⁵).
- **Quantization independence:** Q4_0, Q4_K_M, Q8_0 and F16 give the same z within the spread between
  prompts. A Q4 model on a phone is detected by the same rule as an F16 model on a server.
- **Robustness (512 tokens, pooled):** 87 % without edits, 78 % with 10 %, 54 % with 25 % and 6 % with
  50 % of tokens replaced.
- **Length:** below 64 tokens almost nothing is attributable; the detector says `insufficient` under
  50 scored tokens.
- **δ is model-dependent:** confident models such as Gemma-3-1B need δ ≈ 3
  ([bench/delta_sweep.py](bench/delta_sweep.py)).

![detection by length](bench/results/tpr_by_length_desktop.png)

Phones (Snapdragon 8 Elite, Dimensity 7300): `bench/android/run_device_bench.sh`. Results follow in
`bench/results/report_<device>.md`.

## Status and limits

- KGW is detectable after light editing. It is **not** robust to paraphrasing by another model.
- Whoever holds the key can detect and also forge. Keep keys with the operator.
- Detection needs the vocabulary of the generating model family. Texts from other tokenizers are scored
  against the wrong token ids, and they then (correctly) come out as not watermarked.
- Licensing of third-party components is still to be reviewed.

## Tests

| Component | Command |
|---|---|
| core, sampler | `cd build && ctest` |
| detector-py (incl. C ↔ Python cross-check) | `pytest detector-py/tests` |
| api | `pytest api/tests` |
| evidence | `pytest evidence/tests` |
| Android | `cd android && gradle :stratum-mark:testDebugUnitTest` |
