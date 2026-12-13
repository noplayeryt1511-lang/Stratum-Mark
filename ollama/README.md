# Ollama with the Stratum Mark watermark

Since 0.40, Ollama serves every GGUF model through a `llama-server` subprocess that it builds from a
pinned llama.cpp release. The `stratum-mark-ollama` image rebuilds exactly that `llama-server`, from the
same llama.cpp release and Ollama's own compat patch, with the Stratum Mark patch on top. Then it swaps
three files into the official `ollama/ollama` image:

| File in `/usr/lib/ollama/` | Why |
|---|---|
| `llama-server` | the runner Ollama starts for each model |
| `libllama-server-impl.so` | server code: reports the watermark in `generation_settings` |
| `libllama-common.so.1.*` | sampler setup: inserts the watermark sampler |

Everything else is untouched: the `ollama` binary, the GPU backends and your model store. Ollama passes
its environment on to `llama-server`, so the key is set with `LLAMA_ARG_WATERMARK_KEY`.

## Run

```sh
IMG=ghcr.io/noplayeryt1511-lang/stratum-mark-ollama:latest

# key (keep it secret: whoever holds it can detect and forge)
docker run --rm --entrypoint stratum-mark -v $PWD:/w $IMG keygen --out /w/key.json --key-id prod-1

# Ollama with the watermark, on the usual port and with the usual volume
docker run -d --name ollama -p 11434:11434 -v ollama:/root/.ollama \
  -v $PWD/key.json:/keys/key.json:ro -e LLAMA_ARG_WATERMARK_KEY=/keys/key.json $IMG

docker exec ollama ollama pull qwen2.5:1.5b
curl -s localhost:11434/api/generate \
  -d '{"model":"qwen2.5:1.5b","prompt":"Explain how a heat pump works.","stream":false}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["response"])' > answer.txt

# detect: the CLI is in the image and finds the model's GGUF by its Ollama name
docker exec -i ollama stratum-mark detect --key-file /keys/key.json --ollama-model qwen2.5:1.5b --text - < answer.txt
```

`keygen` writes a `gumbel` key by default (distortion-free, see
[architecture](../docs/architecture.md)); `keygen --scheme kgw` writes a KGW key. Both work in this image.
A gumbel key cannot mark requests with `temperature: 0` (greedy) or mirostat; those answers stay unmarked
and the runner logs a warning. Ollama's default temperature (0.8) is fine. `stratum-mark detect --weighted`
uses the model's probabilities to raise z for gumbel keys (needs the GGUF weights, a few seconds on CPU).

GPU: add `--gpus=all` as with the official image. The GPU backends are Ollama's own; the watermark runs in
the sampler on the CPU side. (Tested here on CPU only.)

Building it yourself takes about 10 minutes on 4 cores:

```sh
docker build -f ollama/Dockerfile -t stratum-mark-ollama .        # OLLAMA_VERSION=0.40.22 by default
docker build -f ollama/Dockerfile --build-arg OLLAMA_VERSION=0.40.x -t stratum-mark-ollama .
```

The build checks that the replaced library matches the base image and fails if it does not. Pin the Ollama
version and rebuild when you upgrade Ollama.

## What is marked

Measured with Ollama 0.40.22, `qwen2.5:1.5b` pulled from the Ollama registry, Ollama's default sampling,
one request each:

| Request | Verdict | z |
|---|---|---|
| `/api/generate` | watermarked | 11.7 |
| `/api/chat`, streamed | watermarked | 9.8 |
| `/v1/chat/completions` (OpenAI API) | watermarked | 9.3 |
| `/api/chat` with `tools` | watermarked | 8.5 |
| `/api/generate` with `"format": "json"` | not marked (by design) | 0.0 |
| same image, no key | not watermarked | −0.9 |

Over the 24 prompts of `stratum-mark-evidence probe` (12 English, 12 German, about 370 tokens each), all
24 answers were detected (median z 9.7, lowest 7.1). The same image without a key produced 0 false
positives in 24 answers (highest z 2.5). Report: [JSON](../evidence/examples/probe_ollama_qwen2.5-1.5b.json),
PDF [en](../evidence/examples/probe_ollama_qwen2.5-1.5b_en.pdf) / [de](../evidence/examples/probe_ollama_qwen2.5-1.5b_de.pdf).

- **Structured output** (`format: json` or a JSON schema) is unmarked by default because forced tokens carry
  little signal. Set `LLAMA_ARG_WATERMARK_GRAMMAR=1` to mark it anyway.
- **Tool calling:** requests with `tools` are marked. Only the tool-call JSON itself is constrained.
- **Only GGUF models.** Models that Ollama runs on its MLX engine (safetensors imports) do not go through
  `llama-server` and are not marked.
- **Embeddings** are unaffected.

`stratum-mark-evidence probe` measures detection on your own deployment and writes the evidence report
(see [evidence/README.md](../evidence/README.md)).
