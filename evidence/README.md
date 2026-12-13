# Evidence reports

`stratum-mark-evidence` writes a hash-sealed JSON report plus a PDF in German or English. The report
records which model is marked, with which scheme and parameters, and how reliably the mark was detected
on marked outputs and on unmarked control texts. It contains counts and z-scores, never the texts
themselves and never the secret key.

```sh
pip install -e detector-py -e evidence
```

## From a running deployment

`probe` sends a fixed prompt set to a llama-server or Ollama endpoint (OpenAI-compatible
`/v1/chat/completions`), detects the mark in every answer and writes the report. The answers stay in
memory and are not written anywhere.

```sh
stratum-mark-evidence probe \
  --endpoint http://localhost:11434 --api-model qwen2.5:1.5b \
  --control-endpoint http://localhost:11435 \
  --ollama-model qwen2.5:1.5b --key-file key.json \
  --operator "ACME GmbH" --system "ACME Assistant 2.1" --lang de --out evidence/acme-2026-12
```

- `--control-endpoint`: the same model without the key. This gives the false-positive side. Without it
  the report states "not measured" (or pass existing texts with `--control`).
- Prompts: the built-in set `builtin-v1` has 24 long-form prompts, 12 in English and 12 in German. You can
  pass your own with `--prompts file.txt` (one per line). The report stores the set's SHA-256, not the
  prompts.
- `--model-gguf FILE` instead of `--ollama-model` for llama-server deployments.
- `--api-key-env VAR` if the endpoint needs a bearer token.
- `--min-rate 0.8` exits with code 3 when the detection rate drops below 80 %. Run it from cron or CI to
  notice when a deployment stops marking, for example after an update that replaced the image.

## From texts you collected

```sh
stratum-mark-evidence --key-file key.json --model-gguf model.gguf \
  --marked wm.jsonl --control plain.jsonl --operator "ACME GmbH" --out evidence/acme
```

Texts can be JSONL with a `text` field (as `sm-generate` writes it), a directory of `.txt` files, or one
`.txt` file.

## Verify

```sh
stratum-mark-evidence --verify evidence/acme.json     # OK <sha256> or MISMATCH
```

Samples: [de](examples/beispiel_qwen2.5-1.5b_q4_k_m.pdf), [en](examples/example_qwen2.5-1.5b_q4_k_m.pdf).
