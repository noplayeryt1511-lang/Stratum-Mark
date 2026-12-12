# Stratum Mark benchmark: desktop

Scheme kgw v1, gamma=0.25, delta=2.0, h=1, threshold z ≥ 4 (theoretical FPR 3.2e-05), at least 50 scored tokens, otherwise counted as not detected.
Sampling: temp 0.7, top-k 40, top-p 0.95. Detection works on text: detokenize, then re-tokenize with the GGUF vocabulary.

## Detection rate of watermarked text by length (n = samples with at least L tokens)

| model | quant | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| llama3.2-1b | Q4_0 | 0% (32) | 19% (32) | 41% (32) | 72% (32) | 91% (32) |
| llama3.2-1b | Q4_K_M | 0% (32) | 12% (32) | 41% (32) | 81% (32) | 94% (32) |
| llama3.2-1b | Q8_0 | 0% (32) | 9% (32) | 47% (32) | 72% (32) | 84% (32) |
| llama3.2-1b | F16 | 0% (32) | 12% (32) | 38% (32) | 69% (32) | 91% (32) |
| qwen2.5-0.5b | Q4_0 | 0% (32) | 47% (32) | 84% (32) | 97% (30) | 96% (25) |
| qwen2.5-0.5b | Q4_K_M | 0% (32) | 59% (32) | 91% (32) | 94% (32) | 100% (21) |
| qwen2.5-0.5b | Q8_0 | 0% (32) | 47% (32) | 78% (32) | 91% (32) | 93% (27) |
| qwen2.5-0.5b | F16 | 0% (32) | 44% (32) | 91% (32) | 94% (32) | 93% (30) |

## False positives on unmarked text (same prompts)

Same key: share of unmarked outputs with z ≥ 4. Random keys: the same texts scored with 100 random keys each (empirical null distribution of z).

| model | quant | L | same key | random keys: FPR | z mean | z sd |
|---|---|---|---|---|---|---|
| llama3.2-1b | Q4_0 | 128 | 0/32 | 1/3200 | -0.01 | 0.99 |
| llama3.2-1b | Q4_0 | 256 | 0/32 | 0/3200 | -0.00 | 1.01 |
| llama3.2-1b | Q4_0 | 512 | 0/32 | 0/3200 | -0.00 | 0.99 |
| llama3.2-1b | Q4_K_M | 128 | 0/32 | 1/3200 | -0.03 | 0.99 |
| llama3.2-1b | Q4_K_M | 256 | 0/32 | 0/3200 | -0.03 | 0.98 |
| llama3.2-1b | Q4_K_M | 512 | 0/32 | 1/3200 | -0.02 | 1.00 |
| llama3.2-1b | Q8_0 | 128 | 0/32 | 0/3200 | -0.03 | 0.98 |
| llama3.2-1b | Q8_0 | 256 | 0/32 | 1/3200 | -0.01 | 0.97 |
| llama3.2-1b | Q8_0 | 512 | 0/32 | 0/3200 | -0.00 | 0.99 |
| llama3.2-1b | F16 | 128 | 0/15 | 0/1500 | -0.02 | 1.01 |
| llama3.2-1b | F16 | 256 | 0/15 | 0/1500 | 0.00 | 1.00 |
| llama3.2-1b | F16 | 512 | 0/15 | 0/1500 | 0.02 | 1.01 |
| qwen2.5-0.5b | Q4_0 | 128 | 0/32 | 0/3200 | -0.03 | 1.01 |
| qwen2.5-0.5b | Q4_0 | 256 | 0/30 | 0/3000 | -0.02 | 0.98 |
| qwen2.5-0.5b | Q4_0 | 512 | 0/23 | 0/2300 | -0.03 | 1.01 |
| qwen2.5-0.5b | Q4_K_M | 128 | 0/32 | 0/3200 | 0.01 | 0.98 |
| qwen2.5-0.5b | Q4_K_M | 256 | 0/30 | 0/3000 | 0.01 | 1.00 |
| qwen2.5-0.5b | Q4_K_M | 512 | 0/24 | 1/2400 | -0.02 | 1.01 |
| qwen2.5-0.5b | Q8_0 | 128 | 0/32 | 0/3200 | 0.03 | 0.99 |
| qwen2.5-0.5b | Q8_0 | 256 | 0/32 | 0/3200 | 0.01 | 1.00 |
| qwen2.5-0.5b | Q8_0 | 512 | 0/24 | 0/2400 | 0.01 | 1.01 |
| qwen2.5-0.5b | F16 | 128 | 0/32 | 0/3200 | -0.02 | 0.99 |
| qwen2.5-0.5b | F16 | 256 | 0/31 | 0/3100 | -0.02 | 0.99 |
| qwen2.5-0.5b | F16 | 512 | 0/23 | 0/2300 | -0.01 | 1.01 |

## Robustness: random token replacement (pooled over models and quants)

| L | none | 10% | 25% | 50% |
|---|---|---|---|---|
| 32 | 0% (256) | 0% (256) | 0% (256) | 0% (256) |
| 64 | 31% (256) | 19% (256) | 5% (256) | 0% (256) |
| 128 | 64% (256) | 44% (256) | 20% (256) | 0% (256) |
| 256 | 83% (254) | 70% (254) | 41% (254) | 2% (254) |
| 512 | 92% (231) | 88% (231) | 58% (231) | 6% (231) |

## Quality and speed

Perplexity: median over prompts, first 256 generated tokens, judged by an oracle (Qwen2.5-1.5B-Instruct Q8_0, re-tokenized). tok/s: decode throughput of the same run. Δ tok/s compares two separate runs and carries run-to-run noise of several percent; 'sampler overhead' is the measured extra sampling time per token divided by the plain time per token, the more robust figure.

| model | quant | size MB | PPL plain | PPL marked | Δ PPL | tok/s plain | tok/s marked | Δ tok/s | sampling ms/token (plain → marked) | sampler overhead |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3.2-1b | Q4_0 | 737 | – | – | –% | 34.1 | 34.0 | 0.1% | 0.12 → 0.47 | 1.2% |
| llama3.2-1b | Q4_K_M | 770 | – | – | –% | 23.0 | 22.2 | 3.1% | 0.12 → 0.48 | 0.8% |
| llama3.2-1b | Q8_0 | 1260 | – | – | –% | 28.6 | 28.4 | 0.4% | 0.13 → 0.46 | 0.9% |
| llama3.2-1b | F16 | 2365 | – | – | –% | 14.9 | 14.7 | 1.0% | 0.12 → 0.47 | 0.5% |
| qwen2.5-0.5b | Q4_0 | 409 | – | – | –% | 70.1 | 63.6 | 9.2% | 0.15 → 0.66 | 3.6% |
| qwen2.5-0.5b | Q4_K_M | 469 | – | – | –% | 43.6 | 38.8 | 11.1% | 0.14 → 0.67 | 2.3% |
| qwen2.5-0.5b | Q8_0 | 644 | – | – | –% | 63.4 | 63.4 | -0.0% | 0.13 → 0.55 | 2.6% |
| qwen2.5-0.5b | F16 | 1208 | – | – | –% | 26.9 | 26.3 | 2.3% | 0.14 → 0.56 | 1.1% |

## Decode regime (ARPL heuristic: tok/s Q4_0 / Q8_0 ≥ 1.3 means bandwidth-bound)

| model | Q4_0/Q8_0 | regime |
|---|---|---|
| llama3.2-1b | 1.19 | compute-bound |
| qwen2.5-0.5b | 1.11 | compute-bound |

![detection by length](tpr_by_length_desktop.png)

![z by quantisation](z_by_quant_desktop.png)

![robustness](robustness_desktop.png)
