# KGW vs Gumbel (desktop)

Same 32 prompts, temperature 0.7, top-k 40, top-p 0.95, up to 512 tokens. Detection on re-tokenized text, threshold z ≥ 4 (false-positive rate 3.2·10⁻⁵) and ≥ 50 scored tokens. Gumbel weighted: token weights from the generating model's own probabilities, without the prompt.

## Detection rate by length

| model | quant | scheme | 64 tok | 128 tok | 256 tok | 512 tok | median z @512 |
|---|---|---|---|---|---|---|---|
| gemma3-1b | Q4_K_M | KGW (δ 2) | 0/32 | 2/32 | 8/32 | 20/32 | 4.40 |
| gemma3-1b | Q4_K_M | Gumbel, key only | 0/32 | 1/32 | 6/32 | 21/32 | 4.46 |
| gemma3-1b | Q4_K_M | Gumbel, weighted | 0/32 | 2/32 | 18/32 | 28/32 | 6.85 |
| llama3.2-1b | Q4_K_M | KGW (δ 2) | 4/32 | 13/32 | 26/32 | 30/32 | 6.80 |
| llama3.2-1b | Q4_K_M | Gumbel, key only | 0/32 | 7/32 | 14/32 | 25/32 | 5.60 |
| llama3.2-1b | Q4_K_M | Gumbel, weighted | 4/32 | 14/32 | 28/32 | 32/32 | 8.92 |
| qwen2.5-0.5b | Q4_K_M | KGW (δ 2) | 19/32 | 29/32 | 30/32 | 21/21 | 10.02 |
| qwen2.5-0.5b | Q4_K_M | Gumbel, key only | 17/32 | 28/32 | 31/32 | 22/22 | 9.61 |
| qwen2.5-0.5b | Q4_K_M | Gumbel, weighted | 23/32 | 32/32 | 32/32 | 22/22 | 12.50 |
| qwen2.5-1.5b | Q4_K_M | KGW (δ 2) | 11/32 | 24/32 | 29/32 | 28/28 | 10.82 |
| qwen2.5-1.5b | Q4_K_M | Gumbel, key only | 6/32 | 21/32 | 32/32 | 30/30 | 8.43 |
| qwen2.5-1.5b | Q4_K_M | Gumbel, weighted | 15/32 | 30/32 | 32/32 | 30/30 | 11.85 |

## Robustness and false positives

| model | quant | scheme | 10 % replaced | 25 % replaced | unmarked, same key | unmarked, 100 random keys | null z mean / sd |
|---|---|---|---|---|---|---|---|
| gemma3-1b | Q4_K_M | KGW (δ 2) | 13/32 | 5/32 | 0/32 | 0/3200 | 0.02 / 1.00 |
| gemma3-1b | Q4_K_M | Gumbel, key only | 7/32 | 0/32 | 0/32 | 0/3200 | -0.02 / 1.00 |
| gemma3-1b | Q4_K_M | Gumbel, weighted | 10/32 | 0/32 | 0/32 | 0/3200 | -0.02 / 0.99 |
| llama3.2-1b | Q4_K_M | KGW (δ 2) | 28/32 | 14/32 | 0/32 | 0/3200 | 0.01 / 0.99 |
| llama3.2-1b | Q4_K_M | Gumbel, key only | 13/32 | 0/32 | 0/32 | 0/3200 | -0.00 / 0.99 |
| llama3.2-1b | Q4_K_M | Gumbel, weighted | 17/32 | 2/32 | 0/32 | 2/3200 | -0.01 / 0.99 |
| qwen2.5-0.5b | Q4_K_M | KGW (δ 2) | 18/21 | 18/21 | 0/32 | 0/3200 | -0.04 / 1.01 |
| qwen2.5-0.5b | Q4_K_M | Gumbel, key only | 20/22 | 8/22 | 0/32 | 0/3200 | 0.01 / 1.02 |
| qwen2.5-0.5b | Q4_K_M | Gumbel, weighted | 21/22 | 4/22 | 0/32 | 0/3200 | 0.01 / 1.02 |
| qwen2.5-1.5b | Q4_K_M | KGW (δ 2) | 27/28 | 25/28 | 0/32 | 0/3200 | -0.02 / 1.01 |
| qwen2.5-1.5b | Q4_K_M | Gumbel, key only | 27/30 | 6/30 | 0/32 | 0/3200 | 0.02 / 1.02 |
| qwen2.5-1.5b | Q4_K_M | Gumbel, weighted | 27/30 | 5/30 | 0/32 | 0/3200 | 0.04 / 1.02 |

## Text quality and cost

Perplexity: Qwen2.5-1.5B (Q8_0) as oracle on the first 256 tokens. rep4: share of repeated 4-grams in the first 256 tokens. Sampling: ms per token in the sampler chain.

| model | quant | | perplexity | rep4 | mean length | stopped by itself | sampling ms/token |
|---|---|---|---|---|---|---|---|
| gemma3-1b | Q4_K_M | plain | 5.17 | 0.016 | 512 | 0/32 | 0.21 |
| gemma3-1b | Q4_K_M | kgw | 5.20 | 0.015 | 512 | 0/32 | 1.14 |
| gemma3-1b | Q4_K_M | gumbel | 5.21 | 0.012 | 512 | 0/32 | 0.24 |
| llama3.2-1b | Q4_K_M | plain | 2.78 | 0.034 | 512 | 0/32 | 0.12 |
| llama3.2-1b | Q4_K_M | kgw | 3.02 | 0.033 | 512 | 0/32 | 0.68 |
| llama3.2-1b | Q4_K_M | gumbel | 2.75 | 0.031 | 512 | 0/32 | 0.12 |
| qwen2.5-0.5b | Q4_K_M | plain | 3.59 | 0.051 | 474 | 8/32 | 0.14 |
| qwen2.5-0.5b | Q4_K_M | kgw | 4.53 | 0.089 | 480 | 11/32 | 0.99 |
| qwen2.5-0.5b | Q4_K_M | gumbel | 3.43 | 0.058 | 480 | 10/32 | 0.14 |
| qwen2.5-1.5b | Q4_K_M | plain | 2.30 | 0.030 | 507 | 2/32 | 0.13 |
| qwen2.5-1.5b | Q4_K_M | kgw | 3.06 | 0.034 | 505 | 4/32 | 0.73 |
| qwen2.5-1.5b | Q4_K_M | gumbel | 2.21 | 0.031 | 506 | 2/32 | 0.14 |
