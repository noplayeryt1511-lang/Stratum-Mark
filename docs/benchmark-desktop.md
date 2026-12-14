# Watermarking llama.cpp output: what KGW costs and what it catches

*Stratum Mark desktop benchmark, December 2026. Raw data, CSVs and plots:
[`bench/results/`](../bench/results/). The tables come from
[`report_desktop.md`](../bench/results/report_desktop.md).*

EU AI Act Art. 50(2) asks providers of generative AI to mark output machine-readably. For server
stacks that is solved: vLLM and transformers ship watermarking. For llama.cpp, which runs most
on-device and self-hosted models, nothing was available. Stratum Mark adds a KGW watermark
(Kirchenbauer et al. 2023) as a regular `llama_sampler`. This post measures what it does on four small
models in four quantizations each.

## Setup

- **Models:** Qwen2.5-0.5B, Qwen2.5-1.5B, Llama-3.2-1B, Gemma-3-1B (all instruct). Each in Q4_0, Q4_K_M,
  Q8_0 and F16 (Gemma: BF16).
- **Prompts:** 32 English prompts (explanations, emails, stories, code, lists), each asking for about
  500 words, with up to 512 generated tokens. The same prompts and seed are used with and without the
  watermark.
- **Sampling:** temperature 0.7, top-k 40, top-p 0.95. These are typical chat defaults, not a
  best-case setting for watermarks.
- **Watermark:** γ = 0.25, δ = 2.0, h = 1. "Detected" means z ≥ 4 with at least 50 scored tokens.
- **Detection works on text, not on token ids:** detokenize, then re-tokenize with the GGUF vocabulary.
  This is what a real detector sees.
- **Hardware:** 4-core x86 cloud VM, CPU only.

## 1. False positives: none with the right key, ~10⁻⁴ with random keys

Over 2,500 unmarked outputs (all models, quants, lengths), the bench key flagged **none**.

To estimate the tail better, every unmarked text was also scored with 100 random keys. At 128 tokens
and above, that gave 12 hits out of 147,600 tests: **8·10⁻⁵** (95 % CI about 4–14·10⁻⁵). The theoretical
value at z ≥ 4 is 3.2·10⁻⁵. The null distribution of z is centred (mean −0.04 … 0.06, sd 0.96 … 1.03 per
cell). The small excess in the far tail comes from the normal approximation at short lengths. An exact
binomial test (the Python detector already reports it) closes that gap.

## 2. Detection depends on length, and on the model's entropy

| tokens | Qwen2.5-0.5B | Qwen2.5-1.5B | Llama-3.2-1B | Gemma-3-1B (δ 2) |
|---|---|---|---|---|
| 64 | 44–59 % | 34–50 % | 9–19 % | 0–3 % |
| 128 | 78–91 % | 66–84 % | 38–47 % | 6–9 % |
| 256 | 91–97 % | 91–97 % | 69–81 % | 22–34 % |
| 512 | 93–100 % | 96–100 % | 84–94 % | 59–77 % |

(range over the four quantizations; n = 32 per cell, fewer at 512 for Qwen-0.5B, which often stops
earlier)

KGW can only steer where the model hesitates. Gemma-3-1B is very confident. On average only about 400
of its 262k tokens per step lie within reach of the +δ bias, against 3,700–4,900 for Qwen and Llama.
With δ = 2 there is too little room.

**δ has to be calibrated per model.** A sweep on Gemma-3-1B Q4_0 (16 prompts, 256 tokens,
[`bench/delta_sweep.py`](../bench/delta_sweep.py)):

| δ | detected | median z | oracle PPL |
|---|---|---|---|
| unmarked | 0/16 | −0.2 | 5.35 |
| 2 | 6/16 | 3.7 | 5.49 (+3 %) |
| 3 | 15/16 | 5.3 | 5.90 (+10 %) |
| 4 | 16/16 | 7.6 | 6.19 (+16 %) |

δ = 3 brings Gemma to the level of the other models at 256 tokens.

Below 50 scored tokens the detector says *insufficient* instead of guessing. A 32-token answer cannot be
attributed reliably with any KGW setting: none of the 512 short samples was detected.

## 3. Quantization does not matter for detection

The green list depends on the key and the previous token ids, never on logits. The median z at
256 tokens across Q4_0 / Q4_K_M / Q8_0 / F16 stays within a narrow band per model:

| model | median z, min–max over quants |
|---|---|
| Qwen2.5-0.5B | 7.9 – 8.3 |
| Qwen2.5-1.5B | 7.2 – 8.2 |
| Llama-3.2-1B | 4.5 – 5.3 |
| Gemma-3-1B | 2.9 – 3.5 |

The spread between quants is no larger than the noise between prompts. The differences between
*models* are large, which again points to entropy. A text generated with a Q4_0 model on a phone is
detected with exactly the same rule as one from an F16 model on a server.

![z by quantization](../bench/results/z_by_quant_desktop.png)

## 4. Robustness against edits

Random token replacement (replacement tokens taken from unmarked outputs of the same model), pooled
over all models:

| tokens | no edits | 10 % | 25 % | 50 % |
|---|---|---|---|---|
| 256 | 72 % | 61 % | 36 % | 2 % |
| 512 | 87 % | 77 % | 54 % | 7 % |

Light editing (typo fixes, a changed sentence) leaves the mark detectable. Rewriting half the text
removes it. This is the known profile of KGW. Paraphrasing by another model was not part of this run
and would score lower still.

![robustness](../bench/results/robustness_desktop.png)

## 5. Cost: about 1–5 % speed, a measurable but moderate quality shift

**Speed.** The sampler adds 0.56–1.07 ms per token, on top of the 0.1–0.23 ms that sampling costs
anyway. Relative to the time per token that is **0.8–5.1 %**: largest for the fastest model
(Qwen-0.5B Q4_0 at 70 tok/s), negligible for F16. The trick is `skip_margin`: green membership is
evaluated only for tokens that can still win after the bias (on average 0.15 % of the vocabulary for Gemma, up to 4 % for Llama).
These figures are for the final sampler, which also keeps end and control tokens at their original
probability; the first version without that protection added 0.3–0.55 ms.

**Quality.** Median perplexity of the first 256 tokens, judged by an independent oracle
(Qwen2.5-1.5B-Instruct Q8_0):

| model | Δ PPL (range over quants) |
|---|---|
| Gemma-3-1B | +0.5 … +11 % |
| Llama-3.2-1B | +5 … +22 % |
| Qwen2.5-0.5B | +14 … +38 % |
| Qwen2.5-1.5B | +27 … +45 % |

The Qwen numbers are inflated by the oracle: it belongs to the same family. Unmarked Qwen text scores
an unusually low perplexity under it (2.0–2.3), so every deviation weighs heavily in relative terms. In
absolute terms the increase is +0.6 … +1.3. For the other families the increase matches what the KGW
paper reports for δ = 2. The trade-off between δ and quality is real and should be set per model and
use case (see the Gemma sweep).

## What this means

- For chat-length answers (a few hundred tokens), KGW on llama.cpp gives reliable detection at a
  practically zero false-positive rate, for every quantization.
- Short answers (< 64 tokens) cannot be attributed. A detector should say so rather than guess.
- The default δ = 2 is not universal. Confident models need δ ≈ 3.
- The overhead is small enough for phones. The device measurements (Snapdragon 8 Elite, Dimensity 7300)
  follow in `bench/results/report_<device>.md`.

## Open points

- Exact binomial test as the default verdict for short texts.
- Device benchmarks (S25 Ultra, CMF Phone 1).
- Optional models (Qwen2.5-3B, Llama-3.2-3B) and paraphrase attacks.
- Marking the draft model in speculative decoding, so that draft acceptance does not drop.

*Technical tool, not legal advice.*
