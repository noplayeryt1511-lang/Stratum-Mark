# Repetition loops and stop behaviour (qwen2.5-1.5b-instruct Q4_K_M, desktop CPU)

32 prompts from the desktop bench, asking for about 150 words (`prompts.jsonl`), up to 600 (T 0.3) or
1000 (T 0.7) tokens, seed 1, top-k 40, top-p 0.95, key `bench/keys/bench_key.json` (γ 0.25, δ 2, h 1).

- `plain`: no watermark
- `old`: sampler before 2026-12-13 (`--bias-special --bias-repeats`): every green token biased, special tokens included
- `current`: shipped sampler: special tokens keep their probability, every other step biased as in the paper
- `guard8`: `current` plus a loop guard (`--loop-ngram 8`, recorded as `-1` = the default at the time): no bias
  on the step after 8 generated tokens that repeat verbatim. Not adopted: no fewer loops.
- `pairs`: `current`, but a (context, token) pair the answer already contains is not biased again. Not adopted:
  it removes the loops, but by pushing the model away from repeating itself where it naturally would
  (marked text had a fifth of the repeated 4-grams of unmarked text, perplexity clearly higher).

A repetition loop is an 8-token sequence occurring 3 or more times in one answer.

## Temperature 0.3

| file | stopped by itself | repetition loops | median length | detected | median z |
|---|---|---|---|---|---|
| t0.3_plain.jsonl | 32/32 | 1 | 224 | 0/32 | 0.23 |
| t0.3_old.jsonl | 32/32 | 6 | 252 | 28/32 | 6.80 |
| t0.3_current.jsonl | 32/32 | 6 | 255 | 29/32 | 6.80 |
| t0.3_guard8.jsonl | 32/32 | 7 | 254 | 28/32 | 6.85 |
| t0.3_pairs.jsonl | 32/32 | 0 | 206 | 29/32 | 7.09 |

## Temperature 0.7

| file | stopped by itself | repetition loops | median length | detected | median z |
|---|---|---|---|---|---|
| t0.7_plain.jsonl | 32/32 | 1 | 270 | 0/32 | 0.35 |
| t0.7_old.jsonl | 32/32 | 0 | 238 | 31/32 | 7.69 |
| t0.7_current.jsonl | 32/32 | 2 | 238 | 31/32 | 7.65 |
| t0.7_guard8.jsonl | 32/32 | 2 | 238 | 30/32 | 7.65 |
| t0.7_pairs.jsonl | 32/32 | 0 | 238 | 31/32 | 8.49 |

At low temperature the bias makes loops more likely (6 of 32 vs 1 of 32 unmarked). No variant tested here
removes them without distorting the text. Use temperature ≥ 0.7 or the runtime's repeat penalty.

Reproduce: `python bench/repeat_loops.py --key-file bench/keys/bench_key.json --model-gguf <model> <files>`
