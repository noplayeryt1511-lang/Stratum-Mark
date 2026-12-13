# Repetition loops and stop behaviour (qwen2.5-1.5b-instruct Q4_K_M, desktop CPU)

32 prompts from the desktop bench, asking for about 150 words (`prompts.jsonl`), up to 600 (T 0.3) or
1000 (T 0.7) tokens, seed 1, top-k 40, top-p 0.95, key `bench/keys/bench_key.json` (γ 0.25, δ 2, h 1).

- `plain`: no watermark
- `old`: sampler before 2026-12-13 (`--bias-special --bias-repeats`): every green token biased, special tokens included
- `new`: current sampler: special tokens keep their probability, a (context, token) pair the answer already contains is not biased again

A repetition loop is an 8-token sequence occurring 3 or more times in one answer.

## Temperature 0.3

| file | stopped by itself | repetition loops | median length | detected | median z |
|---|---|---|---|---|---|
| t0.3_new.jsonl | 32/32 | 0 | 206 | 29/32 | 7.09 |
| t0.3_old.jsonl | 32/32 | 6 | 252 | 28/32 | 6.80 |
| t0.3_plain.jsonl | 32/32 | 1 | 224 | 0/32 | 0.23 |

## Temperature 0.7

| file | stopped by itself | repetition loops | median length | detected | median z |
|---|---|---|---|---|---|
| t0.7_new.jsonl | 32/32 | 0 | 238 | 31/32 | 8.49 |
| t0.7_old.jsonl | 32/32 | 0 | 238 | 31/32 | 7.69 |
| t0.7_plain.jsonl | 32/32 | 1 | 270 | 0/32 | 0.35 |

Reproduce: `python bench/repeat_loops.py --key-file bench/keys/bench_key.json --model-gguf <model> <files>`
