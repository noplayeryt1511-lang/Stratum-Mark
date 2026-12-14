# Gumbel: context length h

Why h = 3 is the default. Same 32 prompts and settings as `schemes_desktop.md` (temperature 0.7,
top-k 40, top-p 0.95, up to 512 tokens, α 0.1, Q4_K_M); only h changes. "w" = weighted by the
generating model. Edits: share of 512-token texts detected after replacing tokens at random.

| model | h | det. 128 | det. 256 | det. 512 | w: det. 128 | w: det. 256 | w: det. 512 | w: 10 % repl. | w: 25 % repl. |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 1 | 4/32 | 11/32 | 12/27 | 13/32 | 21/32 | 23/27 | 8/27 | 0/27 |
| Qwen2.5-1.5B | 2 | 20/32 | 26/31 | 26/28 | 28/32 | 30/31 | 28/28 | 23/28 | 10/28 |
| Qwen2.5-1.5B | **3** | 21/32 | 32/32 | 30/30 | 30/32 | 32/32 | 30/30 | 27/30 | 5/30 |
| Llama-3.2-1B | 1 | 0/32 | 2/32 | 6/32 | 2/32 | 10/32 | 16/32 | 3/32 | 1/32 |
| Llama-3.2-1B | 2 | 6/32 | 11/32 | 21/31 | 11/32 | 25/32 | 31/31 | 14/31 | 1/31 |
| Llama-3.2-1B | **3** | 7/32 | 14/32 | 25/32 | 14/32 | 28/32 | 32/32 | 17/32 | 2/32 |

- h = 1: contexts recur constantly. The sampler marks a context only on its first two occurrences
  and samples plainly after that, so most tokens carry no signal.
- h = 2 is slightly more robust to 25 % replacement on Qwen (10 vs 5 of ~30), but weaker everywhere else.
- No false positives in any variant beyond chance (unmarked text, 100 random keys per text).

Raw generations for h = 1 and h = 2 are not kept; they come from `run_desktop.py` with a key file whose
`params.h` is changed, then `compare_schemes.py --gumbel-key-file`.
