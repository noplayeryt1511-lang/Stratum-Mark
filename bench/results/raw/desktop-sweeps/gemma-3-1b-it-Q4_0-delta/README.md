# Delta sweep: gemma-3-1b-it-Q4_0.gguf

16 prompts, 256 tokens, gamma 0.25, h 1, temp 0.7 / top-k 40 / top-p 0.95, oracle qwen2.5-1.5b-instruct-q8_0.gguf.

| condition | detected (z ≥ 4) | z median | PPL median | Δ PPL | tok/s |
|---|---|---|---|---|---|
| plain | 0/16 | -0.2 | 5.35 | +0.0% | 53.0 |
| d2 | 6/16 | 3.7 | 5.49 | +2.6% | 50.5 |
| d3 | 15/16 | 5.3 | 5.90 | +10.2% | 46.6 |
| d4 | 16/16 | 7.6 | 6.19 | +15.7% | 50.2 |
