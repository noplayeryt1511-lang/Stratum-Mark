# Architecture

Stratum Mark is built in layers. A small C core holds the scheme. Every layer
above it calls that core (or the bit-identical Python port), so a text
watermarked on a phone is detected by exactly the same arithmetic on the server.

```mermaid
flowchart TB
    subgraph core["core/ (pure C, no dependencies)"]
        crypto["SHA-256 · HMAC-SHA256 · SipHash-2-4"]
        kgw["KGW v1: context key · green(v) · bias · score"]
        gmb["Gumbel v1 (default): dual key · uniform(v) · score · saddlepoint p"]
        vec["testvectors/kgw_v1.json"]
        crypto --> kgw
        crypto --> gmb
        kgw -. generates .-> vec
    end

    subgraph gen["Generation side"]
        sampler["llama-sampler/<br/>llama_sampler 'stratum-mark'<br/>(chain API)"]
        server["llama-server patch<br/>--watermark-key"]
        android["android/ AAR<br/>StratumMark.generate()<br/>JNI · Keystore"]
        sampler --> server
        sampler --> android
    end

    subgraph det["Detection side"]
        py["detector-py/<br/>stratum-mark detect<br/>(Python port)"]
        tok["GGUF tokenizer shim<br/>(vocab only, ctypes)"]
        api["api/ FastAPI<br/>POST /v1/detect · /v1/keys<br/>keys sealed at rest"]
        ev["evidence/<br/>JSON + PDF report"]
        py --> api
        py --> ev
        tok --> py
    end

    bench["bench/<br/>TPR · FPR · PPL · tok/s · robustness"]

    kgw --> sampler
    gmb --> sampler
    kgw --> android
    gmb --> android
    vec -. "same vectors" .-> py
    kgw --> bench
    sampler --> bench
```

## Data flow

1. **Key.** A key file (`stratum-mark keygen`, `POST /v1/keys`, or the Android
   `KeyVault`) holds `scheme`, `version`, `key_id`, the parameters
   (`gumbel`: α, h; `kgw`: γ, δ, h) and a 32-byte secret. New keys default to
   `gumbel`. Only the fingerprint
   `sha256("stratum-mark/fingerprint/" ‖ secret)[:16]` ever leaves the holder.
2. **Generation.** `gumbel`: the `stratum-mark-gumbel` sampler replaces the final
   `dist` sampler at the end of the chain; it picks the token from the
   distribution that top-k / top-p / temperature left over. `kgw`: the
   `stratum-mark` sampler sits *before* top-k / top-p / temperature and adds δ to
   the logits of the green tokens. Both derive a context key from the previous h
   token ids and see only token ids and logits, never text.
3. **Detection.** The text is tokenized with the vocabulary of the generating
   model (the vocabulary only, not the weights). The tokens are scored against
   the key, and the result is z, p, T and a verdict. For `gumbel`, the detector
   can optionally weight each token by its probability under the model
   (`--weighted`), which needs the weights, not only the vocabulary.

## Scheme: Gumbel v1 (default)

After Aaronson's Gumbel-max watermark (2022) and Fernandez et al., *Three Bricks
to Consolidate Watermarks for LLMs* (2023), with the dual-key routing of Meta's
TextSeal (2026). Implemented from the papers.

```
key_j(ctx) = HMAC-SHA256(secret, "SMGMB1" ‖ u8(j) ‖ u32le(h) ‖ u32le(t[i-h]) … )[0..16)
u_j(v)     = ((SipHash-2-4(key_j, u32le(v)) >> 12) + 0.5) · 2⁻⁵²      ∈ (0, 1)

generation:  j = 1 with probability α, else 0 (drawn from the sampler's own RNG)
             token = argmax_v  log(u_j(v)) / p(v)      p = final distribution
detection:   for unique (context, token) pairs after position h:
             s = (1−α)·(−ln(1−u₀)) + α·(−ln(1−u₁))
             S = Σ w·s,  p = P(S ≥ S_obs | H0) by saddlepoint, z = Φ⁻¹(1−p)
             verdict: T < 50 → insufficient; z ≥ 4 → watermarked
```

Defaults: α = 0.1, h = 3, z threshold 4.

**Distortion-free.** For a fixed context and key, argmax log(u)/p picks token v
with probability exactly p(v) (Gumbel-max trick). Over keys, the output
distribution equals the model's. There is no bias to tune, no perplexity cost
and no effect on stop decisions, tool calls or special tokens. Sampling costs
the same as plain `dist` (0.13 ms/token on Qwen2.5-1.5B; KGW 0.5–0.8).

**Diversity.** Plain Gumbel-max is deterministic for a given context: the same
prompt gives the same answer. Two mechanisms keep answers varied:

- *Dual key.* With probability α the second key is used. Both keys are scored,
  weighted (1−α, α), so this costs little power.
- *Repeated context.* The sampler tracks which (context) it has already used in
  this generation. The second occurrence takes the other key, the third and
  later are sampled unmarked from the sampler's RNG. Detection scores each
  (context, token) pair once, so repeats carry no signal anyway, and repetition
  loops are not reinforced.

**p-value.** Under H0, −ln(1−u) is Exp(1), so S is a weighted sum of
exponentials with scales w(1−α) and wα. The p-value is the Lugannani–Rice
saddlepoint approximation of that sum (Edgeworth with exact skewness near the
mean). A Gamma moment match, as in TextSeal, is slightly liberal in the tail:
at z ≥ 3.5 in 60k simulated null texts, Gamma gave 20 hits for 14 expected,
the saddlepoint 11. z is reported as the normal equivalent of p, so the
threshold 4 means the same FPR as for KGW.

**Weighting.** Low-entropy tokens carry almost no signal: if p(v) ≈ 1 the token
is chosen regardless of u. With `--weighted`, each token gets the weight
w = ψ(1 + 1/p) + γ_E − 1, the expected excess score under H1 for a token of
probability p, i.e. the locally most powerful linear weight (capped at 3,
floor 0.05). p comes from the model at temperature 1 on the text alone, without
the prompt. A smaller model of the same family works as a proxy. TextSeal uses
a heuristic entropy weight; this weight is derived from the score's
distribution. Weights depend only on the text, never on the key, so the H0
p-value stays exact. Median z at 256 tokens (Qwen2.5-1.5B): 6.4 unweighted,
8.5 with Qwen2.5-0.5B as proxy, 9.4 with the generating model.

**Limits.** Greedy decoding, mirostat and adaptive-p do not end in `dist`; with
those samplers the output stays unmarked and the patch logs a warning.
Unweighted, Gumbel detects somewhat less than KGW at the same length; weighted,
more (`bench/results/schemes_desktop.md`). Gumbel is clearly less robust to
edits: with 25 % of the tokens replaced, 11–14 of 116 texts are still detected,
against 62 of 113 for KGW. Each replaced token breaks h + 1 = 4 scored pairs,
and the per-token signal is smaller than KGW's δ-bias signal. h = 2 did not fix
this and cost clean detection ([h sweep](../bench/results/raw/desktop-schemes/h-sweep.md)).
Quantization behaves as for KGW: u depends on the key and the token ids only.

## Scheme: KGW v1

After Kirchenbauer et al., *A Watermark for Large Language Models* (ICML 2023),
implemented from the paper.

```
ctx_seed = HMAC-SHA256(secret, "SMKGW1" ‖ u32le(h) ‖ u32le(t[i-h]) … u32le(t[i-1]))
sip_key  = ctx_seed[0..16)
green(v) = (SipHash-2-4(sip_key, u32le(v)) >> 32) < ⌊γ · 2³²⌋

generation:  logit[v] += δ   for green v, before top-k/top-p/temperature
detection:   T = unique (context, token) pairs after position h
             G = green among them
             z = (G − γT) / √(T γ (1−γ)),   p = P(Z ≥ z)
             verdict: T < 50 → insufficient; z ≥ 4 → watermarked
```

Defaults: γ = 0.25, δ = 2.0, h = 1, z threshold 4 (one-sided FPR ≈ 3.2·10⁻⁵).

**Deviation from the paper.** The paper partitions the vocabulary with a seeded
random permutation. Here, instead, each token is green independently with
probability γ (a keyed PRF). Under H0 every scored token is still green with
probability γ, which is all the z-test needs. In exchange:

- detection is O(1) per token,
- detection needs no vocabulary size,
- the sampler only has to evaluate the tokens that can still win (`skip_margin`).

The green fraction of a given context then deviates by O(√(γ/|V|)) from γ;
for vocabularies of 32k–256k that is negligible.

**Why detection is independent of quantization.** The green list is a
function of (key, previous token ids) only. Quantization changes the logits,
and therefore *which* tokens are sampled, but not which tokens count as green.
A Q4_0 output and an F16 output are scored by the same rule. The bench measures
this directly (`bench/results/report_desktop.md`, z by quantization).

**Repeated n-grams.** A (context, token) pair that appears again is counted
once. This keeps repetitive text (lists, code) from inflating z in either
direction.

**Repetition loops.** The paper's sampler biases every step. That rewards
repetition loops: with h = 1, once a loop's transitions happen to be green, every
further pass through it gets +δ. At temperature 0.3, 6 of 32 marked answers
looped against 1 of 32 unmarked (Qwen2.5-1.5B). Three counter-measures were
measured and none is on by default:

- Not biasing a (context, token) pair the answer already contains: no loops, but
  it leaves the earlier token at a disadvantage against the other green tokens
  and pushes the model away from repeating itself where it naturally would.
  Marked text had a fifth of the repeated 4-grams of unmarked text and a clearly
  higher perplexity.
- Not biasing any step whose context already occurred: no pressure either way,
  but with h = 1 contexts recur constantly, and detection at 512 tokens fell from
  91 % to 32 % (Llama 3.2 1B).
- A loop guard: no bias on the step after 8 generated tokens that repeat
  verbatim (`loop_ngram`, `sm-generate --loop-ngram 8`). Harmless for detection,
  but 7 loops instead of 6: once the model is inside a loop it stays there
  without help.

The practical answer is the sampling setup: at temperature 0.7, loops are at the
unmarked level (2 vs 1 of 32). A runtime repeat penalty works on top of the
watermark as usual.

**Special tokens.** End-of-generation and control tokens (`<|im_end|>`,
`<|eot_id|>`, chat and tool-call markers) never appear in detected text: the
detector tokenizes text without parsing special tokens. Biasing them adds no
signal. It does change behaviour, though: in the 75 % of contexts where the end
token is red, every green token gains e^δ on it, so the model stops later or
runs on until the length limit. Since this release (`stratum_mark_sampler_set_vocab`,
called by the llama-server patch, `sm-generate` and the Android engine), each
special token is instead multiplied by the factor the bias applied to the mass of
all other tokens, which keeps its probability exactly as without the watermark.
This applies to the stop decision and to the decision to start a tool call. Detection is unchanged and
old keys and reports stay valid; `sm-generate --bias-special` reproduces the
previous behaviour for comparison.

**Versioning.** Every key, every detection result and every evidence report
carries `scheme`, `version` and `key_id`. `gumbel` was added this way next to
`kgw`; existing KGW keys and reports stay valid, and the detector, API, evidence
reports and Android SDK handle both.

## Interaction with llama.cpp features

| Feature | Behaviour |
|---|---|
| Sampler chain | `kgw`: `stratum-mark` is inserted after logit-bias, before top-k/top-p/temp. `gumbel`: `stratum-mark-gumbel` replaces `dist` at the end. |
| Greedy / mirostat / adaptive-p | `gumbel` cannot mark these (no final `dist`); the output stays unmarked with a warning. `kgw` works with all of them. |
| Backend (GPU) sampling | The watermark sampler is CPU only. The patch disables backend sampling while a key is set. |
| Tool calls (lazy grammar) | Marked. A lazy grammar only constrains output after its trigger, so the free text before it is marked as usual (measured through Ollama: z 9.7). |
| Grammar / JSON mode | The watermark is **off** by default for grammar-constrained output, because forced tokens carry no signal and a δ bias can fight the grammar. `--watermark-grammar` turns it on; JSON was then still detected (z 3.9 at 63 tokens, so longer outputs are needed). |
| Speculative decoding | Preserved: draft tokens are verified against the target chain, which includes the watermark sampler (tested with `--spec-type draft-simple`: KGW 3/3 detected; Gumbel 3/3, z 5.7–7.6, draft acceptance 41–55 %, Qwen2.5-1.5B with Qwen2.5-0.5B as draft). |
| `skip_margin` | Membership is evaluated only for tokens with logit ≥ max − δ − 15. A token below that keeps, even with +δ, a probability below e⁻¹⁵ ≈ 3·10⁻⁷ relative to the top token at temperature 1, so skipping it is statistically irrelevant. It brings the cost to 0.7 ms/token instead of 2.4. |

## Threat model (short)

Both schemes detect *unmodified or lightly edited* outputs of a model run with the key.
It is not designed to survive deliberate paraphrasing by another model. The
bench quantifies robustness against 10 / 25 / 50 % token replacement. Whoever
holds the key can detect, and also forge; keys therefore stay with the operator
(Android Keystore, sealed SQLite in the API).
