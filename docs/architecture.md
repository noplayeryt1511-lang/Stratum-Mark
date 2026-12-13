# Architecture

Stratum Mark is built in layers. A small C core holds the scheme. Every layer
above it calls that core (or the bit-identical Python port), so a text
watermarked on a phone is detected by exactly the same arithmetic on the server.

```mermaid
flowchart TB
    subgraph core["core/ (pure C, no dependencies)"]
        crypto["SHA-256 · HMAC-SHA256 · SipHash-2-4"]
        kgw["KGW v1: context key · green(v) · bias · score"]
        vec["testvectors/kgw_v1.json"]
        crypto --> kgw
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
    kgw --> android
    vec -. "same vectors" .-> py
    kgw --> bench
    sampler --> bench
```

## Data flow

1. **Key.** A key file (`stratum-mark keygen`, `POST /v1/keys`, or the Android
   `KeyVault`) holds `scheme`, `version`, `key_id`, the parameters
   (γ, δ, h) and a 32-byte secret. Only the fingerprint
   `sha256("stratum-mark/fingerprint/" ‖ secret)[:16]` ever leaves the holder.
2. **Generation.** The `stratum-mark` sampler sits in the llama.cpp sampler
   chain *before* top-k / top-p / temperature. For each position it derives the
   context key from the previous h token ids and adds δ to the logits of the
   green tokens. It sees only token ids and logits, never text.
3. **Detection.** The text is tokenized with the vocabulary of the generating
   model (the vocabulary only, not the weights). The tokens are scored against
   the key, and the result is z, p, T and a verdict.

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

**Loop guard.** The paper's sampler biases every step. That rewards repetition
loops: with h = 1, once a loop's transitions happen to be green, every further
pass through it gets +δ. A llama-server answer with a tool list in the prompt ran
into exactly that ("a heat pump, a heat exchanger, a heat pump, …" until the
length limit). So when the last 8 generated tokens already occurred verbatim in
the same answer (`loop_ngram`, default 8), the next step is sampled from the
model's own distribution. Inside a loop nothing is lost: the detector counts
each (context, token) pair once. Shorter repeats keep the bias. Recording starts
with the first generated token, so an answer that quotes its prompt (RAG) is
marked as before. `loop_ngram = 0` (`sm-generate --loop-ngram 0`) restores the
paper's behaviour.

Two broader rules were tried first and dropped:

- Not biasing a (context, token) pair the answer already contains: this leaves
  the earlier token at a disadvantage against the other green tokens and pushes
  the model away from repeating itself where it naturally would. Marked text had
  a fifth of the repeated 4-grams of unmarked text and a clearly higher
  perplexity.
- Not biasing any step whose context already occurred: no pressure either way,
  but with h = 1 contexts recur constantly, and detection at 512 tokens fell from
  91 % to 32 % (Llama 3.2 1B).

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
carries `scheme`, `version` and `key_id`. A new scheme (for example a
distortion-free one) is added as a new `scheme` value next to `kgw`. Existing
keys and reports stay valid.

## Interaction with llama.cpp features

| Feature | Behaviour |
|---|---|
| Sampler chain | `stratum-mark` is inserted after logit-bias, before top-k/top-p/temp. |
| Backend (GPU) sampling | The watermark sampler is CPU only. The patch disables backend sampling while a key is set. |
| Tool calls (lazy grammar) | Marked. A lazy grammar only constrains output after its trigger, so the free text before it is marked as usual (measured through Ollama: z 9.7). |
| Grammar / JSON mode | The watermark is **off** by default for grammar-constrained output, because forced tokens carry no signal and a δ bias can fight the grammar. `--watermark-grammar` turns it on; JSON was then still detected (z 3.9 at 63 tokens, so longer outputs are needed). |
| Speculative decoding | Preserved: draft tokens are verified against the target chain, which includes the watermark sampler (tested with `--spec-type draft-simple`, 3/3 detected). |
| `skip_margin` | Membership is evaluated only for tokens with logit ≥ max − δ − 15. A token below that keeps, even with +δ, a probability below e⁻¹⁵ ≈ 3·10⁻⁷ relative to the top token at temperature 1, so skipping it is statistically irrelevant. It brings the cost to 0.7 ms/token instead of 2.4. |

## Threat model (short)

KGW detects *unmodified or lightly edited* outputs of a model run with the key.
It is not designed to survive deliberate paraphrasing by another model. The
bench quantifies robustness against 10 / 25 / 50 % token replacement. Whoever
holds the key can detect, and also forge; keys therefore stay with the operator
(Android Keystore, sealed SQLite in the API).
