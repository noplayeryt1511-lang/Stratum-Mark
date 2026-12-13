"""High-level detection: text/tokens + key -> result dict."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from . import gumbel, kgw
from .keys import WatermarkKey, params_json


@dataclass
class DetectionResult:
    scheme: str
    version: int
    key_id: str
    key_fingerprint: str
    params: dict
    n_tokens: int
    n_scored: int
    n_green: int            # kgw: green tokens; gumbel: tokens with s(i) > 1 (a share of 1/e expected unmarked)
    green_fraction: float
    z_score: float          # kgw: z of the green count; gumbel: normal-equivalent of the p-value
    p_value: float
    p_value_exact: float
    z_threshold: float
    false_positive_rate: float
    min_scored_tokens: int
    verdict: str
    message: str
    weighted_by: str = ""   # gumbel: GGUF file whose token probabilities weighted the score, "" = unweighted

    def to_dict(self) -> dict:
        return asdict(self)


_MESSAGES = {
    "watermarked": "Watermark detected: the token scores are far above chance for this key.",
    "not_watermarked": "No watermark detected for this key.",
    "insufficient": "Not conclusive: too few distinct tokens to decide ({n} scored, {m} needed). "
                    "Short or highly repetitive texts cannot be classified reliably.",
}


def detect_tokens(tokens: list[int], key: WatermarkKey, z_threshold: float = kgw.DEFAULT_Z_THRESHOLD,
                  min_scored: int = kgw.MIN_SCORED_TOKENS, token_probs: list[float] | None = None,
                  weighted_by: str = "") -> DetectionResult:
    """token_probs (gumbel only): model probability of each token, see gumbel.token_weight."""
    if key.scheme == gumbel.SCHEME:
        w = [gumbel.token_weight(p) for p in token_probs] if token_probs is not None else None
        g = gumbel.score(key.secret, key.params, tokens, w)
        hi = sum(1 for v in g.token_scores if v > 1.0)
        n_green, z, p, p_exact = hi, g.z, g.p_value, g.p_value
        n_tokens, n_scored = g.n_tokens, g.n_scored
    else:
        s = kgw.score(key.secret, key.params, tokens)
        n_green, z, p, p_exact = s.n_green, s.z, s.p_value, s.p_value_exact
        n_tokens, n_scored = s.n_tokens, s.n_scored
    if n_scored < min_scored:
        verdict = "insufficient"
    else:
        verdict = "watermarked" if z >= z_threshold else "not_watermarked"
    return DetectionResult(
        scheme=key.scheme,
        version=key.version,
        key_id=key.key_id,
        key_fingerprint=key.fingerprint,
        params=params_json(key.params),
        n_tokens=n_tokens,
        n_scored=n_scored,
        n_green=n_green,
        green_fraction=(n_green / n_scored) if n_scored else 0.0,
        z_score=z,
        p_value=p,
        p_value_exact=p_exact,
        z_threshold=z_threshold,
        false_positive_rate=kgw.p_value_from_z(z_threshold),
        min_scored_tokens=min_scored,
        verdict=verdict,
        message=_MESSAGES[verdict].format(n=n_scored, m=min_scored),
        weighted_by=weighted_by if key.scheme == gumbel.SCHEME and token_probs is not None else "",
    )


def detect_text(text: str, key: WatermarkKey, tokenizer, weights_model=None, **kw) -> DetectionResult:
    """weights_model: optional GGUFModel (same tokenizer) that weights a gumbel score."""
    toks = tokenizer.tokenize(text)
    if weights_model is not None and key.scheme == gumbel.SCHEME:
        import os
        return detect_tokens(toks, key, token_probs=weights_model.token_probs(toks),
                             weighted_by=os.path.basename(weights_model.path), **kw)
    return detect_tokens(toks, key, **kw)
