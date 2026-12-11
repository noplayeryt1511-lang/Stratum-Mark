"""High-level detection: text/tokens + key -> result dict."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from . import kgw
from .keys import WatermarkKey


@dataclass
class DetectionResult:
    scheme: str
    version: int
    key_id: str
    key_fingerprint: str
    params: dict
    n_tokens: int
    n_scored: int
    n_green: int
    green_fraction: float
    z_score: float
    p_value: float
    p_value_exact: float
    z_threshold: float
    false_positive_rate: float
    min_scored_tokens: int
    verdict: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


_MESSAGES = {
    "watermarked": "Watermark detected: the green-token rate is far above chance for this key.",
    "not_watermarked": "No watermark detected for this key.",
    "insufficient": "Not conclusive: too few distinct tokens to decide ({n} scored, {m} needed). "
                    "Short or highly repetitive texts cannot be classified reliably.",
}


def detect_tokens(tokens: list[int], key: WatermarkKey, z_threshold: float = kgw.DEFAULT_Z_THRESHOLD,
                  min_scored: int = kgw.MIN_SCORED_TOKENS) -> DetectionResult:
    s = kgw.score(key.secret, key.params, tokens)
    if s.n_scored < min_scored:
        verdict = "insufficient"
    else:
        verdict = "watermarked" if s.z >= z_threshold else "not_watermarked"
    return DetectionResult(
        scheme=key.scheme,
        version=key.version,
        key_id=key.key_id,
        key_fingerprint=key.fingerprint,
        params={"gamma": key.params.gamma, "delta": key.params.delta, "h": key.params.h},
        n_tokens=s.n_tokens,
        n_scored=s.n_scored,
        n_green=s.n_green,
        green_fraction=(s.n_green / s.n_scored) if s.n_scored else 0.0,
        z_score=s.z,
        p_value=s.p_value,
        p_value_exact=s.p_value_exact,
        z_threshold=z_threshold,
        false_positive_rate=kgw.p_value_from_z(z_threshold),
        min_scored_tokens=min_scored,
        verdict=verdict,
        message=_MESSAGES[verdict].format(n=s.n_scored, m=min_scored),
    )


def detect_text(text: str, key: WatermarkKey, tokenizer, **kw) -> DetectionResult:
    return detect_tokens(tokenizer.tokenize(text), key, **kw)
