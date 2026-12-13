"""Pure-Python port of core/src/sm_gumbel.c (scheme "gumbel", version 1).

Distortion-free Gumbel-max watermark with dual-key routing; see sm_core.h for
the definition. Must match the C reference (tests/test_ctypes_crosscheck.py).
"""
from __future__ import annotations

import hashlib
import hmac
import math
import struct
from dataclasses import dataclass

from .kgw import DEFAULT_Z_THRESHOLD, MAX_H, MIN_SCORED_TOKENS, siphash24

SCHEME = "gumbel"
VERSION = 1
_DOMAIN = b"SMGMB1"

WEIGHT_CAP = 3.0
WEIGHT_FLOOR = 0.05
_EULER = 0.57721566490153286

__all__ = ["SCHEME", "VERSION", "GumbelParams", "GumbelScore", "context_key", "uniform", "score",
           "token_weight", "log_sf", "log_gamma_q", "z_from_log_p", "DEFAULT_Z_THRESHOLD", "MIN_SCORED_TOKENS"]


@dataclass(frozen=True)
class GumbelParams:
    alpha: float = 0.1
    h: int = 3

    def validate(self) -> None:
        if not (0.0 <= self.alpha <= 0.5):
            raise ValueError("alpha must be in [0, 0.5]")
        if not (1 <= self.h <= MAX_H):
            raise ValueError(f"h must be in 1..{MAX_H}")

    def to_json(self) -> dict:
        return {"alpha": self.alpha, "h": self.h}


def context_key(secret: bytes, j: int, ctx: list[int] | tuple[int, ...]) -> bytes:
    h = len(ctx)
    if not (1 <= h <= MAX_H):
        raise ValueError("context length out of range")
    msg = _DOMAIN + bytes([j & 1]) + struct.pack("<I", h) + b"".join(struct.pack("<I", t & 0xFFFFFFFF) for t in ctx)
    return hmac.new(secret, msg, hashlib.sha256).digest()[:16]


def uniform(sip_key: bytes, token: int) -> float:
    m = siphash24(sip_key, struct.pack("<I", token & 0xFFFFFFFF)) >> 12
    return (m + 0.5) * 2.0 ** -52


def log_gamma_q(a: float, x: float) -> float:
    """ln Q(a, x), the regularized upper incomplete gamma function."""
    if not a > 0.0 or math.isnan(x):
        return math.nan
    if x <= 0.0:
        return 0.0
    if math.isinf(x):
        return -math.inf
    lpre = -x + a * math.log(x) - math.lgamma(a)
    eps = 1e-15
    if x < a + 1.0:
        ap, d = a, 1.0 / a
        s = d
        for _ in range(1000000):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * eps:
                break
        p = math.exp(lpre) * s
        return -math.inf if p >= 1.0 else math.log1p(-p)
    tiny = 1e-300
    b = x + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    f = d
    for i in range(1, 1000000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        dl = d * c
        f *= dl
        if abs(dl - 1.0) < eps:
            break
    return lpre + math.log(f)


def _log_norm_sf(z: float) -> float:
    if z < 37.0:
        return math.log(0.5 * math.erfc(z / math.sqrt(2.0)))
    z2 = z * z
    return -0.5 * z2 - math.log(z) - 0.5 * math.log(2.0 * math.pi) + math.log1p(-1.0 / z2 + 3.0 / (z2 * z2))


def z_from_log_p(log_p: float) -> float:
    """z with P(Z >= z) = exp(log_p)."""
    if math.isnan(log_p):
        return math.nan
    if log_p >= 0.0:
        return -math.inf
    if math.isinf(log_p):
        return math.inf
    z = math.sqrt(-2.0 * log_p) if log_p < math.log(0.5) else -math.sqrt(-2.0 * math.log1p(-math.exp(log_p)))
    for _ in range(100):
        ls = _log_norm_sf(z)
        dls = -math.exp(-0.5 * z * z - 0.5 * math.log(2.0 * math.pi) - ls)
        step = (ls - log_p) / dls
        z -= step
        if abs(step) < 1e-12 * (1.0 + abs(z)):
            break
    return z


def _digamma(x: float) -> float:
    r = 0.0
    while x < 6.0:
        r -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    return r + math.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))


def token_weight(p: float) -> float:
    """Detection weight of a token the model gives probability p (temperature 1).

    E[s | p] - 1 for the token Gumbel-max picks with probability p, capped; see sm_core.h.
    """
    p = min(max(p, 1e-12), 1.0)
    m = _digamma(1.0 + 1.0 / p) + _EULER - 1.0
    return min(max(m, 0.0), WEIGHT_CAP) + WEIGHT_FLOOR


def log_sf(alpha: float, weights: list[float] | None, n: int, x: float) -> float:
    """ln P(sum_i w_i ((1-alpha) E_i + alpha E'_i) >= x): Lugannani-Rice saddlepoint (as sm_gumbel_log_sf)."""
    ws = weights if weights is not None else [1.0]
    mult = 1.0 if weights is not None else float(n)
    bs = [b for w in ws for b in (w * (1.0 - alpha), w * alpha) if b > 0.0]

    def cgf(t: float) -> tuple[float, float, float]:
        k = k1 = k2 = 0.0
        for b in bs:
            q = 1.0 - b * t
            k -= math.log(q)
            k1 += b / q
            k2 += (b / q) ** 2
        return k * mult, k1 * mult, k2 * mult

    _, mean, var = cgf(0.0)
    if not mean > 0.0 or not x > 0.0:
        return 0.0
    hi, lo, t = 1.0 / max(bs), -1.0, 0.0
    for _ in range(200):
        if cgf(lo)[1] <= x:
            break
        lo *= 2.0
    for _ in range(300):
        _, k1, k2 = cgf(t)
        f = k1 - x
        if abs(f) <= 1e-13 * x:
            break
        if f > 0.0:
            hi = t
        else:
            lo = t
        tn = t - f / k2
        if not lo < tn < hi:
            tn = 0.5 * (lo + hi)
        if tn == t:
            break
        t = tn
    k, k1, k2 = cgf(t)
    w2 = 2.0 * (t * x - k)
    w = math.copysign(math.sqrt(max(w2, 0.0)), t)
    u = t * math.sqrt(k2)
    if abs(w) < 1e-3 or abs(u) < 1e-8:
        k3 = 2.0 * mult * sum(b ** 3 for b in bs)
        zn = (x - mean) / math.sqrt(var)
        g1 = k3 / var ** 1.5
        return math.log(math.exp(_log_norm_sf(zn)) + math.exp(-0.5 * zn * zn) / math.sqrt(2 * math.pi) * g1 / 6 * (zn * zn - 1))
    lq = _log_norm_sf(w)
    ratio = math.exp(-0.5 * w * w - 0.5 * math.log(2.0 * math.pi) - lq) * (1.0 / u - 1.0 / w)
    return lq + math.log1p(ratio) if ratio > -1.0 else lq


@dataclass
class GumbelScore:
    n_tokens: int
    n_scored: int
    score: float
    z: float
    p_value: float
    log10_p: float
    token_scores: list[float]  # per position: s(i), or -1.0 if not scored (no context / duplicate)

    def verdict(self, z_threshold: float = DEFAULT_Z_THRESHOLD) -> str:
        if self.n_scored < MIN_SCORED_TOKENS:
            return "insufficient"
        return "watermarked" if self.z >= z_threshold else "not_watermarked"


def score(secret: bytes, params: GumbelParams, tokens: list[int], weights: list[float] | None = None) -> GumbelScore:
    """weights: optional per-position detection weights (token_weight of each token's model
    probability); 0 leaves a position out. Without weights every unique pair counts 1."""
    params.validate()
    h, a = params.h, params.alpha
    n = len(tokens)
    if weights is not None and len(weights) != n:
        raise ValueError("weights must have one entry per token")
    per = [-1.0] * n
    if n <= h:
        return GumbelScore(n, 0, 0.0, 0.0, 1.0, 0.0, per)
    seen: set[tuple[int, ...]] = set()
    cache: dict[tuple[int, tuple[int, ...]], bytes] = {}

    def key(j: int, ctx: tuple[int, ...]) -> bytes:
        k = cache.get((j, ctx))
        if k is None:
            k = cache[(j, ctx)] = context_key(secret, j, ctx)
        return k

    total = 0.0
    used: list[float] = []
    for i in range(h, n):
        ctx = tuple(t & 0xFFFFFFFF for t in tokens[i - h : i])
        tok = tokens[i] & 0xFFFFFFFF
        rec = ctx + (tok,)
        if rec in seen:
            continue
        seen.add(rec)
        s = (1.0 - a) * -math.log1p(-uniform(key(0, ctx), tok))
        if a > 0.0:
            s += a * -math.log1p(-uniform(key(1, ctx), tok))
        per[i] = s
        w = 1.0 if weights is None else weights[i]
        if not w > 0.0:
            continue
        used.append(w)
        total += w * s
    scored = len(used)
    if not scored:
        return GumbelScore(n, 0, 0.0, 0.0, 1.0, 0.0, per)
    lq = log_sf(a, used if weights is not None else None, scored, total)
    return GumbelScore(n, scored, total, z_from_log_p(lq), math.exp(lq), lq / math.log(10.0), per)
