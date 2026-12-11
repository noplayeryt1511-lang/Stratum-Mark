"""Pure-Python port of core/ (scheme "kgw", version 1).

Must stay bit-identical with core/src/sm_kgw.c; enforced by
core/testvectors/kgw_v1.json (tests/test_vectors.py).
"""
from __future__ import annotations

import hashlib
import hmac
import math
import struct
from dataclasses import dataclass

SCHEME = "kgw"
VERSION = 1
MAX_H = 16
MIN_SCORED_TOKENS = 50
DEFAULT_Z_THRESHOLD = 4.0
_DOMAIN = b"SMKGW1"
_M64 = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class KGWParams:
    gamma: float = 0.25
    delta: float = 2.0
    h: int = 1

    def validate(self) -> None:
        if not (0.0 < self.gamma < 1.0):
            raise ValueError("gamma must be in (0, 1)")
        if not (self.delta >= 0.0 and math.isfinite(self.delta)):
            raise ValueError("delta must be finite and >= 0")
        if not (1 <= self.h <= MAX_H):
            raise ValueError(f"h must be in 1..{MAX_H}")


def _rotl(x: int, b: int) -> int:
    return ((x << b) | (x >> (64 - b))) & _M64


def siphash24(key: bytes, msg: bytes) -> int:
    """SipHash-2-4, returns a 64-bit int."""
    if len(key) != 16:
        raise ValueError("SipHash key must be 16 bytes")
    k0, k1 = struct.unpack("<QQ", key)
    v0 = 0x736F6D6570736575 ^ k0
    v1 = 0x646F72616E646F6D ^ k1
    v2 = 0x6C7967656E657261 ^ k0
    v3 = 0x7465646279746573 ^ k1

    def rounds(n, v0, v1, v2, v3):
        for _ in range(n):
            v0 = (v0 + v1) & _M64; v1 = _rotl(v1, 13); v1 ^= v0; v0 = _rotl(v0, 32)
            v2 = (v2 + v3) & _M64; v3 = _rotl(v3, 16); v3 ^= v2
            v0 = (v0 + v3) & _M64; v3 = _rotl(v3, 21); v3 ^= v0
            v2 = (v2 + v1) & _M64; v1 = _rotl(v1, 17); v1 ^= v2; v2 = _rotl(v2, 32)
        return v0, v1, v2, v3

    full = len(msg) & ~7
    for i in range(0, full, 8):
        (m,) = struct.unpack_from("<Q", msg, i)
        v3 ^= m
        v0, v1, v2, v3 = rounds(2, v0, v1, v2, v3)
        v0 ^= m
    b = (len(msg) & 0xFF) << 56
    for i, byte in enumerate(msg[full:]):
        b |= byte << (8 * i)
    v3 ^= b
    v0, v1, v2, v3 = rounds(2, v0, v1, v2, v3)
    v0 ^= b
    v2 ^= 0xFF
    v0, v1, v2, v3 = rounds(4, v0, v1, v2, v3)
    return v0 ^ v1 ^ v2 ^ v3


def threshold(gamma: float) -> int:
    if gamma <= 0.0:
        return 0
    if gamma >= 1.0:
        return 0xFFFFFFFF
    return int(math.floor(gamma * 4294967296.0))


def context_key(secret: bytes, ctx: list[int] | tuple[int, ...]) -> bytes:
    h = len(ctx)
    if not (1 <= h <= MAX_H):
        raise ValueError("context length out of range")
    msg = _DOMAIN + struct.pack("<I", h) + b"".join(struct.pack("<I", t & 0xFFFFFFFF) for t in ctx)
    return hmac.new(secret, msg, hashlib.sha256).digest()[:16]


def is_green(sip_key: bytes, token: int, thr: int) -> bool:
    return (siphash24(sip_key, struct.pack("<I", token & 0xFFFFFFFF)) >> 32) < thr


def p_value_from_z(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def binomial_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Bin(n, p); exact, used for short texts."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        for i in range(k, n + 1)
    ]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


@dataclass
class Score:
    n_tokens: int
    n_scored: int
    n_green: int
    z: float
    p_value: float
    p_value_exact: float
    green_mask: list[int]  # per position: 1 green, 0 red, -1 not scored (no context / duplicate)

    def verdict(self, z_threshold: float = DEFAULT_Z_THRESHOLD) -> str:
        if self.n_scored < MIN_SCORED_TOKENS:
            return "insufficient"
        return "watermarked" if self.z >= z_threshold else "not_watermarked"


def score(secret: bytes, params: KGWParams, tokens: list[int]) -> Score:
    params.validate()
    h = params.h
    n = len(tokens)
    mask = [-1] * n
    if n <= h:
        return Score(n, 0, 0, 0.0, 1.0, 1.0, mask)
    thr = threshold(params.gamma)
    seen: set[tuple[int, ...]] = set()
    key_cache: dict[tuple[int, ...], bytes] = {}
    scored = green = 0
    for i in range(h, n):
        ctx = tuple(t & 0xFFFFFFFF for t in tokens[i - h : i])
        rec = ctx + (tokens[i] & 0xFFFFFFFF,)
        if rec in seen:
            continue
        seen.add(rec)
        sk = key_cache.get(ctx)
        if sk is None:
            sk = key_cache[ctx] = context_key(secret, ctx)
        g = is_green(sk, tokens[i], thr)
        mask[i] = int(g)
        scored += 1
        green += int(g)
    gm = params.gamma
    z = (green - gm * scored) / math.sqrt(scored * gm * (1 - gm)) if scored else 0.0
    return Score(n, scored, green, z, p_value_from_z(z), binomial_sf(green, scored, gm), mask)
