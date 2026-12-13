"""Fuzz the Python port against the C library, if it has been built."""
import ctypes
import pathlib
import random

import pytest

from stratum_mark import kgw

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIB = next(iter(sorted((ROOT / "core" / "build").glob("libstratum_mark_core.*"))), None)


@pytest.mark.skipif(LIB is None, reason="core not built (cmake -S core -B core/build)")
def test_random_contexts_match_c():
    lib = ctypes.CDLL(str(LIB))
    lib.sm_kgw_is_green.restype = ctypes.c_int
    rng = random.Random(7)
    for _ in range(300):
        h = rng.randint(1, 8)
        secret = rng.randbytes(rng.randint(1, 80))
        ctx = [rng.randrange(-5, 300000) for _ in range(h)]
        sk_c = (ctypes.c_uint8 * 16)()
        lib.sm_kgw_context_key(secret, ctypes.c_size_t(len(secret)), (ctypes.c_int32 * h)(*ctx), ctypes.c_uint32(h), sk_c)
        sk_py = kgw.context_key(secret, ctx)
        assert bytes(sk_c) == sk_py
        gamma = rng.choice([0.1, 0.25, 0.3333, 0.5, 0.9])
        thr = kgw.threshold(gamma)
        for _ in range(20):
            t = rng.randrange(0, 1 << 31)
            assert lib.sm_kgw_is_green(sk_c, ctypes.c_int32(t), ctypes.c_uint32(thr)) == int(kgw.is_green(sk_py, t, thr))


class _GScore(ctypes.Structure):
    _fields_ = [("n_tokens", ctypes.c_uint32), ("n_scored", ctypes.c_uint32), ("score", ctypes.c_double),
                ("z", ctypes.c_double), ("p_value", ctypes.c_double), ("log10_p", ctypes.c_double)]


class _GParams(ctypes.Structure):
    _fields_ = [("alpha", ctypes.c_double), ("h", ctypes.c_uint32)]


@pytest.mark.skipif(LIB is None, reason="core not built (cmake -S core -B core/build)")
def test_gumbel_matches_c():
    from stratum_mark import gumbel
    lib = ctypes.CDLL(str(LIB))
    lib.sm_gumbel_uniform.restype = ctypes.c_double
    lib.sm_gumbel_token_weight.restype = ctypes.c_double
    lib.sm_gumbel_token_weight.argtypes = [ctypes.c_double]
    rng = random.Random(11)
    for _ in range(100):
        h = rng.randint(1, 6)
        secret = rng.randbytes(rng.randint(1, 64))
        ctx = [rng.randrange(-5, 300000) for _ in range(h)]
        for j in (0, 1):
            sk_c = (ctypes.c_uint8 * 16)()
            lib.sm_gumbel_context_key(secret, ctypes.c_size_t(len(secret)), ctypes.c_uint(j),
                                      (ctypes.c_int32 * h)(*ctx), ctypes.c_uint32(h), sk_c)
            assert bytes(sk_c) == gumbel.context_key(secret, j, ctx)
            for _ in range(10):
                t = rng.randrange(0, 1 << 31)
                assert lib.sm_gumbel_uniform(sk_c, ctypes.c_int32(t)) == gumbel.uniform(bytes(sk_c), t)
    for p in (1.0, 0.9, 0.5, 0.1, 1e-3, 1e-8):
        assert abs(lib.sm_gumbel_token_weight(p) - gumbel.token_weight(p)) < 1e-12
    for weighted in (False, True):
        for _ in range(20):
            params = gumbel.GumbelParams(alpha=rng.choice([0.0, 0.1, 0.5]), h=rng.randint(1, 4))
            secret = rng.randbytes(32)
            n = rng.randint(60, 400)
            toks = [rng.randrange(2000) for _ in range(n)]
            w = [gumbel.token_weight(rng.random()) for _ in range(n)] if weighted else None
            py = gumbel.score(secret, params, toks, w)
            out = _GScore()
            lib.sm_gumbel_score_weighted(secret, ctypes.c_size_t(len(secret)), ctypes.byref(_GParams(params.alpha, params.h)),
                                         (ctypes.c_int32 * n)(*toks), (ctypes.c_double * n)(*w) if w else None,
                                         ctypes.c_size_t(n), ctypes.byref(out), None)
            assert out.n_scored == py.n_scored
            assert abs(out.score - py.score) < 1e-9 * (1 + py.score)
            assert abs(out.z - py.z) < 1e-6
