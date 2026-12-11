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
