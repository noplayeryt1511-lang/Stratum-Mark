import json
import pathlib
import random

import pytest

from stratum_mark import kgw

ROOT = pathlib.Path(__file__).resolve().parents[2]
VECTORS = json.loads((ROOT / "core" / "testvectors" / "kgw_v1.json").read_text())


def test_header():
    assert VECTORS["scheme"] == kgw.SCHEME and VECTORS["version"] == kgw.VERSION


def test_siphash_reference():
    key = bytes(range(16))
    assert kgw.siphash24(key, b"") == 0x726FDB47DD0E0E31
    assert kgw.siphash24(key, bytes(range(15))) == 0xA129CA6149BE45E5


@pytest.mark.parametrize("v", VECTORS["context_keys"])
def test_context_keys_and_green(v):
    secret = bytes.fromhex(v["key"])
    sk = kgw.context_key(secret, v["ctx"])
    assert sk.hex() == v["sip_key"]
    thr = kgw.threshold(v["gamma"])
    assert thr == v["threshold"]
    bits = "".join("1" if kgw.is_green(sk, t, thr) else "0" for t in range(256))
    assert bits == v["green_first256"]
    for tok, g in v["green_large"].items():
        assert int(kgw.is_green(sk, int(tok), thr)) == g


@pytest.mark.parametrize("v", VECTORS["scores"])
def test_scores(v):
    s = kgw.score(bytes.fromhex(v["key"]), kgw.KGWParams(gamma=v["gamma"], h=v["h"]), v["tokens"])
    assert (s.n_scored, s.n_green) == (v["n_scored"], v["n_green"])
    assert s.z == pytest.approx(v["z"], rel=1e-12, abs=1e-12)


def test_binomial_matches_normal_for_large_n():
    p_exact = kgw.binomial_sf(300, 1000, 0.25)
    assert 1e-5 < p_exact < 1e-3


def test_verdicts():
    rng = random.Random(1)
    toks = [rng.randrange(32000) for _ in range(30)]
    assert kgw.score(b"k", kgw.KGWParams(), toks).verdict() == "insufficient"
