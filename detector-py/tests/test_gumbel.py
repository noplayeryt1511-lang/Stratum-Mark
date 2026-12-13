"""Gumbel scheme: statistics, simulated power and null, key files."""
import json
import math
import random

from stratum_mark import gumbel
from stratum_mark.detect import detect_tokens
from stratum_mark.keys import generate_key, load_key, save_key


def log_q_int(a: int, x: float) -> float:
    t = [k * math.log(x) - math.lgamma(k + 1) for k in range(a)]
    m = max(t)
    return -x + m + math.log(sum(math.exp(v - m) for v in t))


def test_log_gamma_q():
    for a in (1, 3, 10, 50, 500):
        for x in (0.1, 1.0, 5.0, 20.0, 60.0, 450.0, 620.0):
            assert math.isclose(gumbel.log_gamma_q(a, x), log_q_int(a, x), rel_tol=1e-9, abs_tol=1e-9)


def test_z_from_log_p():
    for z in (-2.5, 0.0, 1.0, 4.0, 12.0, 30.0):
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        assert abs(gumbel.z_from_log_p(math.log(p)) - z) < 1e-8


def generate(key, n, rng, vocab=64):
    p = key.params
    toks = [rng.randrange(1000) for _ in range(p.h)]
    w = [1.0 / (1 + v) for v in range(vocab)]
    tot = sum(w)
    for _ in range(n - p.h):
        j = 1 if rng.random() < p.alpha else 0
        sk = gumbel.context_key(key.secret, j, toks[-p.h:])
        toks.append(max(range(vocab), key=lambda v: math.log(gumbel.uniform(sk, 7 * v + 11)) / (w[v] / tot)) * 7 + 11)
    return toks


def test_power_and_null():
    rng = random.Random(5)
    key = generate_key(gumbel.GumbelParams())
    assert key.scheme == "gumbel"
    for _ in range(5):
        r = detect_tokens(generate(key, 200, rng), key)
        assert r.verdict == "watermarked" and r.z_score > 6
    other = generate_key(gumbel.GumbelParams())
    zs = [detect_tokens([rng.randrange(5000) for _ in range(200)], other).z_score for _ in range(300)]
    assert max(zs) < 4.0 and abs(sum(zs) / len(zs)) < 0.2


def test_key_roundtrip(tmp_path):
    key = generate_key(gumbel.GumbelParams(alpha=0.25, h=2))
    p = tmp_path / "k.json"
    save_key(key, str(p))
    d = json.loads(p.read_text())
    assert d["scheme"] == "gumbel" and d["params"] == {"alpha": 0.25, "h": 2}
    k2 = load_key(str(p))
    assert k2.params == key.params and k2.secret == key.secret and k2.scheme == "gumbel"


def test_saddlepoint_matches_gamma():
    for n in (50, 200):
        for zz in (-1.0, 0.0, 2.0, 6.0, 10.0):
            x = n + zz * math.sqrt(n)
            assert abs(gumbel.log_sf(0.0, None, n, x) - log_q_int(n, x)) <= 0.01 * abs(log_q_int(n, x)) + 2e-3
            assert math.isclose(gumbel.log_sf(0.0, [2.0] * n, n, 2 * x), gumbel.log_sf(0.0, None, n, x), rel_tol=1e-9, abs_tol=1e-9)


def test_weights():
    assert math.isclose(gumbel.token_weight(1.0), gumbel.WEIGHT_FLOOR)
    assert math.isclose(gumbel.token_weight(0.5), 0.5 + gumbel.WEIGHT_FLOOR)
    assert gumbel.token_weight(1e-9) == gumbel.WEIGHT_CAP + gumbel.WEIGHT_FLOOR
    rng = random.Random(3)
    key = generate_key(gumbel.GumbelParams())
    toks = [rng.randrange(3000) for _ in range(300)]
    a = gumbel.score(key.secret, key.params, toks)
    b = gumbel.score(key.secret, key.params, toks, [1.0] * len(toks))
    assert a.n_scored == b.n_scored and abs(a.z - b.z) < 1e-9
