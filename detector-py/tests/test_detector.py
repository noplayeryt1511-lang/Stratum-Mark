import json
import os
import pathlib
import random
import re
import stat

import pytest

from stratum_mark import kgw
from stratum_mark.cli import main
from stratum_mark.detect import detect_tokens
from stratum_mark.keys import generate_key, load_key, save_key

ROOT = pathlib.Path(__file__).resolve().parents[2]
VOCAB = ROOT / "third_party" / "llama.cpp" / "models" / "ggml-vocab-qwen2.gguf"


def _have_lib():
    try:
        from stratum_mark.tokenizer import _find_lib

        _find_lib()
        return VOCAB.exists()
    except FileNotFoundError:
        return False


def simulate(key, n, p_green, vocab_ids, seed=0, start=None):
    """Toy generator: picks green tokens with probability p_green."""
    rng = random.Random(seed)
    thr = kgw.threshold(key.params.gamma)
    h = key.params.h
    toks = list(start or [rng.choice(vocab_ids) for _ in range(h)])
    while len(toks) < n:
        sk = kgw.context_key(key.secret, toks[-h:])
        want = rng.random() < p_green
        while True:
            t = rng.choice(vocab_ids)
            if kgw.is_green(sk, t, thr) == want:
                break
        toks.append(t)
    return toks


def test_key_roundtrip(tmp_path):
    k = generate_key(kgw.KGWParams(gamma=0.5, delta=1.5, h=2))
    p = tmp_path / "k.json"
    save_key(k, str(p))
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    k2 = load_key(str(p))
    assert (k2.secret, k2.params, k2.key_id) == (k.secret, k.params, k.key_id)
    assert "secret" not in k.to_json(include_secret=False)


def test_bad_key_rejected(tmp_path):
    p = tmp_path / "k.json"
    for bad in ({"scheme": "unigram", "version": 1}, {"scheme": "gumbel", "version": 2},
                {"scheme": "gumbel", "version": 1, "params": {"alpha": 0.7}}):
        p.write_text(json.dumps({**bad, "key_id": "x", "secret": "00" * 32}))
        with pytest.raises(ValueError):
            load_key(str(p))


@pytest.mark.parametrize("h", [1, 2, 3])
def test_detect_simulated(h):
    key = generate_key(kgw.KGWParams(h=h))
    ids = list(range(1000, 30000))
    wm = detect_tokens(simulate(key, 150, 0.7, ids, seed=h), key)
    assert wm.verdict == "watermarked" and wm.z_score > 6
    rng = random.Random(h)
    plain = detect_tokens([rng.choice(ids) for _ in range(300)], key)
    assert plain.verdict == "not_watermarked"
    other = detect_tokens(simulate(key, 150, 0.7, ids, seed=h), generate_key(kgw.KGWParams(h=h)))
    assert other.verdict == "not_watermarked"


def test_short_text_insufficient():
    key = generate_key()
    r = detect_tokens(simulate(key, 30, 1.0, list(range(100, 5000))), key)
    assert r.verdict == "insufficient" and "Not conclusive" in r.message
    assert r.z_score > 4  # strongly green, still refused: too short


def test_repetition_does_not_inflate():
    key = generate_key()
    base = simulate(key, 20, 1.0, list(range(100, 5000)))
    r = detect_tokens(base * 30, key)  # 600 tokens, but only ~20 unique pairs
    assert r.n_scored <= 21 and r.verdict == "insufficient"


def test_cli_tokens(tmp_path, capsys):
    key = generate_key()
    kp = tmp_path / "k.json"
    save_key(key, str(kp))
    tp = tmp_path / "t.json"
    tp.write_text(json.dumps({"tokens": simulate(key, 200, 0.7, list(range(100, 30000)))}))
    assert main(["detect", "--key-file", str(kp), "--tokens", str(tp), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "watermarked"
    assert out["false_positive_rate"] == pytest.approx(3.167e-5, rel=1e-3)
    assert main(["detect", "--key-file", str(kp), "--tokens", str(tp)]) == 0
    assert "WATERMARKED" in capsys.readouterr().out


def test_cli_keygen(tmp_path, capsys):
    kp = tmp_path / "k.json"
    assert main(["keygen", "--out", str(kp), "--gamma", "0.5", "--h", "2"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "secret" not in printed and load_key(str(kp)).params.h == 2


@pytest.mark.skipif(not _have_lib(), reason="libstratum_mark_llama not built")
def test_text_roundtrip_detection(tmp_path, capsys):
    from stratum_mark.tokenizer import GGUFTokenizer

    with GGUFTokenizer(str(VOCAB)) as tok:
        assert tok.n_vocab > 100000
        assert tok.meta("general.architecture")
        # word-like tokens (" word") retokenize stably, so use them for a toy generator
        words = [i for i in range(tok.n_vocab) if re.fullmatch(r" [a-z]{3,10}", tok.detokenize([i]) or "")]
        assert len(words) > 2000
        key = generate_key()
        toks = simulate(key, 200, 0.75, words, seed=5)
        text = tok.detokenize(toks)
        assert tok.tokenize(text) == toks
    kp = tmp_path / "k.json"
    save_key(key, str(kp))
    tf = tmp_path / "t.txt"
    tf.write_text(text)
    assert main(["detect", "--key-file", str(kp), "--model-gguf", str(VOCAB), "--text", str(tf), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "watermarked"
    tf.write_text("This is a perfectly ordinary sentence written by a person. " * 3)
    assert main(["detect", "--key-file", str(kp), "--model-gguf", str(VOCAB), "--text", str(tf), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "insufficient"
