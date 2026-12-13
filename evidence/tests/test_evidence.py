import json
import pathlib
import random
import re

import pytest

from stratum_mark import kgw
from stratum_mark.keys import generate_key, save_key
from stratum_mark_evidence.cli import main
from stratum_mark_evidence.report import wilson

ROOT = pathlib.Path(__file__).resolve().parents[2]
VOCAB = ROOT / "third_party" / "llama.cpp" / "models" / "ggml-vocab-qwen2.gguf"


def have_lib():
    try:
        from stratum_mark.tokenizer import _find_lib

        _find_lib()
        return VOCAB.exists()
    except FileNotFoundError:
        return False


def test_wilson():
    lo, hi = wilson(29, 32)
    assert 0.75 < lo < 0.91 < hi < 0.99


@pytest.mark.skipif(not have_lib(), reason="tokenizer lib not built")
def test_report_end_to_end(tmp_path, capsys):
    from stratum_mark.tokenizer import GGUFTokenizer

    key = generate_key(key_id="acme-prod-1")
    rng = random.Random(1)
    with GGUFTokenizer(str(VOCAB)) as tok:
        words = [i for i in range(tok.n_vocab) if re.fullmatch(r" [a-z]{3,10}", tok.detokenize([i]) or "")]
        thr = kgw.threshold(key.params.gamma)

        def gen(marked, n=160):
            toks = [rng.choice(words)]
            while len(toks) < n:
                sk = kgw.context_key(key.secret, toks[-1:])
                want = rng.random() < (0.75 if marked else key.params.gamma)
                while True:
                    t = rng.choice(words)
                    if kgw.is_green(sk, t, thr) == want:
                        break
                toks.append(t)
            return tok.detokenize(toks)

        marked = [gen(True) for _ in range(6)]
        control = [" ".join(rng.choice(["the", "a", "house", "river", "green", "walks", "quickly", "under"])
                            for _ in range(120)) + f" {i}" for i in range(6)]
    (tmp_path / "wm.jsonl").write_text("\n".join(json.dumps({"text": t}) for t in marked))
    (tmp_path / "plain.jsonl").write_text("\n".join(json.dumps({"text": t}) for t in control))
    save_key(key, str(tmp_path / "k.json"))
    out = tmp_path / "report"
    rc = main(["--key-file", str(tmp_path / "k.json"), "--model-gguf", str(VOCAB), "--marked", str(tmp_path / "wm.jsonl"),
               "--control", str(tmp_path / "plain.jsonl"), "--operator", "ACME GmbH", "--system", "Assistant",
               "--device", "test", "--out", str(out)])
    assert rc == 0
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["detection"]["marked"]["n_detected"] == 6
    assert rep["detection"]["control"]["n_detected"] == 0
    assert rep["watermark"]["key_id"] == "acme-prod-1"
    raw = (tmp_path / "report.json").read_text()
    assert key.secret.hex() not in raw and marked[0][:40] not in raw      # no secret, no text
    assert "keine Rechtsberatung" in rep["disclaimer"]["de"]
    assert rep["model"]["architecture"] == "qwen2" and len(rep["tool"]["sha256"]) == 64
    pdf = (tmp_path / "report.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and len(pdf) > 2000
    capsys.readouterr()
    assert main(["--verify", str(tmp_path / "report.json")]) == 0
    rep["detection"]["marked"]["n_detected"] = 5
    (tmp_path / "tampered.json").write_text(json.dumps(rep))
    assert main(["--verify", str(tmp_path / "tampered.json")]) == 1


@pytest.mark.skipif(not have_lib(), reason="tokenizer lib not built")
def test_report_gumbel_key(tmp_path):
    import math

    from stratum_mark import gumbel
    from stratum_mark.tokenizer import GGUFTokenizer

    key = generate_key(gumbel.GumbelParams(), key_id="acme-gumbel-1")
    rng = random.Random(2)
    with GGUFTokenizer(str(VOCAB)) as tok:
        words = [i for i in range(tok.n_vocab) if re.fullmatch(r" [a-z]{3,10}", tok.detokenize([i]) or "")][:400]

        def gen(n=200):
            toks = [rng.choice(words) for _ in range(3)]
            while len(toks) < n:
                cand = rng.sample(words, 20)   # uniform over 20 candidates per step
                sk = gumbel.context_key(key.secret, 0, toks[-3:])
                toks.append(max(cand, key=lambda t: math.log(gumbel.uniform(sk, t))))
            return tok.detokenize(toks)

        marked = [gen() for _ in range(4)]
        control = [tok.detokenize([rng.choice(words) for _ in range(200)]) for _ in range(4)]
    (tmp_path / "wm.jsonl").write_text("\n".join(json.dumps({"text": t}) for t in marked))
    (tmp_path / "plain.jsonl").write_text("\n".join(json.dumps({"text": t}) for t in control))
    save_key(key, str(tmp_path / "k.json"))
    out = tmp_path / "report"
    rc = main(["--key-file", str(tmp_path / "k.json"), "--model-gguf", str(VOCAB), "--marked", str(tmp_path / "wm.jsonl"),
               "--control", str(tmp_path / "plain.jsonl"), "--out", str(out), "--no-weights"])
    assert rc == 0
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["watermark"]["scheme"] == "gumbel" and rep["watermark"]["params"] == {"alpha": 0.1, "h": 3}
    assert rep["detection"]["marked"]["n_detected"] == 4 and rep["detection"]["control"]["n_detected"] == 0
    assert (tmp_path / "report.pdf").stat().st_size > 1000
