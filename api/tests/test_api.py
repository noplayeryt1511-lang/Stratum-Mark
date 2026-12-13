import base64
import logging
import pathlib
import random
import secrets
import shutil

import pytest
from fastapi.testclient import TestClient

from stratum_mark import kgw
from stratum_mark.keys import WatermarkKey
from stratum_mark_api.app import create_app
from stratum_mark_api.config import Settings

ROOT = pathlib.Path(__file__).resolve().parents[2]
VOCAB = ROOT / "third_party" / "llama.cpp" / "models" / "ggml-vocab-qwen2.gguf"


def have_tokenizer():
    try:
        from stratum_mark.tokenizer import _find_lib

        _find_lib()
        return VOCAB.exists()
    except FileNotFoundError:
        return False


@pytest.fixture()
def env(tmp_path):
    tokdir = tmp_path / "tok"
    tokdir.mkdir()
    if VOCAB.exists():
        shutil.copy(VOCAB, tokdir / "qwen2.gguf")
    s = Settings(master_key=secrets.token_bytes(32), db_path=str(tmp_path / "db.sqlite"),
                 tokenizers_dir=str(tokdir), max_text=10000)
    app = create_app(s)
    client = TestClient(app)
    store = app.state.store
    tid_a, key_a = store.create_tenant("acme")
    tid_b, key_b = store.create_tenant("other")
    return client, store, {"Authorization": f"Bearer {key_a}"}, {"Authorization": f"Bearer {key_b}"}, tmp_path


def simulate(key: WatermarkKey, n=200, p=0.75, seed=0, vocab=range(100, 30000)):
    rng = random.Random(seed)
    vocab = list(vocab)
    toks = [rng.choice(vocab)]
    thr = kgw.threshold(key.params.gamma)
    while len(toks) < n:
        sk = kgw.context_key(key.secret, toks[-1:])
        want = rng.random() < p
        while True:
            t = rng.choice(vocab)
            if kgw.is_green(sk, t, thr) == want:
                break
        toks.append(t)
    return toks


def test_auth_required(env):
    c, *_ = env
    assert c.get("/healthz").status_code == 200
    assert c.post("/v1/keys", json={}).status_code == 401
    assert c.post("/v1/keys", json={}, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_key_lifecycle_and_isolation(env):
    c, store, A, B, _ = env
    r = c.post("/v1/keys", json={"key_id": "acme-prod-1", "scheme": "kgw", "gamma": 0.25, "delta": 2.0, "h": 1}, headers=A)
    assert r.status_code == 201
    body = r.json()
    assert body["key_file"]["secret"] and len(bytes.fromhex(body["key_file"]["secret"])) == 32
    got = c.get("/v1/keys/acme-prod-1", headers=A).json()
    assert "secret" not in got and got["fingerprint"] == body["fingerprint"]
    assert c.get("/v1/keys/acme-prod-1", headers=B).status_code == 404       # tenant isolation
    assert c.post("/v1/keys", json={"key_id": "acme-prod-1"}, headers=B).status_code == 409
    assert c.post("/v1/keys", json={"key_id": "bad id!"}, headers=A).status_code == 422
    assert len(c.get("/v1/keys", headers=A).json()["keys"]) == 1
    # secret is stored sealed, not in clear
    raw = pathlib.Path(store._db.execute("PRAGMA database_list").fetchone()[2]).read_bytes()
    assert bytes.fromhex(body["key_file"]["secret"]) not in raw


def test_detect_tokens_and_revoke(env):
    c, _, A, B, _ = env
    kf = c.post("/v1/keys", json={"scheme": "kgw"}, headers=A).json()["key_file"]
    key = WatermarkKey.from_json(kf)
    toks = simulate(key)
    r = c.post("/v1/detect", json={"tokens": toks}, headers=A).json()
    assert r["verdict"] == "watermarked" and r["key_id"] == key.key_id and r["detection_id"].startswith("det_")
    assert "Technical tool" in r["disclaimer"]
    # other tenant has no keys
    assert c.post("/v1/detect", json={"tokens": toks}, headers=B).status_code == 404
    # second key -> both tested, FPR Bonferroni-adjusted
    c.post("/v1/keys", json={"scheme": "kgw"}, headers=A)
    r2 = c.post("/v1/detect", json={"tokens": toks}, headers=A).json()
    assert r2["keys_tested"] == 2 and r2["false_positive_rate"] == pytest.approx(2 * kgw.p_value_from_z(4.0))
    assert c.delete(f"/v1/keys/{key.key_id}", headers=A).json()["revoked"]
    r3 = c.post("/v1/detect", json={"tokens": toks}, headers=A).json()
    assert r3["verdict"] == "not_watermarked" and r3["keys_tested"] == 1


def test_validation(env):
    c, _, A, _, _ = env
    c.post("/v1/keys", json={"scheme": "kgw"}, headers=A)
    assert c.post("/v1/detect", json={"text": "hello"}, headers=A).status_code == 422   # no tokenizer
    assert c.post("/v1/detect", json={"text": "x", "tokens": [1]}, headers=A).status_code == 422
    assert c.post("/v1/detect", json={"text": "a" * 10001, "tokenizer": "qwen2"}, headers=A).status_code == 413


@pytest.mark.skipif(not have_tokenizer(), reason="tokenizer lib not built")
def test_detect_text_without_logging_text(env, caplog):
    c, store, A, _, _ = env
    assert c.get("/v1/tokenizers", headers=A).json()["tokenizers"] == ["qwen2"]
    kf = c.post("/v1/keys", json={"scheme": "kgw"}, headers=A).json()["key_file"]
    key = WatermarkKey.from_json(kf)
    from stratum_mark.tokenizer import GGUFTokenizer

    with GGUFTokenizer(str(VOCAB)) as tok:
        import re
        words = [i for i in range(tok.n_vocab) if re.fullmatch(r" [a-z]{3,10}", tok.detokenize([i]) or "")]
        text = tok.detokenize(simulate(key, vocab=words, seed=3))
    secret_marker = "CONFIDENTIAL-CUSTOMER-TEXT"
    caplog.set_level(logging.DEBUG)
    r = c.post("/v1/detect", json={"text": secret_marker + text, "tokenizer": "qwen2"}, headers=A)
    assert r.status_code == 200 and r.json()["verdict"] == "watermarked"
    bad = c.post("/v1/detect", json={"text": secret_marker, "tokens": [1]}, headers=A)
    assert secret_marker not in bad.text                      # 422 does not echo the input
    assert secret_marker not in caplog.text                    # nothing logged
    rows = store._db.execute("SELECT * FROM detections").fetchall()
    assert rows and all(secret_marker not in str(tuple(r)) for r in rows)
    assert rows[-1]["text_hmac"] == store.text_hmac(secret_marker + text)


def test_gumbel_key_default(env):
    c, _, A, _, _ = env
    r = c.post("/v1/keys", json={"key_id": "acme-gumbel"}, headers=A)
    assert r.status_code == 201
    kf = r.json()["key_file"]
    assert kf["scheme"] == "gumbel" and kf["params"] == {"alpha": 0.1, "h": 3}
    # unmarked random tokens: not detected with the gumbel key
    import random
    rng = random.Random(4)
    toks = [rng.randrange(1000, 20000) for _ in range(300)]
    d = c.post("/v1/detect", json={"tokens": toks, "key_id": "acme-gumbel"}, headers=A).json()
    assert d["verdict"] == "not_watermarked" and d["scheme"] == "gumbel"
