import hashlib
import json

import pytest

from stratum_mark import cli
from stratum_mark.ollama_models import ModelName, parse_name, resolve_gguf

MODEL_MT = "application/vnd.ollama.image.model"


def _store(root, rel_manifest, layers, blobs):
    for content in blobs:
        h = hashlib.sha256(content).hexdigest()
        p = root / "blobs" / f"sha256-{h}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    m = root / rel_manifest
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"schemaVersion": 2, "layers": layers}))


def _layer(content, mt=MODEL_MT):
    return {"mediaType": mt, "digest": "sha256:" + hashlib.sha256(content).hexdigest(), "size": len(content)}


@pytest.mark.parametrize("name,expected", [
    ("qwen2.5", ModelName("registry.ollama.ai", "library", "qwen2.5", "latest")),
    ("qwen2.5:1.5b", ModelName("registry.ollama.ai", "library", "qwen2.5", "1.5b")),
    ("alice/mymodel:q4", ModelName("registry.ollama.ai", "alice", "mymodel", "q4")),
    ("hf.co/org/repo:Q4_K_M", ModelName("hf.co", "org", "repo", "Q4_K_M")),
    ("localhost:5000/ns/m", ModelName("localhost:5000", "ns", "m", "latest")),
])
def test_parse_name(name, expected):
    assert parse_name(name) == expected


@pytest.mark.parametrize("bad", ["", "a/../b", "a//b", "a/b/c/d", "m:", "../x"])
def test_parse_name_rejects(bad):
    with pytest.raises(ValueError):
        parse_name(bad)


def test_resolve_legacy_store(tmp_path):
    gguf = b"GGUF" + b"\0" * 32
    tmpl = b'{{ .Prompt }}'
    _store(tmp_path, "manifests/registry.ollama.ai/library/qwen2.5/1.5b",
           [_layer(tmpl, "application/vnd.ollama.image.template"), _layer(gguf)], [gguf, tmpl])
    p = resolve_gguf("qwen2.5:1.5b", tmp_path)
    assert p.read_bytes() == gguf


def test_resolve_v2_store_preferred(tmp_path):
    old, new = b"GGUF" + b"old" * 8, b"GGUF" + b"new" * 8
    _store(tmp_path, "manifests/registry.ollama.ai/library/m/latest", [_layer(old)], [old])
    _store(tmp_path, "manifests-v2/ollama.com/library/m/latest", [_layer(new)], [new])
    assert resolve_gguf("m", tmp_path).read_bytes() == new


def test_resolve_host_with_port(tmp_path):
    g = b"GGUF" + b"p" * 8
    _store(tmp_path, "manifests-v2/localhost%3A5000/ns/m/latest", [_layer(g)], [g])
    assert resolve_gguf("localhost:5000/ns/m", tmp_path).read_bytes() == g


def test_resolve_nested_manifest_list(tmp_path):
    g = b"GGUF" + b"n" * 8
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / ("sha256-" + hashlib.sha256(g).hexdigest())).write_bytes(g)
    m = tmp_path / "manifests/registry.ollama.ai/library/m/latest"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"manifests": [{"layers": []}, {"layers": [_layer(g)]}]}))
    assert resolve_gguf("m", tmp_path).read_bytes() == g


def test_resolve_env_dir(tmp_path, monkeypatch):
    g = b"GGUF" + b"e" * 8
    _store(tmp_path, "manifests/registry.ollama.ai/library/m/latest", [_layer(g)], [g])
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    assert resolve_gguf("m").read_bytes() == g


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_gguf("nope:1b", tmp_path)


def test_non_gguf_weights(tmp_path):
    st = b"safetensors-ish"
    _store(tmp_path, "manifests/registry.ollama.ai/library/m/latest", [_layer(st)], [st])
    with pytest.raises(ValueError, match="no GGUF"):
        resolve_gguf("m", tmp_path)


def test_bad_digest_is_rejected(tmp_path):
    m = tmp_path / "manifests/registry.ollama.ai/library/m/latest"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"layers": [{"mediaType": MODEL_MT, "digest": "sha256:../../etc/passwd"}]}))
    with pytest.raises(ValueError, match="digest"):
        resolve_gguf("m", tmp_path)


def test_cli_reports_missing_model(tmp_path, capsys):
    key = tmp_path / "k.json"
    assert cli.main(["keygen", "--out", str(key)]) == 0
    txt = tmp_path / "t.txt"
    txt.write_text("hello")
    rc = cli.main(["detect", "--key-file", str(key), "--ollama-model", "nope", "--ollama-models", str(tmp_path),
                   "--text", str(txt)])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_cli_model_options_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["tokenize", "--model-gguf", "a.gguf", "--ollama-model", "m", "--text", "x"])
