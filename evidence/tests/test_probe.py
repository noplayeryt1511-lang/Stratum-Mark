import io
import json
import random
import re
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from stratum_mark import kgw
from stratum_mark.keys import generate_key, save_key
from stratum_mark_evidence import probe
from stratum_mark_evidence.cli import EXIT_BELOW_MIN_RATE, main

from test_evidence import VOCAB, have_lib


@pytest.mark.parametrize("given,url", [
    ("http://localhost:11434", "http://localhost:11434/v1/chat/completions"),
    ("http://localhost:11434/", "http://localhost:11434/v1/chat/completions"),
    ("http://h:8080/v1", "http://h:8080/v1/chat/completions"),
    ("https://h/x/v1/chat/completions", "https://h/x/v1/chat/completions"),
])
def test_chat_url(given, url):
    assert probe.chat_url(given) == url


def test_endpoint_label_drops_credentials_path_and_query():
    assert probe.endpoint_label("https://user:secret@api.example.com:8443/v1/chat?token=abc") == \
        "https://api.example.com:8443"


def test_builtin_prompts_are_stable():
    set_id, prompts = probe.load_prompts(None)
    assert set_id == "builtin-v1" and len(prompts) == 24
    assert len(set(prompts)) == 24
    assert probe.prompt_set_hash(prompts) == probe.prompt_set_hash(list(probe.BUILTIN_PROMPTS))


def test_custom_prompts(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("# comment\nFirst prompt\n\nSecond prompt\n")
    assert probe.load_prompts(str(f)) == ("custom", ["First prompt", "Second prompt"])
    (tmp_path / "e.txt").write_text("# nothing\n")
    with pytest.raises(ValueError):
        probe.load_prompts(str(tmp_path / "e.txt"))


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ask_sends_openai_request():
    seen = {}

    def opener(req, timeout):
        seen["url"], seen["body"], seen["auth"] = req.full_url, json.loads(req.data), req.get_header("Authorization")
        return _Resp(json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode())

    out = probe.ask("http://h/v1/chat/completions", "m:1b", "P", max_tokens=12, temperature=None, api_key="tok",
                    timeout=5, opener=opener)
    assert out == "hi"
    assert seen["body"] == {"model": "m:1b", "messages": [{"role": "user", "content": "P"}], "max_tokens": 12,
                            "stream": False}
    assert seen["auth"] == "Bearer tok"


def test_ask_http_error_does_not_echo_body():
    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 500, "x", {}, io.BytesIO(b"prompt was: SECRET TEXT"))

    with pytest.raises(RuntimeError) as e:
        probe.ask("http://h:1/v1/chat/completions", "m", "SECRET TEXT", max_tokens=5, temperature=None,
                  api_key=None, timeout=1, opener=opener)
    assert "500" in str(e.value) and "SECRET" not in str(e.value)


def test_ask_rejects_other_shapes():
    with pytest.raises(RuntimeError, match="unexpected response"):
        probe.ask("http://h/v1/chat/completions", "m", "p", max_tokens=5, temperature=None, api_key=None,
                  timeout=1, opener=lambda r, timeout: _Resp(b'{"response": "ollama native"}'))


def _fake_server(make_text):
    """OpenAI-compatible chat server answering with make_text(); returns (base url, server)."""

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions" and body["messages"][0]["role"] == "user"
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": make_text()}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


@pytest.mark.skipif(not have_lib(), reason="tokenizer lib not built")
def test_probe_end_to_end(tmp_path, capsys):
    from stratum_mark.tokenizer import GGUFTokenizer

    key = generate_key(key_id="probe-test")
    save_key(key, str(tmp_path / "k.json"))
    rng = random.Random(7)
    lock = threading.Lock()
    with GGUFTokenizer(str(VOCAB)) as tok:
        words = [i for i in range(tok.n_vocab) if re.fullmatch(r" [a-z]{3,10}", tok.detokenize([i]) or "")]
        thr = kgw.threshold(key.params.gamma)

        def gen(marked, n=160):
            with lock:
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

        sent = []
        wm_url, wm = _fake_server(lambda: sent.append(gen(True)) or sent[-1])
        pl_url, pl = _fake_server(lambda: gen(False))
        try:
            out = tmp_path / "ev" / "probe"
            rc = main(["probe", "--endpoint", wm_url, "--control-endpoint", pl_url, "--api-model", "test:1b",
                       "--n", "6", "--key-file", str(tmp_path / "k.json"), "--model-gguf", str(VOCAB),
                       "--operator", "ACME", "--lang", "en", "--min-rate", "0.9", "--out", str(out)])
            assert rc == 0
            rep = json.loads((tmp_path / "ev" / "probe.json").read_text())
            assert rep["detection"]["marked"]["n_detected"] == 6
            assert rep["detection"]["control"]["n_texts"] == 6 and rep["detection"]["control"]["n_detected"] == 0
            c = rep["collection"]
            assert c["source"] == "endpoint" and c["prompt_set"] == "builtin-v1"
            assert c["marked"]["api_model"] == "test:1b" and c["marked"]["n_prompts"] == 6
            assert c["control"]["endpoint"] == pl_url
            raw = (tmp_path / "ev" / "probe.json").read_text()
            assert all(t[:40] not in raw for t in sent)                   # answers are not stored
            assert not any(p[:30] in raw for p in probe.BUILTIN_PROMPTS)   # nor the prompts
            assert (tmp_path / "ev" / "probe.pdf").read_bytes().startswith(b"%PDF")
            assert main(["--verify", str(tmp_path / "ev" / "probe.json")]) == 0

            # monitoring: an endpoint that stopped marking fails the --min-rate check
            rc = main(["probe", "--endpoint", pl_url, "--api-model", "test:1b", "--n", "4",
                       "--key-file", str(tmp_path / "k.json"), "--model-gguf", str(VOCAB), "--min-rate", "0.8",
                       "--out", str(tmp_path / "ev" / "broken")])
            assert rc == EXIT_BELOW_MIN_RATE
            assert "below --min-rate" in capsys.readouterr().err
            rep = json.loads((tmp_path / "ev" / "broken.json").read_text())
            assert rep["detection"]["control"]["n_texts"] == 0 and rep["collection"]["control"] is None
        finally:
            wm.shutdown()
            pl.shutdown()


def test_probe_unreachable_endpoint(tmp_path, capsys):
    save_key(generate_key(), str(tmp_path / "k.json"))
    rc = main(["probe", "--endpoint", "http://127.0.0.1:9", "--api-model", "m", "--n", "1", "--timeout", "2",
               "--key-file", str(tmp_path / "k.json"), "--model-gguf", "x.gguf", "--out", str(tmp_path / "o")])
    assert rc == 1 and "error:" in capsys.readouterr().err
