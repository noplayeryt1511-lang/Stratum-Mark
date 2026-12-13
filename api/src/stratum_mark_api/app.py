"""Stratum Mark Detection API.

GDPR: request texts are never logged or stored. The audit log keeps only a keyed hash of the text
(so a customer can later prove that *this* text was checked) and the numeric result.
"""
from __future__ import annotations

import logging
import math
import pathlib
import re
import threading
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, model_validator

from stratum_mark import gumbel, kgw
from stratum_mark.detect import detect_tokens
from stratum_mark.keys import WatermarkKey, generate_key

from . import __version__
from .config import Settings
from .store import Store

log = logging.getLogger("stratum_mark_api")
KEY_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class KeyCreate(BaseModel):
    key_id: str | None = Field(None, description="optional; generated when omitted")
    scheme: Literal["gumbel", "kgw"] = Field("gumbel", description="gumbel: distortion-free (default); kgw: green list")
    alpha: float = Field(0.1, ge=0, le=0.5, description="gumbel: share of the second key")
    gamma: float = Field(0.25, gt=0, lt=1, description="kgw: green fraction")
    delta: float = Field(2.0, ge=0, le=20, description="kgw: logit bias")
    h: int | None = Field(None, ge=1, le=kgw.MAX_H, description="context width (default 3 gumbel, 1 kgw)")


class DetectRequest(BaseModel):
    text: str | None = None
    tokens: list[int] | None = Field(None, description="token ids, instead of text + tokenizer")
    tokenizer: str | None = Field(None, description="GET /v1/tokenizers; required with text")
    key_id: str | None = Field(None, description="omit to test all active keys of the tenant")
    z_threshold: float = Field(kgw.DEFAULT_Z_THRESHOLD, ge=1, le=20)

    @model_validator(mode="after")
    def _one_input(self):
        if (self.text is None) == (self.tokens is None):
            raise ValueError("give exactly one of text or tokens")
        if self.text is not None and not self.tokenizer:
            raise ValueError("tokenizer is required with text")
        return self


class Tokenizers:
    """GGUF vocabularies (vocab_only), loaded lazily, one lock per process."""

    def __init__(self, directory: str | None):
        self._paths = {}
        if directory:
            for p in sorted(pathlib.Path(directory).glob("*.gguf")):
                self._paths[p.stem] = str(p)
        self._loaded = {}
        self._lock = threading.Lock()

    def names(self) -> list[str]:
        return list(self._paths)

    def tokenize(self, name: str, text: str) -> list[int]:
        if name not in self._paths:
            raise KeyError(name)
        with self._lock:
            tok = self._loaded.get(name)
            if tok is None:
                from stratum_mark.tokenizer import GGUFTokenizer

                tok = self._loaded[name] = GGUFTokenizer(self._paths[name])
            return tok.tokenize(text)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = Store(settings.db_path, settings.master_key)
    toks = Tokenizers(settings.tokenizers_dir)
    app = FastAPI(title="Stratum Mark Detection API", version=__version__,
                  description="Text watermark detection (KGW) for llama.cpp / on-device LLMs. "
                              "Technical tool, not legal advice.")
    bearer = HTTPBearer(auto_error=False)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        # do not echo request content (it may contain customer text) back or into logs
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": e.get("loc"), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]})

    def tenant(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
        if cred is None or cred.scheme.lower() != "bearer":
            raise HTTPException(401, "missing API key", headers={"WWW-Authenticate": "Bearer"})
        tid = store.tenant_for_api_key(cred.credentials)
        if tid is None:
            raise HTTPException(401, "invalid API key", headers={"WWW-Authenticate": "Bearer"})
        return tid

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/v1/tokenizers")
    def tokenizers(_: str = Depends(tenant)):
        return {"tokenizers": toks.names()}

    @app.post("/v1/keys", status_code=201)
    def create_key(body: KeyCreate, tid: str = Depends(tenant)):
        if body.key_id is not None and not KEY_ID_RE.match(body.key_id):
            raise HTTPException(422, "key_id may contain A-Z a-z 0-9 _ . - (max 64)")
        if body.key_id is not None and store.key_exists(body.key_id):
            raise HTTPException(409, "key_id already exists")
        if body.scheme == "gumbel":
            params = gumbel.GumbelParams(alpha=body.alpha, h=body.h or 3)
        else:
            params = kgw.KGWParams(gamma=body.gamma, delta=body.delta, h=body.h or 1)
        k = generate_key(params, key_id=body.key_id)
        meta = store.add_key(tid, k.key_id, k.scheme, k.version, k.to_json(False)["params"], k.fingerprint, k.secret)
        log.info("key created tenant=%s key=%s", tid, k.key_id)
        # the secret is returned exactly once: it goes into the generating device / server
        return {**meta, "key_file": k.to_json(include_secret=True),
                "note": "Store key_file securely. The secret cannot be retrieved again."}

    @app.get("/v1/keys")
    def list_keys(tid: str = Depends(tenant)):
        return {"keys": store.list_keys(tid, include_revoked=True)}

    @app.get("/v1/keys/{key_id}")
    def get_key(key_id: str, tid: str = Depends(tenant)):
        meta = store.get_key(tid, key_id)
        if meta is None:
            raise HTTPException(404, "unknown key")
        return meta

    @app.delete("/v1/keys/{key_id}")
    def revoke_key(key_id: str, tid: str = Depends(tenant)):
        if not store.revoke_key(tid, key_id):
            raise HTTPException(404, "unknown or already revoked key")
        return {"key_id": key_id, "revoked": True}

    @app.post("/v1/detect")
    def detect(body: DetectRequest, tid: str = Depends(tenant)):
        if body.text is not None:
            if len(body.text) > settings.max_text:
                raise HTTPException(413, f"text longer than {settings.max_text} characters")
            try:
                tokens = toks.tokenize(body.tokenizer, body.text)
            except KeyError:
                raise HTTPException(404, "unknown tokenizer") from None
            audit = store.text_hmac(body.text)
        else:
            tokens = body.tokens
            audit = store.text_hmac(",".join(map(str, tokens)))
        metas = [store.get_key(tid, body.key_id)] if body.key_id else store.list_keys(tid)
        metas = [m for m in metas if m and not m["revoked"]]
        if not metas:
            raise HTTPException(404, "no active watermark key")
        results = []
        for m in metas:
            secret = store.secret(tid, m["key_id"])
            key = WatermarkKey.from_json({**m, "secret": secret.hex()})
            results.append(detect_tokens(tokens, key, z_threshold=body.z_threshold).to_dict())
        best = max(results, key=lambda r: r["z_score"])
        # testing several keys: Bonferroni-adjust the false-positive rate
        best["keys_tested"] = len(results)
        best["false_positive_rate"] = min(1.0, len(results) * best["false_positive_rate"])
        if math.isnan(best["z_score"]):
            best["z_score"] = 0.0
        best["detection_id"] = store.log_detection(tid, best["key_id"], audit, best)
        best["tokenizer"] = body.tokenizer
        best["disclaimer"] = "Technical tool, not legal advice."
        log.info("detect tenant=%s id=%s verdict=%s n=%d", tid, best["detection_id"], best["verdict"], best["n_tokens"])
        return best

    app.state.store = store
    return app


def app_factory() -> FastAPI:  # uvicorn --factory stratum_mark_api.app:app_factory
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app()
