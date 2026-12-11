"""SQLite store: tenants (hashed API keys), watermark keys (secrets sealed with XChaCha20-Poly1305),
detection audit log (no text, only a keyed hash of it)."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from nacl import bindings

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, api_key_hash TEXT UNIQUE NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS wm_keys (
  key_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL REFERENCES tenants(id),
  scheme TEXT NOT NULL, version INTEGER NOT NULL, params TEXT NOT NULL, fingerprint TEXT NOT NULL,
  nonce BLOB NOT NULL, sealed BLOB NOT NULL, created TEXT NOT NULL, revoked TEXT
);
CREATE TABLE IF NOT EXISTS detections (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, key_id TEXT, text_hmac TEXT NOT NULL,
  n_tokens INTEGER, n_scored INTEGER, z REAL, verdict TEXT, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS wm_keys_tenant ON wm_keys(tenant_id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


class Store:
    def __init__(self, path: str, master_key: bytes):
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()
        # independent subkeys from the master key
        self._enc_key = hashlib.blake2b(b"stratum-mark/secrets", key=master_key, digest_size=32).digest()
        self._audit_key = hashlib.blake2b(b"stratum-mark/audit", key=master_key, digest_size=32).digest()

    @contextmanager
    def _tx(self):
        with self._lock:
            self._db.execute("BEGIN")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise

    # ---- tenants ------------------------------------------------------------------
    def create_tenant(self, name: str) -> tuple[str, str]:
        tid = "tn_" + secrets.token_hex(8)
        api_key = "smk_live_" + secrets.token_urlsafe(32)
        with self._tx() as db:
            db.execute("INSERT INTO tenants VALUES (?,?,?,?)", (tid, name, hash_api_key(api_key), now()))
        return tid, api_key

    def tenant_for_api_key(self, api_key: str) -> str | None:
        row = self._db.execute("SELECT id FROM tenants WHERE api_key_hash=?", (hash_api_key(api_key),)).fetchone()
        return row["id"] if row else None

    # ---- watermark keys -------------------------------------------------------------
    def _aad(self, tenant_id: str, key_id: str) -> bytes:
        return f"{tenant_id}/{key_id}".encode()

    def add_key(self, tenant_id: str, key_id: str, scheme: str, version: int, params: dict,
                fingerprint: str, secret: bytes) -> dict:
        nonce = secrets.token_bytes(bindings.crypto_aead_xchacha20poly1305_ietf_NPUBBYTES)
        sealed = bindings.crypto_aead_xchacha20poly1305_ietf_encrypt(secret, self._aad(tenant_id, key_id), nonce, self._enc_key)
        created = now()
        with self._tx() as db:
            db.execute("INSERT INTO wm_keys VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                       (key_id, tenant_id, scheme, version, json.dumps(params), fingerprint, nonce, sealed, created))
        return self.get_key(tenant_id, key_id)

    def _row_to_meta(self, r) -> dict:
        return {"key_id": r["key_id"], "scheme": r["scheme"], "version": r["version"],
                "params": json.loads(r["params"]), "fingerprint": r["fingerprint"],
                "created": r["created"], "revoked": r["revoked"]}

    def get_key(self, tenant_id: str, key_id: str) -> dict | None:
        r = self._db.execute("SELECT * FROM wm_keys WHERE tenant_id=? AND key_id=?", (tenant_id, key_id)).fetchone()
        return self._row_to_meta(r) if r else None

    def key_exists(self, key_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM wm_keys WHERE key_id=?", (key_id,)).fetchone() is not None

    def list_keys(self, tenant_id: str, include_revoked: bool = False) -> list[dict]:
        q = "SELECT * FROM wm_keys WHERE tenant_id=?" + ("" if include_revoked else " AND revoked IS NULL")
        return [self._row_to_meta(r) for r in self._db.execute(q + " ORDER BY created", (tenant_id,))]

    def revoke_key(self, tenant_id: str, key_id: str) -> bool:
        with self._tx() as db:
            cur = db.execute("UPDATE wm_keys SET revoked=? WHERE tenant_id=? AND key_id=? AND revoked IS NULL",
                             (now(), tenant_id, key_id))
        return cur.rowcount > 0

    def secret(self, tenant_id: str, key_id: str) -> bytes:
        r = self._db.execute("SELECT nonce, sealed FROM wm_keys WHERE tenant_id=? AND key_id=?",
                             (tenant_id, key_id)).fetchone()
        if not r:
            raise KeyError(key_id)
        return bindings.crypto_aead_xchacha20poly1305_ietf_decrypt(r["sealed"], self._aad(tenant_id, key_id), r["nonce"], self._enc_key)

    # ---- audit ------------------------------------------------------------------------
    def text_hmac(self, text: str) -> str:
        return hmac.new(self._audit_key, text.encode("utf-8"), hashlib.sha256).hexdigest()

    def log_detection(self, tenant_id: str, key_id: str | None, text_hmac: str, res: dict) -> str:
        did = "det_" + secrets.token_hex(10)
        with self._tx() as db:
            db.execute("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?,?)",
                       (did, tenant_id, key_id, text_hmac, res["n_tokens"], res["n_scored"], res["z_score"],
                        res["verdict"], now()))
        return did
