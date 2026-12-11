"""Key files: {"scheme","version","key_id","secret"(hex),"params":{gamma,delta,h},"created"}."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import secrets
from dataclasses import dataclass, field

from .kgw import SCHEME, VERSION, KGWParams


@dataclass
class WatermarkKey:
    key_id: str
    secret: bytes
    params: KGWParams = field(default_factory=KGWParams)
    scheme: str = SCHEME
    version: int = VERSION
    created: str = ""

    @property
    def fingerprint(self) -> str:
        """Public identifier of the secret (safe to print / put in reports)."""
        return hashlib.sha256(b"stratum-mark/fingerprint/" + self.secret).hexdigest()[:16]

    def to_json(self, include_secret: bool = True) -> dict:
        d = {
            "scheme": self.scheme,
            "version": self.version,
            "key_id": self.key_id,
            "fingerprint": self.fingerprint,
            "params": {"gamma": self.params.gamma, "delta": self.params.delta, "h": self.params.h},
            "created": self.created,
        }
        if include_secret:
            d["secret"] = self.secret.hex()
        return d

    @classmethod
    def from_json(cls, d: dict) -> "WatermarkKey":
        if d.get("scheme") != SCHEME or int(d.get("version", 0)) != VERSION:
            raise ValueError(f"unsupported scheme/version: {d.get('scheme')}/{d.get('version')}")
        p = d.get("params", {})
        params = KGWParams(gamma=float(p.get("gamma", 0.25)), delta=float(p.get("delta", 2.0)), h=int(p.get("h", 1)))
        params.validate()
        secret = bytes.fromhex(d["secret"])
        if len(secret) < 16:
            raise ValueError("secret must be at least 16 bytes")
        return cls(key_id=d["key_id"], secret=secret, params=params, created=d.get("created", ""))


def generate_key(params: KGWParams | None = None, key_id: str | None = None) -> WatermarkKey:
    params = params or KGWParams()
    params.validate()
    return WatermarkKey(
        key_id=key_id or "smk_" + secrets.token_hex(8),
        secret=secrets.token_bytes(32),
        params=params,
        created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    )


def load_key(path: str) -> WatermarkKey:
    with open(path, encoding="utf-8") as f:
        return WatermarkKey.from_json(json.load(f))


def save_key(key: WatermarkKey, path: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(key.to_json(), f, indent=2)
        f.write("\n")
