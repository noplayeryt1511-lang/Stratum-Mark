"""Key files: {"scheme","version","key_id","secret"(hex),"params":{...},"created"}.

Schemes: "kgw" v1 (params gamma, delta, h) and "gumbel" v1 (params alpha, h).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import secrets
from dataclasses import dataclass, field

from . import gumbel
from .gumbel import GumbelParams
from .kgw import SCHEME, VERSION, KGWParams

SCHEMES = {SCHEME: VERSION, gumbel.SCHEME: gumbel.VERSION}


def params_json(p: KGWParams | GumbelParams) -> dict:
    if isinstance(p, GumbelParams):
        return p.to_json()
    return {"gamma": p.gamma, "delta": p.delta, "h": p.h}


@dataclass
class WatermarkKey:
    key_id: str
    secret: bytes
    params: KGWParams | GumbelParams = field(default_factory=KGWParams)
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
            "params": params_json(self.params),
            "created": self.created,
        }
        if include_secret:
            d["secret"] = self.secret.hex()
        return d

    @classmethod
    def from_json(cls, d: dict) -> "WatermarkKey":
        scheme = d.get("scheme")
        if scheme not in SCHEMES or int(d.get("version", 0)) != SCHEMES[scheme]:
            raise ValueError(f"unsupported scheme/version: {d.get('scheme')}/{d.get('version')}")
        p = d.get("params", {})
        if scheme == gumbel.SCHEME:
            params = GumbelParams(alpha=float(p.get("alpha", 0.1)), h=int(p.get("h", 3)))
        else:
            params = KGWParams(gamma=float(p.get("gamma", 0.25)), delta=float(p.get("delta", 2.0)), h=int(p.get("h", 1)))
        params.validate()
        secret = bytes.fromhex(d["secret"])
        if len(secret) < 16:
            raise ValueError("secret must be at least 16 bytes")
        return cls(key_id=d["key_id"], secret=secret, params=params, scheme=scheme, version=SCHEMES[scheme],
                   created=d.get("created", ""))


def generate_key(params: KGWParams | GumbelParams | None = None, key_id: str | None = None) -> WatermarkKey:
    params = params or KGWParams()
    params.validate()
    g = isinstance(params, GumbelParams)
    return WatermarkKey(
        scheme=gumbel.SCHEME if g else SCHEME,
        version=gumbel.VERSION if g else VERSION,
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
