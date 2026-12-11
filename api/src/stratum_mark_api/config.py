"""Configuration from the environment.

SM_MASTER_KEY   base64 of 32 random bytes; encrypts watermark secrets at rest (move to a KMS later)
SM_DB_PATH      SQLite file (default ./stratum_mark.db)
SM_TOKENIZERS   directory of GGUF files; each is offered as tokenizer "<file stem>" (vocab-only load)
SM_MAX_TEXT     maximum characters per detection request (default 200000)
"""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    master_key: bytes
    db_path: str
    tokenizers_dir: str | None
    max_text: int

    @classmethod
    def from_env(cls) -> "Settings":
        raw = os.environ.get("SM_MASTER_KEY")
        if not raw:
            raise RuntimeError("SM_MASTER_KEY is not set (base64 of 32 random bytes)")
        mk = base64.b64decode(raw)
        if len(mk) != 32:
            raise RuntimeError("SM_MASTER_KEY must decode to 32 bytes")
        return cls(
            master_key=mk,
            db_path=os.environ.get("SM_DB_PATH", "stratum_mark.db"),
            tokenizers_dir=os.environ.get("SM_TOKENIZERS") or None,
            max_text=int(os.environ.get("SM_MAX_TEXT", "200000")),
        )
