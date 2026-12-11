"""Admin CLI: stratum-mark-api-admin create-tenant NAME  (prints the API key once)."""
from __future__ import annotations

import argparse
import base64
import secrets
import sys

from .config import Settings
from .store import Store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stratum-mark-api-admin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("create-tenant")
    t.add_argument("name")
    sub.add_parser("gen-master-key", help="print a fresh SM_MASTER_KEY")
    a = ap.parse_args(argv)
    if a.cmd == "gen-master-key":
        print(base64.b64encode(secrets.token_bytes(32)).decode())
        return 0
    s = Settings.from_env()
    tid, key = Store(s.db_path, s.master_key).create_tenant(a.name)
    print(f"tenant_id={tid}\napi_key={key}\n(store the API key now; only its hash is kept)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
