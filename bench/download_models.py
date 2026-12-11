#!/usr/bin/env python3
"""Download the benchmark GGUFs from Hugging Face into --dir (skips existing files)."""
import argparse, json, os, pathlib, shutil, sys, urllib.request

def fetch(repo, fname, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
    tmp = dest.with_suffix(".part")
    print(f"downloading {repo}/{fname}", flush=True)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    tmp.rename(dest)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("SM_MODELS_DIR", "models"))
    ap.add_argument("--tier", default="core", choices=["core", "optional", "all"])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(pathlib.Path(__file__).with_name("models.json")))
    d = pathlib.Path(a.dir); d.mkdir(parents=True, exist_ok=True)
    for m in cfg["models"]:
        if a.models and m["name"] not in a.models: continue
        if a.tier != "all" and m["tier"] != a.tier and not a.models: continue
        for q, fn in m["files"].items():
            fetch(m["repo"], fn, d / fn)
    if a.oracle:
        o = cfg["oracle"]; fetch(o["repo"], o["file"], d / o["file"])

if __name__ == "__main__":
    sys.exit(main())
