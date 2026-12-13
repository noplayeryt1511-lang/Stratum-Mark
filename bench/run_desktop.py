#!/usr/bin/env python3
"""Desktop benchmark driver: generation (marked + unmarked) and oracle perplexity.

Results land in bench/results/raw/<device>/<model>/<quant>/{wm,plain}.jsonl and ppl_{wm,plain}.jsonl.
Existing complete files are skipped, so the run can be resumed.

  python3 bench/run_desktop.py --models-dir /home/user/models --max-len 512
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
GEN = ROOT / "build" / "llama-sampler" / "sm-generate"
LONG_SUFFIX = " Please answer in detail, in about 500 words."


def n_lines(p: pathlib.Path) -> int:
    if not p.exists():
        return 0
    with open(p) as f:
        return sum(1 for line in f if line.strip())


def prepare_prompts(src: pathlib.Path, dst: pathlib.Path, n: int) -> int:
    rows = [json.loads(l) for l in open(src) if l.strip()][:n]
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"] + LONG_SUFFIX}) + "\n")
    return len(rows)


def run(cmd: list[str], log: pathlib.Path) -> None:
    t0 = time.time()
    with open(log, "a") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        lf.flush()
        rc = subprocess.run(cmd, stdout=lf, stderr=lf).returncode
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")
    print(f"    done in {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=os.environ.get("SM_MODELS_DIR", "/home/user/models"))
    ap.add_argument("--device", default="desktop")
    ap.add_argument("--tier", default="core")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--quants", nargs="*")
    ap.add_argument("--prompts", default=str(HERE / "prompts" / "prompts_en.jsonl"))
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--ppl-len", type=int, default=256, help="tokens of each output scored by the oracle")
    ap.add_argument("--key-file", default=str(HERE / "keys" / "bench_key.json"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-ppl", action="store_true")
    ap.add_argument("--ppl-only", action="store_true", help="only oracle perplexity for existing results (e.g. phones)")
    ap.add_argument("--out", default=str(HERE / "results" / "raw"))
    ap.add_argument("--gumbel-key-file", help="also generate with this gumbel key (gwm.jsonl)")
    ap.add_argument("--only", nargs="*", choices=["wm", "gwm", "plain"], help="generate only these conditions")
    a = ap.parse_args()

    cfg = json.load(open(HERE / "models.json"))
    mdir = pathlib.Path(a.models_dir)
    out_root = pathlib.Path(a.out) / a.device
    out_root.mkdir(parents=True, exist_ok=True)
    prompts = out_root / "prompts_used.jsonl"
    n = n_lines(prompts) if a.ppl_only else prepare_prompts(pathlib.Path(a.prompts), prompts, a.n_prompts)
    log = out_root / "run.log"
    common = ["-n", str(a.max_len), "--temp", "0.7", "--top-k", "40", "--top-p", "0.95", "--seed", "1234", "-c", "2048"]
    if a.threads:
        common += ["-t", str(a.threads)]

    jobs = []
    for m in cfg["models"]:
        if a.models and m["name"] not in a.models:
            continue
        if not a.models and a.tier != "all" and m["tier"] != a.tier:
            continue
        for q, fn in m["files"].items():
            if a.quants and q not in a.quants:
                continue
            jobs.append((m["name"], q, mdir / fn))

    if a.ppl_only:  # whatever was measured (e.g. pulled from a phone)
        jobs = []
        for mj in sorted(out_root.glob("*/*/model.json")):
            meta = json.loads(mj.read_text())
            jobs.append((meta["model"], meta["quant"], mdir / meta["file"]))
    for name, q, path in ([] if a.ppl_only else jobs):
        if not path.exists():
            print(f"[skip] {name} {q}: {path} missing", flush=True)
            continue
        d = out_root / name / q
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.json").write_text(json.dumps({"model": name, "quant": q, "file": path.name,
                                                  "size_bytes": path.stat().st_size, "device": a.device}))
        conds = [("wm", ["--key-file", a.key_file]), ("plain", ["--no-watermark"])]
        if a.gumbel_key_file:
            conds.insert(1, ("gwm", ["--key-file", a.gumbel_key_file]))
        if a.only:
            conds = [c for c in conds if c[0] in a.only]
        for cond, extra in conds:
            f = d / f"{cond}.jsonl"
            if n_lines(f) >= n:
                continue
            print(f"[gen] {name} {q} {cond}", flush=True)
            run([str(GEN), "-m", str(path), "--prompts", str(prompts), "--out", str(f)] + common + extra, log)

    if a.no_ppl:
        return 0
    oracle = mdir / cfg["oracle"]["file"]
    if not oracle.exists():
        print(f"[skip ppl] oracle {oracle} missing", flush=True)
        return 0
    # oracle input: first ppl_len generated tokens, as text (re-tokenized by the oracle)
    sys.path.insert(0, str(ROOT / "detector-py" / "src"))
    from stratum_mark.tokenizer import GGUFTokenizer  # noqa: E402

    for name, q, path in jobs:
        d = out_root / name / q
        for cond in ("wm", "gwm", "plain"):
            src, dst = d / f"{cond}.jsonl", d / f"ppl_{cond}.jsonl"
            if not src.exists() or n_lines(dst) >= n_lines(src):
                continue
            inp = d / f"ppl_in_{cond}.jsonl"
            with GGUFTokenizer(str(path)) as tok, open(inp, "w") as fo:
                for line in open(src):
                    r = json.loads(line)
                    user = r["prompt"]
                    fo.write(json.dumps({"id": r["id"], "prompt": user,
                                         "text": tok.detokenize(r["tokens"][: a.ppl_len])}) + "\n")
            print(f"[ppl] {name} {q} {cond}", flush=True)
            run([str(GEN), "-m", str(oracle), "--ppl", str(inp), "--out", str(dst), "-c", "2048"]
                + (["-t", str(a.threads)] if a.threads else []), log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
