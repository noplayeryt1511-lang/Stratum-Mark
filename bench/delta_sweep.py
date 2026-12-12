#!/usr/bin/env python3
"""Delta calibration for one model: detection rate, z and oracle perplexity per delta.

Low-entropy models (e.g. Gemma 3 1B) need a larger delta than the default 2.0. This runs
N prompts at L tokens for each delta plus an unmarked baseline, scores the generated tokens
and judges perplexity with the bench oracle.

  python3 bench/delta_sweep.py --model gemma-3-1b-it-Q4_0.gguf --deltas 2 3 4
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "detector-py" / "src"))
from stratum_mark import kgw  # noqa: E402
from stratum_mark.keys import load_key  # noqa: E402

GEN = ROOT / "build" / "llama-sampler" / "sm-generate"
SAMPLING = ["--temp", "0.7", "--top-k", "40", "--top-p", "0.95", "--seed", "1234", "-c", "2048"]


def sh(cmd, log):
    with open(log, "w") as f:
        if subprocess.run([str(c) for c in cmd], stdout=f, stderr=f).returncode:
            raise SystemExit(f"failed, see {log}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="GGUF file name in --models-dir")
    ap.add_argument("--models-dir", default="/home/user/models")
    ap.add_argument("--deltas", type=float, nargs="+", default=[2.0, 3.0, 4.0])
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--key-file", default=str(HERE / "keys" / "bench_key.json"))
    ap.add_argument("--out", default=str(HERE / "results" / "raw" / "desktop-sweeps"))
    a = ap.parse_args()

    cfg = json.load(open(HERE / "models.json"))
    mdir = pathlib.Path(a.models_dir)
    oracle = mdir / cfg["oracle"]["file"]
    out = pathlib.Path(a.out) / (pathlib.Path(a.model).stem + "-delta")
    out.mkdir(parents=True, exist_ok=True)
    prompts = out / "prompts.jsonl"
    src = HERE / "results" / "raw" / "desktop" / "prompts_used.jsonl"
    prompts.write_text("".join(open(src).readlines()[: a.n_prompts]))

    conds = [("plain", ["--no-watermark"])] + [
        (f"d{d:g}", ["--key-file", a.key_file, "--delta", f"{d:g}"]) for d in a.deltas]
    key = load_key(a.key_file)
    rows = []
    for name, extra in conds:
        f = out / f"{name}.jsonl"
        sh([GEN, "-m", mdir / a.model, "--prompts", prompts, "-n", a.length, *SAMPLING, *extra, "--out", f],
           out / f"{name}.log")
        sh([GEN, "-m", oracle, "--ppl", f, "-c", "2048", "--out", out / f"ppl_{name}.jsonl"], out / f"ppl_{name}.log")
        rs = [json.loads(l) for l in open(f)]
        sc = [kgw.score(key.secret, key.params, r["tokens"][: a.length]) for r in rs]
        ppl = [json.loads(l)["ppl"] for l in open(out / f"ppl_{name}.jsonl")]
        rows.append(dict(condition=name, n=len(rs),
                         detected=sum(1 for s in sc if s.n_scored >= kgw.MIN_SCORED_TOKENS and s.z >= kgw.DEFAULT_Z_THRESHOLD),
                         z_median=statistics.median(s.z for s in sc), ppl_median=statistics.median(ppl),
                         tok_s=statistics.mean(r["timing"]["tok_s"] for r in rs)))
    base = rows[0]["ppl_median"]
    lines = [f"# Delta sweep: {a.model}", "",
             f"{a.n_prompts} prompts, {a.length} tokens, gamma {key.params.gamma}, h {key.params.h}, "
             f"temp 0.7 / top-k 40 / top-p 0.95, oracle {oracle.name}.", "",
             "| condition | detected (z ≥ 4) | z median | PPL median | Δ PPL | tok/s |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['condition']} | {r['detected']}/{r['n']} | {r['z_median']:.1f} | {r['ppl_median']:.2f} | "
                     f"{100 * (r['ppl_median'] / base - 1):+.1f}% | {r['tok_s']:.1f} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
