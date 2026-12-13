"""KGW vs Gumbel on the same prompts, models and quantizations.

Reads <raw>/<device>/<model>/<quant>/{plain,wm,gwm}.jsonl (+ ppl_*.jsonl) as written by
run_desktop.py --gumbel-key-file, re-tokenizes every text from its string (as a detector
would), and reports per cell and scheme: detection rate and median z by length, false
positives (same key and 100 random keys on unmarked text), robustness to replaced tokens,
oracle perplexity, repetition, stop rate and sampling cost. Gumbel is scored unweighted
(key only) and weighted by the generating model's own token probabilities (--weighted,
as the detector does with an Ollama model name).

  python bench/compare_schemes.py --raw bench/results/raw --models-dir models --out bench/results
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import pathlib
import random
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "detector-py" / "src"))
from stratum_mark import gumbel  # noqa: E402
from stratum_mark.keys import load_key  # noqa: E402
from stratum_mark.tokenizer import GGUFModel, GGUFTokenizer  # noqa: E402

LENGTHS = [64, 128, 256, 512]
EDIT_RATES = [0.10, 0.25]
Z_THR = 4.0
N_NULL_KEYS = 100
MIN_SCORED = 50


class Core:
    class KScore(ctypes.Structure):
        _fields_ = [("n_tokens", ctypes.c_uint32), ("n_scored", ctypes.c_uint32), ("n_green", ctypes.c_uint32),
                    ("z", ctypes.c_double), ("p_value", ctypes.c_double)]

    class KParams(ctypes.Structure):
        _fields_ = [("gamma", ctypes.c_double), ("delta", ctypes.c_double), ("h", ctypes.c_uint32)]

    class GScore(ctypes.Structure):
        _fields_ = [("n_tokens", ctypes.c_uint32), ("n_scored", ctypes.c_uint32), ("score", ctypes.c_double),
                    ("z", ctypes.c_double), ("p_value", ctypes.c_double), ("log10_p", ctypes.c_double)]

    class GParams(ctypes.Structure):
        _fields_ = [("alpha", ctypes.c_double), ("h", ctypes.c_uint32)]

    def __init__(self):
        cands = sorted((ROOT / "build" / "core").glob("libstratum_mark_core.*")) + \
            sorted((ROOT / "core" / "build").glob("libstratum_mark_core.*"))
        if not cands:
            raise FileNotFoundError("libstratum_mark_core not built")
        self.lib = ctypes.CDLL(str(cands[0]))

    def score(self, key_secret: bytes, key, tokens: list[int], weights: list[float] | None = None):
        """(z, n_scored) for either scheme."""
        n = len(tokens)
        arr = (ctypes.c_int32 * max(1, n))(*tokens)
        if key.scheme == gumbel.SCHEME:
            out = self.GScore()
            w = (ctypes.c_double * max(1, n))(*weights) if weights is not None else None
            rc = self.lib.sm_gumbel_score_weighted(key_secret, ctypes.c_size_t(len(key_secret)),
                                                   ctypes.byref(self.GParams(key.params.alpha, key.params.h)),
                                                   arr, w, ctypes.c_size_t(n), ctypes.byref(out), None)
        else:
            out = self.KScore()
            rc = self.lib.sm_kgw_score(key_secret, ctypes.c_size_t(len(key_secret)),
                                       ctypes.byref(self.KParams(key.params.gamma, key.params.delta, key.params.h)),
                                       arr, ctypes.c_size_t(n), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError("scoring failed")
        return out.z, out.n_scored


def load_jsonl(p: pathlib.Path):
    return [json.loads(line) for line in open(p) if line.strip()] if p.exists() else []


def rep4(tokens: list[int]) -> float:
    grams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def detected(z: float, n: int) -> bool:
    return z >= Z_THR and n >= MIN_SCORED


def cell(d: pathlib.Path, models_dir: pathlib.Path, kkey, gkey, core: Core, rng: random.Random, weighted: bool):
    meta = json.loads((d / "model.json").read_text())
    plain, wm, gwm = (load_jsonl(d / f"{c}.jsonl") for c in ("plain", "wm", "gwm"))
    if not plain or not gwm:
        return None
    gguf = str(models_dir / meta["file"])
    pool = [t for r in plain for t in r["tokens"]]
    null_keys = [rng.randbytes(32) for _ in range(N_NULL_KEYS)]
    res = {"model": meta["model"], "quant": meta["quant"], "schemes": {}}
    lm = GGUFModel(gguf) if weighted else None
    try:
        with GGUFTokenizer(gguf) as tok:
            def retok(tokens):
                return tok.tokenize(tok.detokenize(tokens))

            def weights_for(tokens):
                return [gumbel.token_weight(p) for p in lm.token_probs(tokens)]

            variants = [("kgw", kkey, wm, False), ("gumbel", gkey, gwm, False)]
            if weighted:
                variants.append(("gumbel_weighted", gkey, gwm, True))
            for name, key, recs, use_w in variants:
                if not recs:
                    continue
                out = {"by_length": {}, "edits_512": {}}
                full = {r["id"]: retok(r["tokens"]) for r in recs}
                fullw = {i: weights_for(t) for i, t in full.items()} if use_w else {}
                for L in LENGTHS:
                    zs, k = [], 0
                    for r in recs:
                        if len(r["tokens"]) < L:
                            continue
                        t = retok(r["tokens"][:L])
                        w = None
                        if use_w:
                            f = full[r["id"]]
                            w = fullw[r["id"]][:len(t)] if f[:len(t)] == t else weights_for(t)
                        z, n = core.score(key.secret, key, t, w)
                        zs.append(z)
                        k += detected(z, n)
                    out["by_length"][L] = {"n": len(zs), "detected": k, "z_median": statistics.median(zs) if zs else None}
                L = 512
                for rate in EDIT_RATES:
                    k = n_all = 0
                    for r in recs:
                        if len(r["tokens"]) < L:
                            continue
                        e = list(r["tokens"][:L])
                        for i in rng.sample(range(L), int(round(rate * L))):
                            e[i] = rng.choice(pool)
                        t = retok(e)
                        z, n = core.score(key.secret, key, t, weights_for(t) if use_w else None)
                        k += detected(z, n)
                        n_all += 1
                    out["edits_512"][f"{int(rate * 100)}%"] = {"n": n_all, "detected": k}
                # false positives on unmarked text: this key, and random keys (256 tokens)
                fp_same = fp_rand = n_rand = 0
                zr = []
                for r in plain:
                    t = retok(r["tokens"][:256])
                    w = weights_for(t) if use_w else None
                    z, n = core.score(key.secret, key, t, w)
                    fp_same += detected(z, n)
                    for nk in null_keys:
                        z, n = core.score(nk, key, t, w)
                        zr.append(z)
                        fp_rand += detected(z, n)
                        n_rand += 1
                out["false_pos_same_key"] = {"n": len(plain), "detected": fp_same}
                out["false_pos_random_keys"] = {"n": n_rand, "detected": fp_rand, "z_mean": statistics.fmean(zr),
                                                "z_sd": statistics.pstdev(zr), "z_ge_3": sum(z >= 3 for z in zr)}
                res["schemes"][name] = out
    finally:
        if lm:
            lm.close()

    def gen_stats(recs, ppl_file):
        if not recs:
            return None
        ppl = [r["ppl"] for r in load_jsonl(d / ppl_file) if r.get("ppl")]
        return {
            "ppl_median": statistics.median(ppl) if ppl else None,
            "rep4_mean": statistics.fmean(rep4(r["tokens"][:256]) for r in recs),
            "len_mean": statistics.fmean(r["n_gen"] for r in recs),
            "stopped": sum(1 for r in recs if r.get("eog")),
            "n": len(recs),
            "sample_ms_per_tok": sum(r["timing"]["sample_ms"] for r in recs) / max(1, sum(r["timing"]["n_sample"] for r in recs)),
            "tok_s": statistics.fmean(r["timing"]["tok_s"] for r in recs if r["n_gen"] >= 32),
        }

    res["generation"] = {"plain": gen_stats(plain, "ppl_plain.jsonl"), "kgw": gen_stats(wm, "ppl_wm.jsonl"),
                         "gumbel": gen_stats(gwm, "ppl_gwm.jsonl")}
    return res


def fmt(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def report(cells, device):
    names = {"kgw": "KGW (δ 2)", "gumbel": "Gumbel, key only", "gumbel_weighted": "Gumbel, weighted"}
    out = [f"# KGW vs Gumbel ({device})", "",
           "Same 32 prompts, temperature 0.7, top-k 40, top-p 0.95, up to 512 tokens. Detection on re-tokenized "
           "text, threshold z ≥ 4 (false-positive rate 3.2·10⁻⁵) and ≥ 50 scored tokens. Gumbel weighted: "
           "token weights from the generating model's own probabilities, without the prompt.", ""]
    out += ["## Detection rate by length", "",
            "| model | quant | scheme | " + " | ".join(f"{L} tok" for L in LENGTHS) + " | median z @512 |",
            "|---|---|---|" + "---|" * len(LENGTHS) + "---|"]
    for c in cells:
        for s, v in c["schemes"].items():
            bl = v["by_length"]
            out.append(f"| {c['model']} | {c['quant']} | {names[s]} | "
                       + " | ".join(f"{bl[L]['detected']}/{bl[L]['n']}" for L in LENGTHS)
                       + f" | {fmt(bl[512]['z_median'])} |")
    out += ["", "## Robustness and false positives", "",
            "| model | quant | scheme | 10 % replaced | 25 % replaced | unmarked, same key | unmarked, 100 random keys | null z mean / sd |",
            "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        for s, v in c["schemes"].items():
            e, fs, fr = v["edits_512"], v["false_pos_same_key"], v["false_pos_random_keys"]
            out.append(f"| {c['model']} | {c['quant']} | {names[s]} | {e['10%']['detected']}/{e['10%']['n']} | "
                       f"{e['25%']['detected']}/{e['25%']['n']} | {fs['detected']}/{fs['n']} | {fr['detected']}/{fr['n']} | "
                       f"{fmt(fr['z_mean'])} / {fmt(fr['z_sd'])} |")
    out += ["", "## Text quality and cost", "",
            "Perplexity: Qwen2.5-1.5B (Q8_0) as oracle on the first 256 tokens. rep4: share of repeated 4-grams "
            "in the first 256 tokens. Sampling: ms per token in the sampler chain.", "",
            "| model | quant | | perplexity | rep4 | mean length | stopped by itself | sampling ms/token |",
            "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        for s in ("plain", "kgw", "gumbel"):
            g = c["generation"].get(s)
            if not g:
                continue
            out.append(f"| {c['model']} | {c['quant']} | {s} | {fmt(g['ppl_median'])} | {fmt(g['rep4_mean'], 3)} | "
                       f"{fmt(g['len_mean'], 0)} | {g['stopped']}/{g['n']} | {fmt(g['sample_ms_per_tok'])} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(HERE / "results" / "raw"))
    ap.add_argument("--device", default="desktop")
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--key-file", default=str(HERE / "keys" / "bench_key.json"))
    ap.add_argument("--gumbel-key-file", default=str(HERE / "keys" / "bench_key_gumbel.json"))
    ap.add_argument("--no-weighted", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    kkey, gkey = load_key(a.key_file), load_key(a.gumbel_key_file)
    core = Core()
    rng = random.Random(2026)
    cells = []
    for d in sorted((pathlib.Path(a.raw) / a.device).glob("*/*")):
        if (d / "gwm.jsonl").exists():
            print(f"[cell] {d.parent.name} {d.name}", flush=True)
            c = cell(d, pathlib.Path(a.models_dir), kkey, gkey, core, rng, not a.no_weighted)
            if c:
                cells.append(c)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"schemes_{a.device}.json").write_text(json.dumps(cells, indent=1))
    (out / f"schemes_{a.device}.md").write_text(report(cells, a.device))
    print(report(cells, a.device))


if __name__ == "__main__":
    main()
