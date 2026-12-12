#!/usr/bin/env python3
"""Turns bench/results/raw/<device>/<model>/<quant>/ into CSV, plots and a Markdown report.

Detection always goes through text: the first L generated tokens are detokenized and
re-tokenized with the GGUF's own vocabulary, exactly as a third party would do it.

  python3 bench/analyze.py [--raw bench/results/raw] [--out bench/results]
"""
from __future__ import annotations

import argparse
import csv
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

from stratum_mark import kgw  # noqa: E402
from stratum_mark.keys import load_key  # noqa: E402
from stratum_mark.tokenizer import GGUFTokenizer  # noqa: E402

LENGTHS = [32, 64, 128, 256, 512]
EDIT_RATES = [0.10, 0.25, 0.50]
Z_THR = 4.0
N_NULL_KEYS = 100
QUANT_ORDER = ["Q4_0", "Q4_K_M", "Q8_0", "F16", "BF16"]


# ---- fast scoring through the C core ---------------------------------------------

class CScorer:
    class Score(ctypes.Structure):
        _fields_ = [("n_tokens", ctypes.c_uint32), ("n_scored", ctypes.c_uint32), ("n_green", ctypes.c_uint32),
                    ("z", ctypes.c_double), ("p_value", ctypes.c_double)]

    class Params(ctypes.Structure):
        _fields_ = [("gamma", ctypes.c_double), ("delta", ctypes.c_double), ("h", ctypes.c_uint32)]

    def __init__(self):
        cands = sorted((ROOT / "build" / "core").glob("libstratum_mark_core.*")) + \
            sorted((ROOT / "core" / "build").glob("libstratum_mark_core.*"))
        if not cands:
            raise FileNotFoundError("libstratum_mark_core not built")
        self.lib = ctypes.CDLL(str(cands[0]))
        self.lib.sm_kgw_score.restype = ctypes.c_int

    def score(self, secret: bytes, params: kgw.KGWParams, tokens: list[int]):
        p = self.Params(params.gamma, params.delta, params.h)
        s = self.Score()
        arr = (ctypes.c_int32 * max(1, len(tokens)))(*tokens)
        rc = self.lib.sm_kgw_score(secret, ctypes.c_size_t(len(secret)), ctypes.byref(p), arr,
                                   ctypes.c_size_t(len(tokens)), ctypes.byref(s))
        if rc != 0:
            raise RuntimeError("sm_kgw_score failed")
        return s


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def load_jsonl(p: pathlib.Path):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def analyze_cell(d: pathlib.Path, key, scorer: CScorer, rng: random.Random):
    meta = json.loads((d / "model.json").read_text())
    wm, plain = load_jsonl(d / "wm.jsonl"), load_jsonl(d / "plain.jsonl")
    if not wm or not plain:
        return [], None
    gguf = pathlib.Path(meta.get("path") or (pathlib.Path(args.models_dir) / meta["file"]))
    rows = []
    null_keys = [rng.randbytes(32) for _ in range(N_NULL_KEYS)]
    # natural replacement tokens for edits: tokens the model itself produces without watermark
    pool = [t for r in plain for t in r["tokens"]]
    with GGUFTokenizer(str(gguf)) as tok:
        def retok(tokens):
            return tok.tokenize(tok.detokenize(tokens))

        for L in LENGTHS:
            base = dict(device=meta["device"], model=meta["model"], quant=meta["quant"], length=L)
            # watermarked, clean and edited
            conds = {"wm": [], "plain_same_key": []}
            for rate in EDIT_RATES:
                conds[f"wm_edit{int(rate * 100)}"] = []
            for r in wm:
                if len(r["tokens"]) < L:
                    continue
                t = r["tokens"][:L]
                conds["wm"].append(scorer.score(key.secret, key.params, retok(t)))
                for rate in EDIT_RATES:
                    e = list(t)
                    for i in rng.sample(range(L), int(round(rate * L))):
                        e[i] = rng.choice(pool)
                    conds[f"wm_edit{int(rate * 100)}"].append(scorer.score(key.secret, key.params, retok(e)))
            null_z = []
            for r in plain:
                if len(r["tokens"]) < L:
                    continue
                rt = retok(r["tokens"][:L])
                conds["plain_same_key"].append(scorer.score(key.secret, key.params, rt))
                for nk in null_keys:
                    null_z.append(scorer.score(nk, key.params, rt).z)
            for cond, scores in conds.items():
                n = len(scores)
                k = sum(1 for s in scores if s.z >= Z_THR and s.n_scored >= kgw.MIN_SCORED_TOKENS)
                k_raw = sum(1 for s in scores if s.z >= Z_THR)
                lo, hi = wilson(k, n)
                zs = [s.z for s in scores]
                rows.append(dict(base, condition=cond, n=n, positives=k, rate=k / n if n else float("nan"),
                                 ci_lo=lo, ci_hi=hi, rate_ignoring_min_tokens=k_raw / n if n else float("nan"),
                                 z_mean=statistics.fmean(zs) if zs else float("nan"),
                                 z_median=statistics.median(zs) if zs else float("nan"),
                                 scored_mean=statistics.fmean(s.n_scored for s in scores) if scores else float("nan")))
            n0 = len(null_z)
            k0 = sum(1 for z in null_z if z >= Z_THR)
            lo, hi = wilson(k0, n0)
            rows.append(dict(base, condition=f"plain_{N_NULL_KEYS}_random_keys", n=n0, positives=k0,
                             rate=k0 / n0 if n0 else float("nan"), ci_lo=lo, ci_hi=hi,
                             rate_ignoring_min_tokens=k0 / n0 if n0 else float("nan"),
                             z_mean=statistics.fmean(null_z) if null_z else float("nan"),
                             z_median=statistics.median(null_z) if null_z else float("nan"),
                             scored_mean=float("nan"), z_sd=statistics.pstdev(null_z) if null_z else float("nan")))

    # quality + speed
    def mean_of(rows_, f):
        v = [f(r) for r in rows_ if f(r) is not None]
        return statistics.fmean(v) if v else float("nan")

    ppl_wm = [r["ppl"] for r in load_jsonl(d / "ppl_wm.jsonl") if r.get("ppl")]
    ppl_pl = [r["ppl"] for r in load_jsonl(d / "ppl_plain.jsonl") if r.get("ppl")]
    tok_wm = mean_of(wm, lambda r: r["timing"]["tok_s"] if r["n_gen"] >= 32 else None)
    tok_pl = mean_of(plain, lambda r: r["timing"]["tok_s"] if r["n_gen"] >= 32 else None)
    smp_wm = sum(r["timing"]["sample_ms"] for r in wm) / max(1, sum(r["timing"]["n_sample"] for r in wm))
    smp_pl = sum(r["timing"]["sample_ms"] for r in plain) / max(1, sum(r["timing"]["n_sample"] for r in plain))
    tele = {}
    tp = d / "telemetry.csv"
    if tp.exists():
        trows = list(csv.DictReader(open(tp)))
        def col(name):
            return [float(r[name]) for r in trows if r.get(name) not in (None, "")]
        st = col("thermal_status")
        pols = [k for k in (trows[0].keys() if trows else []) if k.startswith("policy")]
        top = max(pols, key=lambda k: max(col(k) or [0])) if pols else None
        fr = col(top) if top else []
        tele = dict(thermal_status_max=max(st) if st else float("nan"),
                    batt_c_max=max(col("batt_c")) / 10 if col("batt_c") else float("nan"),
                    top_cluster_mhz_min=min(fr) / 1000 if fr else float("nan"),
                    top_cluster_mhz_max=max(fr) / 1000 if fr else float("nan"))
    summ = dict(device=meta["device"], model=meta["model"], quant=meta["quant"], file=meta["file"],
                interleaved=bool(meta.get("interleaved", False)), **tele,
                size_mb=round(meta.get("size_bytes", 0) / 2**20),
                n_prompts=len(wm), mean_len_wm=statistics.fmean(r["n_gen"] for r in wm),
                mean_len_plain=statistics.fmean(r["n_gen"] for r in plain),
                ppl_wm_median=statistics.median(ppl_wm) if ppl_wm else float("nan"),
                ppl_plain_median=statistics.median(ppl_pl) if ppl_pl else float("nan"),
                ppl_delta_pct=(100 * (statistics.median(ppl_wm) / statistics.median(ppl_pl) - 1))
                if ppl_wm and ppl_pl else float("nan"),
                tok_s_wm=tok_wm, tok_s_plain=tok_pl,
                tok_s_overhead_pct=100 * (1 - tok_wm / tok_pl) if tok_pl == tok_pl and tok_pl else float("nan"),
                sample_ms_per_tok_wm=smp_wm, sample_ms_per_tok_plain=smp_pl,
                # robust estimate: extra sampling time relative to the plain per-token time
                sampler_overhead_pct=100 * (smp_wm - smp_pl) * tok_pl / 1000 if tok_pl == tok_pl and tok_pl else float("nan"))
    return rows, summ


# ---- plots ---------------------------------------------------------------------------

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference palette slots 1-4 (validated)
MARKERS = ["o", "s", "^", "D"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def quant_key(q):
    return QUANT_ORDER.index(q) if q in QUANT_ORDER else 99


def plot_all(rows, summ, out: pathlib.Path, device: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in rows})
    quants = sorted({r["quant"] for r in rows}, key=quant_key)
    # 16-bit variants share the 4th slot
    qcolor = {q: SERIES[min(quant_key(q), 3)] for q in quants}
    qmark = {q: MARKERS[min(quant_key(q), 3)] for q in quants}
    qlabel = lambda q: "F16 / BF16" if quant_key(q) >= 3 else q  # noqa: E731

    # 1) TPR vs length per model, one line per quant (+ FPR line)
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.0), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for q in quants:
            pts = sorted((r["length"], r["rate"]) for r in rows
                         if r["model"] == m and r["quant"] == q and r["condition"] == "wm" and r["n"] > 0)
            if pts:
                ax.plot(*zip(*pts), color=qcolor[q], marker=qmark[q], markersize=4, linewidth=2, label=qlabel(q))
        fp = sorted((r["length"], r["rate"]) for r in rows
                    if r["model"] == m and r["condition"] == "plain_same_key" and r["n"] > 0)
        if fp:
            agg = {}
            for L, v in fp:
                agg.setdefault(L, []).append(v)
            ax.plot(sorted(agg), [max(agg[L]) for L in sorted(agg)], color=TEXT2, linestyle="--", linewidth=1.5,
                    label="FPR (max over quants)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(LENGTHS, [str(L) for L in LENGTHS])
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(m, color=TEXT, fontsize=10)
        ax.set_xlabel("generated tokens", color=TEXT2, fontsize=8)
        style(ax)
    axes[0][0].set_ylabel(f"detection rate (z ≥ {Z_THR:g})", color=TEXT2, fontsize=8)
    seen = {}
    for a_ in axes[0]:
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            seen.setdefault(l_, h_)
    lab = [l_ for l_ in seen if l_.startswith("FPR")]
    lab = [l_ for l_ in seen if not l_.startswith("FPR")] + lab
    h = [seen[l_] for l_ in lab]
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / f"tpr_by_length_{device}.png", dpi=200)
    plt.close(fig)

    # 2) z-score at L=256, per model and quant (marked vs unmarked) - quantisation independence
    L0 = 256
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(models) * len(quants) / 2), 3.2))
    xs, labels, groups = [], [], []
    x = 0
    for m in models:
        x_first = x
        for q in quants:
            cell = {r["condition"]: r for r in rows if r["model"] == m and r["quant"] == q and r["length"] == L0}
            if "wm" not in cell or cell["wm"]["n"] == 0:
                continue
            ax.scatter([x], [cell["wm"]["z_median"]], color=qcolor[q], marker=qmark[q], s=36, zorder=3,
                       edgecolors="white", linewidths=1.5)
            ax.scatter([x], [cell["plain_same_key"]["z_median"]], color=TEXT2, marker=qmark[q], s=24, zorder=3,
                       facecolors="none")
            xs.append(x)
            labels.append(q)
            x += 1
        if x > x_first:
            groups.append(((x_first + x - 1) / 2, m))
        x += 0.6
    ax.axhline(Z_THR, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(xs[-1] + 0.4 if xs else 0, Z_THR, f" z = {Z_THR:g}", color=TEXT2, fontsize=7, va="bottom")
    ax.set_xticks(xs, labels, fontsize=7, rotation=0)
    for gx, m in groups:  # model name once per group, below the quant labels
        ax.text(gx, -0.16, m, transform=ax.get_xaxis_transform(), ha="center", va="top", color=TEXT, fontsize=8)
    ax.set_ylabel(f"median z-score at {L0} tokens", color=TEXT2, fontsize=8)
    ax.set_title("Filled: watermarked. Hollow: unmarked text, same prompts.", color=TEXT2, fontsize=8, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / f"z_by_quant_{device}.png", dpi=200)
    plt.close(fig)

    # 3) robustness: detection vs length for edit rates (pooled over models and quants)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    conds = [("wm", "no edits"), ("wm_edit10", "10% replaced"), ("wm_edit25", "25% replaced"),
             ("wm_edit50", "50% replaced")]
    for (c, lab), col, mk in zip(conds, SERIES, MARKERS):
        pts = []
        for L in LENGTHS:
            sel = [r for r in rows if r["condition"] == c and r["length"] == L and r["n"] > 0]
            n = sum(r["n"] for r in sel)
            if n:
                pts.append((L, sum(r["positives"] for r in sel) / n))
        if pts:
            ax.plot(*zip(*pts), color=col, marker=mk, markersize=4, linewidth=2, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(LENGTHS, [str(L) for L in LENGTHS])
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("generated tokens", color=TEXT2, fontsize=8)
    ax.set_ylabel(f"detection rate (z ≥ {Z_THR:g})", color=TEXT2, fontsize=8)
    ax.legend(frameon=False, fontsize=7, labelcolor=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / f"robustness_{device}.png", dpi=200)
    plt.close(fig)


# ---- report -----------------------------------------------------------------------------

def fmt(v, nd=2, pct=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{100 * v:.0f}%" if pct else f"{v:.{nd}f}"


def report(rows, summ, out: pathlib.Path, device: str, key):
    by = {(r["model"], r["quant"], r["length"], r["condition"]): r for r in rows}
    models = sorted({r["model"] for r in rows})
    lines = [f"# Stratum Mark benchmark: {device}", "",
             f"Scheme kgw v1, gamma={key.params.gamma}, delta={key.params.delta}, h={key.params.h}, "
             f"threshold z ≥ {Z_THR:g} (theoretical FPR {kgw.p_value_from_z(Z_THR):.1e}), "
             f"at least {kgw.MIN_SCORED_TOKENS} scored tokens, otherwise counted as not detected.",
             "Sampling: temp 0.7, top-k 40, top-p 0.95. Detection works on text: detokenize, then "
             "re-tokenize with the GGUF vocabulary.", ""]
    lines += ["## Detection rate of watermarked text by length (n = samples with at least L tokens)", "",
              "| model | quant | " + " | ".join(f"{L}" for L in LENGTHS) + " |",
              "|---|---|" + "---|" * len(LENGTHS)]
    for m in models:
        for q in sorted({r["quant"] for r in rows if r["model"] == m}, key=quant_key):
            cells = []
            for L in LENGTHS:
                r = by.get((m, q, L, "wm"))
                cells.append(f"{fmt(r['rate'], pct=True)} ({r['n']})" if r and r["n"] else "–")
            lines.append(f"| {m} | {q} | " + " | ".join(cells) + " |")
    lines += ["", "## False positives on unmarked text (same prompts)", "",
              f"Same key: share of unmarked outputs with z ≥ {Z_THR:g}. Random keys: the same texts scored with "
              f"{N_NULL_KEYS} random keys each (empirical null distribution of z).", "",
              "| model | quant | L | same key | random keys: FPR | z mean | z sd |", "|---|---|---|---|---|---|---|"]
    for m in models:
        for q in sorted({r["quant"] for r in rows if r["model"] == m}, key=quant_key):
            for L in (128, 256, 512):
                r1 = by.get((m, q, L, "plain_same_key"))
                r2 = by.get((m, q, L, f"plain_{N_NULL_KEYS}_random_keys"))
                if not r1 or not r1["n"]:
                    continue
                lines.append(f"| {m} | {q} | {L} | {r1['positives']}/{r1['n']} | {r2['positives']}/{r2['n']} | "
                             f"{fmt(r2['z_mean'])} | {fmt(r2.get('z_sd'))} |")
    lines += ["", "## Robustness: random token replacement (pooled over models and quants)", "",
              "| L | none | 10% | 25% | 50% |", "|---|---|---|---|---|"]
    for L in LENGTHS:
        cells = []
        for c in ("wm", "wm_edit10", "wm_edit25", "wm_edit50"):
            sel = [r for r in rows if r["condition"] == c and r["length"] == L and r["n"]]
            n = sum(r["n"] for r in sel)
            cells.append(f"{fmt(sum(r['positives'] for r in sel) / n, pct=True)} ({n})" if n else "–")
        lines.append(f"| {L} | " + " | ".join(cells) + " |")
    lines += ["", "## Quality and speed", "",
              "Perplexity: median over prompts, first 256 generated tokens, judged by an oracle "
              "(Qwen2.5-1.5B-Instruct Q8_0, re-tokenized). tok/s: decode throughput of the same run. "
              "Δ tok/s compares two separate runs and carries run-to-run noise of several percent; "
              "'sampler overhead' is the measured extra sampling time per token divided by the plain "
              "time per token, the more robust figure.", "",
              "| model | quant | size MB | PPL plain | PPL marked | Δ PPL | tok/s plain | tok/s marked | Δ tok/s | "
              "sampling ms/token (plain → marked) | sampler overhead |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(summ, key=lambda s: (s["model"], quant_key(s["quant"]))):
        lines.append(f"| {s['model']} | {s['quant']} | {s['size_mb']} | {fmt(s['ppl_plain_median'])} | "
                     f"{fmt(s['ppl_wm_median'])} | {fmt(s['ppl_delta_pct'], 1)}% | {fmt(s['tok_s_plain'], 1)} | "
                     f"{fmt(s['tok_s_wm'], 1)} | {fmt(s['tok_s_overhead_pct'], 1)}% | "
                     f"{fmt(s['sample_ms_per_tok_plain'])} → {fmt(s['sample_ms_per_tok_wm'])} | "
                     f"{fmt(s['sampler_overhead_pct'], 1)}% |")
    # ARPL regime heuristic: decode is bandwidth-bound when halving weight bytes (Q8_0 -> Q4_0) speeds it up
    reg = []
    for m in models:
        t = {s_["quant"]: s_["tok_s_plain"] for s_ in summ if s_["model"] == m}
        if "Q4_0" in t and "Q8_0" in t and t["Q8_0"] == t["Q8_0"] and t["Q8_0"]:
            r_ = t["Q4_0"] / t["Q8_0"]
            reg.append(f"| {m} | {r_:.2f} | {'bandwidth-bound' if r_ >= 1.3 else 'compute-bound'} |")
    if reg:
        lines += ["", "## Decode regime (ARPL heuristic: tok/s Q4_0 / Q8_0 ≥ 1.3 means bandwidth-bound)", "",
                  "| model | Q4_0/Q8_0 | regime |", "|---|---|---|"] + reg
    if any("thermal_status_max" in s_ for s_ in summ):
        lines += ["", "## Thermals during the runs", "", "| model | quant | max thermal status | max battery °C | "
                  "top cluster MHz min–max | interleaved |", "|---|---|---|---|---|---|"]
        for s_ in sorted(summ, key=lambda s_: (s_["model"], quant_key(s_["quant"]))):
            if "thermal_status_max" in s_:
                lines.append(f"| {s_['model']} | {s_['quant']} | {fmt(s_['thermal_status_max'], 0)} | "
                             f"{fmt(s_['batt_c_max'], 1)} | {fmt(s_['top_cluster_mhz_min'], 0)}–"
                             f"{fmt(s_['top_cluster_mhz_max'], 0)} | {s_['interleaved']} |")
    lines += ["", f"![detection by length](tpr_by_length_{device}.png)", "",
              f"![z by quantisation](z_by_quant_{device}.png)", "", f"![robustness](robustness_{device}.png)", ""]
    (out / f"report_{device}.md").write_text("\n".join(lines))


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(HERE / "results" / "raw"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--device", default="desktop")
    ap.add_argument("--models-dir", default="/home/user/models")
    ap.add_argument("--key-file", default=str(HERE / "keys" / "bench_key.json"))
    args = ap.parse_args()
    key = load_key(args.key_file)
    scorer = CScorer()
    rng = random.Random(20261211)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, summ = [], []
    for d in sorted((pathlib.Path(args.raw) / args.device).glob("*/*")):
        if not (d / "model.json").exists():
            continue
        print(f"analyzing {d.relative_to(args.raw)}", flush=True)
        r, s = analyze_cell(d, key, scorer, rng)
        rows += r
        if s:
            summ.append(s)
    if not rows:
        print("no results")
        return 1
    fields = ["device", "model", "quant", "length", "condition", "n", "positives", "rate", "ci_lo", "ci_hi",
              "rate_ignoring_min_tokens", "z_mean", "z_median", "z_sd", "scored_mean"]
    with open(out / f"detection_{args.device}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out / f"summary_{args.device}.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for s_ in summ for k in s_))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)
    plot_all(rows, summ, out, args.device)
    report(rows, summ, out, args.device, key)
    print(f"wrote {out}/report_{args.device}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
