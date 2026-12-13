"""Builds the evidence record: what was marked, with which parameters, and how well it is detected."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics

from stratum_mark import __version__ as detector_version
from stratum_mark import kgw
from stratum_mark.detect import detect_tokens
from stratum_mark.keys import WatermarkKey

from . import __version__

FTYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
          12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
          19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
          26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
          36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3"}

DISCLAIMER_DE = ("Technisches Werkzeug, keine Rechtsberatung. Dieser Bericht dokumentiert die technische "
                 "Markierung und Erkennbarkeit von KI-generiertem Text. Ob die Pflichten aus Art. 50 Abs. 2 "
                 "der Verordnung (EU) 2024/1689 erfüllt sind, ist rechtlich gesondert zu beurteilen.")
DISCLAIMER_EN = ("Technical tool, not legal advice. This report documents the technical marking and "
                 "detectability of AI-generated text. Whether the obligations of Art. 50(2) of Regulation (EU) "
                 "2024/1689 are met requires a separate legal assessment.")


def sha256_file(path: str | pathlib.Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def tool_hash() -> dict:
    """Hash over the detector + evidence source code and the native core actually loaded."""
    import stratum_mark
    import stratum_mark_evidence

    h = hashlib.sha256()
    files = []
    for pkg in (stratum_mark, stratum_mark_evidence):
        base = pathlib.Path(pkg.__file__).parent
        for p in sorted(base.rglob("*.py")):
            h.update(p.relative_to(base.parent).as_posix().encode())
            h.update(p.read_bytes())
            files.append(p.relative_to(base.parent).as_posix())
    native = None
    try:
        from stratum_mark.tokenizer import _find_lib

        native = _find_lib()
        h.update(pathlib.Path(native).read_bytes())
    except FileNotFoundError:
        pass
    return {"sha256": h.hexdigest(), "files": len(files), "native_lib": pathlib.Path(native).name if native else None,
            "detector_version": detector_version, "evidence_version": __version__}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - half), min(1.0, c + half))


def load_texts(path: str | pathlib.Path) -> list[str]:
    """JSONL with a "text" field (e.g. sm-generate output), a directory of .txt files, or one .txt file."""
    p = pathlib.Path(path)
    if p.is_dir():
        return [f.read_text(encoding="utf-8") for f in sorted(p.glob("*.txt"))]
    if p.suffix == ".jsonl":
        return [json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [p.read_text(encoding="utf-8")]


def model_info(gguf: str, tokenizer) -> dict:
    ft = tokenizer.meta("general.file_type")
    return {
        "file": pathlib.Path(gguf).name,
        "sha256": sha256_file(gguf),
        "name": tokenizer.meta("general.name"),
        "architecture": tokenizer.meta("general.architecture"),
        "quantization": FTYPES.get(int(ft), f"ftype {ft}") if ft and ft.isdigit() else None,
        "n_vocab": tokenizer.n_vocab,
    }


def summarize(results: list[dict]) -> dict:
    n = len(results)
    decided = [r for r in results if r["verdict"] != "insufficient"]
    pos = sum(1 for r in results if r["verdict"] == "watermarked")
    lo, hi = wilson(pos, n)
    zs = [r["z_score"] for r in results]
    return {
        "n_texts": n,
        "n_conclusive": len(decided),
        "n_insufficient": n - len(decided),
        "n_detected": pos,
        "rate": pos / n if n else math.nan,
        "rate_ci95": [lo, hi],
        "z_median": statistics.median(zs) if zs else math.nan,
        "z_min": min(zs) if zs else math.nan,
        "z_max": max(zs) if zs else math.nan,
        "tokens_median": statistics.median(r["n_tokens"] for r in results) if results else 0,
    }


def build_report(key: WatermarkKey, gguf: str, marked: list[str], control: list[str], *, operator: str = "",
                 system: str = "", device: str = "", z_threshold: float = kgw.DEFAULT_Z_THRESHOLD,
                 notes: str = "", collection: dict | None = None,
                 ollama_name: str | None = None, weighted: bool | None = None) -> dict:
    """weighted (gumbel keys): weight tokens by the model's own probabilities; default on for gumbel."""
    from stratum_mark.keys import params_json
    from stratum_mark.tokenizer import GGUFModel, GGUFTokenizer

    use_w = key.scheme == "gumbel" and (weighted is None or weighted)
    with GGUFTokenizer(gguf) as tok:
        minfo = model_info(gguf, tok)
        if ollama_name:
            minfo["ollama_name"] = ollama_name
        lm = GGUFModel(gguf) if use_w else None
        try:
            def det(text: str) -> dict:
                toks = tok.tokenize(text)
                if lm is None:
                    return detect_tokens(toks, key, z_threshold=z_threshold).to_dict()
                return detect_tokens(toks, key, z_threshold=z_threshold, token_probs=lm.token_probs(toks),
                                     weighted_by=os.path.basename(gguf)).to_dict()

            res_m = [det(t) for t in marked]
            res_c = [det(t) for t in control]
        finally:
            if lm is not None:
                lm.close()
    for r in res_m + res_c:      # per-text records without the text itself
        r.pop("message", None)
    rep = {
        "report_type": "stratum-mark/evidence",
        "report_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "operator": operator,
        "system": system,
        "device": device,
        "model": minfo,
        "watermark": {"scheme": key.scheme, "version": key.version, "key_id": key.key_id,
                      "key_fingerprint": key.fingerprint,
                      "params": params_json(key.params),
                      "detection_weighted_by_model": use_w},
        "detection": {
            "z_threshold": z_threshold,
            "theoretical_fpr": kgw.p_value_from_z(z_threshold),
            "min_scored_tokens": kgw.MIN_SCORED_TOKENS,
            "marked": summarize(res_m),
            "control": summarize(res_c),
        },
        "collection": collection or {"source": "files"},
        "per_text": {"marked": [_slim(r) for r in res_m], "control": [_slim(r) for r in res_c]},
        "tool": {**tool_hash(), "python": platform.python_version(), "platform": platform.platform()},
        "notes": notes,
        "disclaimer": {"de": DISCLAIMER_DE, "en": DISCLAIMER_EN},
    }
    rep["report_sha256"] = report_hash(rep)
    return rep


def _slim(r: dict) -> dict:
    return {k: r[k] for k in ("n_tokens", "n_scored", "n_green", "z_score", "p_value", "verdict")}


def report_hash(rep: dict) -> str:
    """SHA-256 over the canonical JSON without the hash field (verifiable with --verify)."""
    body = {k: v for k, v in rep.items() if k != "report_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                     allow_nan=True).encode()).hexdigest()
