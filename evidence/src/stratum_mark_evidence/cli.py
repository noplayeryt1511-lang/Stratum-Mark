"""stratum-mark-evidence: build (or verify) an evidence report.

  stratum-mark-evidence --key-file k.json --model-gguf model.gguf --marked wm.jsonl --control plain.jsonl \\
      --operator "ACME GmbH" --system "ACME Assistant 2.1" --device "Samsung S25 Ultra" --out evidence/acme
  stratum-mark-evidence --verify evidence/acme.json
"""
from __future__ import annotations

import argparse
import json
import sys

from stratum_mark import kgw
from stratum_mark.keys import load_key

from .pdf import render_pdf
from .report import build_report, load_texts, report_hash


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stratum-mark-evidence")
    ap.add_argument("--verify", help="check the hash of an existing JSON report")
    ap.add_argument("--key-file")
    ap.add_argument("--model-gguf")
    ap.add_argument("--marked", help="watermarked outputs: JSONL with 'text', a .txt, or a directory of .txt")
    ap.add_argument("--control", help="unmarked control texts, same formats")
    ap.add_argument("--operator", default="")
    ap.add_argument("--system", default="")
    ap.add_argument("--device", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--z-threshold", type=float, default=kgw.DEFAULT_Z_THRESHOLD)
    ap.add_argument("--lang", choices=["de", "en"], default="de")
    ap.add_argument("--out", help="output path without extension (.json and .pdf are written)")
    a = ap.parse_args(argv)

    if a.verify:
        rep = json.load(open(a.verify, encoding="utf-8"))
        ok = report_hash(rep) == rep.get("report_sha256")
        print(("OK " if ok else "MISMATCH ") + rep.get("report_sha256", ""))
        return 0 if ok else 1
    missing = [n for n in ("key_file", "model_gguf", "marked", "control", "out") if not getattr(a, n)]
    if missing:
        ap.error("missing: " + ", ".join("--" + m.replace("_", "-") for m in missing))
    rep = build_report(load_key(a.key_file), a.model_gguf, load_texts(a.marked), load_texts(a.control),
                       operator=a.operator, system=a.system, device=a.device, z_threshold=a.z_threshold, notes=a.notes)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    render_pdf(rep, a.out + ".pdf", a.lang)
    d = rep["detection"]
    print(f"marked:  {d['marked']['n_detected']}/{d['marked']['n_texts']} detected")
    print(f"control: {d['control']['n_detected']}/{d['control']['n_texts']} false positives")
    print(f"wrote {a.out}.json, {a.out}.pdf (report sha256 {rep['report_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
