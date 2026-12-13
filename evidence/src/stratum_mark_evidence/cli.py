"""stratum-mark-evidence: build (or verify) an evidence report.

From texts you collected:
  stratum-mark-evidence --key-file k.json --model-gguf model.gguf --marked wm.jsonl --control plain.jsonl \\
      --operator "ACME GmbH" --system "ACME Assistant 2.1" --device "Samsung S25 Ultra" --out evidence/acme

From a running deployment (llama-server or Ollama), answers stay in memory:
  stratum-mark-evidence probe --endpoint http://localhost:11434 --api-model qwen2.5:1.5b \\
      --ollama-model qwen2.5:1.5b --key-file k.json --control-endpoint http://localhost:11435 --out evidence/acme

  stratum-mark-evidence --verify evidence/acme.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from stratum_mark import kgw
from stratum_mark.keys import load_key

from .pdf import render_pdf
from .report import build_report, load_texts, report_hash

EXIT_BELOW_MIN_RATE = 3


def _common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--key-file")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--model-gguf", help="GGUF of the generating model (only the vocabulary is loaded)")
    g.add_argument("--ollama-model", metavar="NAME[:TAG]", help="read the GGUF from a local Ollama store")
    ap.add_argument("--ollama-models", metavar="DIR", help="Ollama models directory (default: $OLLAMA_MODELS or ~/.ollama/models)")
    ap.add_argument("--operator", default="")
    ap.add_argument("--system", default="")
    ap.add_argument("--device", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--z-threshold", type=float, default=kgw.DEFAULT_Z_THRESHOLD)
    ap.add_argument("--no-weights", action="store_true",
                    help="gumbel keys: score with the key only, without loading the full model for token weights")
    ap.add_argument("--lang", choices=["de", "en"], default="de")
    ap.add_argument("--out", help="output path without extension (.json and .pdf are written)")


def _gguf(a) -> str | None:
    if a.model_gguf:
        return a.model_gguf
    if a.ollama_model:
        from stratum_mark.ollama_models import resolve_gguf

        return str(resolve_gguf(a.ollama_model, a.ollama_models))
    return None


def _write(rep: dict, a) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    render_pdf(rep, a.out + ".pdf", a.lang)
    d = rep["detection"]
    print(f"marked:  {d['marked']['n_detected']}/{d['marked']['n_texts']} detected")
    if d["control"]["n_texts"]:
        print(f"control: {d['control']['n_detected']}/{d['control']['n_texts']} false positives")
    else:
        print("control: not measured")
    print(f"wrote {a.out}.json, {a.out}.pdf (report sha256 {rep['report_sha256'][:16]}...)")


def _files_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="stratum-mark-evidence",
                                 epilog="Use 'stratum-mark-evidence probe --help' to test a running deployment.")
    ap.add_argument("--verify", help="check the hash of an existing JSON report")
    _common(ap)
    ap.add_argument("--marked", help="watermarked outputs: JSONL with 'text', a .txt, or a directory of .txt")
    ap.add_argument("--control", help="unmarked control texts, same formats")
    a = ap.parse_args(argv)

    if a.verify:
        rep = json.load(open(a.verify, encoding="utf-8"))
        ok = report_hash(rep) == rep.get("report_sha256")
        print(("OK " if ok else "MISMATCH ") + rep.get("report_sha256", ""))
        return 0 if ok else 1
    missing = [n for n in ("key_file", "marked", "control", "out") if not getattr(a, n)]
    if not (a.model_gguf or a.ollama_model):
        missing.insert(1, "model_gguf")
    if missing:
        ap.error("missing: " + ", ".join("--" + m.replace("_", "-") for m in missing))
    rep = build_report(load_key(a.key_file), _gguf(a), load_texts(a.marked), load_texts(a.control),
                       operator=a.operator, system=a.system, device=a.device, z_threshold=a.z_threshold, notes=a.notes,
                       ollama_name=a.ollama_model, weighted=not a.no_weights)
    _write(rep, a)
    return 0


def _probe_main(argv) -> int:
    from .probe import PROMPT_SET_ID, collect, load_prompts, prompt_set_hash

    ap = argparse.ArgumentParser(
        prog="stratum-mark-evidence probe",
        description="Send a fixed prompt set to a running deployment (llama-server or Ollama, OpenAI-compatible "
                    "/v1/chat/completions), detect the watermark in every answer and write the evidence report. "
                    "Answers are kept in memory only.")
    ap.add_argument("--endpoint", required=True, help="deployment with the watermark, e.g. http://localhost:11434")
    ap.add_argument("--api-model", required=True, help="model name the endpoint expects (Ollama: e.g. qwen2.5:1.5b)")
    ap.add_argument("--control-endpoint", help="same model without the watermark, for the false-positive side")
    ap.add_argument("--control", help="or: unmarked control texts (JSONL/.txt/directory)")
    ap.add_argument("--prompts", help=f"one prompt per line (default: built-in set '{PROMPT_SET_ID}', 24 prompts EN/DE)")
    ap.add_argument("--n", type=int, help="use only the first N prompts")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, help="default: the deployment's own setting")
    ap.add_argument("--api-key-env", metavar="VAR", help="environment variable that holds a bearer token for the endpoints")
    ap.add_argument("--timeout", type=float, default=600, help="seconds per request")
    ap.add_argument("--min-rate", type=float,
                    help=f"exit with code {EXIT_BELOW_MIN_RATE} if the detection rate is below this (0-1), for monitoring")
    _common(ap)
    a = ap.parse_args(argv)
    missing = [n for n in ("key_file", "out") if not getattr(a, n)]
    if not (a.model_gguf or a.ollama_model):
        missing.insert(1, "model_gguf")
    if missing:
        ap.error("missing: " + ", ".join("--" + m.replace("_", "-") for m in missing))
    if a.control and a.control_endpoint:
        ap.error("use either --control or --control-endpoint")

    key = load_key(a.key_file)
    gguf = _gguf(a)
    set_id, prompts = load_prompts(a.prompts)
    if a.n:
        prompts = prompts[: a.n]
    api_key = os.environ.get(a.api_key_env) if a.api_key_env else None

    def progress(i, n, what="marked"):
        print(f"\r{what}: {i}/{n}", end="", file=sys.stderr, flush=True)
        if i == n:
            print(file=sys.stderr)

    opts = dict(max_tokens=a.max_tokens, temperature=a.temperature, api_key=api_key, timeout=a.timeout)
    marked, rec = collect(a.endpoint, a.api_model, prompts, progress=progress, **opts)
    control: list[str] = []
    rec_c = None
    if a.control_endpoint:
        control, rec_c = collect(a.control_endpoint, a.api_model, prompts,
                                 progress=lambda i, n: progress(i, n, "control"), **opts)
    elif a.control:
        control = load_texts(a.control)
    collection = {"source": "endpoint", "prompt_set": set_id, "prompt_set_sha256": prompt_set_hash(prompts),
                  "marked": rec, "control": rec_c or ({"source": "files", "n_texts": len(control)} if control else None)}
    rep = build_report(key, gguf, marked, control, operator=a.operator, system=a.system, device=a.device,
                       z_threshold=a.z_threshold, notes=a.notes, collection=collection,
                       ollama_name=a.ollama_model, weighted=not a.no_weights)
    del marked, control
    _write(rep, a)
    rate = rep["detection"]["marked"]["rate"]
    if a.min_rate is not None and not rate >= a.min_rate:
        print(f"detection rate {rate:.1%} is below --min-rate {a.min_rate:.0%}", file=sys.stderr)
        return EXIT_BELOW_MIN_RATE
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        if argv and argv[0] == "probe":
            return _probe_main(argv[1:])
        return _files_main(argv)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
