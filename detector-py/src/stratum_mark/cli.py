"""stratum-mark CLI: keygen, detect, tokenize."""
from __future__ import annotations

import argparse
import json
import sys

from . import kgw
from .detect import detect_text, detect_tokens
from .keys import generate_key, load_key, save_key


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path, encoding="utf-8") as f:
        return f.read()


def cmd_keygen(a) -> int:
    k = generate_key(kgw.KGWParams(gamma=a.gamma, delta=a.delta, h=a.h), key_id=a.key_id)
    save_key(k, a.out)
    print(json.dumps(k.to_json(include_secret=False), indent=2))
    return 0


def _fmt_p(p: float) -> str:
    return f"{p:.3e}" if p < 1e-3 else f"{p:.4f}"


def cmd_detect(a) -> int:
    key = load_key(a.key_file)
    if a.tokens:
        with open(a.tokens, encoding="utf-8") as f:
            data = json.load(f)
        toks = data["tokens"] if isinstance(data, dict) else data
        res = detect_tokens([int(t) for t in toks], key, z_threshold=a.z_threshold, min_scored=a.min_tokens)
    else:
        if not a.model_gguf:
            print("error: --model-gguf is required to tokenize text (or pass --tokens)", file=sys.stderr)
            return 2
        from .tokenizer import GGUFTokenizer

        with GGUFTokenizer(a.model_gguf) as tok:
            res = detect_text(_read_text(a.text), key, tok, z_threshold=a.z_threshold, min_scored=a.min_tokens)
    if a.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(f"verdict:          {res.verdict.upper()}")
        print(f"                  {res.message}")
        print(f"z-score:          {res.z_score:.3f}  (threshold {res.z_threshold:g})")
        print(f"p-value:          {_fmt_p(res.p_value)}  (exact binomial {_fmt_p(res.p_value_exact)})")
        print(f"false-pos. rate:  {_fmt_p(res.false_positive_rate)} at z >= {res.z_threshold:g}")
        print(f"tokens:           {res.n_tokens} total, {res.n_scored} scored, {res.n_green} green "
              f"({100 * res.green_fraction:.1f}%, expected {100 * key.params.gamma:.0f}% without watermark)")
        print(f"key:              {res.key_id} ({res.scheme} v{res.version}, gamma={key.params.gamma}, "
              f"delta={key.params.delta}, h={key.params.h})")
    return 0


def cmd_tokenize(a) -> int:
    from .tokenizer import GGUFTokenizer

    with GGUFTokenizer(a.model_gguf) as tok:
        print(json.dumps({"tokens": tok.tokenize(_read_text(a.text))}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="stratum-mark", description="Text watermark detection for llama.cpp / GGUF models")
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen", help="create a new watermark key file")
    k.add_argument("--out", required=True)
    k.add_argument("--key-id")
    k.add_argument("--gamma", type=float, default=0.25)
    k.add_argument("--delta", type=float, default=2.0)
    k.add_argument("--h", type=int, default=1)
    k.set_defaults(fn=cmd_keygen)

    d = sub.add_parser("detect", help="detect a watermark in text")
    d.add_argument("--key-file", required=True)
    d.add_argument("--model-gguf", help="GGUF of the generating model (only the vocabulary is loaded)")
    src = d.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="text file, or - for stdin")
    src.add_argument("--tokens", help="JSON file with token ids (list or {\"tokens\": [...]})")
    d.add_argument("--z-threshold", type=float, default=kgw.DEFAULT_Z_THRESHOLD)
    d.add_argument("--min-tokens", type=int, default=kgw.MIN_SCORED_TOKENS)
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_detect)

    t = sub.add_parser("tokenize", help="tokenize text with a GGUF vocabulary")
    t.add_argument("--model-gguf", required=True)
    t.add_argument("--text", required=True)
    t.set_defaults(fn=cmd_tokenize)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
