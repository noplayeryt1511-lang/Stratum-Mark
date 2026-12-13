"""stratum-mark CLI: keygen, detect, tokenize."""
from __future__ import annotations

import argparse
import json
import sys

from . import gumbel, kgw
from .detect import detect_text, detect_tokens
from .keys import generate_key, load_key, save_key


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path, encoding="utf-8") as f:
        return f.read()


def cmd_keygen(a) -> int:
    if a.scheme == "gumbel":
        params = gumbel.GumbelParams(alpha=a.alpha, h=a.h if a.h is not None else 3)
    else:
        params = kgw.KGWParams(gamma=a.gamma, delta=a.delta, h=a.h if a.h is not None else 1)
    k = generate_key(params, key_id=a.key_id)
    save_key(k, a.out)
    print(json.dumps(k.to_json(include_secret=False), indent=2))
    return 0


def _fmt_p(p: float) -> str:
    return f"{p:.3e}" if p < 1e-3 else f"{p:.4f}"


def _model_path(a) -> str | None:
    if getattr(a, "model_gguf", None):
        return a.model_gguf
    if getattr(a, "ollama_model", None):
        from .ollama_models import resolve_gguf

        return str(resolve_gguf(a.ollama_model, a.ollama_models))
    return None


def _add_model_args(parser, required: bool) -> None:
    g = parser.add_mutually_exclusive_group(required=required)
    g.add_argument("--model-gguf", help="GGUF of the generating model (only the vocabulary is loaded)")
    g.add_argument("--ollama-model", metavar="NAME[:TAG]",
                   help="model name in a local Ollama store, e.g. qwen2.5:1.5b (reads its GGUF blob)")
    parser.add_argument("--ollama-models", metavar="DIR",
                        help="Ollama models directory (default: $OLLAMA_MODELS or ~/.ollama/models)")


def cmd_detect(a) -> int:
    key = load_key(a.key_file)
    if a.tokens:
        with open(a.tokens, encoding="utf-8") as f:
            data = json.load(f)
        toks = data["tokens"] if isinstance(data, dict) else data
        res = detect_tokens([int(t) for t in toks], key, z_threshold=a.z_threshold, min_scored=a.min_tokens)
    else:
        gguf = _model_path(a)
        if not gguf:
            print("error: --model-gguf or --ollama-model is required to tokenize text (or pass --tokens)",
                  file=sys.stderr)
            return 2
        from .tokenizer import GGUFModel, GGUFTokenizer

        wpath = a.weights_model or (gguf if a.weighted else None)
        if wpath and key.scheme != gumbel.SCHEME:
            print("note: model weighting applies to gumbel keys only; ignored", file=sys.stderr)
            wpath = None
        with GGUFTokenizer(gguf) as tok:
            wm = GGUFModel(wpath) if wpath else None
            try:
                res = detect_text(_read_text(a.text), key, tok, weights_model=wm,
                                  z_threshold=a.z_threshold, min_scored=a.min_tokens)
            finally:
                if wm:
                    wm.close()
    if a.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(f"verdict:          {res.verdict.upper()}")
        print(f"                  {res.message}")
        print(f"z-score:          {res.z_score:.3f}  (threshold {res.z_threshold:g})")
        if res.scheme == gumbel.SCHEME:
            print(f"p-value:          {_fmt_p(res.p_value)}")
        else:
            print(f"p-value:          {_fmt_p(res.p_value)}  (exact binomial {_fmt_p(res.p_value_exact)})")
        print(f"false-pos. rate:  {_fmt_p(res.false_positive_rate)} at z >= {res.z_threshold:g}")
        if res.scheme == gumbel.SCHEME:
            print(f"tokens:           {res.n_tokens} total, {res.n_scored} scored"
                  + (f", weighted by {res.weighted_by}" if res.weighted_by else ", unweighted"))
            print(f"key:              {res.key_id} ({res.scheme} v{res.version}, alpha={key.params.alpha}, h={key.params.h})")
        else:
            print(f"tokens:           {res.n_tokens} total, {res.n_scored} scored, {res.n_green} green "
                  f"({100 * res.green_fraction:.1f}%, expected {100 * key.params.gamma:.0f}% without watermark)")
            print(f"key:              {res.key_id} ({res.scheme} v{res.version}, gamma={key.params.gamma}, "
                  f"delta={key.params.delta}, h={key.params.h})")
    return 0


def cmd_tokenize(a) -> int:
    from .tokenizer import GGUFTokenizer

    with GGUFTokenizer(_model_path(a)) as tok:
        print(json.dumps({"tokens": tok.tokenize(_read_text(a.text))}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="stratum-mark", description="Text watermark detection for llama.cpp / GGUF models")
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen", help="create a new watermark key file")
    k.add_argument("--out", required=True)
    k.add_argument("--key-id")
    k.add_argument("--scheme", choices=["gumbel", "kgw"], default="gumbel",
                   help="gumbel: distortion-free (default); kgw: green-list bias, also marks greedy decoding")
    k.add_argument("--alpha", type=float, default=0.1, help="gumbel: share of the second key (diversity)")
    k.add_argument("--gamma", type=float, default=0.25, help="kgw: green fraction")
    k.add_argument("--delta", type=float, default=2.0, help="kgw: logit bias")
    k.add_argument("--h", type=int, default=None, help="context width (default 3 for gumbel, 1 for kgw)")
    k.set_defaults(fn=cmd_keygen)

    d = sub.add_parser("detect", help="detect a watermark in text")
    d.add_argument("--key-file", required=True)
    _add_model_args(d, required=False)
    src = d.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="text file, or - for stdin")
    src.add_argument("--tokens", help="JSON file with token ids (list or {\"tokens\": [...]})")
    wg = d.add_mutually_exclusive_group()
    wg.add_argument("--weighted", action="store_true",
                    help="gumbel: weight tokens by the probabilities of the --model-gguf / --ollama-model itself "
                         "(loads the full model on the CPU; stronger detection)")
    wg.add_argument("--weights-model", metavar="GGUF",
                    help="gumbel: weight with this model instead (same tokenizer, e.g. a smaller model of the family)")
    d.add_argument("--z-threshold", type=float, default=kgw.DEFAULT_Z_THRESHOLD)
    d.add_argument("--min-tokens", type=int, default=kgw.MIN_SCORED_TOKENS)
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_detect)

    t = sub.add_parser("tokenize", help="tokenize text with a GGUF vocabulary")
    _add_model_args(t, required=True)
    t.add_argument("--text", required=True)
    t.set_defaults(fn=cmd_tokenize)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
