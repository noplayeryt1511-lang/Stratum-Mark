"""Repetition loops and stop behaviour: no watermark vs. old vs. current sampler.

Reads sm-generate JSONL outputs and prints, per file: how many answers ended by
themselves (end-of-generation token), how many contain a repetition loop (an
8-token sequence occurring 3 or more times), median length, and detection.

  sm-generate ... --no-watermark                 --out plain.jsonl
  sm-generate ... --bias-special --bias-repeats  --out old.jsonl    # sampler before 2026-12-13
  sm-generate ...                                --out new.jsonl
  python bench/repeat_loops.py --key-file k.json --model-gguf m.gguf plain.jsonl old.jsonl new.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics

from stratum_mark.detect import detect_text
from stratum_mark.keys import load_key
from stratum_mark.tokenizer import GGUFTokenizer


def max_ngram_repeats(tokens: list[int], n: int = 8) -> int:
    c = collections.Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return max(c.values()) if c else 0


def summarize(path: str, key, tok) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    det = [detect_text(r["text"], key, tok) for r in rows]
    return {
        "file": path.rsplit("/", 1)[-1],
        "n": len(rows),
        "stopped": sum(bool(r["eog"]) for r in rows),
        "loops": sum(max_ngram_repeats(r["tokens"]) >= 3 for r in rows),
        "median_len": statistics.median(r["n_gen"] for r in rows),
        "detected": sum(d.verdict == "watermarked" for d in det),
        "median_z": statistics.median(d.z_score for d in det),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model-gguf", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    key = load_key(a.key_file)
    print("| file | stopped by itself | repetition loops | median length | detected | median z |")
    print("|---|---|---|---|---|---|")
    with GGUFTokenizer(a.model_gguf) as tok:
        for f in a.files:
            s = summarize(f, key, tok)
            print(f"| {s['file']} | {s['stopped']}/{s['n']} | {s['loops']} | {s['median_len']:.0f} | "
                  f"{s['detected']}/{s['n']} | {s['median_z']:.2f} |")


if __name__ == "__main__":
    main()
