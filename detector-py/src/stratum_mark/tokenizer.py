"""GGUF tokenizer via libllama (vocab_only load), through libstratum_mark_llama's smt_* shim.

The detector must tokenize exactly like the generating llama.cpp build, so we use
libllama itself instead of re-implementing pre-tokenizers in Python.
Library lookup: $STRATUM_MARK_LLAMA_LIB, then build/ next to the repo checkout.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys

_LIBNAMES = {"linux": "libstratum_mark_llama.so", "darwin": "libstratum_mark_llama.dylib", "win32": "stratum_mark_llama.dll"}


def _find_lib() -> str:
    env = os.environ.get("STRATUM_MARK_LLAMA_LIB")
    if env:
        return env
    name = _LIBNAMES.get(sys.platform, "libstratum_mark_llama.so")
    here = pathlib.Path(__file__).resolve()
    for root in [here.parents[i] for i in range(2, min(6, len(here.parents)))]:
        for cand in (root / "build" / "llama-sampler" / name, root / "build" / "bin" / name, root / "lib" / name):
            if cand.exists():
                return str(cand)
    raise FileNotFoundError(
        f"{name} not found. Build it (cmake -S . -B build && cmake --build build --target stratum_mark_llama) "
        "or set STRATUM_MARK_LLAMA_LIB."
    )


_lib = None


def _load():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(_find_lib())
        lib.smt_vocab_load.restype = ctypes.c_void_p
        lib.smt_vocab_load.argtypes = [ctypes.c_char_p]
        lib.smt_vocab_free.argtypes = [ctypes.c_void_p]
        lib.smt_vocab_n_tokens.restype = ctypes.c_int32
        lib.smt_vocab_n_tokens.argtypes = [ctypes.c_void_p]
        lib.smt_tokenize.restype = ctypes.c_int32
        lib.smt_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
                                     ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool]
        lib.smt_detokenize.restype = ctypes.c_int32
        lib.smt_detokenize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
                                       ctypes.c_char_p, ctypes.c_int32, ctypes.c_bool, ctypes.c_bool]
        lib.smt_meta.restype = ctypes.c_int32
        lib.smt_meta.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        if hasattr(lib, "smt_lm_load"):
            lib.smt_lm_load.restype = ctypes.c_void_p
            lib.smt_lm_load.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
            lib.smt_lm_free.argtypes = [ctypes.c_void_p]
            lib.smt_lm_token_probs.restype = ctypes.c_int32
            lib.smt_lm_token_probs.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
                                               ctypes.POINTER(ctypes.c_float)]
        _lib = lib
    return _lib


class GGUFTokenizer:
    def __init__(self, gguf_path: str):
        self._lib = _load()
        self.path = gguf_path
        if not os.path.exists(gguf_path):
            raise FileNotFoundError(gguf_path)
        self._h = self._lib.smt_vocab_load(os.fsencode(gguf_path))
        if not self._h:
            raise RuntimeError(f"failed to load vocabulary from {gguf_path}")

    def close(self):
        if self._h:
            self._lib.smt_vocab_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def n_vocab(self) -> int:
        return self._lib.smt_vocab_n_tokens(self._h)

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        cap = len(raw) + 16
        buf = (ctypes.c_int32 * cap)()
        n = self._lib.smt_tokenize(self._h, raw, len(raw), buf, cap, add_special, parse_special)
        if n < 0:
            cap = -n
            buf = (ctypes.c_int32 * cap)()
            n = self._lib.smt_tokenize(self._h, raw, len(raw), buf, cap, add_special, parse_special)
        return list(buf[:n])

    def detokenize(self, tokens: list[int]) -> str:
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        cap = len(tokens) * 16 + 16
        buf = ctypes.create_string_buffer(cap)
        n = self._lib.smt_detokenize(self._h, arr, len(tokens), buf, cap, False, False)
        if n < 0:
            cap = -n
            buf = ctypes.create_string_buffer(cap)
            n = self._lib.smt_detokenize(self._h, arr, len(tokens), buf, cap, False, False)
        return buf.raw[:n].decode("utf-8", errors="replace")

    def meta(self, key: str) -> str | None:
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.smt_meta(self._h, key.encode(), buf, 1024)
        return buf.value.decode("utf-8", errors="replace") if n >= 0 else None


class GGUFModel:
    """Full CPU load of a GGUF model, for per-token probabilities (weighted gumbel detection).

    Use the generating model, or a smaller one with the same tokenizer. The text is scored
    without its prompt (the detector does not have it), conditioned on BOS only."""

    def __init__(self, gguf_path: str, n_ctx: int = 2048, n_threads: int = 0):
        self._lib = _load()
        if not hasattr(self._lib, "smt_lm_load"):
            raise RuntimeError("libstratum_mark_llama is too old for model weighting; rebuild it")
        if not os.path.exists(gguf_path):
            raise FileNotFoundError(gguf_path)
        self.path = gguf_path
        self._h = self._lib.smt_lm_load(os.fsencode(gguf_path), n_ctx, n_threads)
        if not self._h:
            raise RuntimeError(f"failed to load model {gguf_path}")

    def token_probs(self, tokens: list[int]) -> list[float]:
        n = len(tokens)
        arr = (ctypes.c_int32 * max(n, 1))(*tokens)
        out = (ctypes.c_float * max(n, 1))()
        if self._lib.smt_lm_token_probs(self._h, arr, n, out) < 0:
            raise RuntimeError("model evaluation failed")
        return list(out[:n])

    def close(self):
        if self._h:
            self._lib.smt_lm_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
