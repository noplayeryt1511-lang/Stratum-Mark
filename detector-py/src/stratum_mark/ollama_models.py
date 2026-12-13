"""Find the GGUF file of a model in a local Ollama model store.

Ollama keeps a manifest per model name and stores the weights as content
addressed blobs. Detection only needs the model's vocabulary, which is the
first GGUF blob the manifest names. Nothing here talks to a running Ollama:
only files under the models directory are read.

Layout (Ollama 0.40, older stores still use the first form):
    <models>/manifests/<host>/<namespace>/<model>/<tag>
    <models>/manifests-v2/<host>/<namespace>/<model>/<tag>
    <models>/blobs/sha256-<hex>
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

MEDIA_TYPE_MODEL = "application/vnd.ollama.image.model"
DEFAULT_HOST = "registry.ollama.ai"
V2_HOST = "ollama.com"
DEFAULT_NAMESPACE = "library"
DEFAULT_TAG = "latest"
GGUF_MAGIC = b"GGUF"


@dataclass(frozen=True)
class ModelName:
    host: str
    namespace: str
    model: str
    tag: str

    def __str__(self) -> str:
        return f"{self.host}/{self.namespace}/{self.model}:{self.tag}"


def parse_name(name: str) -> ModelName:
    """Parse ``[host/][namespace/]model[:tag]`` the way Ollama fills defaults."""
    s = name.strip()
    if not s:
        raise ValueError("empty Ollama model name")
    tag = DEFAULT_TAG
    last = s.rsplit("/", 1)[-1]
    if ":" in last:
        s, tag = s.rsplit(":", 1)
        if not tag:
            raise ValueError(f"invalid Ollama model name: {name!r}")
    parts = s.split("/")
    if any(not p or p in (".", "..") for p in parts) or len(parts) > 3:
        raise ValueError(f"invalid Ollama model name: {name!r}")
    if len(parts) == 1:
        host, ns, model = DEFAULT_HOST, DEFAULT_NAMESPACE, parts[0]
    elif len(parts) == 2:
        host, (ns, model) = DEFAULT_HOST, parts
    else:
        host, ns, model = parts
    if tag in (".", "..") or "/" in tag or "\\" in tag:
        raise ValueError(f"invalid Ollama model name: {name!r}")
    return ModelName(host, ns, model, tag)


def default_models_dirs() -> list[Path]:
    """Directories Ollama uses for its store, most specific first."""
    env = os.environ.get("OLLAMA_MODELS")
    if env:
        return [Path(env).expanduser()]
    dirs = [Path.home() / ".ollama" / "models"]
    for extra in ("/usr/share/ollama/.ollama/models", "/var/lib/ollama/models", "/root/.ollama/models"):
        p = Path(extra)
        if p not in dirs:
            dirs.append(p)
    return dirs


def _is_public(host: str) -> bool:
    return host.lower() in (DEFAULT_HOST, V2_HOST)


def _manifest_candidates(root: Path, n: ModelName) -> list[Path]:
    rel = [n.namespace, n.model, n.tag]
    v2_host = V2_HOST if _is_public(n.host) else n.host
    cands = [root.joinpath("manifests-v2", v2_host.replace(":", "%3A"), *rel)]
    hosts = [n.host]
    if _is_public(n.host):
        hosts = [DEFAULT_HOST, V2_HOST]
    cands += [root.joinpath("manifests", h, *rel) for h in hosts]
    return cands


def _blob_path(root: Path, digest: str) -> Path:
    d = digest.strip().lower()
    for prefix in ("sha256:", "sha256-"):
        if d.startswith(prefix):
            hexpart = d[len(prefix):]
            break
    else:
        raise ValueError(f"unsupported blob digest: {digest!r}")
    if len(hexpart) != 64 or any(c not in "0123456789abcdef" for c in hexpart):
        raise ValueError(f"unsupported blob digest: {digest!r}")
    return root / "blobs" / f"sha256-{hexpart}"


def _model_digests(manifest: dict) -> list[str]:
    """Digests of model layers; looks into nested manifest lists as well."""
    out = [l.get("digest", "") for l in manifest.get("layers") or [] if l.get("mediaType") == MEDIA_TYPE_MODEL]
    for sub in manifest.get("manifests") or []:
        if isinstance(sub, dict):
            out += _model_digests(sub)
    return [d for d in out if d]


def _is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == GGUF_MAGIC
    except OSError:
        return False


def resolve_gguf(name: str, models_dir: str | os.PathLike | None = None) -> Path:
    """Return the path of the GGUF blob behind an Ollama model name.

    Raises FileNotFoundError with the places it looked when the model is not
    in the store, and ValueError when the manifest names no GGUF weights.
    """
    n = parse_name(name)
    roots = [Path(models_dir).expanduser()] if models_dir else default_models_dirs()
    looked: list[str] = []
    for root in roots:
        for mpath in _manifest_candidates(root, n):
            looked.append(str(mpath))
            if not mpath.is_file():
                continue
            with open(mpath, encoding="utf-8") as f:
                manifest = json.load(f)
            digests = _model_digests(manifest)
            if not digests:
                raise ValueError(f"{name}: the Ollama manifest names no model weights ({mpath})")
            for d in digests:
                blob = _blob_path(root, d)
                if _is_gguf(blob):
                    return blob
            raise ValueError(f"{name}: no GGUF blob found for this model (weights in another format, "
                             f"or blobs missing under {root / 'blobs'})")
    hint = "set OLLAMA_MODELS or pass --ollama-models" if not models_dir else "check --ollama-models"
    raise FileNotFoundError(f"Ollama model {name} ({n}) not found; {hint}. Looked at: " + ", ".join(looked))
