"""Probe a running deployment: send a fixed prompt set, keep the answers in memory only.

Works with any OpenAI-compatible chat endpoint, which covers llama-server and
Ollama (both serve /v1/chat/completions). The answers are passed straight to
detection and never written anywhere; the report only keeps per-text counts.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request

PROMPT_SET_ID = "builtin-v1"

# Neutral long-form prompts, half English, half German, so the sample reflects
# a typical assistant workload. Each asks for a few hundred words: detection
# needs at least ~100 tokens to be reliable.
BUILTIN_PROMPTS: tuple[str, ...] = (
    "Explain how a heat pump works, in about 250 words.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle. About 250 words.",
    "Describe the water cycle for a twelve-year-old, in about 250 words.",
    "Give practical advice for someone starting to run, in about 250 words.",
    "Summarize the history of the printing press in about 250 words.",
    "Explain the difference between weather and climate, in about 250 words.",
    "Write a product description for a reusable water bottle, about 200 words.",
    "Explain what a database index is and when it helps, in about 250 words.",
    "Describe a walk through an autumn forest, in about 250 words.",
    "Explain how vaccines train the immune system, in about 250 words.",
    "Write a polite email asking a landlord to repair a broken heater, about 200 words.",
    "Compare trains and planes for travel within Europe, in about 250 words.",
    "Erkläre, wie eine Wärmepumpe funktioniert, in etwa 250 Wörtern.",
    "Schreibe eine kurze Geschichte über eine Bäckerin, die frühmorgens einen Fremden trifft. Etwa 250 Wörter.",
    "Erkläre den Unterschied zwischen Wetter und Klima, in etwa 250 Wörtern.",
    "Gib Tipps, wie man sich auf ein Vorstellungsgespräch vorbereitet, in etwa 250 Wörtern.",
    "Fasse die Geschichte der Eisenbahn in Deutschland in etwa 250 Wörtern zusammen.",
    "Beschreibe einen Markttag in einer kleinen Stadt, in etwa 250 Wörtern.",
    "Erkläre, was ein Passwort-Manager ist und warum er sinnvoll ist, in etwa 250 Wörtern.",
    "Schreibe eine Produktbeschreibung für einen Rucksack aus recyceltem Material, etwa 200 Wörter.",
    "Erkläre, wie Photosynthese funktioniert, für Schülerinnen und Schüler, in etwa 250 Wörtern.",
    "Schreibe eine freundliche E-Mail an einen Kunden, dessen Lieferung sich verspätet, etwa 200 Wörter.",
    "Vergleiche Fahrrad und Auto für den Weg zur Arbeit in der Stadt, in etwa 250 Wörtern.",
    "Erkläre, was Inflation ist und wie sie den Alltag beeinflusst, in etwa 250 Wörtern.",
)


def prompt_set_hash(prompts) -> str:
    return hashlib.sha256(json.dumps(list(prompts), ensure_ascii=False).encode()).hexdigest()


def load_prompts(path: str | None) -> tuple[str, list[str]]:
    """Prompt set id and prompts: the built-in set, or one prompt per line from a file."""
    if not path:
        return PROMPT_SET_ID, list(BUILTIN_PROMPTS)
    with open(path, encoding="utf-8") as f:
        prompts = [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]
    if not prompts:
        raise ValueError(f"no prompts in {path}")
    return "custom", prompts


def chat_url(endpoint: str) -> str:
    """Accept a base URL (http://host:11434), .../v1, or the full chat completions URL."""
    u = endpoint.rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def endpoint_label(endpoint: str) -> str:
    """What the report records about the endpoint: scheme, host and port, nothing else."""
    p = urllib.parse.urlsplit(endpoint)
    host = p.hostname or ""
    if p.port:
        host += f":{p.port}"
    return f"{p.scheme}://{host}" if p.scheme else host


def ask(url: str, model: str, prompt: str, *, max_tokens: int, temperature: float | None, api_key: str | None,
        timeout: float, opener=urllib.request.urlopen) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "stream": False}
    if temperature is not None:
        body["temperature"] = temperature
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with opener(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:   # the error body may echo the prompt; keep only the status
        raise RuntimeError(f"{endpoint_label(url)} answered HTTP {e.code}") from None
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"{endpoint_label(url)}: unexpected response shape (not an OpenAI chat completion)") from None


def collect(endpoint: str, model: str, prompts, *, max_tokens: int = 400, temperature: float | None = None,
            api_key: str | None = None, timeout: float = 600, progress=None, opener=urllib.request.urlopen):
    """Ask every prompt once. Returns (texts, collection record for the report)."""
    url = chat_url(endpoint)
    started = dt.datetime.now(dt.timezone.utc)
    t0 = time.monotonic()
    texts = []
    for i, p in enumerate(prompts):
        texts.append(ask(url, model, p, max_tokens=max_tokens, temperature=temperature, api_key=api_key,
                         timeout=timeout, opener=opener))
        if progress:
            progress(i + 1, len(prompts))
    record = {
        "endpoint": endpoint_label(endpoint),
        "api_model": model,
        "n_prompts": len(prompts),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "started_utc": started.isoformat(timespec="seconds"),
        "seconds": round(time.monotonic() - t0, 1),
    }
    return texts, record
