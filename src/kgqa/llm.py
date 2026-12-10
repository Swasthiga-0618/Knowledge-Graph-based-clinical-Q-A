"""Provider-neutral LLM layer: structured (Pydantic) outputs from Gemini, Groq or Claude.

Callers pass `content` as a string or a list of strings / PDF Paths; each
provider converts these into its own request format.
"""
from __future__ import annotations

import base64
import re
import threading
import time
from datetime import datetime, timedelta
from functools import lru_cache, wraps
from pathlib import Path
from typing import Sequence, TypeVar, Union

from pydantic import BaseModel

from .config import settings

T = TypeVar("T", bound=BaseModel)
Content = Union[str, list[Union[str, Path]]]


class LLMRefusal(RuntimeError):
    """The model declined or was blocked by a safety filter."""


class QuotaExhausted(RuntimeError):
    """A daily (or otherwise non-transient) quota is used up -- retrying won't help today."""


class ModelUnavailable(RuntimeError):
    """This model id isn't available to this key (404 / not found / no free access)."""


# Models whose daily quota ran out (or that are unavailable) -> time (epoch s) until which they are
# skipped. Quota skips end at the next daily reset, so a long-running app recovers by itself.
_SKIP: dict[str, float] = {}
_SKIP_LOCK = threading.Lock()
UNAVAILABLE_RETRY_S = 6 * 3600

# The model that served the most recent successful call *in this thread*. Thread-local because
# the app answers with two pipelines in parallel (compare mode). Read it with last_model_used().
_local = threading.local()
last_model: str | None = None  # process-wide copy, kept for single-threaded scripts


def _singleton(fn):
    """Thread-safe lru_cache(maxsize=1) for API clients. With a plain lru_cache two threads
    starting at once (compare mode) could each build a client; the one not cached was then
    garbage-collected mid-request, closing its connection ("client has been closed")."""
    cached = lru_cache(maxsize=1)(fn)
    lock = threading.Lock()

    @wraps(fn)
    def get():
        with lock:
            return cached()
    get.cache_clear = cached.cache_clear
    return get


def last_model_used() -> str | None:
    return getattr(_local, "model", None)


def next_quota_reset(now: float | None = None) -> float:
    """Epoch time of the next Gemini free-tier reset (midnight Pacific) plus 5 minutes' margin."""
    from zoneinfo import ZoneInfo
    pt = ZoneInfo("America/Los_Angeles")
    t = datetime.fromtimestamp(now if now is not None else time.time(), pt)
    reset = (t + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    if t.hour == 0 and t.minute < 5:
        reset = t.replace(minute=5, second=0, microsecond=0)
    return reset.timestamp()


def _is_skipped(m: str) -> bool:
    with _SKIP_LOCK:
        until = _SKIP.get(m)
        if until is None:
            return False
        if time.time() >= until:
            del _SKIP[m]  # quota has reset (or retry window passed): try this model again
            return False
        return True


def _skip(m: str, err: Exception) -> None:
    until = next_quota_reset() if isinstance(err, QuotaExhausted) else time.time() + UNAVAILABLE_RETRY_S
    with _SKIP_LOCK:
        _SKIP[m] = until


def parse(*, system: str, content: Content, output: type[T], effort: str, max_tokens: int = 16000,
          model: str | Sequence[str] | None = None, provider: str | None = None) -> T:
    """Call an LLM and return a validated Pydantic object.

    effort:   "low" | "medium" | "high" -- mapped to each provider's reasoning control.
    provider: "gemini" | "groq" | "anthropic"; defaults to settings.provider (extraction).
    model:    one model id or a fallback chain; defaults to settings.models. When a
              model's daily quota is exhausted, the next model in the chain is used.
    """
    global last_model
    parts = [content] if isinstance(content, str) else list(content)
    provider = (provider or settings.provider).lower()
    chain = [model] if isinstance(model, str) else list(model or settings.models)
    call = {"anthropic": _anthropic_parse, "groq": _groq_parse}.get(provider, _gemini_parse)

    tried = []
    for m in chain:
        if _is_skipped(m):
            continue
        try:
            result = call(system, parts, output, effort, max_tokens, m)
            _local.model = last_model = m
            return result
        except (QuotaExhausted, ModelUnavailable) as e:
            _skip(m, e)
            tried.append(f"{m}: {e}")
            print(f"[llm] {m} unavailable ({type(e).__name__}); trying next model", flush=True)
    raise QuotaExhausted("All models in the chain are out of quota or unavailable:\n  "
                         + "\n  ".join(tried or [f"{m}: skipped earlier" for m in chain]))


# --------------------------------------------------------------------- Gemini
@_singleton
def _gemini_client():
    from google import genai
    from google.genai import types
    # Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment / .env.
    # SDK retries transient 5xx; 429s are handled in _gemini_generate so that a
    # per-DAY quota fails fast instead of burning time on hopeless retries.
    return genai.Client(http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=4, initial_delay=5, max_delay=60,
                                             http_status_codes=[500, 503, 504])))


def _gemini_generate(model: str, contents, config, max_wait_retries: int = 5):
    from google.genai import errors
    for attempt in range(max_wait_retries + 1):
        try:
            client = _gemini_client()  # hold a reference for the whole request
            return client.models.generate_content(model=model, contents=contents, config=config)
        except errors.ClientError as e:
            if e.code == 404:
                raise ModelUnavailable(f"model {model} not found for this key") from e
            if e.code != 429:
                raise
            msg = str(e)
            if "PerDay" in msg or "per day" in msg.lower():
                raise QuotaExhausted(f"daily free-tier quota for {model} is used up") from e
            if attempt == max_wait_retries:
                raise
            m = re.search(r"retry in ([\d.]+)s", msg)  # per-minute limit: wait as told
            wait = min(float(m.group(1)) + 1, 90) if m else 20 * (attempt + 1)
            print(f"[llm] {model}: per-minute rate limit, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)


def _gemini_parse(system: str, parts: list, output: type[T], effort: str, max_tokens: int, model: str) -> T:
    from google.genai import types

    contents = [
        types.Part.from_bytes(data=p.read_bytes(), mime_type="application/pdf") if isinstance(p, Path) else p
        for p in parts
    ]
    resp = _gemini_generate(model, contents, types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_schema=output,
        max_output_tokens=max_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=effort),
    ))
    cand = resp.candidates[0] if resp.candidates else None
    reason = getattr(getattr(cand, "finish_reason", None), "name", None)
    if cand is None or reason in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}:
        block = getattr(resp.prompt_feedback, "block_reason", None) if resp.prompt_feedback else None
        raise LLMRefusal(f"Gemini blocked the response ({reason or block})")
    if reason == "MAX_TOKENS":
        raise RuntimeError("Output truncated (MAX_TOKENS); raise max_tokens for this call.")
    if isinstance(resp.parsed, output):
        return resp.parsed
    return output.model_validate_json(resp.text)


# ----------------------------------------------------------------------- Groq
@_singleton
def _groq_client():
    from groq import Groq
    # Reads GROQ_API_KEY. The SDK retries 429s (honouring retry-after) and 5xx.
    return Groq(max_retries=5)


def _strict_schema(schema: dict) -> dict:
    """Make a Pydantic JSON schema valid for strict structured outputs:
    every object closes (additionalProperties: false) and lists all keys as required."""
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        return node
    return walk(schema)


def _groq_parse(system: str, parts: list, output: type[T], effort: str, max_tokens: int, model: str) -> T:
    import groq

    if any(isinstance(p, Path) for p in parts):
        raise ValueError("Groq models can't read PDFs; use Gemini (or Claude) for extraction.")
    # Strict json_schema is supported on Groq's gpt-oss models; others get best-effort JSON mode.
    strict = model.startswith("openai/gpt-oss")
    kwargs = {}
    if strict:
        kwargs["reasoning_effort"] = effort
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {
            "name": output.__name__, "schema": _strict_schema(output.model_json_schema()), "strict": True}}
    else:
        import json
        kwargs["response_format"] = {"type": "json_object"}
        system += ("\n\nRespond with ONLY a JSON object matching this JSON schema:\n"
                   + json.dumps(output.model_json_schema()))
    try:
        resp = _groq_client().chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": "\n\n".join(parts)}],
            max_completion_tokens=max_tokens,
            **kwargs,
        )
    except groq.RateLimitError as e:
        msg = str(e).lower()
        if "per day" in msg or "(rpd)" in msg or "(tpd)" in msg:
            raise QuotaExhausted(f"Daily Groq quota for {model} is used up: {e}") from e
        raise
    choice = resp.choices[0]
    if choice.finish_reason == "length":
        raise RuntimeError("Output truncated (length); raise max_tokens for this call.")
    return output.model_validate_json(choice.message.content or "")


# ------------------------------------------------------------------ Anthropic
@_singleton
def _anthropic_client():
    import anthropic
    return anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile


def _anthropic_parse(system: str, parts: list, output: type[T], effort: str, max_tokens: int, model: str) -> T:
    blocks = []
    for p in parts:
        if isinstance(p, Path):
            blocks.append({"type": "document", "title": p.name, "source": {
                "type": "base64", "media_type": "application/pdf",
                "data": base64.standard_b64encode(p.read_bytes()).decode("ascii")}})
        else:
            blocks.append({"type": "text", "text": p})
    resp = _anthropic_client().beta.messages.parse(
        model=model,
        max_tokens=max_tokens,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # retry on a fallback model if a safety classifier declines
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": blocks}],
        output_config={"effort": effort},
        output_format=output,
    )
    if resp.stop_reason == "refusal":
        raise LLMRefusal(f"Model declined: {getattr(resp.stop_details, 'category', None)}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Output truncated (max_tokens); raise max_tokens for this call.")
    if resp.parsed_output is None:
        raise RuntimeError("No structured output returned.")
    return resp.parsed_output
