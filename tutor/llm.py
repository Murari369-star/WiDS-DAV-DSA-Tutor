"""A thin wrapper around any OpenAI-compatible chat API.

Every LLM call in this project goes through `chat()`. Keeping it in one place means
that later we can log cost/latency, cache answers or swap providers in one line.
"""
from __future__ import annotations

import time

from tutor import config

_client = None

# Give up on a single request after this many seconds (then chat() may retry).
REQUEST_TIMEOUT_SECONDS = 60.0


def get_client():
    """Create the API client once and reuse it."""
    global _client
    if _client is None:
        from openai import OpenAI

        if not config.LLM_API_KEY and "localhost" not in config.LLM_BASE_URL:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in "
                "(see setup/setup_guide.md)."
            )
        # timeout: the library's default is 10 minutes per attempt, so a busy server looked "stuck".
        # max_retries=0: the library would also retry silently on its own; chat() does the
        # retrying instead, with backoff and a visible message, so there's only one retry loop.
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY or "ollama",
                         timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
    return _client


# Task 0, Level 3: one small record per API call (model, latency, tokens).
# Week 4 reports cost and speed per question, and they are read from here.
LOG: list[dict] = []

# First wait before a retry, in seconds; it doubles each attempt (5s, 10s, 20s...).
BACKOFF_SECONDS = 5.0

# Token budget used when a thinking model ran out of tokens before writing any answer.
MIN_THINKING_TOKENS = 1024


def _is_retryable(err: Exception) -> bool:
    """Retry only errors that waiting can fix: rate limits, timeouts, dropped
    connections and server-side (5xx) errors. A wrong key (401) or an unknown
    model (404) will fail the same way every time, so we fail fast on those."""
    try:
        import openai
    except ImportError:
        return False
    return isinstance(err, (openai.RateLimitError, openai.APITimeoutError,
                            openai.APIConnectionError, openai.InternalServerError))


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.0,
         max_tokens: int = 800, retries: int = 3, _grown: bool = False) -> str:
    """Send a list of chat messages and return the assistant's reply as a string.

    messages: e.g. [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
    retries:  total attempts for temporary errors, waiting 5s, 10s, 20s... in between
              (exponential backoff). The error is re-raised after the last attempt.
    """
    model = model or config.LLM_MODEL
    if not model:
        raise RuntimeError("LLM_MODEL is not set in your .env")
    client = get_client()

    extra = {}
    if config.LLM_REASONING_EFFORT:
        extra["reasoning_effort"] = config.LLM_REASONING_EFFORT

    attempts = max(1, retries)
    for attempt in range(attempts):
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens, **extra,
            )
        except Exception as err:  # noqa: BLE001
            if attempt == attempts - 1 or not _is_retryable(err):
                raise
            wait = BACKOFF_SECONDS * (2 ** attempt)
            print(f"[llm] {type(err).__name__}; retrying in {wait:.0f}s "
                  f"(attempt {attempt + 2}/{attempts})")
            time.sleep(wait)
            continue

        usage = getattr(response, "usage", None)
        LOG.append({
            "model": model,
            "seconds": time.perf_counter() - start,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "attempts": attempt + 1,
        })
        choice = response.choices[0]
        text = choice.message.content or ""

        # Thinking models spend part of max_tokens reasoning *before* they write the answer.
        # With a small limit (verify_setup's "pong" check uses 10) the budget can run out
        # mid-thought, giving an empty reply with finish_reason "length". Ask once more with
        # room to think, rather than silently returning "".
        if not text and getattr(choice, "finish_reason", None) == "length" and not _grown:
            bigger = max(max_tokens * 4, MIN_THINKING_TOKENS)
            print(f"[llm] empty reply: the {max_tokens}-token limit ran out while the model was "
                  f"thinking; retrying with {bigger}")
            return chat(messages, model=model, temperature=temperature,
                        max_tokens=bigger, retries=retries, _grown=True)
        return text


def summary() -> dict:
    """Print and return: number of calls, average latency and total tokens so far."""
    n = len(LOG)
    stats = {
        "calls": n,
        "avg_seconds": sum(r["seconds"] for r in LOG) / n if n else 0.0,
        "prompt_tokens": sum(r["prompt_tokens"] for r in LOG),
        "completion_tokens": sum(r["completion_tokens"] for r in LOG),
    }
    stats["total_tokens"] = stats["prompt_tokens"] + stats["completion_tokens"]
    print(f"{n} calls | avg {stats['avg_seconds']:.2f}s | "
          f"{stats['total_tokens']} tokens "
          f"({stats['prompt_tokens']} in, {stats['completion_tokens']} out)")
    return stats


def ask(question: str, system: str = "You are a helpful tutor for data structures and algorithms.") -> str:
    """Convenience: one question in, one answer out."""
    return chat([{"role": "system", "content": system}, {"role": "user", "content": question}])
