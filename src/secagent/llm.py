"""Model calls: one place for the client, token prices and per-call accounting.

The API key is read from MODEL_API_KEY in the environment (or from the .env file
named by ENV_FILE) and is never printed or written anywhere.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

import anthropic
from dotenv import dotenv_values

from secagent import data

# USD per million tokens (input, output) at list price. Haiku 5.5 doubles both above
# 100K prompt tokens.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, 2.0)}

_client = None
_lock = threading.Lock()


def api_key() -> str:
    key = os.environ.get("MODEL_API_KEY")
    for env in (os.environ.get("ENV_FILE"), data.REPO / ".env", data.BENCH / ".env"):
        if key:
            break
        if env:
            key = dotenv_values(env).get("MODEL_API_KEY")
    if not key:
        raise RuntimeError("Set MODEL_API_KEY (or ENV_FILE pointing to a .env with it)")
    return key


def client() -> anthropic.Anthropic:
    global _client
    with _lock:
        if _client is None:
            _client = anthropic.Anthropic(api_key=api_key(), max_retries=6, timeout=300)
    return _client


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES[model]
    if model in LONG_PROMPT and input_tokens > LONG_PROMPT[model][0]:
        m = LONG_PROMPT[model][1]
        pin, pout = pin * m, pout * m
    return (input_tokens * pin + output_tokens * pout) / 1e6


@dataclass
class Meter:
    """Tokens, dollars and time across the calls for one question."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    dollars: float = 0.0
    seconds: float = 0.0
    stop_reasons: list[str] = field(default_factory=list)


def create(meter: Meter, *, model: str, effort: str, max_tokens: int = 8000, **kw):
    t = time.time()
    r = client().messages.create(
        model=model,
        max_tokens=max_tokens,
        output_config={"effort": effort, **kw.pop("output_config", {})},
        **kw,
    )
    meter.seconds += time.time() - t
    meter.calls += 1
    meter.input_tokens += r.usage.input_tokens
    meter.output_tokens += r.usage.output_tokens
    meter.dollars += cost(model, r.usage.input_tokens, r.usage.output_tokens)
    meter.stop_reasons.append(r.stop_reason)
    return r


def text_of(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text")
