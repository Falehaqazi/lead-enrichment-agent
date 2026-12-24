"""Token accounting and rough API cost per domain."""

from __future__ import annotations

import os

from .models import Usage

# USD per 1M tokens (input, output). Public list prices; edit or override via env.
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
}


def price_for(model: str) -> tuple[float, float] | None:
    env_in, env_out = os.getenv("LLM_PRICE_INPUT_PER_M"), os.getenv("LLM_PRICE_OUTPUT_PER_M")
    if env_in and env_out:
        try:
            return float(env_in), float(env_out)
        except ValueError:
            pass
    return PRICES_PER_MILLION.get(model)


def add_usage(usage: Usage, model: str, prompt_tokens: int, completion_tokens: int) -> None:
    usage.llm_calls += 1
    usage.prompt_tokens += prompt_tokens
    usage.completion_tokens += completion_tokens
    usage.total_tokens += prompt_tokens + completion_tokens
    prices = price_for(model)
    if prices:
        cost = (prompt_tokens * prices[0] + completion_tokens * prices[1]) / 1_000_000
        usage.estimated_cost_usd = round(usage.estimated_cost_usd + cost, 6)
