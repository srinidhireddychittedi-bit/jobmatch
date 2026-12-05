"""Estimated LLM cost from token counts.

Prices in USD per 1 million tokens, copied from https://console.groq.com/docs/models
on 2026-12-05. They change, so this is an estimate for tracking trends, not billing.
Unknown models (including local Ollama ones) cost 0.
"""

from jobmatch.llm.base import Usage

# model id -> (input $/1M tokens, output $/1M tokens)
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
}


def estimate_cost_usd(model: str, usage: Usage) -> float:
    input_price, output_price = PRICES_PER_MILLION.get(model, (0.0, 0.0))
    return (usage.input_tokens * input_price + usage.output_tokens * output_price) / 1_000_000
