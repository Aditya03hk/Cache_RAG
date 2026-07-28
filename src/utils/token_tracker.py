"""Token and cost tracking utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import tiktoken


@dataclass
class TokenUsage:
    """Tracks token usage per request."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class SessionMetrics:
    """Aggregate session metrics."""
    total_queries: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    avg_confidence: float = 0.0
    queries_by_route: dict = field(default_factory=lambda: {"retrieval": 0, "code": 0, "conversational": 0, "web_search": 0})
    latency_history: list = field(default_factory=list)

    def add_query(self, result: dict[str, Any], latency_ms: float) -> None:
        """Record a query result."""
        self.total_queries += 1
        self.total_latency_ms += latency_ms
        self.latency_history.append(latency_ms)

        if result.get("from_cache"):
            self.cache_hits += 1
        else:
            self.cache_misses += 1

        # Track route
        route = result.get("route", "retrieval")
        if route in self.queries_by_route:
            self.queries_by_route[route] += 1

        # Running average confidence
        conf = result.get("confidence", 0.5)
        self.avg_confidence = (
            (self.avg_confidence * (self.total_queries - 1) + conf) / self.total_queries
        )

    def add_tokens(self, usage: TokenUsage) -> None:
        """Track token usage."""
        self.total_tokens += usage.total_tokens
        self.total_cost_usd += usage.estimated_cost_usd

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total_queries if self.total_queries else 0

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "total_tokens": self.total_tokens,
            "total_cost_usd": f"${self.total_cost_usd:.4f}",
            "avg_latency_ms": f"{self.avg_latency_ms:.0f}ms",
            "cache_hit_rate": f"{self.cache_hit_rate:.0%}",
            "avg_confidence": f"{self.avg_confidence:.1%}",
            "queries_by_route": self.queries_by_route,
        }


# Pricing per 1M tokens (GPT-4o as of 2024)
PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
}


def estimate_tokens(text: str, model: str = "gpt-4o") -> int:
    """Estimate token count for a text string."""
    try:
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        # Rough approximation: ~4 chars per token
        return len(text) // 4


def estimate_cost(prompt_tokens: int, completion_tokens: int, model: str = "gpt-4o") -> float:
    """Estimate cost in USD."""
    prices = PRICING.get(model, PRICING["gpt-4o"])
    cost = (prompt_tokens * prices["input"] + completion_tokens * prices["output"]) / 1_000_000
    return cost
