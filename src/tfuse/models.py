"""Core exception types and immutable data models for TokenFuse."""

from __future__ import annotations

from dataclasses import dataclass, field


class TokenFuseError(Exception):
    """Base error raised by TokenFuse circuit breakers."""


class BudgetExceededError(TokenFuseError):
    """Raised when a tenant exceeds its daily or monthly USD spend limit."""


class EmergencyStopError(TokenFuseError):
    """Raised when the global emergency kill-switch is tripped."""


class LoopDetectedError(TokenFuseError):
    """Raised when an agent repeats identical prompts or tool calls beyond max_repeat_calls."""


class RateLimitExceededError(TokenFuseError):
    """Raised when a tenant exceeds its tokens-per-minute (TPM) sliding-window limit."""


@dataclass(frozen=True)
class ModelPrice:
    """USD cost per 1 million input/output tokens."""

    model: str
    provider: str
    input_per_1m_usd: float
    output_per_1m_usd: float


@dataclass(frozen=True)
class UsageEvent:
    """Single LLM call spend & token usage record."""

    timestamp_utc: str
    tenant_id: str
    feature_tag: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    prompt_hash: str
    prompt_preview: str = ""
    latency_ms: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BreakerConfig:
    """Configuration for TokenFuse's 4 hard in-process circuit breakers."""

    max_usd_per_tenant_day: float | None = None
    max_usd_per_tenant_month: float | None = None
    max_global_usd_day: float | None = None
    emergency_stop: bool = False
    max_repeat_calls: int | None = 3
    repeat_window_size: int = 12
    max_tokens_per_minute: int | None = None
    default_tenant_id: str = "default"
    default_feature_tag: str = "general"
