"""In-process guards around LLM calls."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from time import monotonic

from tfuse.ledger import SpendLedger
from tfuse.models import (
    BreakerConfig,
    BudgetExceededError,
    EmergencyStopError,
    LoopDetectedError,
    RateLimitExceededError,
    UsageEvent,
)
from tfuse.pricing import PricingCatalog


def compute_prompt_hash(model: str, payload: object) -> str:
    canonical = json.dumps(
        {"model": model, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class _RepeatWindow:
    history: deque[str] = field(default_factory=deque)
    counts: Counter[str] = field(default_factory=Counter)

    def append(self, prompt_hash: str, size: int) -> None:
        if len(self.history) == size:
            oldest = self.history.popleft()
            self.counts[oldest] -= 1
            if self.counts[oldest] == 0:
                del self.counts[oldest]
        self.history.append(prompt_hash)
        self.counts[prompt_hash] += 1


@dataclass(slots=True)
class _TokenUse:
    time: float
    tokens: int
    pending_hash: str | None = None


@dataclass(slots=True)
class _TokenWindow:
    history: deque[_TokenUse] = field(default_factory=deque)
    pending: dict[str, deque[_TokenUse]] = field(default_factory=dict)
    total: int = 0

    def expire(self, now: float) -> None:
        cutoff = now - 60.0
        while self.history and self.history[0].time <= cutoff:
            oldest = self.history.popleft()
            self.total -= oldest.tokens
            if oldest.pending_hash is not None:
                self._take_pending(oldest.pending_hash)

    def _take_pending(self, prompt_hash: str) -> _TokenUse | None:
        queue = self.pending.get(prompt_hash)
        if queue is None:
            return None
        use = queue.popleft()
        if not queue:
            del self.pending[prompt_hash]
        return use

    def reserve(self, now: float, prompt_hash: str, tokens: int) -> None:
        use = _TokenUse(now, tokens, prompt_hash)
        self.history.append(use)
        self.pending.setdefault(prompt_hash, deque()).append(use)
        self.total += tokens

    def complete(self, now: float, prompt_hash: str, tokens: int) -> None:
        self.expire(now)
        reservation = self._take_pending(prompt_hash)
        if reservation is not None:
            self.total -= reservation.tokens
            reservation.tokens = 0
            reservation.pending_hash = None
        if tokens:
            self.history.append(_TokenUse(now, tokens))
            self.total += tokens


class CircuitBreakerEngine:
    """Check limits before dispatch and reconcile token estimates on completion."""

    def __init__(
        self, config: BreakerConfig, ledger: SpendLedger, pricing: PricingCatalog | None = None
    ) -> None:
        if config.max_repeat_calls is not None:
            if config.max_repeat_calls <= 0:
                raise ValueError("max_repeat_calls must be positive when set")
            if config.repeat_window_size < config.max_repeat_calls:
                raise ValueError("repeat_window_size must be at least max_repeat_calls")
        self._config = config
        self._ledger = ledger
        self._pricing = PricingCatalog() if pricing is None else pricing
        self._emergency_stop = config.emergency_stop
        self._lock = Lock()
        self._repeats: dict[str, _RepeatWindow] = {}
        self._tokens: dict[str, _TokenWindow] = {}

    def set_emergency_stop(self, active: bool) -> None:
        with self._lock:
            self._emergency_stop = active

    def _check_spend(self, tenant_id: str) -> None:
        config = self._config
        now = datetime.now(UTC)
        if (
            config.max_global_usd_day is not None
            and self._ledger.global_spend_today_usd(now) >= config.max_global_usd_day
        ):
            raise EmergencyStopError("Global daily spend limit reached")
        if (
            config.max_usd_per_tenant_day is not None
            and self._ledger.tenant_spend_today_usd(tenant_id, now) >= config.max_usd_per_tenant_day
        ):
            raise BudgetExceededError(f"Daily spend limit reached for tenant {tenant_id!r}")
        if (
            config.max_usd_per_tenant_month is not None
            and self._ledger.tenant_spend_month_usd(tenant_id, now)
            >= config.max_usd_per_tenant_month
        ):
            raise BudgetExceededError(f"Monthly spend limit reached for tenant {tenant_id!r}")

    def pre_call_check(
        self, tenant_id: str, model: str, payload: object, estimated_tokens: int = 0
    ) -> str:
        if self._emergency_stop:
            raise EmergencyStopError("Emergency stop is active")
        self._check_spend(tenant_id)
        if estimated_tokens < 0:
            raise ValueError("estimated_tokens must be nonnegative")
        self._pricing.get(model)
        prompt_hash = compute_prompt_hash(model, payload)

        with self._lock:
            if self._emergency_stop:
                raise EmergencyStopError("Emergency stop is active")

            max_repeats = self._config.max_repeat_calls
            repeats = None
            if max_repeats is not None:
                repeats = self._repeats.get(tenant_id)
                if repeats is None:
                    repeats = self._repeats[tenant_id] = _RepeatWindow()
                if repeats.counts[prompt_hash] >= max_repeats:
                    raise LoopDetectedError(
                        f"Repeated prompt {prompt_hash} for tenant {tenant_id!r}"
                    )

            max_tpm = self._config.max_tokens_per_minute
            if max_tpm is not None:
                tokens = self._tokens.get(tenant_id)
                if tokens is None:
                    tokens = self._tokens[tenant_id] = _TokenWindow()
                now = monotonic()
                tokens.expire(now)
                if tokens.total >= max_tpm or tokens.total + estimated_tokens > max_tpm:
                    raise RateLimitExceededError(
                        f"Token rate limit reached for tenant {tenant_id!r}"
                    )
                tokens.reserve(now, prompt_hash, estimated_tokens)

            if repeats is not None:
                repeats.append(prompt_hash, self._config.repeat_window_size)
        return prompt_hash

    def post_call_record(
        self,
        tenant_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        prompt_hash: str,
        *,
        feature_tag: str | None = None,
        provider: str | None = None,
        prompt_preview: str = "",
        latency_ms: float = 0.0,
        metadata: dict[str, str] | None = None,
    ) -> UsageEvent:
        event = UsageEvent(
            timestamp_utc=datetime.now(UTC).isoformat(),
            tenant_id=tenant_id,
            feature_tag=self._config.default_feature_tag if feature_tag is None else feature_tag,
            provider=self._pricing.get(model).provider if provider is None else provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=self._pricing.calculate_cost_usd(model, input_tokens, output_tokens),
            prompt_hash=prompt_hash,
            prompt_preview=prompt_preview,
            latency_ms=latency_ms,
            metadata={} if metadata is None else dict(metadata),
        )
        if self._config.max_tokens_per_minute is not None:
            with self._lock:
                tokens = self._tokens.get(tenant_id)
                if tokens is None:
                    tokens = self._tokens[tenant_id] = _TokenWindow()
                tokens.complete(monotonic(), prompt_hash, input_tokens + output_tokens)
        self._ledger.record(event)
        return event
