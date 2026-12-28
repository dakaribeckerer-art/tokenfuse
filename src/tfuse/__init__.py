"""Core package implementation for TokenFuse."""

from __future__ import annotations

from tfuse.ledger import SpendLedger
from tfuse.models import (
    BreakerConfig,
    BudgetExceededError,
    EmergencyStopError,
    LoopDetectedError,
    RateLimitExceededError,
)
from tfuse.pricing import PricingCatalog
from tfuse.router import IntentRouter, RouteDecision, RouteRule
from tfuse.wrapper import TokenFuse, tokenfuse_context

__all__ = [
    "BreakerConfig",
    "BudgetExceededError",
    "EmergencyStopError",
    "IntentRouter",
    "LoopDetectedError",
    "PricingCatalog",
    "RateLimitExceededError",
    "RouteDecision",
    "RouteRule",
    "SpendLedger",
    "TokenFuse",
    "tokenfuse_context",
]

__version__ = "0.1.0"
