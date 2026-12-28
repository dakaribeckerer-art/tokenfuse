"""Declarative model routing with estimates against a frontier baseline."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from tfuse.pricing import PricingCatalog

_PROVIDER_MODELS = {
    "openai": ("gpt-4o-mini", "gpt-4o"),
    "anthropic": ("claude-3-5-haiku-20241022", "claude-sonnet-4-20250514"),
}


@dataclass(frozen=True)
class RouteRule:
    intent: str
    target_model: str
    max_prompt_chars: int | None = None
    keywords: tuple[str, ...] = ()
    priority: int = 0


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    selected_model: str
    baseline_model: str
    estimated_savings_ratio: float


def _default_rules(cheap: str, frontier: str) -> tuple[RouteRule, ...]:
    return (
        RouteRule("reasoning", frontier, keywords=("reasoning", "reason through", "analyze")),
        RouteRule("synthesis", frontier, keywords=("synthesize", "synthesis")),
        RouteRule("classification", cheap, keywords=("classify", "classification", "categorize")),
        RouteRule("extraction", cheap, keywords=("extract", "extraction")),
        RouteRule("routing", cheap, keywords=("route ", "routing", "dispatch")),
    )


class IntentRouter:
    """Apply the highest-priority matching rule, breaking ties in declaration order."""

    def __init__(
        self, rules: Iterable[RouteRule] | None = None, *, pricing: PricingCatalog | None = None
    ) -> None:
        self.pricing = PricingCatalog() if pricing is None else pricing
        self._rules = (
            None if rules is None else tuple(sorted(rules, key=lambda rule: -rule.priority))
        )

    def route(
        self,
        prompt: str,
        *,
        intent: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int = 128,
    ) -> RouteDecision:
        """Estimate fractional savings versus the provider's frontier model.

        An explicit intent selects rules by name. Otherwise keywords match case-insensitively.
        With no match, the requested model is used when supplied.
        """
        if provider is None:
            provider = "anthropic" if model and model.startswith("claude-") else "openai"
        cheap, baseline = _PROVIDER_MODELS[provider]
        rules = _default_rules(cheap, baseline) if self._rules is None else self._rules
        intent = intent.casefold() if intent is not None else None
        prompt_lower = prompt.casefold()
        selected = model or baseline
        for rule in rules:
            if rule.max_prompt_chars is not None and len(prompt) > rule.max_prompt_chars:
                continue
            rule_intent = rule.intent.casefold()
            if intent is None:
                if not any(keyword.casefold() in prompt_lower for keyword in rule.keywords):
                    continue
            elif intent != rule_intent:
                continue
            intent, selected = rule_intent, rule.target_model
            break

        if input_tokens is None:
            input_tokens = (len(prompt) + 3) // 4
        baseline_cost = self.pricing.calculate_cost_usd(baseline, input_tokens, output_tokens)
        selected_cost = self.pricing.calculate_cost_usd(selected, input_tokens, output_tokens)
        savings = (baseline_cost - selected_cost) / baseline_cost if baseline_cost else 0.0
        return RouteDecision(intent or "general", selected, baseline, savings)
