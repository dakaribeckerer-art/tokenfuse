"""Model prices and local catalog updates."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from tfuse.models import ModelPrice

DEFAULT_PRICING: dict[str, ModelPrice] = {
    price.model: price
    for price in (
        ModelPrice("gpt-4o", "openai", 2.50, 10.00),
        ModelPrice("gpt-4o-mini", "openai", 0.15, 0.60),
        ModelPrice("gpt-4.1", "openai", 2.00, 8.00),
        ModelPrice("gpt-4.1-mini", "openai", 0.40, 1.60),
        ModelPrice("o3-mini", "openai", 1.10, 4.40),
        ModelPrice("claude-3-5-sonnet-20241022", "anthropic", 3.00, 15.00),
        ModelPrice("claude-3-5-haiku-20241022", "anthropic", 0.80, 4.00),
        ModelPrice("claude-sonnet-4-20250514", "anthropic", 3.00, 15.00),
        ModelPrice("gemini-2.5-flash", "gemini", 0.30, 2.50),
        ModelPrice("gemini-2.5-pro", "gemini", 1.25, 10.00),
    )
}

_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}(?:-\d{2}-\d{2}|\d{4})$")


class PricingCatalog:
    """Store per-million-token prices and resolve dated snapshots of catalog models."""

    def __init__(
        self, prices: Mapping[str, ModelPrice] | None = None, *, allow_unknown: bool = False
    ) -> None:
        self._prices = dict(DEFAULT_PRICING if prices is None else prices)
        self.allow_unknown = allow_unknown

    def get(self, model: str) -> ModelPrice:
        price = self._prices.get(model)
        if price is not None:
            return price
        snapshot = _SNAPSHOT_SUFFIX.search(model)
        if snapshot is not None:
            price = self._prices.get(model[: snapshot.start()])
            if price is not None:
                return price
        if self.allow_unknown:
            return ModelPrice(model, "unknown", 15.00, 75.00)
        raise KeyError(model)

    def calculate_cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts must be nonnegative")
        price = self.get(model)
        return (input_tokens * price.input_per_1m_usd + output_tokens * price.output_per_1m_usd) / (
            1_000_000
        )

    @classmethod
    def load_from_json(cls, path: Path) -> PricingCatalog:
        data = json.loads(path.read_text(encoding="utf-8"))
        catalog = cls({}, allow_unknown=data.get("allow_unknown", False))
        for entry in data["prices"]:
            catalog.upsert(ModelPrice(**entry))
        return catalog

    def save_to_json(self, path: Path) -> None:
        data = {
            "allow_unknown": self.allow_unknown,
            "prices": [asdict(self._prices[model]) for model in sorted(self._prices)],
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def upsert(self, price: ModelPrice) -> None:
        rates = (price.input_per_1m_usd, price.output_per_1m_usd)
        if any(not isfinite(rate) or rate < 0 for rate in rates):
            raise ValueError("Model prices must be finite and nonnegative")
        self._prices[price.model] = price
