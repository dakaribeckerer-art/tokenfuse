import type { ModelPrice } from "./types.js";

function price(model: string, provider: string, inputPer1mUsd: number, outputPer1mUsd: number) {
  return { model, provider, inputPer1mUsd, outputPer1mUsd };
}

export const DEFAULT_PRICING: Record<string, ModelPrice> = {
  "gpt-4o": price("gpt-4o", "openai", 2.5, 10),
  "gpt-4o-mini": price("gpt-4o-mini", "openai", 0.15, 0.6),
  "gpt-4.1": price("gpt-4.1", "openai", 2, 8),
  "gpt-4.1-mini": price("gpt-4.1-mini", "openai", 0.4, 1.6),
  "o3-mini": price("o3-mini", "openai", 1.1, 4.4),
  "claude-3-5-sonnet-20241022": price("claude-3-5-sonnet-20241022", "anthropic", 3, 15),
  "claude-3-5-haiku-20241022": price("claude-3-5-haiku-20241022", "anthropic", 0.8, 4),
  "claude-sonnet-4-20250514": price("claude-sonnet-4-20250514", "anthropic", 3, 15),
  "gemini-2.5-flash": price("gemini-2.5-flash", "gemini", 0.3, 2.5),
  "gemini-2.5-pro": price("gemini-2.5-pro", "gemini", 1.25, 10),
};

const SNAPSHOT_SUFFIX = /-\d{4}(?:-\d{2}-\d{2}|\d{4})$/;

export function findModelPrice(
  model: string,
  customPricing?: Record<string, ModelPrice>,
): ModelPrice | undefined {
  const lookup = (name: string) =>
    (customPricing && Object.hasOwn(customPricing, name) ? customPricing[name] : undefined)
    ?? (Object.hasOwn(DEFAULT_PRICING, name) ? DEFAULT_PRICING[name] : undefined);
  const baseModel = model.replace(SNAPSHOT_SUFFIX, "");
  return lookup(model) ?? (baseModel === model ? undefined : lookup(baseModel));
}

export function getModelPrice(model: string, customPricing?: Record<string, ModelPrice>): ModelPrice {
  const entry = findModelPrice(model, customPricing);
  if (!entry) {
    throw new RangeError(`No pricing configured for model "${model}"`);
  }
  if (![entry.inputPer1mUsd, entry.outputPer1mUsd].every((rate) => Number.isFinite(rate) && rate >= 0)) {
    throw new RangeError(`Model prices must be finite and nonnegative for "${model}"`);
  }
  return entry;
}

export function calculateCostUsd(
  model: string,
  inputTokens: number,
  outputTokens: number,
  customPricing?: Record<string, ModelPrice>,
): number {
  if (![inputTokens, outputTokens].every((tokens) => Number.isFinite(tokens) && tokens >= 0)) {
    throw new RangeError("Token counts must be finite and nonnegative");
  }
  const { inputPer1mUsd, outputPer1mUsd } = getModelPrice(model, customPricing);
  return (inputTokens * inputPer1mUsd + outputTokens * outputPer1mUsd) / 1_000_000;
}
