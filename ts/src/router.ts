import { calculateCostUsd } from "./pricing.js";
import type { ModelPrice, RouteDecision, RouteRule } from "./types.js";

type Provider = "openai" | "anthropic";

interface RouteOptions {
  intent?: string;
  provider?: Provider;
  model?: string;
  inputTokens?: number;
  outputTokens?: number;
}

const FRONTIER_MODELS = {
  openai: "gpt-4o",
  anthropic: "claude-sonnet-4-20250514",
};

function defaultRules(cheap: string, frontier: string): RouteRule[] {
  return [
    { intent: "reasoning", targetModel: frontier, keywords: ["reasoning", "reason through", "analyze"] },
    { intent: "synthesis", targetModel: frontier, keywords: ["synthesize", "synthesis"] },
    { intent: "classification", targetModel: cheap, keywords: ["classify", "classification", "categorize"] },
    { intent: "extraction", targetModel: cheap, keywords: ["extract", "extraction"] },
    { intent: "routing", targetModel: cheap, keywords: ["route ", "routing", "dispatch"] },
  ];
}

const DEFAULT_RULES = {
  openai: defaultRules("gpt-4o-mini", FRONTIER_MODELS.openai),
  anthropic: defaultRules("claude-3-5-haiku-20241022", FRONTIER_MODELS.anthropic),
};

export class IntentRouter {
  private readonly rules?: RouteRule[];

  constructor(rules?: Iterable<RouteRule>, readonly customPricing?: Record<string, ModelPrice>) {
    if (rules) {
      this.rules = [...rules].sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
    }
  }

  route(prompt: string, options: RouteOptions = {}): RouteDecision {
    const {
      provider = options.model?.startsWith("claude-") ? "anthropic" : "openai",
      inputTokens = Math.ceil(prompt.length / 4),
      outputTokens = 128,
    } = options;
    const intent = options.intent?.toLowerCase();
    const promptLower = prompt.toLowerCase();
    const rule = (this.rules ?? DEFAULT_RULES[provider]).find((candidate) => {
      if (candidate.maxPromptChars !== undefined && prompt.length > candidate.maxPromptChars) {
        return false;
      }
      return intent === undefined
        ? candidate.keywords?.some((keyword) => promptLower.includes(keyword.toLowerCase()))
        : candidate.intent.toLowerCase() === intent;
    });

    const baselineModel = FRONTIER_MODELS[provider];
    const selectedModel = rule?.targetModel ?? options.model ?? baselineModel;
    const baselineCost = calculateCostUsd(baselineModel, inputTokens, outputTokens, this.customPricing);
    const selectedCost = calculateCostUsd(selectedModel, inputTokens, outputTokens, this.customPricing);
    return {
      intent: rule?.intent.toLowerCase() ?? intent ?? "general",
      selectedModel,
      baselineModel,
      estimatedSavingsRatio: baselineCost === 0 ? 0 : (baselineCost - selectedCost) / baselineCost,
    };
  }
}
