export class TokenFuseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = new.target.name;
  }
}

export class BudgetExceededError extends TokenFuseError {}
export class EmergencyStopError extends TokenFuseError {}
export class LoopDetectedError extends TokenFuseError {}
export class RateLimitExceededError extends TokenFuseError {}

export interface ModelPrice {
  model: string;
  provider: string;
  inputPer1mUsd: number;
  outputPer1mUsd: number;
}

export interface UsageEvent {
  timestampUtc: string;
  tenantId: string;
  featureTag: string;
  provider: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
  promptHash: string;
  promptPreview: string;
  latencyMs: number;
  metadata: Record<string, string>;
}

export interface BreakerConfig {
  maxUsdPerTenantDay?: number;
  maxUsdPerTenantMonth?: number;
  maxGlobalUsdDay?: number;
  emergencyStop?: boolean;
  /** Defaults to 3. Set to null to disable repeat detection. */
  maxRepeatCalls?: number | null;
  /** The number of admitted calls to keep per tenant. Defaults to 12. */
  repeatWindowSize?: number;
  maxTokensPerMinute?: number;
  defaultTenantId?: string;
  defaultFeatureTag?: string;
  jsonlPath?: string;
  customPricing?: Record<string, ModelPrice>;
}

export interface RouteRule {
  intent: string;
  targetModel: string;
  maxPromptChars?: number;
  keywords?: readonly string[];
  priority?: number;
}

export interface RouteDecision {
  intent: string;
  selectedModel: string;
  baselineModel: string;
  estimatedSavingsRatio: number;
}
