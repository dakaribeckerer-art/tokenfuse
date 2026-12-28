import { createHash } from "node:crypto";
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { performance } from "node:perf_hooks";
import { calculateCostUsd, getModelPrice } from "./pricing.js";
import {
  BudgetExceededError,
  EmergencyStopError,
  LoopDetectedError,
  RateLimitExceededError,
} from "./types.js";
import type { BreakerConfig, UsageEvent } from "./types.js";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

function canonicalJson(value: Json): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(",")}]`;
  }
  const pairs = Object.entries(value).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${pairs.map(([key, item]) => `${JSON.stringify(key)}:${canonicalJson(item)}`).join(",")}}`;
}

export function computePromptHash(model: string, payload: unknown): string {
  const json = JSON.stringify({ model, payload }, (_key, value: unknown) => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new TypeError("Prompt numbers must be finite");
    }
    return value;
  });
  return createHash("sha256").update(canonicalJson(JSON.parse(json) as Json)).digest("hex").slice(0, 16);
}

class RepeatWindow {
  private readonly history: string[] = [];
  private readonly counts = new Map<string, number>();
  private next = 0;

  count(hash: string): number {
    return this.counts.get(hash) ?? 0;
  }

  add(hash: string, size: number): void {
    const oldest = this.history[this.next];
    if (oldest !== undefined) {
      const count = this.count(oldest);
      if (count === 1) {
        this.counts.delete(oldest);
      } else {
        this.counts.set(oldest, count - 1);
      }
    }
    this.history[this.next] = hash;
    this.next = (this.next + 1) % size;
    this.counts.set(hash, this.count(hash) + 1);
  }
}

interface TokenCharge {
  time: number;
  tokens: number;
  pendingHash?: string;
}

class TokenWindow {
  private readonly history = new Set<TokenCharge>();
  total = 0;

  expire(now: number): void {
    for (const charge of this.history) {
      if (charge.time > now - 60_000) {
        break;
      }
      this.remove(charge);
    }
  }

  add(time: number, tokens: number, pendingHash?: string): TokenCharge {
    const charge = { time, tokens, pendingHash };
    this.history.add(charge);
    this.total += tokens;
    return charge;
  }

  remove(charge: TokenCharge): void {
    if (this.history.delete(charge)) {
      this.total -= charge.tokens;
    }
  }

  pending(hash: string): TokenCharge | undefined {
    for (const charge of this.history) {
      if (charge.pendingHash === hash) {
        return charge;
      }
    }
  }
}

type UsageDetails = Partial<Pick<UsageEvent, "featureTag" | "provider" | "promptPreview" | "latencyMs" | "metadata">> & {
  /** Input-token equivalent of any provider cache surcharge or discount. */
  inputTokenAdjustment?: number;
};

interface CallReservation {
  promptHash: string;
  cancel(): void;
  recordUsage(model: string, inputTokens: number, outputTokens: number, details?: UsageDetails): UsageEvent;
}

export class CircuitBreakerEngine {
  private readonly config: BreakerConfig;
  private readonly maxRepeatCalls: number | null;
  private readonly repeatWindowSize: number;
  private emergencyStop: boolean;
  private readonly repeats = new Map<string, RepeatWindow>();
  private readonly tokens = new Map<string, TokenWindow>();
  private readonly dailySpend = new Map<string, number>();
  private readonly monthlySpend = new Map<string, number>();
  private day = "";
  private month = "";
  private globalDailySpend = 0;

  constructor(config: BreakerConfig = {}) {
    this.config = { ...config };
    this.maxRepeatCalls = config.maxRepeatCalls === undefined ? 3 : config.maxRepeatCalls;
    this.repeatWindowSize = config.repeatWindowSize ?? Math.max(12, this.maxRepeatCalls ?? 0);
    this.emergencyStop = config.emergencyStop ?? false;
    if (this.maxRepeatCalls !== null &&
        (!Number.isSafeInteger(this.maxRepeatCalls) || this.maxRepeatCalls <= 0 ||
         !Number.isSafeInteger(this.repeatWindowSize) || this.repeatWindowSize < this.maxRepeatCalls)) {
      throw new RangeError("Repeat limits must be positive integers and the window must fit the limit");
    }
    for (const limit of [
      config.maxUsdPerTenantDay, config.maxUsdPerTenantMonth,
      config.maxGlobalUsdDay, config.maxTokensPerMinute,
    ]) {
      if (limit !== undefined && (!Number.isFinite(limit) || limit < 0)) {
        throw new RangeError("Spend and token limits must be finite and nonnegative");
      }
    }
    if (config.jsonlPath !== undefined) {
      mkdirSync(dirname(config.jsonlPath), { recursive: true });
    }
  }

  setEmergencyStop(active: boolean): void {
    this.emergencyStop = active;
  }

  private refreshSpendPeriods(timestampUtc: string): void {
    const day = timestampUtc.slice(0, 10);
    const month = timestampUtc.slice(0, 7);
    if (day !== this.day) {
      this.dailySpend.clear();
      this.globalDailySpend = 0;
      this.day = day;
    }
    if (month !== this.month) {
      this.monthlySpend.clear();
      this.month = month;
    }
  }

  tenantSpendTodayUsd(tenantId: string): number {
    this.refreshSpendPeriods(new Date().toISOString());
    return this.dailySpend.get(tenantId) ?? 0;
  }

  tenantSpendMonthUsd(tenantId: string): number {
    this.refreshSpendPeriods(new Date().toISOString());
    return this.monthlySpend.get(tenantId) ?? 0;
  }

  private tokenWindow(tenantId: string): TokenWindow | undefined {
    if (this.config.maxTokensPerMinute === undefined) {
      return undefined;
    }
    let tokens = this.tokens.get(tenantId);
    if (!tokens) {
      tokens = new TokenWindow();
      this.tokens.set(tenantId, tokens);
    }
    return tokens;
  }

  private admit(tenantId: string, model: string, payload: unknown, estimatedTokens: number) {
    if (this.emergencyStop) {
      throw new EmergencyStopError("Emergency stop is active");
    }
    this.refreshSpendPeriods(new Date().toISOString());
    const { maxGlobalUsdDay, maxUsdPerTenantDay, maxUsdPerTenantMonth, maxTokensPerMinute } = this.config;
    if (maxGlobalUsdDay !== undefined && this.globalDailySpend >= maxGlobalUsdDay) {
      throw new EmergencyStopError("Global daily spend limit reached");
    }
    if (maxUsdPerTenantDay !== undefined && (this.dailySpend.get(tenantId) ?? 0) >= maxUsdPerTenantDay) {
      throw new BudgetExceededError(`Daily spend limit reached for tenant "${tenantId}"`);
    }
    if (maxUsdPerTenantMonth !== undefined && (this.monthlySpend.get(tenantId) ?? 0) >= maxUsdPerTenantMonth) {
      throw new BudgetExceededError(`Monthly spend limit reached for tenant "${tenantId}"`);
    }
    if (!Number.isFinite(estimatedTokens) || estimatedTokens < 0) {
      throw new RangeError("Estimated tokens must be finite and nonnegative");
    }
    getModelPrice(model, this.config.customPricing);
    const promptHash = computePromptHash(model, payload);
    let repeats: RepeatWindow | undefined;
    if (this.maxRepeatCalls !== null) {
      repeats = this.repeats.get(tenantId) ?? new RepeatWindow();
      if (repeats.count(promptHash) >= this.maxRepeatCalls) {
        throw new LoopDetectedError(`Repeated prompt ${promptHash} for tenant "${tenantId}"`);
      }
    }
    const window = this.tokenWindow(tenantId);
    const now = performance.now();
    window?.expire(now);
    if (window && maxTokensPerMinute !== undefined &&
        (window.total >= maxTokensPerMinute || window.total + estimatedTokens > maxTokensPerMinute)) {
      throw new RateLimitExceededError(`Token rate limit reached for tenant "${tenantId}"`);
    }
    if (repeats) {
      repeats.add(promptHash, this.repeatWindowSize);
      this.repeats.set(tenantId, repeats);
    }
    return { promptHash, window, now };
  }

  preCallCheck(tenantId: string, model: string, payload: unknown, estimatedTokens = 0): string {
    const { promptHash, window, now } = this.admit(tenantId, model, payload, estimatedTokens);
    if (estimatedTokens > 0) {
      window?.add(now, estimatedTokens, promptHash);
    }
    return promptHash;
  }

  /** Track an individual request so overlapping calls can settle in any order. */
  beginCall(tenantId: string, model: string, payload: unknown, estimatedTokens = 0): CallReservation {
    const { promptHash, window, now } = this.admit(tenantId, model, payload, estimatedTokens);
    const charge = estimatedTokens > 0 ? window?.add(now, estimatedTokens) : undefined;
    let finished = false;
    const cancel = () => {
      finished = true;
      if (charge) {
        window?.remove(charge);
      }
    };
    return {
      promptHash,
      cancel,
      recordUsage: (responseModel, inputTokens, outputTokens, details) => {
        if (finished) {
          throw new Error("This call has already settled");
        }
        cancel();
        return this.record(tenantId, responseModel, inputTokens, outputTokens, promptHash, details);
      },
    };
  }

  postCallRecord(
    tenantId: string,
    model: string,
    inputTokens: number,
    outputTokens: number,
    promptHash: string,
    details?: UsageDetails,
  ): UsageEvent {
    const window = this.tokenWindow(tenantId);
    window?.expire(performance.now());
    const charge = window?.pending(promptHash);
    if (charge) {
      window?.remove(charge);
    }
    return this.record(tenantId, model, inputTokens, outputTokens, promptHash, details);
  }

  private record(
    tenantId: string,
    model: string,
    inputTokens: number,
    outputTokens: number,
    promptHash: string,
    details: UsageDetails = {},
  ): UsageEvent {
    const { customPricing, jsonlPath } = this.config;
    const price = getModelPrice(model, customPricing);
    const baseCost = calculateCostUsd(model, inputTokens, outputTokens, customPricing);
    const adjustment = (details.inputTokenAdjustment ?? 0) * price.inputPer1mUsd / 1_000_000;
    const costUsd = baseCost + adjustment;
    if (!Number.isFinite(costUsd) || costUsd < 0) {
      throw new RangeError("Usage cost must be finite and nonnegative");
    }
    const timestampUtc = new Date().toISOString();
    const event: UsageEvent = {
      timestampUtc,
      tenantId,
      featureTag: details.featureTag ?? this.config.defaultFeatureTag ?? "general",
      provider: details.provider ?? price.provider,
      model,
      inputTokens,
      outputTokens,
      costUsd,
      promptHash,
      promptPreview: details.promptPreview ?? "",
      latencyMs: details.latencyMs ?? 0,
      metadata: { ...details.metadata },
    };
    this.refreshSpendPeriods(timestampUtc);
    this.globalDailySpend += costUsd;
    this.dailySpend.set(tenantId, (this.dailySpend.get(tenantId) ?? 0) + costUsd);
    this.monthlySpend.set(tenantId, (this.monthlySpend.get(tenantId) ?? 0) + costUsd);
    const window = this.tokenWindow(tenantId);
    if (window) {
      const now = performance.now();
      window.expire(now);
      if (inputTokens + outputTokens > 0) {
        window.add(now, inputTokens + outputTokens);
      }
    }
    if (jsonlPath !== undefined) {
      appendFileSync(jsonlPath, `${JSON.stringify(event)}\n`, "utf8");
    }
    return event;
  }
}
