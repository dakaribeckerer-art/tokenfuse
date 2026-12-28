import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  BudgetExceededError,
  CircuitBreakerEngine,
  EmergencyStopError,
  IntentRouter,
  LoopDetectedError,
  RateLimitExceededError,
  TokenFuseError,
  calculateCostUsd,
  computePromptHash,
  createTokenFuse,
} from "../src/index.js";
import type { UsageEvent } from "../src/index.js";

const model = "gpt-4o";
const messages = [{ role: "user", content: "Classify the ticket" }];

interface OpenAIRequest {
  model: string;
  messages: typeof messages;
  stream?: boolean;
  stream_options?: { include_usage?: boolean };
}

interface OpenAICompletion {
  id: string;
  model: string;
  usage: { prompt_tokens: number; completion_tokens: number };
}

interface OpenAIChunk {
  choices: Array<{ delta: { content: string } }>;
  usage?: OpenAICompletion["usage"];
}

class OpenAICompletions {
  #id = "completion-1";
  readonly dispatch = vi.fn<(request: OpenAIRequest, options?: { timeout: number }) => void>();

  create(request: OpenAIRequest & { stream: true }, options?: { timeout: number }): Promise<AsyncIterable<OpenAIChunk>>;
  create(request: OpenAIRequest & { stream?: false }, options?: { timeout: number }): Promise<OpenAICompletion>;
  create(request: OpenAIRequest, options?: { timeout: number }): Promise<OpenAICompletion | AsyncIterable<OpenAIChunk>>;
  async create(
    request: OpenAIRequest,
    options?: { timeout: number },
  ): Promise<OpenAICompletion | AsyncIterable<OpenAIChunk>> {
    this.dispatch(request, options);
    if (request.stream) {
      return this.stream(request.stream_options?.include_usage);
    }
    return { id: this.#id, model: request.model, usage: { prompt_tokens: 4_000, completion_tokens: 1_000 } };
  }

  private async *stream(includeUsage = false): AsyncGenerator<OpenAIChunk> {
    yield { choices: [{ delta: { content: "done" } }] };
    if (includeUsage) {
      yield { choices: [], usage: { prompt_tokens: 7, completion_tokens: 2 } };
    }
  }
}

function openAI() {
  const completions = new OpenAICompletions();
  return { chat: { completions }, embeddings: { create: () => "embedding" } };
}

interface AnthropicRequest {
  model: string;
  messages: typeof messages;
  max_tokens: number;
  stream?: boolean;
}

function anthropic() {
  const dispatch = vi.fn();
  async function* stream() {
    yield { type: "message_start", message: { usage: { input_tokens: 20, output_tokens: 1 } } };
    yield { type: "content_block_delta", delta: { text: "done" } };
    yield { type: "message_delta", usage: { output_tokens: 6 } };
  }
  return {
    messages: {
      dispatch,
      async create(request: AnthropicRequest) {
        dispatch(request);
        if (request.stream) {
          return stream();
        }
        return {
          usage: {
            input_tokens: 20,
            output_tokens: 6,
            cache_creation_input_tokens: 10,
            cache_read_input_tokens: 15,
          },
        };
      },
    },
  };
}

const temporaryDirs: string[] = [];

function logPath(): string {
  const directory = mkdtempSync(join(tmpdir(), "tokenfuse-sdk-"));
  temporaryDirs.push(directory);
  return join(directory, "usage.jsonl");
}

function readLog(path: string): UsageEvent[] {
  return readFileSync(path, "utf8").trimEnd().split("\n").map((line) => JSON.parse(line) as UsageEvent);
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  for (const directory of temporaryDirs.splice(0)) {
    rmSync(directory, { recursive: true, force: true });
  }
});

describe("pricing and prompt identity", () => {
  it("prices dated snapshots and applies custom rates", () => {
    expect(calculateCostUsd("gpt-4o-2024-08-06", 4_000, 1_000)).toBe(0.02);
    expect(calculateCostUsd(model, 500_000, 250_000, {
      [model]: { model, provider: "openai", inputPer1mUsd: 4, outputPer1mUsd: 8 },
    })).toBe(4);
    expect(() => calculateCostUsd("missing-model", 1, 0)).toThrow(RangeError);
    expect(() => calculateCostUsd(model, -1, 0)).toThrow(RangeError);
  });

  it("hashes canonical JSON recursively and includes the model", () => {
    const expected = createHash("sha256")
      .update('{"model":"gpt-4o","payload":{"10":1,"2":3,"messages":[{"a":"é","z":true}]}}')
      .digest("hex").slice(0, 16);
    const payload = { "2": 3, "10": 1, messages: [{ z: true, a: "é" }] };
    expect(computePromptHash(model, payload)).toBe(expected);
    expect(computePromptHash("gpt-4o-mini", payload)).not.toBe(expected);
    expect(() => computePromptHash(model, { value: NaN })).toThrow(TypeError);
  });
});

describe("circuit breakers", () => {
  it("blocks the fourth repeat and admits the call again after the rolling window moves", () => {
    const engine = new CircuitBreakerEngine({ maxRepeatCalls: 3, repeatWindowSize: 4 });
    for (let attempt = 0; attempt < 3; attempt++) {
      engine.preCallCheck("tenant", model, { messages });
    }
    expect(() => engine.preCallCheck("tenant", model, { messages })).toThrow(LoopDetectedError);
    expect(() => engine.preCallCheck("other", model, { messages })).not.toThrow();
    engine.preCallCheck("tenant", model, { messages: [] });
    expect(() => engine.preCallCheck("tenant", model, { messages })).toThrow(LoopDetectedError);
    engine.preCallCheck("tenant", model, { messages: ["other"] });
    expect(() => engine.preCallCheck("tenant", model, { messages })).not.toThrow();
  });

  it("enforces day and month budgets using UTC periods and tenant isolation", () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-01-30T23:59:59Z"));
    const engine = new CircuitBreakerEngine({
      maxUsdPerTenantDay: 0.05, maxUsdPerTenantMonth: 0.075,
    });
    const hash = engine.preCallCheck("tenant", model, {});
    engine.postCallRecord("tenant", model, 20_000, 0, hash);
    expect(engine.tenantSpendTodayUsd("tenant")).toBe(0.05);
    expect(() => engine.preCallCheck("tenant", model, {})).toThrow(BudgetExceededError);
    expect(() => engine.preCallCheck("other", model, {})).not.toThrow();

    vi.setSystemTime(new Date("2026-01-31T00:00:00Z"));
    expect(engine.tenantSpendTodayUsd("tenant")).toBe(0);
    const nextHash = engine.preCallCheck("tenant", model, {});
    engine.postCallRecord("tenant", model, 10_000, 0, nextHash);
    expect(engine.tenantSpendMonthUsd("tenant")).toBeCloseTo(0.075);
    expect(() => engine.preCallCheck("tenant", model, {})).toThrow(/Monthly spend/);

    vi.setSystemTime(new Date("2026-02-01T00:00:00Z"));
    expect(engine.tenantSpendMonthUsd("tenant")).toBe(0);
    expect(() => engine.preCallCheck("tenant", model, {})).not.toThrow();
  });

  it("honors the global switch and stops all tenants at the global daily limit", () => {
    const engine = new CircuitBreakerEngine({ emergencyStop: true, maxGlobalUsdDay: 0.05 });
    expect(() => engine.preCallCheck("a", model, {})).toThrow(EmergencyStopError);
    expect(() => engine.preCallCheck("b", model, {})).toThrow(TokenFuseError);
    engine.setEmergencyStop(false);
    const hash = engine.preCallCheck("a", model, {});
    engine.postCallRecord("a", model, 20_000, 0, hash);
    expect(() => engine.preCallCheck("b", model, {})).toThrow(/Global daily spend/);
  });

  it("reserves estimated tokens, reconciles actual usage and expires charges after 60 seconds", () => {
    let now = 0;
    vi.spyOn(performance, "now").mockImplementation(() => now);
    const engine = new CircuitBreakerEngine({ maxTokensPerMinute: 10 });
    const hash = engine.preCallCheck("tenant", model, {}, 7);
    expect(() => engine.preCallCheck("tenant", model, { messages }, 4)).toThrow(RateLimitExceededError);
    expect(() => engine.preCallCheck("other", model, {}, 10)).not.toThrow();
    now = 100;
    engine.postCallRecord("tenant", model, 3, 2, hash);
    expect(() => engine.preCallCheck("tenant", model, { messages }, 5)).not.toThrow();
    now = 60_099;
    expect(() => engine.preCallCheck("tenant", model, {}, 1)).toThrow(RateLimitExceededError);
    now = 60_100;
    expect(() => engine.preCallCheck("tenant", model, {}, 10)).not.toThrow();
  });

  it("settles concurrent identical prompts independently of completion order", () => {
    const engine = new CircuitBreakerEngine({ maxTokensPerMinute: 10 });
    const first = engine.beginCall("tenant", model, {}, 7);
    const second = engine.beginCall("tenant", model, {}, 3);
    second.recordUsage(model, 1, 1);
    expect(() => engine.beginCall("tenant", model, {}, 2)).toThrow(RateLimitExceededError);
    first.cancel();
    expect(() => engine.beginCall("tenant", model, {}, 8)).not.toThrow();
  });
});

describe("provider wrappers", () => {
  it("preserves OpenAI request options and response types, strips attribution and enforces the budget", async () => {
    const client = openAI();
    const wrapped = createTokenFuse(client, { maxUsdPerTenantDay: 0.05, maxRepeatCalls: null });
    expect(wrapped.embeddings.create()).toBe("embedding");
    const body = { model, messages, tenantId: "team", featureTag: "triage", intent: "classification" };
    for (let attempt = 0; attempt < 3; attempt++) {
      const completion = await wrapped.chat.completions.create(body, { timeout: 500 });
      expect(completion.id).toBe("completion-1");
    }
    expect(body.tenantId).toBe("team");
    expect(client.chat.completions.dispatch).toHaveBeenLastCalledWith({ model, messages }, { timeout: 500 });
    expect(wrapped.breakers.tenantSpendTodayUsd("team")).toBeCloseTo(0.06);
    await expect(wrapped.chat.completions.create(body)).rejects.toBeInstanceOf(BudgetExceededError);
    expect(client.chat.completions.dispatch).toHaveBeenCalledTimes(3);
  });

  it("applies the other three breakers before calling the provider and releases a failed reservation", async () => {
    const client = openAI();
    const wrapped = createTokenFuse(client, { maxRepeatCalls: 3, maxTokensPerMinute: 5_007 });
    const request = { model, messages };
    wrapped.breakers.setEmergencyStop(true);
    await expect(wrapped.chat.completions.create(request)).rejects.toBeInstanceOf(EmergencyStopError);
    wrapped.breakers.setEmergencyStop(false);
    client.chat.completions.dispatch.mockImplementationOnce(() => { throw new Error("provider down"); });
    await expect(wrapped.chat.completions.create(request)).rejects.toThrow("provider down");
    await wrapped.chat.completions.create(request);
    const larger = { model, messages: [{ role: "user", content: "x".repeat(44) }] };
    await expect(wrapped.chat.completions.create(larger)).rejects.toBeInstanceOf(RateLimitExceededError);
    client.chat.completions.dispatch.mockImplementationOnce(() => { throw new Error("provider down again"); });
    await expect(wrapped.chat.completions.create(request)).rejects.toThrow("provider down again");
    await expect(wrapped.chat.completions.create(request)).rejects.toBeInstanceOf(LoopDetectedError);
    expect(client.chat.completions.dispatch).toHaveBeenCalledTimes(3);
  });

  it("meters OpenAI streams and preserves caller-requested usage chunks", async () => {
    const path = logPath();
    const client = openAI();
    const wrapped = createTokenFuse(client, { jsonlPath: path });
    const stream = await wrapped.chat.completions.create({ model, messages, stream: true, featureTag: "triage" });
    const chunks: OpenAIChunk[] = [];
    for await (const chunk of stream) {
      chunks.push(chunk);
    }
    expect(chunks).toEqual([{ choices: [{ delta: { content: "done" } }] }]);
    expect(client.chat.completions.dispatch).toHaveBeenCalledWith(
      { model, messages, stream: true, stream_options: { include_usage: true } }, undefined,
    );
    expect(readLog(path)[0]).toMatchObject({
      featureTag: "triage", inputTokens: 7, outputTokens: 2, provider: "openai",
    });

    const explicit = await wrapped.chat.completions.create({
      model, messages, stream: true, stream_options: { include_usage: true },
    });
    const explicitChunks: OpenAIChunk[] = [];
    for await (const chunk of explicit) {
      explicitChunks.push(chunk);
    }
    expect(explicitChunks[1]?.usage).toEqual({ prompt_tokens: 7, completion_tokens: 2 });
  });

  it("settles OpenAI usage on early exit with estimates for missing usage", async () => {
    const path = logPath();
    const wrapped = createTokenFuse(openAI(), { jsonlPath: path });
    const stream = await wrapped.chat.completions.create({ model, messages, stream: true });
    for await (const chunk of stream) {
      expect(chunk.choices).toHaveLength(1);
      break;
    }
    expect(readLog(path)).toMatchObject([{
      inputTokens: 5,
      outputTokens: 1,
      metadata: { input_tokens_estimated: "true", output_tokens_estimated: "true" },
    }]);
  });

  it("records Anthropic message usage, cache charges, and cumulative stream usage", async () => {
    const path = logPath();
    const client = anthropic();
    const wrapped = createTokenFuse(client, { jsonlPath: path });
    const request = { model: "claude-sonnet-4-20250514", messages, max_tokens: 64 };
    await expect(wrapped.messages.create({ ...request, tenantId: "team", intent: "reasoning" }))
      .resolves.toHaveProperty("usage.output_tokens", 6);
    expect(client.messages.dispatch).toHaveBeenLastCalledWith(request);
    const reply = await wrapped.messages.create({ ...request, stream: true, featureTag: "analysis" });
    expect(Symbol.asyncIterator in reply).toBe(true);
    if (Symbol.asyncIterator in reply) {
      const events: string[] = [];
      for await (const event of reply) {
        events.push(event.type);
      }
      expect(events).toEqual(["message_start", "content_block_delta", "message_delta"]);
    }
    const events = readLog(path);
    expect(events).toMatchObject([
      { provider: "anthropic", tenantId: "team", inputTokens: 45, outputTokens: 6 },
      { provider: "anthropic", featureTag: "analysis", inputTokens: 20, outputTokens: 6 },
    ]);
    expect(events[0]?.costUsd).toBeCloseTo((3 * (20 + 1.25 * 10 + 0.1 * 15) + 15 * 6) / 1_000_000);
  });
});

describe("routing and spend logs", () => {
  it("routes cheap intents to lightweight models and reports savings against the frontier", () => {
    const router = new IntentRouter();
    expect(router.route("Classify the ticket")).toMatchObject({
      intent: "classification", selectedModel: "gpt-4o-mini", baselineModel: model,
    });
    expect(router.route("Ticket", { intent: "classification" }).estimatedSavingsRatio).toBeCloseTo(0.94);
    expect(router.route("Ticket", { provider: "anthropic", intent: "extraction" })).toMatchObject({
      selectedModel: "claude-3-5-haiku-20241022", estimatedSavingsRatio: expect.any(Number),
    });
    expect(router.route("Reason through the ticket", { provider: "anthropic" })).toEqual({
      intent: "reasoning",
      selectedModel: "claude-sonnet-4-20250514",
      baselineModel: "claude-sonnet-4-20250514",
      estimatedSavingsRatio: 0,
    });
    expect(router.route("Extract a name", { intent: "reasoning" }).selectedModel).toBe(model);
  });

  it("respects rule priority and prompt limits", () => {
    const router = new IntentRouter([
      { intent: "extraction", targetModel: model },
      { intent: "extraction", targetModel: "gpt-4o-mini", priority: 1, maxPromptChars: 4 },
    ]);
    expect(router.route("name", { intent: "extraction" }).selectedModel).toBe("gpt-4o-mini");
    expect(router.route("full name", { intent: "extraction" }).selectedModel).toBe(model);
  });

  it("dispatches the routed model and appends JSONL across wrapper instances", async () => {
    const path = logPath();
    writeFileSync(path, '{"existing":true}\n');
    const client = openAI();
    const options = { jsonlPath: path, router: new IntentRouter(), defaultTenantId: "ops" };
    const request = { model, messages };
    await createTokenFuse(client, options).chat.completions.create(request);
    await createTokenFuse(client, options).chat.completions.create({ ...request, intent: "reasoning" });
    expect(client.chat.completions.dispatch).toHaveBeenNthCalledWith(1, { model: "gpt-4o-mini", messages }, undefined);
    expect(readLog(path)).toMatchObject([
      { existing: true },
      { tenantId: "ops", model: "gpt-4o-mini", metadata: { intent: "classification" } },
      { tenantId: "ops", model, metadata: { intent: "reasoning", baseline_model: model } },
    ]);
    expect(readFileSync(path, "utf8").endsWith("\n")).toBe(true);
  });
});

it("adds under 2 ms per call on average without disk logging", async () => {
  const client = {
    chat: {
      completions: {
        async create(_: OpenAIRequest) {
          return { usage: { prompt_tokens: 7, completion_tokens: 2 } };
        },
      },
    },
  };
  const wrapped = createTokenFuse(client, {
    maxRepeatCalls: null,
    maxTokensPerMinute: 100_000,
    maxUsdPerTenantDay: 1,
    maxUsdPerTenantMonth: 1,
    maxGlobalUsdDay: 1,
  });
  const request = { model, messages };
  for (let attempt = 0; attempt < 100; attempt++) {
    await wrapped.chat.completions.create(request);
  }
  const runs = 1_000;
  const measure = async (call: (body: OpenAIRequest) => Promise<unknown>) => {
    const started = performance.now();
    for (let attempt = 0; attempt < runs; attempt++) {
      await call(request);
    }
    return performance.now() - started;
  };
  const baseline = await measure(client.chat.completions.create);
  const guarded = await measure(wrapped.chat.completions.create);
  expect((guarded - baseline) / runs).toBeLessThan(2);
});
