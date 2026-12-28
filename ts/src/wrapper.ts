import { performance } from "node:perf_hooks";
import { CircuitBreakerEngine } from "./breakers.js";
import { findModelPrice } from "./pricing.js";
import type { IntentRouter } from "./router.js";
import type { BreakerConfig } from "./types.js";

export interface TokenFuseOptions extends BreakerConfig {
  config?: BreakerConfig;
  router?: IntentRouter;
}

export interface RequestAttribution {
  tenantId?: string;
  featureTag?: string;
  intent?: string;
}

type WithAttribution<Args extends unknown[]> = {
  [Index in keyof Args]: Index extends "0" ? Args[Index] & RequestAttribution : Args[Index];
};

// Each SDK has two stream-specific overloads and a third accepting either request shape.
type WrappedCreate<Create> = Create extends {
  (...args: infer First): infer FirstResult;
  (...args: infer Second): infer SecondResult;
  (...args: infer Third): infer ThirdResult;
} ? {
  (...args: WithAttribution<First>): Promise<Awaited<FirstResult>>;
  (...args: WithAttribution<Second>): Promise<Awaited<SecondResult>>;
  (...args: WithAttribution<Third>): Promise<Awaited<ThirdResult>>;
} : Create;

type WrappedResource<Resource> = {
  [Key in keyof Resource]: Key extends "create" ? WrappedCreate<Resource[Key]> : Resource[Key];
};

type WrappedChat<Chat> = {
  [Key in keyof Chat]: Key extends "completions" ? WrappedResource<Chat[Key]> : Chat[Key];
};

export type TokenFuseClient<Client> = {
  [Key in keyof Client]: Key extends "chat" ? WrappedChat<Client[Key]>
    : Key extends "messages" ? WrappedResource<Client[Key]> : Client[Key];
} & { readonly breakers: CircuitBreakerEngine };

type Provider = "openai" | "anthropic";
type Data = Record<string, unknown>;

const PROMPT_FIELDS = ["messages", "system", "tools", "tool_choice", "functions", "function_call"];
const OPENAI_CACHE_RATES = new Map([
  ["gpt-4o", 0.5], ["gpt-4o-mini", 0.5], ["gpt-4.1", 0.25], ["gpt-4.1-mini", 0.25], ["o3-mini", 0.5],
]);

function data(value: unknown): Data | undefined {
  return value !== null && typeof value === "object" ? value as Data : undefined;
}

function items(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function* promptText(value: unknown): Iterable<string> {
  if (typeof value === "string") {
    yield value;
  } else if (Array.isArray(value)) {
    for (const part of value) {
      yield* promptText(part);
    }
  } else {
    const part = data(value);
    const text = part?.content ?? part?.text;
    if (text !== undefined) {
      yield* promptText(text);
    }
  }
}

function tokenCount(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function textLength(value: unknown, ...fields: string[]): number {
  const record = data(value);
  let length = 0;
  for (const field of fields) {
    const text = record?.[field];
    if (typeof text === "string") {
      length += text.length;
    }
  }
  return length;
}

function outputChars(part: Data, provider: Provider): number {
  let length = 0;
  if (provider === "anthropic") {
    length += textLength(part.delta, "text", "partial_json", "thinking");
    length += textLength(part.content_block, "text", "thinking", "name");
    for (const block of items(part.content)) {
      length += textLength(block, "text", "thinking", "name");
    }
    return length;
  }
  for (const choice of items(part.choices)) {
    const choiceData = data(choice);
    const message = data(choiceData?.delta ?? choiceData?.message);
    length += textLength(message, "content", "refusal", "reasoning_content");
    length += textLength(message?.function_call, "name", "arguments");
    for (const tool of items(message?.tool_calls)) {
      length += textLength(data(tool)?.function, "name", "arguments");
    }
  }
  return length;
}

function forwardedProperty(target: object, key: PropertyKey): unknown {
  const value: unknown = Reflect.get(target, key, target);
  return typeof value === "function" ? value.bind(target) : value;
}

function isAsyncIterable(result: unknown): result is AsyncIterable<unknown> {
  return result !== null && typeof result === "object" &&
    typeof (result as Partial<AsyncIterable<unknown>>)[Symbol.asyncIterator] === "function";
}

function meterStream(
  stream: AsyncIterable<unknown>,
  observe: (chunk: unknown) => boolean,
  finish: () => void,
): AsyncIterable<unknown> {
  const source = stream[Symbol.asyncIterator]();
  async function nextVisible(
    read: () => Promise<IteratorResult<unknown>>,
  ): Promise<IteratorResult<unknown>> {
    try {
      let step = await read();
      while (!step.done && !observe(step.value)) {
        step = await source.next();
      }
      if (step.done) {
        finish();
      }
      return step;
    } catch (error) {
      finish();
      throw error;
    }
  }
  const iterator: AsyncIterableIterator<unknown> = {
    [Symbol.asyncIterator]() {
      return this;
    },
    next(...args) {
      return nextVisible(() => source.next(...args));
    },
    async return(value: unknown) {
      try {
        return await source.return?.(value) ?? { done: true, value };
      } finally {
        finish();
      }
    },
    async throw(error: unknown) {
      if (source.throw) {
        return nextVisible(source.throw.bind(source, error));
      }
      await iterator.return?.();
      throw error;
    },
  };
  return new Proxy(stream, {
    get(target, key) {
      if (key === Symbol.asyncIterator) {
        return () => iterator;
      }
      if ((key === "next" || key === "return" || key === "throw") && Reflect.has(target, key)) {
        return iterator[key];
      }
      return forwardedProperty(target, key);
    },
  });
}

export function createTokenFuse<Client extends object>(
  client: Client,
  options: TokenFuseOptions = {},
): TokenFuseClient<Client> {
  const { config, router, ...limits } = options;
  const effective = { customPricing: router?.customPricing, ...config, ...limits };
  const breakers = new CircuitBreakerEngine(effective);

  async function create(
    provider: Provider,
    dispatch: (request: Data, ...args: unknown[]) => unknown,
    request: Data & RequestAttribution,
    ...args: unknown[]
  ): Promise<unknown> {
    const started = performance.now();
    const {
      tenantId = effective.defaultTenantId ?? "default",
      featureTag = effective.defaultFeatureTag ?? "general",
      intent,
      ...body
    } = request;
    if (typeof body.model !== "string") {
      throw new TypeError("A model is required");
    }
    let model = body.model;
    const payload: Data = {};
    for (const field of PROMPT_FIELDS) {
      if (body[field] !== undefined) {
        payload[field] = body[field];
      }
    }
    const prompt = [...promptText(payload.system), ...promptText(payload.messages)].join("\n");
    const estimate = Math.ceil(prompt.length / 4);
    const metadata: Record<string, string> = {};
    if (router) {
      const decision = router.route(prompt, { provider, intent, model, inputTokens: estimate });
      body.model = model = decision.selectedModel;
      metadata.intent = decision.intent;
      metadata.baseline_model = decision.baselineModel;
      metadata.estimated_savings_ratio = String(decision.estimatedSavingsRatio);
    } else if (intent !== undefined) {
      metadata.intent = intent;
    }
    const call = breakers.beginCall(tenantId, model, payload, estimate);

    let hideUsageChunk = false;
    if (provider === "openai" && body.stream === true) {
      const streamOptions = data(body.stream_options);
      if (streamOptions?.include_usage === undefined) {
        body.stream_options = { ...streamOptions, include_usage: true };
        hideUsageChunk = true;
      }
    }

    let inputTokens: number | undefined;
    let outputTokens: number | undefined;
    let responseModel = model;
    let unreportedOutputChars = 0;
    let cacheReads = 0;
    let cacheWrites = 0;
    let cacheWrites1h = 0;
    let finished = false;

    function observe(value: unknown): boolean {
      const part = data(value);
      if (!part) {
        return true;
      }
      const message = part.type === "message_start" ? data(part.message) : part;
      if (typeof message?.model === "string") {
        responseModel = message.model;
      }
      unreportedOutputChars += outputChars(part, provider);
      const usage = data(message?.usage);
      if (!usage) {
        return true;
      }
      const usedOutput = tokenCount(provider === "openai" ? usage.completion_tokens : usage.output_tokens);
      if (usedOutput !== undefined) {
        outputTokens = usedOutput;
        unreportedOutputChars = 0;
      }
      if (provider === "openai") {
        inputTokens = tokenCount(usage.prompt_tokens) ?? inputTokens;
        cacheReads = tokenCount(data(usage.prompt_tokens_details)?.cached_tokens) ?? cacheReads;
      } else {
        inputTokens = tokenCount(usage.input_tokens) ?? inputTokens;
        const creation = data(usage.cache_creation);
        cacheWrites1h = tokenCount(creation?.ephemeral_1h_input_tokens) ?? cacheWrites1h;
        cacheWrites = tokenCount(usage.cache_creation_input_tokens)
          ?? (creation ? (tokenCount(creation.ephemeral_5m_input_tokens) ?? 0) + cacheWrites1h : cacheWrites);
        cacheReads = tokenCount(usage.cache_read_input_tokens) ?? cacheReads;
      }
      return !(hideUsageChunk && Array.isArray(part.choices) && part.choices.length === 0);
    }

    function finish(): void {
      if (finished) {
        return;
      }
      finished = true;
      if (inputTokens === undefined) {
        metadata.input_tokens_estimated = "true";
      }
      if (outputTokens === undefined || unreportedOutputChars > 0) {
        metadata.output_tokens_estimated = "true";
      }
      if (cacheReads > 0) {
        metadata.cache_read_input_tokens = String(cacheReads);
      }
      if (cacheWrites > 0) {
        metadata.cache_creation_input_tokens = String(cacheWrites);
      }
      if (cacheWrites1h > 0) {
        metadata.ephemeral_1h_input_tokens = String(cacheWrites1h);
      }
      const responsePrice = findModelPrice(responseModel, effective.customPricing);
      const pricedModel = responsePrice ? responseModel : model;
      const price = responsePrice ?? findModelPrice(model, effective.customPricing);
      const openaiCacheRate = OPENAI_CACHE_RATES.get(price?.model ?? "") ?? 1;
      const usedInput = (inputTokens ?? Math.max(1, estimate)) +
        (provider === "anthropic" ? cacheWrites + cacheReads : 0);
      const inputTokenAdjustment = provider === "anthropic"
        ? 0.25 * (cacheWrites - cacheWrites1h) + cacheWrites1h - 0.9 * cacheReads
        : (openaiCacheRate - 1) * Math.min(cacheReads, usedInput);
      call.recordUsage(pricedModel, usedInput, (outputTokens ?? 0) + Math.ceil(unreportedOutputChars / 4), {
        provider,
        featureTag,
        promptPreview: prompt.slice(0, 160),
        latencyMs: performance.now() - started,
        inputTokenAdjustment,
        metadata,
      });
    }

    try {
      const result = await dispatch(body, ...args);
      if (isAsyncIterable(result)) {
        return meterStream(result, observe, finish);
      }
      observe(result);
      finish();
      return result;
    } catch (error) {
      call.cancel();
      throw error;
    }
  }

  const resources = new WeakMap<object, object>();
  function resourceProxy(target: object, provider: Provider): object {
    const existing = resources.get(target);
    if (existing) {
      return existing;
    }
    const proxy = new Proxy(target, {
      get(resource, key) {
        const value = forwardedProperty(resource, key);
        if (key === "create" && typeof value === "function") {
          return (request: Data & RequestAttribution, ...args: unknown[]) =>
            create(provider, value as (request: Data, ...args: unknown[]) => unknown, request, ...args);
        }
        return value;
      },
    });
    resources.set(target, proxy);
    return proxy;
  }

  let chat: object | undefined;
  let wrappedChat: object | undefined;
  return new Proxy(client, {
    get(target, key) {
      if (key === "breakers") {
        return breakers;
      }
      const value = forwardedProperty(target, key);
      if (key === "messages" && data(value)) {
        return resourceProxy(value as object, "anthropic");
      }
      if (key === "chat" && data(value)) {
        if (chat !== value) {
          chat = value as object;
          wrappedChat = new Proxy(chat, {
            get(resource, property) {
              const subresource = forwardedProperty(resource, property);
              return property === "completions" && data(subresource)
                ? resourceProxy(subresource as object, "openai")
                : subresource;
            },
          });
        }
        return wrappedChat;
      }
      return value;
    },
  }) as TokenFuseClient<Client>;
}
