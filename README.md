# TokenFuse

[![CI](https://github.com/dakaribeckerer-art/tokenfuse/actions/workflows/ci.yml/badge.svg)](https://github.com/dakaribeckerer-art/tokenfuse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Local-First Per-Tenant LLM Cost & Loop Circuit-Breaker SDK (Python 3.12 + TypeScript) — Zero External Proxy, `<2 ms` Overhead, Intent-Router, and CLI Spend Auditor.**

![TokenFuse Demo](assets/demo.gif)

## Why TokenFuse?

- **Zero External Proxy:** API keys never leave your client process — drop-in wrapper for OpenAI & Anthropic SDKs (sync, async, and streaming).
- **4 Hard In-Process Circuit Breakers (`<2 ms` hot-path check):**
  1. Per-tenant daily & monthly USD budget limits (`BudgetExceededError`)
  2. Global emergency stop switch & global daily cap (`EmergencyStopError`)
  3. Agent retry-loop detector over rolling prompt/tool-call hashes (`LoopDetectedError`)
  4. Sliding-window Tokens-Per-Minute (TPM) rate limiter (`RateLimitExceededError`)
- **Declarative Intent-Router:** Routes lightweight classification/extraction calls to cheap models (`gpt-4o-mini` / `claude-3-5-haiku`) and reserves frontier models for final reasoning steps (3–4× bill reduction).
- **Local SQLite WAL + JSONL Ledger & CLI (`tokenfuse`):** `tokenfuse report`, `tokenfuse audit ./usage.jsonl` (top-3 most expensive prompts/tenants + loop clusters), and updatable `tokenfuse pricing`.

## Python Quickstart

```python
from tokenfuse import TokenFuse, BudgetExceededError, LoopDetectedError

client = TokenFuse(
    openai_client,
    max_usd_per_tenant_day=0.05,
    max_repeat_calls=3,
    db_path="./spend.db",
    jsonl_path="./usage.jsonl",
)

resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Summarize ticket #42"}],
    tenant_id="acme-corp",
    feature_tag="support-bot",
)
```

## TypeScript Quickstart (`ts/`)

```ts
import { createTokenFuse } from "@tokenfuse/sdk";

const client = createTokenFuse(openaiClient, {
  maxUsdPerTenantDay: 0.05,
  maxRepeatCalls: 3,
  jsonlPath: "./usage.jsonl",
});
```

## CLI

```bash
tokenfuse report --db ./spend.db
tokenfuse audit ./usage.jsonl --top 3
tokenfuse pricing
```

## License

MIT
