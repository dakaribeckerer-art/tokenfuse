# Changelog

## 0.1.0 — 2026-12-28

- Python 3.12 in-process SDK (`tokenfuse` / `tfuse`) with 4 hard circuit breakers (`BudgetExceededError`, `EmergencyStopError`, `LoopDetectedError`, `RateLimitExceededError`) at `<2 ms` overhead.
- Drop-in OpenAI and Anthropic client wrappers supporting sync, async, and streaming responses with SQLite WAL + JSONL logging by `tenant_id` and `feature_tag`.
- Declarative `IntentRouter` and updatable JSON model pricing catalog.
- Typer CLI (`tokenfuse report`, `tokenfuse audit`, `tokenfuse pricing`).
- Companion TypeScript SDK (`ts/`, `@tokenfuse/sdk`) mirroring all 4 circuit breakers, streaming OpenAI/Anthropic wrappers, and `IntentRouter`.
