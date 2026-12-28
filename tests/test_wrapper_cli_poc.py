from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from gc import collect
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import perf_counter
from types import SimpleNamespace
from typing import Any
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

from tfuse import (
    BudgetExceededError,
    IntentRouter,
    LoopDetectedError,
    PricingCatalog,
    RouteRule,
    TokenFuse,
    tokenfuse_context,
)
from tfuse.cli import app
from tfuse.ledger import read_jsonl_events


class _MockOpenAI(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(data)
        result = {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 1_767_225_600,
            "model": data["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Mock reply"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 1600, "total_tokens": 3600},
        }
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _MockServer(ThreadingHTTPServer):
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        super().__init__(("127.0.0.1", 0), _MockOpenAI)


class _HttpCompletions:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.last_response: dict[str, Any] | None = None

    def create(self, *, model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        request = Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps({"model": model, "messages": messages}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            result: dict[str, Any] = json.load(response)
        self.last_response = result
        return result


def _client(completions: object) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _messages(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


@pytest.fixture(scope="module")
def mock_api() -> Iterator[tuple[_MockServer, _HttpCompletions]]:
    with _MockServer() as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server, _HttpCompletions(f"http://127.0.0.1:{server.server_port}")
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_http_loop_breaker(mock_api: tuple[_MockServer, _HttpCompletions]) -> None:
    server, completions = mock_api
    client = TokenFuse(_client(completions), max_usd_per_tenant_day=1.00, max_repeat_calls=3)
    before = len(server.requests)
    try:
        for _ in range(3):
            response = client.chat.completions.create(model="gpt-4o", messages=_messages("repeat"))
            assert response is completions.last_response
            assert response["usage"]["total_tokens"] == 3600
        with pytest.raises(LoopDetectedError):
            started = perf_counter()
            try:
                client.chat.completions.create(model="gpt-4o", messages=_messages("repeat"))
            finally:
                elapsed = perf_counter() - started
        assert elapsed < 0.002
        assert len(server.requests) - before == 3
        assert client.ledger.tenant_spend_today_usd("default") == pytest.approx(0.063)
    finally:
        client.ledger.close()


def test_http_budget_breaker(mock_api: tuple[_MockServer, _HttpCompletions]) -> None:
    server, completions = mock_api
    client = TokenFuse(_client(completions), max_usd_per_tenant_day=0.05, max_repeat_calls=50)
    before = len(server.requests)
    try:
        for index in range(3):
            assert client.ledger.tenant_spend_today_usd("default") < 0.05
            client.chat.completions.create(model="gpt-4o", messages=_messages(f"prompt {index}"))
        assert client.ledger.tenant_spend_today_usd("default") == pytest.approx(0.063)
        with pytest.raises(BudgetExceededError):
            client.chat.completions.create(model="gpt-4o", messages=_messages("new prompt"))
        assert len(server.requests) - before == 3
    finally:
        client.ledger.close()


def test_anthropic_sync_and_context(tmp_path: Path) -> None:
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=120, output_tokens=15))

    def create(*, model: str, messages: list[dict[str, str]], max_tokens: int) -> object:
        assert model == "claude-3-5-haiku-20241022"
        assert messages == _messages("Classify the message")
        assert max_tokens == 120
        return response

    mirror = tmp_path / "usage.jsonl"
    client = TokenFuse(
        SimpleNamespace(messages=SimpleNamespace(create=create)),
        router=IntentRouter(),
        jsonl_path=mirror,
    )
    try:
        with tokenfuse_context(tenant_id="tenant-from-context", feature_tag="intake"):
            with tokenfuse_context(feature_tag="classification"):
                assert client.messages.create(
                    model="claude-sonnet-4-20250514", messages=_messages("Classify the message"),
                    max_tokens=120, intent="classification",
                ) is response
            client.messages.create(
                model="claude-sonnet-4-20250514", messages=_messages("Classify the message"),
                max_tokens=120, tenant_id="explicit-tenant",
            )
        events = read_jsonl_events(mirror)
        assert [(event.tenant_id, event.feature_tag) for event in events] == [
            ("tenant-from-context", "classification"), ("explicit-tenant", "intake")
        ]
        assert events[0].provider == "anthropic"
        assert (events[0].input_tokens, events[0].output_tokens) == (120, 15)
        assert events[0].cost_usd == pytest.approx((120 * 0.80 + 15 * 4.00) / 1_000_000)
    finally:
        client.ledger.close()


def test_sdk_objects_are_preserved_and_hashed_as_prompt_data() -> None:
    class OpenAIMessage:
        def __iter__(self) -> Iterator[tuple[str, str]]:
            return iter(self.fields.items())

        fields = {"role": "assistant", "content": "OpenAI reply"}

        def model_dump(self, *, mode: str, exclude_unset: bool) -> dict[str, str]:
            return self.fields

    class AnthropicBlock:
        def __iter__(self) -> Iterator[tuple[str, str]]:
            return iter(self.fields.items())

        fields = {"type": "text", "text": "Anthropic reply"}

        def dict(self, *, exclude_unset: bool) -> dict[str, str]:
            return self.fields

    openai_reply = OpenAIMessage()
    block = AnthropicBlock()
    openai_messages = [openai_reply]
    anthropic_messages = [{"role": "assistant", "content": [block]}]

    def openai_create(*, model: str, messages: list[object]) -> object:
        assert messages is openai_messages
        assert messages[0] is openai_reply
        return {"usage": {"prompt_tokens": 16, "completion_tokens": 1}}

    def anthropic_create(*, model: str, messages: list[dict[str, Any]]) -> object:
        assert messages is anthropic_messages
        assert messages[0]["content"][0] is block
        return {"usage": {"input_tokens": 12, "output_tokens": 1}}

    raw = _client(SimpleNamespace(create=openai_create))
    raw.messages = SimpleNamespace(create=anthropic_create)
    client = TokenFuse(raw, max_repeat_calls=1)
    try:
        client.chat.completions.create(model="gpt-4o", messages=openai_messages)
        client.messages.create(model="claude-sonnet-4-20250514", messages=anthropic_messages)
        with pytest.raises(LoopDetectedError):
            client.chat.completions.create(model="gpt-4o", messages=[openai_reply.fields])
        with pytest.raises(LoopDetectedError):
            client.messages.create(
                model="claude-sonnet-4-20250514",
                messages=[{"role": "assistant", "content": [block.fields]}],
            )
    finally:
        client.ledger.close()


def test_anthropic_cache_prices_are_used_for_spend_and_budget(tmp_path: Path) -> None:
    usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 600,
        "cache_creation": {"ephemeral_5m_input_tokens": 200, "ephemeral_1h_input_tokens": 400},
    }

    def create(*, model: str, messages: list[dict[str, str]]) -> object:
        return {"usage": usage}

    expected = (100 * 3 + 1000 * 0.3 + 200 * 3.75 + 400 * 6 + 20 * 15) / 1_000_000
    mirror = tmp_path / "usage.jsonl"
    client = TokenFuse(
        SimpleNamespace(messages=SimpleNamespace(create=create)),
        jsonl_path=mirror,
        max_usd_per_tenant_day=0.005,
    )
    try:
        for prompt in ("first", "second"):
            client.messages.create(model="claude-sonnet-4-20250514", messages=_messages(prompt))
        with pytest.raises(BudgetExceededError):
            client.messages.create(model="claude-sonnet-4-20250514", messages=_messages("third"))
        first, second = read_jsonl_events(mirror)
        assert (first.input_tokens, first.output_tokens) == (1700, 20)
        assert first.cost_usd == second.cost_usd == pytest.approx(expected)
        assert client.ledger.tenant_spend_today_usd("default") == pytest.approx(2 * expected)
    finally:
        client.ledger.close()


def test_async_wrapper(mock_api: tuple[_MockServer, _HttpCompletions]) -> None:
    _, completions = mock_api

    async def create(*, model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        return await asyncio.to_thread(completions.create, model=model, messages=messages)

    async def run() -> None:
        client = TokenFuse(_client(SimpleNamespace(create=create)), max_repeat_calls=1)
        try:
            with tokenfuse_context(tenant_id="async-tenant"):
                response = await client.chat.completions.create(
                    model="gpt-4o", messages=_messages("async"), feature_tag="async-feature"
                )
                blocked = client.chat.completions.create(
                    model="gpt-4o", messages=_messages("async")
                )
                with pytest.raises(LoopDetectedError):
                    await blocked
            assert response is completions.last_response
            row, = client.ledger.summarize_by_tenant_and_feature()
            assert row == {
                "tenant_id": "async-tenant", "feature_tag": "async-feature", "calls": 1,
                "input_tokens": 2000, "output_tokens": 1600, "cost_usd": pytest.approx(0.021),
            }
        finally:
            client.ledger.close()

    asyncio.run(run())


@pytest.mark.parametrize("options", [None, {}, {"include_usage": True}])
def test_openai_sync_stream_accounts_final_usage(options: dict[str, bool] | None) -> None:
    chunks = [
        SimpleNamespace(choices=["delta"], usage=None),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(
                prompt_tokens=20, completion_tokens=7,
                prompt_tokens_details=SimpleNamespace(cached_tokens=8),
            ),
        ),
    ]

    def create(
        *, model: str, messages: list[dict[str, str]], stream: bool, stream_options: dict[str, bool]
    ) -> Iterator[SimpleNamespace]:
        assert stream and stream_options == {"include_usage": True}
        assert messages == _messages("stream")
        return iter(chunks)

    client = TokenFuse(_client(SimpleNamespace(create=create)))
    try:
        with client.chat.completions.create(
            model="gpt-4o", messages=iter(_messages("stream")), stream=True,
            **({} if options is None else {"stream_options": options}),
        ) as stream:
            assert next(stream) is chunks[0]
            assert client.ledger.summarize_by_tenant_and_feature() == []
            if options and options["include_usage"]:
                assert next(stream) is chunks[1]
            with pytest.raises(StopIteration):
                next(stream)
        row, = client.ledger.summarize_by_tenant_and_feature()
        assert (row["calls"], row["input_tokens"], row["output_tokens"]) == (1, 20, 7)
        assert row["cost_usd"] == pytest.approx(0.00011)
    finally:
        client.ledger.close()


def test_openai_stream_with_minimal_client() -> None:
    chunk = {"usage": {"prompt_tokens": 9, "completion_tokens": 2}}

    def create(*, model: str, messages: list[dict[str, str]], stream: bool) -> Iterator[object]:
        assert stream
        yield chunk

    client = TokenFuse(_client(SimpleNamespace(create=create)))
    try:
        received, = client.chat.completions.create(
            model="gpt-4o", messages=_messages("minimal stream"), stream=True
        )
        assert received is chunk
        row, = client.ledger.summarize_by_tenant_and_feature()
        assert (row["calls"], row["input_tokens"], row["output_tokens"]) == (1, 9, 2)
    finally:
        client.ledger.close()


@pytest.mark.parametrize("abandoned", [False, True])
def test_openai_stream_without_reported_usage_is_charged(
    tmp_path: Path, abandoned: bool
) -> None:
    chunks = [{"choices": [{"delta": {"content": "12345678"}}]}]

    def create(
        *, model: str, messages: list[dict[str, str]], stream: bool, stream_options: dict[str, bool]
    ) -> Iterator[object]:
        assert stream and stream_options == {"include_usage": False}
        return iter(chunks)

    mirror = tmp_path / "usage.jsonl"
    client = TokenFuse(
        _client(SimpleNamespace(create=create)), jsonl_path=mirror, max_usd_per_tenant_day=0.00002
    )
    try:
        stream = client.chat.completions.create(
            model="gpt-4o", messages=_messages("prompt tokens"), stream=True,
            stream_options={"include_usage": False},
        )
        if abandoned:
            for chunk in stream:
                assert chunk is chunks[0]
                break
            del stream
            collect()
        else:
            assert list(stream) == chunks
            stream.close()
        with pytest.raises(BudgetExceededError):
            client.chat.completions.create(model="gpt-4o", messages=_messages("second prompt"))
        event, = read_jsonl_events(mirror)
        assert (event.input_tokens, event.output_tokens) == (4, 2)
        assert event.cost_usd == pytest.approx(0.00003)
        assert event.metadata["input_tokens_estimated"] == "true"
        assert event.metadata["output_tokens_estimated"] == "true"
    finally:
        client.ledger.close()


def test_abandoned_async_stream_uses_partial_counts() -> None:
    async def create(
        *, model: str, messages: list[dict[str, str]], stream: bool
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "message_start", "message": {"usage": {"input_tokens": 16}}}
        yield {"type": "content_block_delta", "delta": {"text": "12345678"}}

    async def run() -> None:
        client = TokenFuse(SimpleNamespace(messages=SimpleNamespace(create=create)))
        try:
            stream = client.messages.create(
                model="claude-sonnet-4-20250514", messages=_messages("stream"), stream=True
            )
            async for event in stream:
                if event["type"] == "content_block_delta":
                    break
            del stream
            collect()
            row, = client.ledger.summarize_by_tenant_and_feature()
            assert (row["calls"], row["input_tokens"], row["output_tokens"]) == (1, 16, 2)
        finally:
            client.ledger.close()

    asyncio.run(run())


def test_anthropic_async_stream_accounts_cumulative_usage() -> None:
    events = [
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 30, "output_tokens": 1,
                    "cache_creation_input_tokens": 25, "cache_read_input_tokens": 50,
                },
            },
        },
        {"type": "content_block_delta", "delta": {"text": "hello"}},
        {"type": "message_delta", "usage": {"input_tokens": None, "output_tokens": 4}},
        {"type": "message_delta", "usage": {"output_tokens": 9}},
        {"type": "message_stop"},
    ]

    async def stream_events() -> AsyncIterator[dict[str, Any]]:
        for event in events:
            yield event

    async def create(
        *, model: str, messages: list[dict[str, str]], max_tokens: int, stream: bool
    ) -> AsyncIterator[dict[str, Any]]:
        assert stream
        return stream_events()

    async def run() -> None:
        client = TokenFuse(SimpleNamespace(messages=SimpleNamespace(create=create)))
        try:
            stream = await client.messages.create(
                model="claude-sonnet-4-20250514", messages=_messages("stream"),
                max_tokens=50, stream=True,
            )
            async with stream:
                received = [event async for event in stream]
            assert len(received) == len(events)
            assert all(
                actual is original for actual, original in zip(received, events, strict=True)
            )
            row, = client.ledger.summarize_by_tenant_and_feature()
            assert (row["calls"], row["input_tokens"], row["output_tokens"]) == (1, 105, 9)
            assert row["cost_usd"] == pytest.approx((30 * 3 + 25 * 3.75 + 50 * 0.3 + 9 * 15) / 1e6)
        finally:
            client.ledger.close()

    asyncio.run(run())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_intent_router_workflow_saves_more_than_threefold(provider: str) -> None:
    prices = PricingCatalog()
    router = IntentRouter(pricing=prices)
    workflow = [
        ("classification", 8000, 30), ("extraction", 4000, 200), ("reasoning", 350, 125),
    ]
    baseline_total = routed_total = 0.0
    for intent, inputs, outputs in workflow:
        decision = router.route(
            intent, intent=intent, provider=provider, input_tokens=inputs, output_tokens=outputs
        )
        baseline = prices.calculate_cost_usd(decision.baseline_model, inputs, outputs)
        selected = prices.calculate_cost_usd(decision.selected_model, inputs, outputs)
        assert decision.intent == intent
        assert decision.estimated_savings_ratio == pytest.approx(1 - selected / baseline)
        assert (decision.selected_model == decision.baseline_model) == (intent == "reasoning")
        baseline_total += baseline
        routed_total += selected
    assert baseline_total / routed_total > 3


def test_declarative_routing_keywords_priority_and_length() -> None:
    router = IntentRouter([
        RouteRule("extraction", "gpt-4o", keywords=("extract",)),
        RouteRule("extraction", "gpt-4o-mini", 20, ("extract",), priority=5),
    ])
    assert router.route("EXTRACT names").selected_model == "gpt-4o-mini"
    assert router.route("Extract names from the full transcript").selected_model == "gpt-4o"
    assert router.route("Please find names", intent="extraction").selected_model == "gpt-4o-mini"


def test_cli_end_to_end(
    mock_api: tuple[_MockServer, _HttpCompletions], tmp_path: Path
) -> None:
    _, completions = mock_api
    db, mirror = tmp_path / "spend.db", tmp_path / "usage.jsonl"
    client = TokenFuse(_client(completions), db_path=db, jsonl_path=mirror)
    try:
        for tenant, feature, prompt in [
            ("acme", "billing", "retry"), ("acme", "billing", "retry"),
            ("acme", "search", "different"), ("beta", "billing", "retry"),
        ]:
            client.chat.completions.create(
                model="gpt-4o", messages=_messages(prompt), tenant_id=tenant, feature_tag=feature
            )
    finally:
        client.ledger.close()

    runner = CliRunner()
    report = runner.invoke(app, ["report", "--db", str(db)])
    assert report.exit_code == 0, report.output
    assert "acme" in report.output and "billing" in report.output and "$0.042000" in report.output
    db_report = runner.invoke(app, ["report", "--db", str(db), "--json"])
    log_report = runner.invoke(app, ["report", "--jsonl", str(mirror), "--json"])
    assert db_report.exit_code == log_report.exit_code == 0
    rows = json.loads(db_report.output)
    assert rows == json.loads(log_report.output)
    assert rows[0] == {
        "tenant_id": "acme", "feature_tag": "billing", "calls": 2,
        "input_tokens": 4000, "output_tokens": 3200, "cost_usd": pytest.approx(0.042),
    }

    audit = runner.invoke(app, ["audit", str(mirror)])
    assert audit.exit_code == 0, audit.output
    for heading in ("Most expensive prompts", "Most expensive tenants", "Retry-loop clusters"):
        assert heading in audit.output
    audit_json = runner.invoke(app, ["audit", str(mirror), "--json"])
    assert audit_json.exit_code == 0, audit_json.output
    results = json.loads(audit_json.output)
    assert len(results["top_prompts"]) == 3
    assert results["top_tenants"][0] == {"tenant_id": "acme", "cost_usd": pytest.approx(0.063)}
    cluster, = results["loop_clusters"]
    assert cluster["tenant_id"] == "acme" and cluster["count"] == 2
    assert cluster["cost_usd"] == pytest.approx(0.042)

    pricing = runner.invoke(app, ["pricing"])
    assert pricing.exit_code == 0, pricing.output
    assert "gpt-4o-mini" in pricing.output
    pricing_json = runner.invoke(app, ["pricing", "--json"])
    assert pricing_json.exit_code == 0, pricing_json.output
    models = {price["model"]: price for price in json.loads(pricing_json.output)}
    assert models["gpt-4o"]["input_per_1m_usd"] == 2.50
