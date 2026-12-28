from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean, median
from threading import Event
from time import perf_counter_ns

import pytest

import tfuse.breakers as breakers
from tfuse.breakers import CircuitBreakerEngine, compute_prompt_hash
from tfuse.ledger import SpendLedger, audit_usage_events, read_jsonl_events
from tfuse.models import (
    BreakerConfig,
    BudgetExceededError,
    EmergencyStopError,
    LoopDetectedError,
    ModelPrice,
    RateLimitExceededError,
    UsageEvent,
)
from tfuse.pricing import DEFAULT_PRICING, PricingCatalog


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[SpendLedger]:
    store = SpendLedger(tmp_path / "spend.db")
    try:
        yield store
    finally:
        store.close()


def _event(
    timestamp: datetime, tenant: str, prompt_hash: str, cost: float, feature: str = "chat"
) -> UsageEvent:
    return UsageEvent(
        timestamp_utc=timestamp.isoformat(),
        tenant_id=tenant,
        feature_tag=feature,
        provider="openai",
        model="gpt-4o",
        input_tokens=10,
        output_tokens=5,
        cost_usd=cost,
        prompt_hash=prompt_hash,
        prompt_preview="héllo\nworld",
        latency_ms=20.0,
        metadata={"environment": "test"},
    )


def test_pricing_calculation_and_json_roundtrip(tmp_path: Path) -> None:
    assert set(DEFAULT_PRICING) == {
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
        "o3-mini",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "claude-sonnet-4-20250514",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    }
    catalog = PricingCatalog()
    assert catalog.calculate_cost_usd("gpt-4o", 1_000_000, 500_000) == 7.5
    assert catalog.get("gpt-4o-mini-2024-07-18") == DEFAULT_PRICING["gpt-4o-mini"]
    with pytest.raises(KeyError):
        catalog.get("gpt-4o-unlisted")

    catalog.allow_unknown = True
    path = tmp_path / "pricing.json"
    override = ModelPrice("gpt-4o-mini-2024-07-18", "openai", 0.1, 0.5)
    catalog.upsert(override)
    catalog.save_to_json(path)
    restored = PricingCatalog.load_from_json(path)
    assert restored.get(override.model) == override
    assert restored.get("gpt-4o-mini") == DEFAULT_PRICING["gpt-4o-mini"]
    assert restored.calculate_cost_usd(override.model, 1_000_000, 1_000_000) == 0.6
    assert restored.get("unlisted").output_per_1m_usd >= max(
        price.output_per_1m_usd for price in DEFAULT_PRICING.values()
    )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (BreakerConfig(max_usd_per_tenant_day=2.5), "Daily"),
        (BreakerConfig(max_usd_per_tenant_day=5.0, max_usd_per_tenant_month=2.5), "Monthly"),
    ],
)
def test_tenant_budget_limits(ledger: SpendLedger, config: BreakerConfig, message: str) -> None:
    engine = CircuitBreakerEngine(config, ledger)
    prompt_hash = engine.pre_call_check("tenant-a", "gpt-4o", {"prompt": "hello"})
    event = engine.post_call_record("tenant-a", "gpt-4o", 1_000_000, 0, prompt_hash)
    assert event.cost_usd == 2.5
    with pytest.raises(BudgetExceededError, match=message):
        engine.pre_call_check("tenant-a", "gpt-4o", {"prompt": "next"})
    engine.pre_call_check("tenant-b", "gpt-4o", {"prompt": "hello"})


def test_emergency_stop(ledger: SpendLedger) -> None:
    engine = CircuitBreakerEngine(
        BreakerConfig(emergency_stop=True, max_global_usd_day=2.5), ledger
    )
    with pytest.raises(EmergencyStopError, match="active"):
        engine.pre_call_check("tenant-a", "gpt-4o", "hello")
    engine.set_emergency_stop(False)
    engine.pre_call_check("tenant-a", "gpt-4o", "hello")
    engine.set_emergency_stop(True)
    with pytest.raises(EmergencyStopError, match="active"):
        engine.pre_call_check("tenant-b", "gpt-4o", "hello")
    engine.set_emergency_stop(False)

    ledger.record(_event(datetime.now(UTC), "tenant-a", "hash", 2.5))
    with pytest.raises(EmergencyStopError, match="Global daily"):
        engine.pre_call_check("tenant-b", "gpt-4o", "hello")


def test_unknown_model_is_rejected_before_dispatch(ledger: SpendLedger) -> None:
    config = BreakerConfig(max_usd_per_tenant_day=15.0)
    model = "gpt-4o-unlisted"
    with pytest.raises(KeyError, match=model):
        CircuitBreakerEngine(config, ledger).pre_call_check("tenant-a", model, "hello")

    engine = CircuitBreakerEngine(config, ledger, PricingCatalog(allow_unknown=True))
    prompt_hash = engine.pre_call_check("tenant-a", model, "hello")
    event = engine.post_call_record("tenant-a", model, 1_000_000, 0, prompt_hash)
    assert ledger.tenant_spend_today_usd("tenant-a") == event.cost_usd >= 15.0
    with pytest.raises(BudgetExceededError):
        engine.pre_call_check("tenant-a", model, "next")


@pytest.mark.parametrize(
    ("max_repeat_calls", "repeat_window_size", "message"),
    [(0, 12, "max_repeat_calls"), (-1, 12, "max_repeat_calls"), (3, 2, "repeat_window_size")],
)
def test_invalid_loop_configuration(
    ledger: SpendLedger, max_repeat_calls: int, repeat_window_size: int, message: str
) -> None:
    config = BreakerConfig(
        max_repeat_calls=max_repeat_calls, repeat_window_size=repeat_window_size
    )
    with pytest.raises(ValueError, match=message):
        CircuitBreakerEngine(config, ledger)


def test_fourth_repeat_is_blocked_then_ages_out(ledger: SpendLedger) -> None:
    engine = CircuitBreakerEngine(BreakerConfig(max_repeat_calls=3, repeat_window_size=3), ledger)
    payload = {"tool": "search", "arguments": {"query": "hello", "limit": 10}}
    reordered = {"arguments": {"limit": 10, "query": "hello"}, "tool": "search"}
    prompt_hash = compute_prompt_hash("gpt-4o", payload)
    assert len(prompt_hash) == 16
    assert prompt_hash != compute_prompt_hash("gpt-4o-mini", payload)
    for form in (payload, reordered, payload):
        assert engine.pre_call_check("tenant-a", "gpt-4o", form) == prompt_hash
    with pytest.raises(LoopDetectedError):
        engine.pre_call_check("tenant-a", "gpt-4o", reordered)
    assert engine.pre_call_check("tenant-b", "gpt-4o", reordered) == prompt_hash
    engine.pre_call_check("tenant-a", "gpt-4o", "different")
    assert engine.pre_call_check("tenant-a", "gpt-4o", payload) == prompt_hash


def test_token_rate_limit_reconciles_actuals_and_expires(
    ledger: SpendLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = 100.0
    monkeypatch.setattr(breakers, "monotonic", lambda: clock)
    engine = CircuitBreakerEngine(BreakerConfig(max_tokens_per_minute=100), ledger)
    first = engine.pre_call_check("tenant-a", "gpt-4o", "first", estimated_tokens=70)
    with pytest.raises(RateLimitExceededError):
        engine.pre_call_check("tenant-a", "gpt-4o", "second", estimated_tokens=40)
    engine.pre_call_check("tenant-b", "gpt-4o", "second", estimated_tokens=100)
    engine.post_call_record("tenant-a", "gpt-4o", 20, 10, first)

    clock = 130.0
    engine.pre_call_check("tenant-a", "gpt-4o", "second", estimated_tokens=70)
    with pytest.raises(RateLimitExceededError):
        engine.pre_call_check("tenant-a", "gpt-4o", "third")
    clock = 160.0
    engine.pre_call_check("tenant-a", "gpt-4o", "third", estimated_tokens=30)
    with pytest.raises(RateLimitExceededError):
        engine.pre_call_check("tenant-a", "gpt-4o", "fourth", estimated_tokens=1)


def test_sqlite_jsonl_persistence_and_audit(tmp_path: Path) -> None:
    db_path, mirror_path = tmp_path / "spend.db", tmp_path / "spend.jsonl"
    now = datetime(2026, 12, 15, 0, 0, 30, tzinfo=UTC)
    events = [
        _event(now - timedelta(seconds=40), "a", "loop", 5.0),
        _event(now, "a", "loop", 2.0),
        _event(now, "a", "search", 4.0, "search"),
        _event(now, "b", "loop", 8.0),
        _event(now, "c", "report", 6.0),
        _event(now, "d", "small", 1.0),
        _event(now - timedelta(seconds=60), "e", "cutoff", 0.5),
        _event(now - timedelta(days=31), "a", "previous-month", 0.1),
    ]
    store = SpendLedger(db_path, jsonl_path=mirror_path)
    try:
        for event in events:
            store.record(event)
    finally:
        store.close()

    restored = SpendLedger(db_path, jsonl_path=mirror_path)
    try:
        assert restored.tenant_spend_today_usd("a", now) == 6.0
        assert restored.tenant_spend_month_usd("a", now) == 11.0
        assert restored.global_spend_today_usd(now) == 21.0
        assert restored.tenant_tokens_in_window("a", now_utc=now) == 45
        assert restored.tenant_tokens_in_window("a", window_seconds=40, now_utc=now) == 30
        assert restored.tenant_tokens_in_window("e", now_utc=now) == 0
        assert restored.summarize_by_tenant_and_feature()[:2] == [
            {
                "tenant_id": "a",
                "feature_tag": "chat",
                "calls": 3,
                "input_tokens": 30,
                "output_tokens": 15,
                "cost_usd": pytest.approx(7.1),
            },
            {
                "tenant_id": "a",
                "feature_tag": "search",
                "calls": 1,
                "input_tokens": 10,
                "output_tokens": 5,
                "cost_usd": 4.0,
            },
        ]
    finally:
        restored.close()

    connection = sqlite3.connect(db_path)
    try:
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert connection.execute("SELECT COUNT(*) FROM usage_events").fetchone() == (len(events),)
    finally:
        connection.close()
    mirrored = read_jsonl_events(mirror_path)
    assert mirrored == events
    audit = audit_usage_events(mirrored)
    assert audit == {
        "top_prompts": [vars(events[index]) for index in (3, 4, 0)],
        "top_tenants": [
            {"tenant_id": "a", "cost_usd": pytest.approx(11.1)},
            {"tenant_id": "b", "cost_usd": 8.0},
            {"tenant_id": "c", "cost_usd": 6.0},
        ],
        "loop_clusters": [{"tenant_id": "a", "prompt_hash": "loop", "count": 2, "cost_usd": 7.0}],
    }


def test_failed_mirror_write_preserves_committed_spend(tmp_path: Path) -> None:
    store = SpendLedger(tmp_path / "spend.db", jsonl_path=tmp_path)
    now = datetime.now(UTC)
    try:
        with pytest.raises(IsADirectoryError):
            store.record(_event(now, "a", "hash", 2.5))
        assert store.summarize_by_tenant_and_feature()[0]["calls"] == 1
        assert store.global_spend_today_usd(now) == 2.5
    finally:
        store.close()


def test_failed_sqlite_commit_does_not_append_to_mirror(tmp_path: Path) -> None:
    mirror_path = tmp_path / "spend.jsonl"
    store = SpendLedger(tmp_path / "spend.db", jsonl_path=mirror_path)
    now = datetime.now(UTC)
    committed = _event(now, "a", "committed", 2.5)
    try:
        store._db.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE test_parent (id INTEGER PRIMARY KEY);
            CREATE TABLE test_child (
                parent_id INTEGER REFERENCES test_parent (id) DEFERRABLE INITIALLY DEFERRED
            );
            CREATE TRIGGER test_fail_commit AFTER INSERT ON usage_events
            WHEN NEW.prompt_hash = 'rejected'
            BEGIN
                INSERT INTO test_child (parent_id) VALUES (1);
            END;
            """
        )
        store.record(committed)
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            store.record(_event(now, "a", "rejected", 10.0))
        assert store.global_spend_today_usd(now) == 2.5
        assert read_jsonl_events(mirror_path) == [committed]
    finally:
        store.close()


def test_breaker_checks_continue_during_a_mirror_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror_path = tmp_path / "spend.jsonl"
    started, release = Event(), Event()
    open_path = Path.open

    def open_with_delay(path: Path, *args, **kwargs):
        if path == mirror_path:
            started.set()
            assert release.wait(timeout=10)
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_with_delay)
    store = SpendLedger(tmp_path / "spend.db", jsonl_path=mirror_path)
    try:
        engine = CircuitBreakerEngine(
            BreakerConfig(max_usd_per_tenant_day=2.5, max_tokens_per_minute=1_000_000),
            store,
        )
        prompt_hash = engine.pre_call_check("tenant-a", "gpt-4o", "first", estimated_tokens=1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            write = pool.submit(
                engine.post_call_record, "tenant-a", "gpt-4o", 1_000_000, 0, prompt_hash
            )
            try:
                assert started.wait(timeout=5)
                check = pool.submit(engine.pre_call_check, "tenant-b", "gpt-4o", "next")
                assert check.result(timeout=5) == compute_prompt_hash("gpt-4o", "next")
                denied = pool.submit(engine.pre_call_check, "tenant-a", "gpt-4o", "next")
                with pytest.raises(BudgetExceededError):
                    denied.result(timeout=5)
            finally:
                release.set()
            assert write.result(timeout=5).cost_usd == 2.5
    finally:
        store.close()


def test_pre_call_overhead_under_two_milliseconds(
    ledger: SpendLedger, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = CircuitBreakerEngine(
        BreakerConfig(
            max_global_usd_day=100.0,
            max_usd_per_tenant_day=10.0,
            max_usd_per_tenant_month=20.0,
            max_tokens_per_minute=100_000,
        ),
        ledger,
    )
    samples_ms = []
    for index in range(200):
        payload = {"messages": [{"role": "user", "content": f"Prompt {index}"}]}
        start = perf_counter_ns()
        prompt_hash = engine.pre_call_check("tenant", "gpt-4o", payload, estimated_tokens=100)
        samples_ms.append((perf_counter_ns() - start) / 1_000_000)
        engine.post_call_record("tenant", "gpt-4o", 40, 60, prompt_hash)

    median_ms, mean_ms = median(samples_ms), mean(samples_ms)
    with capsys.disabled():
        print(f"\n200 pre_call_check calls, median {median_ms:.3f} ms and mean {mean_ms:.3f} ms")
    assert median_ms < 2.0
    assert mean_ms < 2.0
