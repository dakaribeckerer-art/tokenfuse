"""Local usage storage and spend auditing."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

from tfuse.models import UsageEvent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_events (
    timestamp_utc TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    feature_tag TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    prompt_hash TEXT NOT NULL,
    prompt_preview TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_events_tenant_timestamp
    ON usage_events (tenant_id, timestamp_utc);

CREATE TABLE IF NOT EXISTS spend_totals (
    scope TEXT NOT NULL,
    period TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    PRIMARY KEY (scope, period, tenant_id)
) WITHOUT ROWID;

CREATE TRIGGER IF NOT EXISTS usage_events_update_spend AFTER INSERT ON usage_events
BEGIN
    INSERT INTO spend_totals (scope, period, tenant_id, cost_usd)
    VALUES ('global_day', substr(NEW.timestamp_utc, 1, 10), '', NEW.cost_usd),
           ('tenant_day', substr(NEW.timestamp_utc, 1, 10), NEW.tenant_id, NEW.cost_usd),
           ('tenant_month', substr(NEW.timestamp_utc, 1, 7), NEW.tenant_id, NEW.cost_usd)
    ON CONFLICT (scope, period, tenant_id) DO UPDATE
        SET cost_usd = spend_totals.cost_usd + excluded.cost_usd;
END;
"""


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _utc_now(now_utc: datetime | None) -> datetime:
    return datetime.now(UTC) if now_utc is None else _as_utc(now_utc)


def _timestamp(value: datetime) -> str:
    return value.isoformat(timespec="microseconds")


class SpendLedger:
    """Append usage to SQLite and optionally mirror each committed event to JSONL."""

    def __init__(self, db_path: Path, jsonl_path: Path | None = None) -> None:
        self._jsonl_path = jsonl_path
        self._record_lock = Lock()
        self._db_lock = Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        try:
            self._db.execute("PRAGMA busy_timeout = 5000")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.executescript(_SCHEMA)
            if str(db_path) == ":memory:":
                self._read_db = self._db
                self._read_lock = self._db_lock
            else:
                # WAL lets spend checks read committed totals while writes are in progress.
                self._read_db = sqlite3.connect(db_path, timeout=5.0, check_same_thread=False)
                self._read_lock = Lock()
        except BaseException:
            self._db.close()
            raise

    def record(self, event: UsageEvent) -> None:
        """Commit usage before appending to the mirror. Mirror errors leave spend committed."""
        timestamp = _timestamp(_as_utc(datetime.fromisoformat(event.timestamp_utc)))
        metadata_json = json.dumps(event.metadata, allow_nan=False)
        line = (
            json.dumps(asdict(event), ensure_ascii=False, allow_nan=False) + "\n"
            if self._jsonl_path is not None
            else None
        )
        with self._record_lock:
            with self._db_lock, self._db:
                self._db.execute(
                    """INSERT INTO usage_events (
                           timestamp_utc, tenant_id, feature_tag, provider, model, input_tokens,
                           output_tokens, cost_usd, prompt_hash, prompt_preview, latency_ms,
                           metadata_json
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        timestamp,
                        event.tenant_id,
                        event.feature_tag,
                        event.provider,
                        event.model,
                        event.input_tokens,
                        event.output_tokens,
                        event.cost_usd,
                        event.prompt_hash,
                        event.prompt_preview,
                        event.latency_ms,
                        metadata_json,
                    ),
                )
            if self._jsonl_path is not None and line is not None:
                with self._jsonl_path.open("a", encoding="utf-8") as mirror:
                    mirror.write(line)

    def _spend(self, scope: str, period: str, tenant_id: str) -> float:
        with self._read_lock:
            row = self._read_db.execute(
                """SELECT cost_usd FROM spend_totals
                   WHERE scope = ? AND period = ? AND tenant_id = ?""",
                (scope, period, tenant_id),
            ).fetchone()
        return 0.0 if row is None else float(row[0])

    def tenant_spend_today_usd(self, tenant_id: str, now_utc: datetime | None = None) -> float:
        return self._spend("tenant_day", _utc_now(now_utc).date().isoformat(), tenant_id)

    def tenant_spend_month_usd(self, tenant_id: str, now_utc: datetime | None = None) -> float:
        return self._spend("tenant_month", _utc_now(now_utc).date().isoformat()[:7], tenant_id)

    def global_spend_today_usd(self, now_utc: datetime | None = None) -> float:
        return self._spend("global_day", _utc_now(now_utc).date().isoformat(), "")

    def tenant_tokens_in_window(
        self, tenant_id: str, window_seconds: int = 60, now_utc: datetime | None = None
    ) -> int:
        end = _utc_now(now_utc)
        start = end - timedelta(seconds=window_seconds)
        with self._read_lock:
            row = self._read_db.execute(
                """SELECT COALESCE(SUM(input_tokens + output_tokens), 0)
                   FROM usage_events
                   WHERE tenant_id = ? AND timestamp_utc > ? AND timestamp_utc <= ?""",
                (tenant_id, _timestamp(start), _timestamp(end)),
            ).fetchone()
        return int(row[0])

    def summarize_by_tenant_and_feature(self) -> list[dict[str, object]]:
        with self._read_lock:
            cursor = self._read_db.execute(
                """SELECT tenant_id, feature_tag, COUNT(*) AS calls,
                          SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
                          SUM(cost_usd) AS cost_usd
                   FROM usage_events
                   GROUP BY tenant_id, feature_tag
                   ORDER BY tenant_id, feature_tag"""
            )
            cursor.row_factory = sqlite3.Row
            return [dict(row) for row in cursor]

    def close(self) -> None:
        with self._record_lock, self._read_lock:
            if self._read_db is not self._db:
                self._read_db.close()
            self._db.close()


_CAMEL_TO_SNAKE_USAGE_KEYS: dict[str, str] = {
    "timestampUtc": "timestamp_utc",
    "tenantId": "tenant_id",
    "featureTag": "feature_tag",
    "inputTokens": "input_tokens",
    "outputTokens": "output_tokens",
    "costUsd": "cost_usd",
    "promptHash": "prompt_hash",
    "promptPreview": "prompt_preview",
    "latencyMs": "latency_ms",
}


def _normalize_jsonl_record(raw: dict[str, object]) -> dict[str, object]:
    if "tenant_id" in raw and "timestamp_utc" in raw:
        return raw
    normalized: dict[str, object] = {}
    for key, value in raw.items():
        mapped = _CAMEL_TO_SNAKE_USAGE_KEYS.get(key, key)
        if mapped == "metadata" and isinstance(value, dict):
            normalized[mapped] = {str(k): str(v) for k, v in value.items()}
        else:
            normalized[mapped] = value
    return normalized


def read_jsonl_events(path: Path) -> list[UsageEvent]:
    events: list[UsageEvent] = []
    with path.open(encoding="utf-8") as mirror:
        for line in mirror:
            stripped = line.strip()
            if not stripped:
                continue
            record = _normalize_jsonl_record(json.loads(stripped))
            events.append(UsageEvent(**record))  # type: ignore[arg-type]
    return events


def audit_usage_events(events: list[UsageEvent], top_n: int = 3) -> dict[str, object]:
    """Rank individual calls and tenant totals, and group repeat hashes within each tenant."""
    if top_n < 0:
        raise ValueError("top_n must be nonnegative")

    prompt_events = sorted(events, key=lambda event: event.cost_usd, reverse=True)
    tenant_costs: dict[str, float] = defaultdict(float)
    repeats: dict[tuple[str, str], list[UsageEvent]] = defaultdict(list)
    for event in events:
        tenant_costs[event.tenant_id] += event.cost_usd
        repeats[event.tenant_id, event.prompt_hash].append(event)

    top_tenants = sorted(tenant_costs.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    loop_clusters = [
        {
            "tenant_id": tenant_id,
            "prompt_hash": prompt_hash,
            "count": len(cluster),
            "cost_usd": sum(event.cost_usd for event in cluster),
        }
        for (tenant_id, prompt_hash), cluster in repeats.items()
        if len(cluster) > 1
    ]
    loop_clusters.sort(key=lambda cluster: (cluster["count"], cluster["cost_usd"]), reverse=True)
    return {
        "top_prompts": [asdict(event) for event in prompt_events[:top_n]],
        "top_tenants": [
            {"tenant_id": tenant_id, "cost_usd": cost} for tenant_id, cost in top_tenants
        ],
        "loop_clusters": loop_clusters,
    }
