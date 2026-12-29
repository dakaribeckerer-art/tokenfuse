"""Real-world polyglot E2E & FinOps value proof for TokenFuse (Python + TypeScript + CLI)."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from tfuse.breakers import compute_prompt_hash
from tfuse.models import BreakerConfig, BudgetExceededError
from tfuse.router import IntentRouter
from tfuse.wrapper import TokenFuse, tokenfuse_context

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeOpenAICompletions:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **kwargs: object) -> object:
        self.calls += 1
        model = str(kwargs.get("model", "gpt-4o"))
        if kwargs.get("stream"):

            def _gen() -> Iterator[object]:
                delta = SimpleNamespace(content="ok")
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=2_000,
                        completion_tokens=200,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=1_000),
                    ),
                )

            return _gen()
        return SimpleNamespace(
            model=model,
            choices=[SimpleNamespace(message=SimpleNamespace(content="done"))],
            usage=SimpleNamespace(
                prompt_tokens=4_000,
                completion_tokens=500,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.completions_impl = _FakeOpenAICompletions()
        self.chat = SimpleNamespace(completions=self.completions_impl)


def test_polyglot_ts_and_python_shared_jsonl_cli_audit(tmp_path: Path) -> None:
    """Prove TS SDK (@tokenfuse/sdk) and Python SDK share one JSONL audited by `tokenfuse` CLI."""
    shared_jsonl = tmp_path / "polyglot_usage.jsonl"
    sqlite_db = tmp_path / "tokenfuse.db"

    ts_dist = (REPO_ROOT / "ts" / "dist" / "index.js").as_posix()
    node_script = "\n".join([
        f"import * as tf from {json.dumps(ts_dist)};",
        "const engine = new tf.CircuitBreakerEngine({",
        "  maxUsdPerTenantDay: 5.0,",
        "  maxRepeatCalls: 3,",
        "  repeatWindowSize: 12,",
        f"  jsonlPath: {json.dumps(str(shared_jsonl))},",
        "});",
        "const router = new tf.IntentRouter();",
        'const dec = router.route("Classify customer ticket #881 into billing or auth", {',
        '  provider: "openai", inputTokens: 1200, outputTokens: 60,',
        "});",
        "const stuck = {",
        '  messages: [{ role: "user", content: "SELECT * FROM retry_same_tool" }],',
        "  temperature: 0.5,",
        "};",
        "let blockedAt = -1;",
        "for (let i = 1; i <= 20; i++) {",
        "  try {",
        '    const call = engine.beginCall("tenant-web-ts", dec.selectedModel, stuck, 500);',
        "    call.recordUsage(dec.selectedModel, 1200, 60, {",
        '      featureTag: "ticket-classifier",',
        '      provider: "openai",',
        '      promptPreview: "Classify ticket loop",',
        "      latencyMs: 42.5,",
        '      metadata: { runtime: "node24" },',
        "    });",
        "  } catch (err) {",
        "    if (err instanceof tf.LoopDetectedError) { blockedAt = i; break; }",
        "    throw err;",
        "  }",
        "}",
        "console.log(JSON.stringify({",
        "  blockedAt,",
        "  hash: tf.computePromptHash(dec.selectedModel, stuck),",
        "  selectedModel: dec.selectedModel,",
        "  savingsRatio: dec.estimatedSavingsRatio,",
        "}));",
    ])
    ts_proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    ts_summary = json.loads(ts_proc.stdout.strip())
    assert ts_summary["blockedAt"] == 4, "TS loop breaker must stop runaway loop at call #4"
    assert ts_summary["selectedModel"] == "gpt-4o-mini"
    assert ts_summary["savingsRatio"] >= 0.90, "IntentRouter must save >=90% on classification"

    py_payload = {
        "messages": [{"role": "user", "content": "SELECT * FROM retry_same_tool"}],
        "temperature": 0.5,
    }
    py_hash = compute_prompt_hash("gpt-4o-mini", py_payload)
    assert ts_summary["hash"] == py_hash

    raw_client = _FakeOpenAIClient()
    client = TokenFuse(
        raw_client,
        db_path=sqlite_db,
        jsonl_path=shared_jsonl,
        router=IntentRouter(),
        config=BreakerConfig(max_usd_per_tenant_day=0.05, max_repeat_calls=3),
    )
    try:
        with tokenfuse_context(tenant_id="tenant-api-py", feature_tag="deep-synthesis"):
            client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Synthesize Q4 incident root causes"}],
            )
            stream = client.chat.completions.create(
                model="gpt-4o",
                stream=True,
                messages=[{"role": "user", "content": "Stream cached follow-up mitigation table"}],
            )
            assert len(list(stream)) == 1

        calls_before_block = raw_client.completions_impl.calls
        with (
            pytest.raises(BudgetExceededError),
            tokenfuse_context(tenant_id="tenant-api-py", feature_tag="deep-synthesis"),
        ):
            for i in range(5):
                client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": f"Large synthesis batch #{i}"}],
                )
        assert raw_client.completions_impl.calls < calls_before_block + 5
    finally:
        client.ledger.close()

    # Run real installed `tokenfuse` CLI against the mixed TS + Python JSONL log
    cli_exe = Path(sys.executable).with_name("tokenfuse")
    report_proc = subprocess.run(
        [str(cli_exe), "report", "--jsonl", str(shared_jsonl), "--json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    report_rows = json.loads(report_proc.stdout)
    by_tenant = {row["tenant_id"]: row for row in report_rows}
    assert by_tenant["tenant-web-ts"]["calls"] == 3
    assert by_tenant["tenant-web-ts"]["input_tokens"] == 3_600
    assert by_tenant["tenant-api-py"]["calls"] == raw_client.completions_impl.calls == 4

    audit_proc = subprocess.run(
        [str(cli_exe), "audit", str(shared_jsonl), "--top", "5", "--json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    audit_data = json.loads(audit_proc.stdout)
    assert any(
        c["tenant_id"] == "tenant-web-ts" and c["count"] == 3 and c["prompt_hash"] == py_hash
        for c in audit_data["loop_clusters"]
    )
