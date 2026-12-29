"""Live local-first TokenFuse PoC demo (zero external proxy, <2ms circuit breakers)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from tfuse import (
    BudgetExceededError,
    IntentRouter,
    LoopDetectedError,
    TokenFuse,
)
from tfuse.cli import app


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        model = str(payload.get("model", "gpt-4o"))
        body = json.dumps(
            {
                "id": "chatcmpl-demo",
                "model": model,
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 3000, "completion_tokens": 1200},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class _LocalOpenAIClient:
    def __init__(self, base_url: str) -> None:
        self._url = f"{base_url}/v1/chat/completions"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: object) -> SimpleNamespace:
        req = urllib.request.Request(
            self._url,
            data=json.dumps(kwargs).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        usage = SimpleNamespace(**data["usage"])
        return SimpleNamespace(id=data["id"], model=data["model"], usage=usage)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    with tempfile.TemporaryDirectory(prefix="tokenfuse-poc-") as tmp:
        db_path = Path(tmp) / "spend.db"
        jsonl_path = Path(tmp) / "usage.jsonl"
        raw = _LocalOpenAIClient(base_url)

        print("1) Loop Circuit-Breaker PoC (max_repeat_calls=3):")
        client = TokenFuse(
            raw,
            max_usd_per_tenant_day=0.05,
            max_repeat_calls=3,
            db_path=db_path,
            jsonl_path=jsonl_path,
        )
        for attempt in range(1, 5):
            t0 = time.perf_counter()
            try:
                client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": "retry stuck tool call"}],
                    tenant_id="acme-corp",
                    feature_tag="support-agent",
                )
                print(f"   call #{attempt}: allowed")
            except LoopDetectedError as exc:
                dt_ms = (time.perf_counter() - t0) * 1000
                print(
                    f"   call #{attempt}: BLOCKED -> {type(exc).__name__} ({dt_ms:.2f} ms): {exc}"
                )

        print("\n2) Per-Tenant USD Budget Circuit-Breaker PoC (max_usd_per_tenant_day=$0.05):")
        for idx in range(1, 6):
            t0 = time.perf_counter()
            try:
                client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": f"analyze contract #{idx}"}],
                    tenant_id="beta-inc",
                    feature_tag="contract-review",
                )
                print(f"   call #{idx}: allowed")
            except BudgetExceededError as exc:
                dt_ms = (time.perf_counter() - t0) * 1000
                print(f"   call #{idx}: BLOCKED -> {type(exc).__name__} ({dt_ms:.2f} ms): {exc}")
                break

        print("\n3) Intent-Router Cost Savings:")
        router = IntentRouter()
        for intent in ("classification", "extraction", "reasoning"):
            dec = router.route(f"Run {intent} step on support ticket #42", intent=intent)
            print(
                f"   intent={intent:<14} -> {dec.selected_model:<12} "
                f"(baseline={dec.baseline_model}, savings={dec.estimated_savings_ratio * 100:.1f}%)"
            )

        print("\n4) CLI `tokenfuse report` & `tokenfuse audit`:")
        runner = CliRunner()
        res_report = runner.invoke(app, ["report", "--db", str(db_path)])
        print(res_report.output.strip())
        res_audit = runner.invoke(app, ["audit", str(jsonl_path), "--top", "3"])
        print(res_audit.output.strip())

    server.shutdown()
    server.server_close()


if __name__ == "__main__":
    main()
