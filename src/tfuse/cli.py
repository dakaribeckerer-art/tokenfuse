"""Local spend reporting, usage auditing, and model pricing commands."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from tfuse.ledger import SpendLedger, audit_usage_events, read_jsonl_events
from tfuse.models import UsageEvent
from tfuse.pricing import DEFAULT_PRICING

app = typer.Typer(help="Report and audit local LLM usage.")
_DEFAULT_DB = Path("tokenfuse.db")


@app.callback()
def _root() -> None:
    """TokenFuse command line interface."""


def _summarize_events(events: list[UsageEvent]) -> list[dict[str, object]]:
    totals: dict[tuple[str, str], tuple[int, int, int, float]] = {}
    for event in events:
        key = event.tenant_id, event.feature_tag
        calls, inputs, outputs, cost = totals.get(key, (0, 0, 0, 0.0))
        totals[key] = (
            calls + 1, inputs + event.input_tokens, outputs + event.output_tokens,
            cost + event.cost_usd,
        )
    return [
        {
            "tenant_id": tenant, "feature_tag": feature, "calls": calls,
            "input_tokens": inputs, "output_tokens": outputs, "cost_usd": cost,
        }
        for (tenant, feature), (calls, inputs, outputs, cost) in sorted(totals.items())
    ]


def _usd(value: object) -> str:
    return f"${cast(float, value):,.6f}"


@app.command()
def report(
    db: Annotated[Path, typer.Option(help="SQLite spend ledger.")] = _DEFAULT_DB,
    jsonl: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Use this JSONL usage log.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Show spend grouped by tenant and feature."""
    if jsonl is not None:
        rows = _summarize_events(read_jsonl_events(jsonl))
    elif db.is_file():
        ledger = SpendLedger(db)
        try:
            rows = ledger.summarize_by_tenant_and_feature()
        finally:
            ledger.close()
    elif db == _DEFAULT_DB:
        rows = []
    else:
        raise typer.BadParameter(f"Ledger file does not exist: {db}", param_hint="--db")
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return

    table = Table(
        "Tenant", "Feature", "Calls", "Input tokens", "Output tokens", "Total USD",
        title="Usage report",
    )
    for row in rows:
        table.add_row(
            Text(str(row["tenant_id"])), Text(str(row["feature_tag"])), str(row["calls"]),
            str(row["input_tokens"]), str(row["output_tokens"]), _usd(row["cost_usd"]),
        )
    Console().print(table)


@app.command()
def audit(
    jsonl_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    top: Annotated[int, typer.Option(min=0, help="Number of prompts and tenants to rank.")] = 3,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Rank expensive calls and tenants, and show repeated prompt clusters."""
    results = cast(
        dict[str, list[dict[str, Any]]], audit_usage_events(read_jsonl_events(jsonl_path), top)
    )
    if as_json:
        typer.echo(json.dumps(results, indent=2))
        return

    prompts = Table("Tenant", "Model", "Prompt", "USD", title="Most expensive prompts")
    for row in results["top_prompts"]:
        prompts.add_row(
            Text(row["tenant_id"]), Text(row["model"]),
            Text(row["prompt_preview"] or row["prompt_hash"]), _usd(row["cost_usd"]),
        )
    tenants = Table("Tenant", "Total USD", title="Most expensive tenants")
    for row in results["top_tenants"]:
        tenants.add_row(Text(row["tenant_id"]), _usd(row["cost_usd"]))
    loops = Table("Tenant", "Prompt hash", "Calls", "Total USD", title="Retry-loop clusters")
    for row in results["loop_clusters"]:
        loops.add_row(Text(row["tenant_id"]), row["prompt_hash"], str(row["count"]),
                      _usd(row["cost_usd"]))
    Console().print(prompts, tenants, loops, sep="\n")


@app.command()
def pricing(as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False) -> None:
    """Show the bundled model prices per million tokens."""
    prices = [DEFAULT_PRICING[model] for model in sorted(DEFAULT_PRICING)]
    if as_json:
        typer.echo(json.dumps([asdict(price) for price in prices], indent=2))
        return

    table = Table("Model", "Provider", "Input USD / 1M", "Output USD / 1M", title="Model pricing")
    for price in prices:
        table.add_row(price.model, price.provider, f"${price.input_per_1m_usd:.2f}",
                      f"${price.output_per_1m_usd:.2f}")
    Console().print(table)


def main() -> None:
    app()
