"""Write results to JSON and CSV."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from .models import DomainResult


def write_json(results: list[DomainResult], path: Path, model: str, provider: str) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm": {"provider": provider, "model": model},
        "totals": {
            "domains": len(results),
            "succeeded": sum(r.status.value == "success" for r in results),
            "total_tokens": sum(r.usage.total_tokens for r in results),
            "estimated_cost_usd": round(sum(r.usage.estimated_cost_usd for r in results), 6),
        },
        "results": [r.model_dump(mode="json") for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(results: list[DomainResult], path: Path) -> None:
    fields = [
        "domain", "status", "company_name", "company_overview", "target_audience",
        "contact_emails", "key_leadership", "data_confidence_score",
        "pages_ok", "total_tokens", "estimated_cost_usd", "warnings",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            leaders = "; ".join(
                f"{p.name} ({p.title or 'n/a'})" + (f" {p.linkedin_url}" if p.linkedin_url else "")
                for p in r.key_leadership
            )
            writer.writerow({
                "domain": r.domain,
                "status": r.status.value,
                "company_name": r.company_name or "",
                "company_overview": r.company_overview or "",
                "target_audience": r.target_audience or "",
                "contact_emails": "; ".join(r.contact_emails),
                "key_leadership": leaders,
                "data_confidence_score": r.data_confidence_score,
                "pages_ok": sum(p.ok for p in r.pages_crawled),
                "total_tokens": r.usage.total_tokens,
                "estimated_cost_usd": r.usage.estimated_cost_usd,
                "warnings": " | ".join(r.warnings),
            })
