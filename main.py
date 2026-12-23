"""Command-line entry point.

Examples:
    python main.py                                   # runs the 3 test domains
    python main.py stripe.com linear.app --csv output.csv
    python main.py --input domains.txt --smart-nav
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from enricher.config import Settings
from enricher.crawler import HybridFetcher
from enricher.llm import LLMClient
from enricher.output import write_csv, write_json
from enricher.pipeline import run_batch
from enricher.search import LinkedInSearch

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Crawl company websites and extract structured lead data with an LLM.")
    p.add_argument("domains", nargs="*", help="Company domains, e.g. postman.com supabase.com")
    p.add_argument("--input", type=Path, help="Text file with one domain per line")
    p.add_argument("--out", type=Path, default=Path("output.json"), help="JSON output path (default: output.json)")
    p.add_argument("--csv", type=Path, help="Also write a CSV to this path")
    p.add_argument("--smart-nav", action="store_true", help="Let the LLM choose which subpages to visit")
    p.add_argument("--no-browser", action="store_true", help="Skip headless Chromium and use plain HTTP only")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def load_domains(args: argparse.Namespace) -> list[str]:
    domains = list(args.domains)
    if args.input:
        lines = args.input.read_text(encoding="utf-8").splitlines()
        domains += [l.strip() for l in lines if l.strip() and not l.startswith("#")]
    return list(dict.fromkeys(domains)) or DEFAULT_DOMAINS


def print_summary(results) -> None:
    print("\n" + "-" * 72)
    for r in results:
        pages_ok = sum(p.ok for p in r.pages_crawled)
        print(f"{r.domain:<16} {r.status.value:<8} pages {pages_ok}/{len(r.pages_crawled):<3} "
              f"leaders {len(r.key_leadership):<3} emails {len(r.contact_emails):<3} "
              f"confidence {r.data_confidence_score:.2f}  tokens {r.usage.total_tokens:<6} "
              f"~${r.usage.estimated_cost_usd:.5f}")
        for w in r.warnings:
            print(f"    note: {w}")
    print("-" * 72)


async def amain(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    problems = settings.validate()
    if problems:
        for msg in problems:
            print(f"Config error: {msg}", file=sys.stderr)
        return 2

    domains = load_domains(args)
    llm = LLMClient(settings)
    search = LinkedInSearch(settings.tavily_api_key)
    logging.info("LLM: %s / %s | LinkedIn search: %s", settings.llm_provider, settings.llm_model,
                 "on" if search.enabled else "off (no TAVILY_API_KEY)")

    async with HybridFetcher(timeout=settings.page_timeout_seconds, use_browser=not args.no_browser) as fetcher:
        results = await run_batch(domains, fetcher, llm, search, settings, smart_nav=args.smart_nav)

    write_json(results, args.out, settings.llm_model, settings.llm_provider)
    if args.csv:
        write_csv(results, args.csv)
    print_summary(results)
    print(f"Saved {args.out}" + (f" and {args.csv}" if args.csv else ""))
    return 0


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    sys.exit(asyncio.run(amain(args)))


if __name__ == "__main__":
    main()
