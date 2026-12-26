"""The agent loop for one domain: crawl -> clean -> extract with the LLM -> verify -> enrich."""

from __future__ import annotations

import asyncio
import logging
import time
from urllib.parse import urlparse

from .cleaner import CleanPage, Link, clean_html
from .config import Settings
from .crawler import Fetcher, FetchResult
from .discovery import classify, guessed_urls, is_company_page, pick_subpages
from .llm import LLMClient, LLMError
from .models import CompanyProfile, DomainResult, LeaderOut, PageResult, Status
from .search import LinkedInSearch

log = logging.getLogger(__name__)

# Order pages are packed into the LLM context: most informative first.
_GROUP_PRIORITY = {"team": 0, "about": 1, "contact": 2, "pricing": 3, "careers": 4, None: 5}


def normalize_domain(raw: str) -> str:
    raw = raw.strip().lower()
    if "://" in raw:
        raw = urlparse(raw).hostname or raw
    return raw.strip("/").removeprefix("www.")


def _page_record(r: FetchResult, chars: int = 0) -> PageResult:
    return PageResult(url=r.final_url or r.url, status_code=r.status, ok=r.ok, method=r.method, chars=chars, error=r.error)


def build_context(pages: list[CleanPage], max_chars: int) -> tuple[str, list[str], list[Link]]:
    """Pack cleaned pages into one prompt, plus the regex-found emails and LinkedIn links."""
    emails: list[str] = []
    linkedin: list[Link] = []
    for p in pages:
        emails += [e for e in p.emails if e not in emails]
        linkedin += [l for l in p.linkedin_links if l.url not in {x.url for x in linkedin}]

    home, rest = pages[0], pages[1:]
    rest.sort(key=lambda p: _GROUP_PRIORITY[classify(Link(p.url, p.title))[0]])
    parts: list[str] = []
    used = 0
    for p in [home, *rest]:
        block = f"## Page: {p.url}\nTitle: {p.title}\n{p.text}\n"
        if used + len(block) > max_chars:
            room = max_chars - used
            if room < 500:
                break
            block = block[:room] + "\n[truncated]\n"
        parts.append(block)
        used += len(block)

    people = [l for l in linkedin if "/in/" in l.url.lower()]
    company_pages = [l for l in linkedin if "/in/" not in l.url.lower()]
    signals = [
        "## Signals extracted directly from the HTML",
        "Emails found: " + (", ".join(emails) if emails else "none"),
        "LinkedIn links found (personal profiles): "
        + ("; ".join(f"{l.url} (link text: {l.text or 'n/a'})" for l in people) if people else "none"),
        "LinkedIn links found (company pages): " + (", ".join(l.url for l in company_pages) or "none"),
    ]
    return "\n".join(parts + signals), emails, linkedin


def _norm_url(u: str) -> str:
    return u.lower().split("?")[0].rstrip("/").replace("://www.", "://")


def verify_profile(profile: CompanyProfile, context: str, emails: list[str], linkedin: list[Link], company_text: str) -> tuple[list[str], list[LeaderOut], list[str]]:
    """Drop anything the model can't back up with the crawled content."""
    warnings: list[str] = []
    lower_ctx = context.lower()

    final_emails = [e for e in profile.contact_emails if e in emails or e in lower_ctx]
    dropped = set(profile.contact_emails) - set(final_emails)
    if dropped:
        warnings.append(f"Dropped emails not found on the site: {', '.join(sorted(dropped))}")
    final_emails += [e for e in emails if e not in final_emails]

    known_links = {_norm_url(l.url): l.url for l in linkedin}
    leaders: list[LeaderOut] = []
    for person in profile.key_leadership:
        if person.name.lower() not in lower_ctx:
            warnings.append(f"Dropped leader not named in the content: {person.name}")
            continue
        # People quoted on homepages and solution pages are usually customers, not staff.
        if person.name.lower() not in company_text.lower():
            warnings.append(f"Dropped {person.name}: not named on the company's own about or team pages")
            continue
        url, source = None, None
        if person.linkedin_url:
            match = known_links.get(_norm_url(person.linkedin_url))
            if match:
                url, source = match, "website"
            else:
                warnings.append(f"Removed LinkedIn URL for {person.name}: not present on the site")
        leaders.append(LeaderOut(name=person.name, title=person.title, linkedin_url=url, linkedin_source=source))
    return final_emails, leaders, warnings


def score_confidence(result: DomainResult, llm_score: float, pages_ok: int) -> dict[str, float]:
    """Blend the model's self-estimate with a completeness check we compute ourselves."""
    completeness = 0.0
    completeness += 0.25 if result.company_overview and pages_ok else 0.0
    completeness += 0.15 if result.target_audience else 0.0
    completeness += 0.20 if result.contact_emails else 0.0
    if result.key_leadership:
        completeness += 0.25
        with_links = sum(1 for p in result.key_leadership if p.linkedin_url)
        completeness += 0.15 * with_links / len(result.key_leadership)
    final = round(0.5 * llm_score + 0.5 * completeness, 2)
    return {"llm_self_estimate": round(llm_score, 2), "completeness_check": round(completeness, 2), "final": final}


async def _crawl(domain: str, fetcher: Fetcher, llm: LLMClient | None, settings: Settings, smart_nav: bool, result: DomainResult) -> list[CleanPage]:
    base = f"https://{domain}"
    home = await fetcher.fetch(base)
    if not home.ok:
        alt = await fetcher.fetch(f"https://www.{domain}")
        if alt.ok:
            home = alt
    if not home.ok:
        result.pages_crawled.append(_page_record(home))
        result.warnings.append(f"Homepage unreachable: {home.error or 'unknown error'}")
        return []

    root_host = urlparse(home.final_url).hostname or domain
    home_page = clean_html(home.html, home.final_url, root_host, settings.max_chars_per_page)
    result.pages_crawled.append(_page_record(home, len(home_page.text)))
    pages = [home_page]
    budget = settings.max_pages_per_domain - 1
    home_root = f"{urlparse(home.final_url).scheme}://{root_host}"

    chosen, covered = pick_subpages(home_page.internal_links, budget)
    if smart_nav and llm is not None and home_page.internal_links:
        candidates = list(dict.fromkeys(l.url.rstrip("/") for l in home_page.internal_links))
        try:
            picked = await llm.choose_links(domain, candidates, budget, result.usage)
            if picked:
                chosen = picked
                covered = {g for g in (classify(Link(u, ""))[0] for u in picked) if g}
        except (LLMError, ValueError) as e:
            result.warnings.append(f"Smart navigation failed, used keyword ranking instead ({e})")

    visited = {home.final_url.rstrip("/"), base.rstrip("/")}

    async def visit(urls: list[str]) -> None:
        urls = [u for u in urls if u.rstrip("/") not in visited][: budget - (len(pages) - 1)]
        if not urls:
            return
        visited.update(u.rstrip("/") for u in urls)
        fetched = await asyncio.gather(*(fetcher.fetch(u) for u in urls))
        for r in fetched:
            if r.ok:
                page = clean_html(r.html, r.final_url, root_host, settings.max_chars_per_page)
                if len(page.text) < 80:  # empty shell or redirect to homepage
                    result.pages_crawled.append(_page_record(r, len(page.text)))
                    continue
                pages.append(page)
                result.pages_crawled.append(_page_record(r, len(page.text)))
            else:
                result.pages_crawled.append(_page_record(r))

    await visit(chosen)
    # Second hop: team/leadership pages are often linked from the about page, not the homepage.
    if "team" not in covered and len(pages) - 1 < budget:
        deeper = [l for p in pages[1:] for l in p.internal_links]
        more, _ = pick_subpages([l for l in deeper if classify(l)[0] == "team"], 1)
        await visit(more)
        if more:
            covered.add("team")
    # Last resort: well-known paths for anything still missing (404s are expected and harmless).
    if len(pages) - 1 < budget:
        await visit(guessed_urls(home_root, covered))
    return pages


async def enrich_domain(
    raw_domain: str,
    fetcher: Fetcher,
    llm: LLMClient | None,
    search: LinkedInSearch | None,
    settings: Settings,
    smart_nav: bool = False,
) -> DomainResult:
    start = time.perf_counter()
    domain = normalize_domain(raw_domain)
    result = DomainResult(domain=domain, status=Status.FAILED)
    try:
        pages = await _crawl(domain, fetcher, llm, settings, smart_nav, result)
        if not pages:
            return result
        context, emails, linkedin = build_context(pages, settings.max_context_chars)
        result.contact_emails = emails
        result.status = Status.PARTIAL

        if llm is None:
            result.warnings.append("LLM step skipped")
            return result
        try:
            profile = await llm.extract_profile(domain, context, result.usage)
        except LLMError as e:
            result.warnings.append(f"LLM extraction failed: {e}")
            return result

        company_text = "\n".join(p.text for p in pages if is_company_page(p.url))
        final_emails, leaders, warnings = verify_profile(profile, context, emails, linkedin, company_text)
        result.company_name = profile.company_name
        result.company_overview = profile.company_overview
        result.target_audience = profile.target_audience
        result.contact_emails = final_emails
        result.key_leadership = leaders
        result.warnings += warnings

        if search is not None and search.enabled:
            for person in [p for p in leaders if not p.linkedin_url][:6]:
                url = await search.find_profile(person.name, profile.company_name, domain)
                if url:
                    person.linkedin_url, person.linkedin_source = url, "web_search"

        pages_ok = sum(1 for p in result.pages_crawled if p.ok)
        result.confidence_breakdown = score_confidence(result, profile.data_confidence_score, pages_ok)
        result.data_confidence_score = result.confidence_breakdown["final"]
        result.status = Status.SUCCESS
        return result
    except Exception as e:  # noqa: BLE001 - one bad site must never stop the batch
        log.exception("Unexpected error on %s", domain)
        result.warnings.append(f"Unexpected error: {type(e).__name__}: {str(e)[:200]}")
        return result
    finally:
        result.duration_seconds = round(time.perf_counter() - start, 2)


async def run_batch(
    domains: list[str],
    fetcher: Fetcher,
    llm: LLMClient | None,
    search: LinkedInSearch | None,
    settings: Settings,
    smart_nav: bool = False,
) -> list[DomainResult]:
    sem = asyncio.Semaphore(settings.concurrency)

    async def one(d: str) -> DomainResult:
        async with sem:
            log.info("Enriching %s", d)
            r = await enrich_domain(d, fetcher, llm, search, settings, smart_nav)
            log.info(
                "%s -> %s | pages ok %d/%d | %d tokens | ~$%.5f | %.1fs",
                r.domain, r.status.value, sum(p.ok for p in r.pages_crawled), len(r.pages_crawled),
                r.usage.total_tokens, r.usage.estimated_cost_usd, r.duration_seconds,
            )
            return r

    return list(await asyncio.gather(*(one(d) for d in domains)))
