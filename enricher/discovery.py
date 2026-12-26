"""Pick which subpages are worth crawling, from the links found on the homepage."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from .cleaner import Link

# Each group is one kind of page we want; keywords are matched on path and link text.
PAGE_GROUPS: dict[str, tuple[int, tuple[str, ...]]] = {
    "team": (10, ("team", "leadership", "founders", "people", "management", "our-story", "who-we-are")),
    "about": (9, ("about", "company", "story", "mission")),
    "contact": (8, ("contact", "support", "help", "sales", "talk-to")),
    "pricing": (6, ("pricing", "plans")),
    "careers": (2, ("careers", "jobs")),
}
# Fallback paths to try if the homepage doesn't link to a group (404s are fine).
GUESSED_PATHS: dict[str, list[str]] = {
    "about": ["/about", "/company"],
    "team": ["/team"],
    "contact": ["/contact"],
    "pricing": ["/pricing"],
}
_SKIP = re.compile(
    r"/(blog|docs?|documentation|news|press|legal|privacy|terms|cookie|security|status|login|"
    r"signin|sign-in|signup|sign-up|register|dashboard|app|changelog|events?|webinars?|"
    r"case-studies|customers/[^/]+|integrations?/[^/]+|templates?/[^/]+)(/|$)",
    re.I,
)
_FILE = re.compile(r"\.(pdf|png|jpe?g|gif|svg|zip|xml|json|txt|mp4)$", re.I)
_LOCALE = re.compile(r"^/(?:[a-z]{2}(?:-[a-z]{2})?)(?:/|$)", re.I)


def classify(link: Link) -> tuple[str | None, int]:
    """Return (group, score) for a link, or (None, 0) if it isn't useful."""
    parsed = urlparse(link.url)
    path = parsed.path.lower() or "/"
    if path == "/" or _SKIP.search(path) or _FILE.search(path) or parsed.query:
        return None, 0
    if _LOCALE.match(path) and not path.startswith(("/about", "/team", "/contact")):
        return None, 0  # /de/, /fr-fr/ translations duplicate the English pages
    depth = len([p for p in path.split("/") if p])
    haystack = f"{path} {link.text.lower()}"
    best: tuple[str | None, int] = (None, 0)
    for group, (weight, words) in PAGE_GROUPS.items():
        if any(w in haystack for w in words):
            score = weight - max(0, depth - 2) * 3  # deep pages are usually articles
            if any(w in path for w in words):
                score += 2  # a match in the URL is a stronger signal than link text
            if score > best[1]:
                best = (group, score)
    return best


def pick_subpages(links: list[Link], budget: int) -> tuple[list[str], set[str]]:
    """Choose up to `budget` URLs, covering as many groups as possible first.

    Returns the chosen URLs and the set of groups they cover.
    """
    scored: dict[str, list[tuple[int, str]]] = {}
    for link in links:
        group, score = classify(link)
        if group and score > 0:
            scored.setdefault(group, []).append((score, link.url.rstrip("/")))

    chosen: list[str] = []
    covered: set[str] = set()
    # Round 1: the best link from each group, highest-value groups first.
    for group in sorted(scored, key=lambda g: -PAGE_GROUPS[g][0]):
        if len(chosen) >= budget:
            break
        best_url = max(scored[group])[1]
        if best_url not in chosen:
            chosen.append(best_url)
            covered.add(group)
    # Round 2: fill the remaining budget with the next-best links overall.
    rest = sorted(
        ((s, u) for items in scored.values() for s, u in items if u not in chosen), reverse=True
    )
    for _, url in rest:
        if len(chosen) >= budget:
            break
        if url not in chosen:
            chosen.append(url)
    return chosen, covered


def guessed_urls(base_url: str, covered: set[str]) -> list[str]:
    """Well-known paths for the groups the homepage didn't link to."""
    root = base_url.rstrip("/")
    out = []
    for group, paths in GUESSED_PATHS.items():
        if group not in covered:
            out.extend(root + p for p in paths)
    return out


_COMPANY_SEGMENTS = {
    "about", "about-us", "company", "team", "our-team", "leadership", "founders",
    "people", "management", "our-story", "story", "who-we-are",
}


def is_company_page(url: str) -> bool:
    """True for pages where a company introduces its own staff, like /about or /company/leadership.

    Matches whole path segments, so /solutions/innovation-teams doesn't count as a team page.
    """
    return any(seg in _COMPANY_SEGMENTS for seg in urlparse(url).path.lower().split("/"))
