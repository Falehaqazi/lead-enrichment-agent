"""Bonus: look up founders' LinkedIn profiles with web search when the site doesn't link them.

Uses Tavily (https://tavily.com, free tier). Skipped entirely if TAVILY_API_KEY is not set.
A match is only accepted if the result is a linkedin.com/in/ profile whose title
contains the person's full name AND mentions the company, to avoid wrong-person matches.
"""

from __future__ import annotations

import logging
import re
import unicodedata

import httpx

log = logging.getLogger(__name__)
TAVILY_URL = "https://api.tavily.com/search"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def _name_matches(name: str, text: str) -> bool:
    parts = [p for p in _norm(name).split() if len(p) > 1]
    hay = _norm(text)
    return bool(parts) and all(p in hay.split() for p in parts)


class LinkedInSearch:
    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    async def find_profile(self, name: str, company: str, domain: str) -> str | None:
        if not self.enabled:
            return None
        query = f'"{name}" {company} LinkedIn'
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.post(
                    TAVILY_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"query": query, "max_results": 5, "include_domains": ["linkedin.com"]},
                )
                r.raise_for_status()
                results = r.json().get("results", [])
        except (httpx.HTTPError, ValueError) as e:
            log.warning("LinkedIn search failed for %s (%s)", name, type(e).__name__)
            return None

        company_words = {_norm(company), _norm(domain.split(".")[0])} - {""}
        for item in results:
            url = (item.get("url") or "").split("?")[0]
            if "linkedin.com/in/" not in url.lower():
                continue
            text = f"{item.get('title', '')} {item.get('content', '')}"
            if _name_matches(name, item.get("title", "")) and any(w in _norm(text) for w in company_words):
                return url
        return None
