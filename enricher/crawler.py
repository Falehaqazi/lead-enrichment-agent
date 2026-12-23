"""Fetching pages: headless Chromium (Playwright) first, plain HTTP as a fallback.

Every public method returns a FetchResult instead of raising, so one bad page or
one bad site never takes the whole run down.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
BROWSER_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
_BLOCK_MARKERS = re.compile(
    r"just a moment\.\.\.|attention required|verify you are human|cf-chl-|captcha|"
    r"access denied|request blocked|are you a robot|enable javascript and cookies",
    re.I,
)
_SKIP_RESOURCES = {"image", "media", "font", "stylesheet"}


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int | None
    html: str
    method: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.status is not None and 200 <= self.status < 400 and bool(self.html)


def looks_blocked(status: int | None, html: str) -> bool:
    """Heuristic for bot walls (Cloudflare challenge pages and similar)."""
    if status in (403, 429, 503):
        return True
    # Only check the start of small pages: real pages can mention 'captcha' in passing.
    return len(html) < 60_000 and bool(_BLOCK_MARKERS.search(html[:5000]))


class Fetcher(Protocol):
    async def fetch(self, url: str) -> FetchResult: ...


class HttpxFetcher:
    """Plain HTTP fetch. Fast, but cannot run JavaScript."""

    def __init__(self, timeout: float = 20.0) -> None:
        self._client = httpx.AsyncClient(
            headers=BROWSER_HEADERS, follow_redirects=True, timeout=timeout, http2=False
        )

    async def fetch(self, url: str) -> FetchResult:
        try:
            r = await self._client.get(url)
            html = r.text if "html" in r.headers.get("content-type", "html") else ""
            err = None
            if r.status_code >= 400:
                err = f"HTTP {r.status_code}"
            elif looks_blocked(r.status_code, html):
                err = "bot protection page"
            return FetchResult(url, str(r.url), r.status_code, html, "httpx", err)
        except httpx.TimeoutException:
            return FetchResult(url, url, None, "", "httpx", "timeout")
        except httpx.HTTPError as e:
            return FetchResult(url, url, None, "", "httpx", f"network error: {type(e).__name__}")

    async def close(self) -> None:
        await self._client.aclose()


class PlaywrightFetcher:
    """Headless Chromium so JavaScript-rendered sites (React/Next.js) return real content."""

    def __init__(self, timeout: float = 25.0) -> None:
        self.timeout_ms = int(timeout * 1000)
        self._pw = None
        self._browser = None
        self._context = None

    async def start(self) -> None:
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=True)
        self._context = await self._browser.new_context(
            user_agent=USER_AGENT,
            locale="en-US",
            viewport={"width": 1366, "height": 900},
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
        )

        async def _block_heavy(route):  # images/fonts/css are useless for text extraction
            if route.request.resource_type in _SKIP_RESOURCES:
                await route.abort()
            else:
                await route.continue_()

        await self._context.route("**/*", _block_heavy)

    async def fetch(self, url: str) -> FetchResult:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import TimeoutError as PlaywrightTimeout

        if self._context is None:
            return FetchResult(url, url, None, "", "playwright", "browser not started")
        page = await self._context.new_page()
        try:
            response = await page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            try:  # let client-side rendering settle, but don't wait forever
                await page.wait_for_load_state("networkidle", timeout=6000)
            except PlaywrightTimeout:
                pass
            # Scroll once so lazy-loaded sections (team grids, footers) render.
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(800)
            html = await page.content()
            status = response.status if response else None
            err = None
            if status is not None and status >= 400:
                err = f"HTTP {status}"
            elif looks_blocked(status, html):
                err = "bot protection page"
            return FetchResult(url, page.url, status, html, "playwright", err)
        except PlaywrightTimeout:
            return FetchResult(url, url, None, "", "playwright", "timeout")
        except PlaywrightError as e:
            msg = str(e).splitlines()[0][:160]
            return FetchResult(url, url, None, "", "playwright", f"browser error: {msg}")
        finally:
            await page.close()

    async def close(self) -> None:
        for obj in (self._context, self._browser):
            if obj is not None:
                try:
                    await obj.close()
                except Exception:  # noqa: BLE001 - shutting down, nothing useful to do
                    pass
        if self._pw is not None:
            await self._pw.stop()


class HybridFetcher:
    """Playwright first; on failure (or if Chromium isn't installed) fall back to httpx.

    Retries once on timeouts and rate limits with a short backoff.
    """

    def __init__(self, timeout: float = 25.0, use_browser: bool = True) -> None:
        self.timeout = timeout
        self.use_browser = use_browser
        self.browser: PlaywrightFetcher | None = None
        self.http = HttpxFetcher(timeout=min(timeout, 20.0))
        self.browser_error: str | None = None

    async def __aenter__(self) -> "HybridFetcher":
        if self.use_browser:
            try:
                self.browser = PlaywrightFetcher(self.timeout)
                await self.browser.start()
            except Exception as e:  # noqa: BLE001 - any launch failure means "no browser"
                self.browser_error = str(e).splitlines()[0][:200]
                log.warning("Headless browser unavailable (%s). Falling back to plain HTTP.", self.browser_error)
                self.browser = None
        return self

    async def __aexit__(self, *exc) -> None:
        if self.browser:
            await self.browser.close()
        await self.http.close()

    async def _once(self, url: str) -> FetchResult:
        if self.browser:
            result = await self.browser.fetch(url)
            # A 404 is a real answer; anything else that failed gets a plain HTTP try.
            if result.ok or result.status == 404:
                return result
            fallback = await self.http.fetch(url)
            if fallback.ok:
                return fallback
            return result
        return await self.http.fetch(url)

    async def fetch(self, url: str) -> FetchResult:
        result = await self._once(url)
        if result.ok or result.status == 404:
            return result
        if result.error in ("timeout",) or result.status in (429, 502, 503, 504):
            await asyncio.sleep(2.0)
            retry = await self._once(url)
            if retry.ok:
                return retry
        return result
