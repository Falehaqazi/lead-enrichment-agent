"""Shared test helpers: a local fake website and a fake LLM, so tests run offline."""

from __future__ import annotations

import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from enricher.crawler import FetchResult, HttpxFetcher  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"

# host -> {path: (status, file)}
SITES: dict[str, dict[str, tuple[int, str]]] = {
    "acme.test": {
        "/": (200, "acme/index.html"),
        "/about": (200, "acme/about.html"),
        "/about/leadership": (200, "acme/leadership.html"),
        "/contact": (200, "acme/contact.html"),
        "/pricing": (200, "acme/about.html"),
    },
    "blocked.test": {"/": (403, "blocked.html")},
}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def do_GET(self):
        host = self.headers.get("X-Test-Host", "")
        path = self.path.split("?")[0].rstrip("/") or "/"
        status, name = SITES.get(host, {}).get(path, (404, ""))
        body = (FIXTURES / name).read_bytes() if name else b"<html><body>Not found</body></html>"
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="session")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


class LocalFetcher:
    """Routes https://<host>/path to the local server; unknown hosts act as dead domains."""

    def __init__(self, base: str) -> None:
        self.base = base
        self.http = HttpxFetcher(timeout=5)
        self.calls: list[str] = []

    async def fetch(self, url: str) -> FetchResult:
        from urllib.parse import urlparse

        self.calls.append(url)
        parsed = urlparse(url)
        host = (parsed.hostname or "").removeprefix("www.")
        if host not in SITES:
            return FetchResult(url, url, None, "", "httpx", "network error: ConnectError")
        self.http._client.headers["X-Test-Host"] = host
        r = await self.http.fetch(self.base + (parsed.path or "/"))
        # Report the URL the caller asked for, as a real fetch would.
        r.url = url
        r.final_url = url
        return r
