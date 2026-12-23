"""Turn raw HTML into compact, LLM-ready text plus deterministic signals.

The LLM never sees raw HTML. We strip scripts, styles, SVGs, navigation and
cookie banners, convert what is left to markdown, and separately pull out the
facts that regexes handle better than a model: emails, LinkedIn links and
internal links for subpage discovery.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urldefrag, urlparse

from bs4 import BeautifulSoup, Comment
from markdownify import markdownify

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}")
_ASSET_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".avif", ".css", ".js")
_NOISE_TAGS = ["script", "style", "noscript", "svg", "iframe", "canvas", "template", "picture", "video", "audio", "form"]
_BOILERPLATE_TAGS = ["nav", "header", "footer", "aside"]
_BANNER_HINT = re.compile(r"cookie|consent|gdpr|banner|announcement|newsletter|modal|popup", re.I)


@dataclass
class Link:
    url: str
    text: str


@dataclass
class CleanPage:
    url: str
    title: str = ""
    text: str = ""
    emails: list[str] = field(default_factory=list)
    linkedin_links: list[Link] = field(default_factory=list)
    internal_links: list[Link] = field(default_factory=list)


def _decode_cf_email(encoded: str) -> str | None:
    """Decode Cloudflare's email obfuscation (data-cfemail / #hex links)."""
    try:
        key = int(encoded[:2], 16)
        return "".join(chr(int(encoded[i : i + 2], 16) ^ key) for i in range(2, len(encoded), 2))
    except (ValueError, IndexError):
        return None


def _valid_email(e: str) -> bool:
    e = e.lower()
    if e.endswith(_ASSET_SUFFIXES):
        return False
    local, _, domain = e.partition("@")
    if not local or "." not in domain:
        return False
    # Skip placeholder/example addresses and tracking ids.
    if domain in {"example.com", "domain.com", "email.com", "yourcompany.com"}:
        return False
    if "sentry" in domain or len(local) > 40:
        return False
    return True


def _same_site(url: str, root_host: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    root = root_host.lower().removeprefix("www.")
    return host == root or host.endswith("." + root)


def extract_signals(soup: BeautifulSoup, base_url: str, root_host: str) -> tuple[list[str], list[Link], list[Link]]:
    emails: list[str] = []
    linkedin: list[Link] = []
    internal: list[Link] = []

    def add_email(e: str | None) -> None:
        if e:
            e = e.strip().strip(".").lower()
            if _valid_email(e) and e not in emails:
                emails.append(e)

    for el in soup.select("[data-cfemail]"):
        add_email(_decode_cf_email(el.get("data-cfemail", "")))

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        text = " ".join(a.get_text(" ", strip=True).split())[:120]
        if href.lower().startswith("mailto:"):
            add_email(href[7:].split("?")[0])
            continue
        if "/cdn-cgi/l/email-protection#" in href:
            add_email(_decode_cf_email(href.split("#", 1)[1]))
            continue
        absolute, _ = urldefrag(urljoin(base_url, href))
        if not absolute.startswith(("http://", "https://")):
            continue
        if "linkedin.com/" in absolute.lower():
            label = text or a.get("aria-label", "") or a.get("title", "")
            if not any(link.url == absolute for link in linkedin):
                linkedin.append(Link(absolute, label))
        elif _same_site(absolute, root_host):
            if not any(link.url.rstrip("/") == absolute.rstrip("/") for link in internal):
                internal.append(Link(absolute, text))

    for match in EMAIL_RE.findall(soup.get_text(" ")):
        add_email(match)

    return emails, linkedin, internal


def _strip_noise(soup: BeautifulSoup) -> None:
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()
    for tag in soup.find_all(_BOILERPLATE_TAGS):
        tag.decompose()
    for tag in soup.select('[role="navigation"], [role="banner"], [aria-hidden="true"], [hidden]'):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.decomposed:
            continue
        ident = " ".join([tag.get("id") or "", *(tag.get("class") or [])])
        if ident and _BANNER_HINT.search(ident):
            tag.decompose()
    for img in soup.find_all("img"):
        img.decompose()


def _compact(markdown: str, max_chars: int) -> str:
    lines: list[str] = []
    seen: set[str] = set()
    for raw in markdown.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        # Drop markdown link targets: the model only needs the visible text.
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        if not line or line in {"*", "-", "#", "|"}:
            continue
        key = line.lower()
        if key in seen:  # repeated taglines, buttons, logo walls
            continue
        seen.add(key)
        lines.append(line)
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0] + "\n[truncated]"
    return text


def clean_html(html: str, url: str, root_host: str, max_chars: int = 6000) -> CleanPage:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(strip=True) if soup.title else ""
    emails, linkedin, internal = extract_signals(soup, url, root_host)

    _strip_noise(soup)
    main = soup.find("main") or soup.find(attrs={"role": "main"})
    body = main if main and len(main.get_text(strip=True)) > 200 else (soup.body or soup)
    markdown = markdownify(str(body), heading_style="ATX", strip=["a", "img"])
    return CleanPage(
        url=url,
        title=title,
        text=_compact(markdown, max_chars),
        emails=emails,
        linkedin_links=linkedin,
        internal_links=internal,
    )
