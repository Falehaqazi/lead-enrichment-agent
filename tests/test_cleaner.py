from enricher.cleaner import clean_html
from tests.conftest import FIXTURES


def _page(name, url="https://acme.test/"):
    return clean_html((FIXTURES / name).read_text(), url, "acme.test")


def test_strips_noise_and_keeps_content():
    page = _page("acme/index.html")
    assert "API platform for backend developers" in page.text
    for junk in ("window.__DATA__", "color:red", "M0 0L10", "cookies", "Log in", "Privacy"):
        assert junk not in page.text
    # repeated lines are collapsed
    assert page.text.count("Trusted by startups") == 1


def test_extracts_signals():
    page = _page("acme/index.html")
    assert page.emails == ["hello@acme.test"]
    assert "logo@2x.png" not in " ".join(page.emails)
    assert any("linkedin.com/company/acme-api-cloud" in l.url for l in page.linkedin_links)
    paths = {l.url for l in page.internal_links}
    assert "https://acme.test/about" in paths and "https://acme.test/contact" in paths


def test_decodes_cloudflare_emails():
    page = _page("acme/contact.html", "https://acme.test/contact")
    assert set(page.emails) == {"sales@acme.test", "support@acme.test"}


def test_truncates_long_pages():
    html = "<html><body><main>" + "".join(f"<p>line {i} unique text</p>" for i in range(2000)) + "</main></body></html>"
    page = clean_html(html, "https://x.test/", "x.test", max_chars=500)
    assert len(page.text) <= 520 and page.text.endswith("[truncated]")
