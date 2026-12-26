import asyncio
import json

from enricher.config import Settings
from enricher.llm import LLMError
from enricher.models import CompanyProfile, Leader, Status
from enricher.output import write_csv, write_json
from enricher.pipeline import normalize_domain, run_batch
from tests.conftest import LocalFetcher

SETTINGS = Settings(
    llm_provider="groq", llm_model="llama-3.3-70b-versatile", llm_api_key="x", llm_base_url=None,
    tavily_api_key="", max_pages_per_domain=6, page_timeout_seconds=5, max_chars_per_page=6000,
    max_context_chars=18000, concurrency=3,
)


class FakeLLM:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.contexts: dict[str, str] = {}

    async def extract_profile(self, domain, context, usage):
        self.contexts[domain] = context
        usage.llm_calls += 1
        usage.prompt_tokens += len(context) // 4
        usage.total_tokens += len(context) // 4
        if self.fail:
            raise LLMError("LLM API rejected the key (check your .env)")
        return CompanyProfile(
            company_name="Acme",
            company_overview="Acme is an API platform. Teams use it to design, test and ship APIs.",
            target_audience="Backend developers and engineering teams",
            contact_emails=["hello@acme.test", "ceo@acme.test"],  # second one is made up
            key_leadership=[
                Leader(name="Priya Raman", title="Co-founder & CEO", linkedin_url="https://linkedin.com/in/priya-raman-acme"),
                Leader(name="Daniel Okafor", title="Co-founder & CTO", linkedin_url="https://linkedin.com/in/made-up"),
                Leader(name="Bob Invented", title="CFO"),
                Leader(name="Carla Mendes", title="VP of Platform"),  # a customer quoted on the homepage
            ],
            data_confidence_score=0.9,
        )

    async def choose_links(self, domain, candidates, budget, usage):
        return candidates[:budget]


def _run(server, llm, domains):
    fetcher = LocalFetcher(server)

    async def go():
        try:
            return await run_batch(domains, fetcher, llm, None, SETTINGS)
        finally:
            await fetcher.http.close()

    return asyncio.run(go()), fetcher


def test_full_run_extracts_and_verifies(server):
    llm = FakeLLM()
    results, fetcher = _run(server, llm, ["https://www.acme.test/"])
    r = results[0]
    assert r.domain == "acme.test" and r.status == Status.SUCCESS

    # crawled home, about, contact, pricing, then found leadership via the about page
    urls = {p.url for p in r.pages_crawled if p.ok}
    assert "https://acme.test/about/leadership" in urls
    assert "https://acme.test/blog/launch-week" not in fetcher.calls
    assert "https://acme.test/login" not in fetcher.calls

    # the LLM never sees raw HTML, and gets regex signals
    ctx = llm.contexts["acme.test"]
    assert "<div" not in ctx and "window.__DATA__" not in ctx
    assert "sales@acme.test" in ctx and "linkedin.com/in/priya-raman-acme" in ctx

    # hallucinations are removed, real site emails are added back
    assert "ceo@acme.test" not in r.contact_emails
    assert {"hello@acme.test", "sales@acme.test", "support@acme.test"} <= set(r.contact_emails)
    names = [p.name for p in r.key_leadership]
    assert names == ["Priya Raman", "Daniel Okafor"]
    priya, daniel = r.key_leadership
    assert priya.linkedin_url == "https://www.linkedin.com/in/priya-raman-acme/" and priya.linkedin_source == "website"
    assert daniel.linkedin_url is None
    assert any("Bob Invented" in w for w in r.warnings)
    assert any("Carla Mendes" in w and "about or team pages" in w for w in r.warnings)
    assert 0.0 <= r.data_confidence_score <= 1.0
    assert r.confidence_breakdown["llm_self_estimate"] == 0.9


def test_bad_sites_never_crash_the_batch(server, tmp_path):
    results, _ = _run(server, FakeLLM(), ["acme.test", "blocked.test", "does-not-exist.test"])
    by = {r.domain: r for r in results}
    assert by["acme.test"].status == Status.SUCCESS
    assert by["blocked.test"].status == Status.FAILED
    assert "bot protection" in by["blocked.test"].warnings[0] or "403" in by["blocked.test"].warnings[0]
    assert by["does-not-exist.test"].status == Status.FAILED

    out_json, out_csv = tmp_path / "out.json", tmp_path / "out.csv"
    write_json(results, out_json, "m", "p")
    write_csv(results, out_csv)
    data = json.loads(out_json.read_text())
    assert data["totals"]["domains"] == 3 and data["totals"]["succeeded"] == 1
    assert out_csv.read_text().count("\n") == 4


def test_llm_failure_gives_partial_result(server):
    results, _ = _run(server, FakeLLM(fail=True), ["acme.test"])
    r = results[0]
    assert r.status == Status.PARTIAL
    assert "hello@acme.test" in r.contact_emails
    assert any("LLM extraction failed" in w for w in r.warnings)


def test_normalize_domain():
    assert normalize_domain("https://www.Postman.com/") == "postman.com"
    assert normalize_domain(" vapi.ai ") == "vapi.ai"
