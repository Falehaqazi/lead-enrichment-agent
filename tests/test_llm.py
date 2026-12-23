import asyncio
import json
from types import SimpleNamespace

import pytest

from enricher.config import Settings
from enricher.llm import LLMClient, LLMError
from enricher.models import Usage

GOOD = {
    "company_name": "Acme",
    "company_overview": "Acme builds API tools. Teams use it to ship faster.",
    "target_audience": "Backend developers",
    "contact_emails": ["MailTo:Hello@Acme.test", "hello@acme.test"],
    "key_leadership": [{"name": "Priya Raman", "title": "CEO", "linkedin_url": "https://twitter.com/priya"}],
    "data_confidence_score": 0.8,
}


def _client(replies):
    s = Settings("groq", "llama-3.3-70b-versatile", "key", None, "", 6, 5, 6000, 18000, 1)
    c = LLMClient(s)
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        content = replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200),
        )

    c.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return c, calls


def test_parses_and_cleans_output():
    c, calls = _client(["```json\n" + json.dumps(GOOD) + "\n```"])
    usage = Usage()
    p = asyncio.run(c.extract_profile("acme.test", "content", usage))
    assert p.contact_emails == ["hello@acme.test"]
    assert p.key_leadership[0].linkedin_url is None  # non-LinkedIn URL rejected
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert usage.total_tokens == 1200 and usage.estimated_cost_usd > 0


def test_repairs_invalid_output_once():
    bad = dict(GOOD, data_confidence_score=7)
    c, calls = _client([json.dumps(bad), json.dumps(GOOD)])
    usage = Usage()
    p = asyncio.run(c.extract_profile("acme.test", "content", usage))
    assert p.data_confidence_score == 0.8 and len(calls) == 2 and usage.llm_calls == 2


def test_gives_up_after_second_bad_output():
    c, _ = _client(["{}", "{}"])
    with pytest.raises(LLMError):
        asyncio.run(c.extract_profile("acme.test", "content", Usage()))
