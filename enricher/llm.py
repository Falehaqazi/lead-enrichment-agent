"""LLM calls with structured (Pydantic-validated) JSON output.

Works with any OpenAI-compatible API (Groq, OpenAI, Together, local Ollama).
We use JSON mode plus a Pydantic schema, and if the model returns something that
doesn't validate we send the validation error back once and ask it to fix it.
"""

from __future__ import annotations

import asyncio
import json
import logging

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from .config import Settings
from .cost import add_usage
from .models import CompanyProfile, Usage

log = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You extract company intelligence from website text for a B2B lead database.

Rules:
- Use ONLY the website content you are given. Never use outside knowledge to add people, emails or facts.
- company_overview: exactly two sentences, plain and specific, about what the company does.
- target_audience: who the product is built for, in one short phrase or sentence.
- contact_emails: only addresses that appear in the content or in the "Emails found" list. Never guess an address.
- key_leadership: people who work at this company and are named in the content with a role. Skip anyone quoted in a customer testimonial or case study.
  Use a LinkedIn URL only if it appears in the "LinkedIn links found" list and clearly belongs to that person; else null.
- data_confidence_score (0.0 to 1.0): 0.9+ when overview, audience, emails and named leaders are all well supported;
  around 0.5 to 0.7 when only overview and audience are supported; below 0.4 when the content was thin or blocked.

Reply with a single JSON object that matches this JSON schema, and nothing else:
{schema}"""

LINK_PICKER_PROMPT = """You are deciding which pages of {domain} to open next to learn: what the company does,
who it is for, public contact emails, and the names and roles of its leadership team.
From the candidate links below, choose at most {budget} URLs, most useful first.
Reply with JSON: {{"urls": ["..."]}}. Only use URLs from the list.

Candidates:
{candidates}"""


class LinkChoice(BaseModel):
    urls: list[str] = Field(default_factory=list)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model
        self.client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=60.0,
            max_retries=0,  # we handle retries ourselves to respect rate limits
        )

    async def _chat_json(self, messages: list[dict], usage: Usage, max_tokens: int = 1200) -> str:
        delay = 5.0
        for attempt in range(4):
            try:
                resp = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                if resp.usage:
                    add_usage(usage, self.model, resp.usage.prompt_tokens, resp.usage.completion_tokens)
                return resp.choices[0].message.content or ""
            except RateLimitError as e:
                retry_after = _retry_after_seconds(e) or delay
                log.warning("Rate limited by the LLM API, waiting %.0fs (attempt %d)", retry_after, attempt + 1)
                await asyncio.sleep(min(retry_after, 60))
                delay *= 2
            except (APITimeoutError, APIConnectionError) as e:
                log.warning("LLM API connection problem (%s), retrying", type(e).__name__)
                await asyncio.sleep(delay)
                delay *= 2
            except APIStatusError as e:
                if e.status_code in (401, 403):
                    raise LLMError("LLM API rejected the key (check your .env)") from e
                if e.status_code >= 500 and attempt < 3:
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue
                raise LLMError(f"LLM API error {e.status_code}: {str(e)[:200]}") from e
        raise LLMError("LLM API kept failing after retries")

    async def extract_profile(self, domain: str, context: str, usage: Usage) -> CompanyProfile:
        schema = json.dumps(CompanyProfile.model_json_schema(), separators=(",", ":"))
        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT.format(schema=schema)},
            {"role": "user", "content": f"Company domain: {domain}\n\n{context}"},
        ]
        raw = await self._chat_json(messages, usage)
        try:
            return CompanyProfile.model_validate_json(_strip_fences(raw))
        except ValidationError as e:
            log.info("%s: model output failed validation, asking for a fix", domain)
            messages += [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "That JSON did not match the schema. Errors:\n"
                    f"{e.errors(include_url=False)}\nReturn the corrected JSON object only.",
                },
            ]
            raw = await self._chat_json(messages, usage)
            try:
                return CompanyProfile.model_validate_json(_strip_fences(raw))
            except ValidationError as e2:
                raise LLMError(f"model output failed schema validation twice: {e2.error_count()} errors") from e2

    async def choose_links(self, domain: str, candidates: list[str], budget: int, usage: Usage) -> list[str]:
        prompt = LINK_PICKER_PROMPT.format(domain=domain, budget=budget, candidates="\n".join(candidates[:60]))
        raw = await self._chat_json([{"role": "user", "content": prompt}], usage, max_tokens=400)
        choice = LinkChoice.model_validate_json(_strip_fences(raw))
        allowed = set(candidates)
        return [u for u in choice.urls if u in allowed][:budget]


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
    return raw.strip()


def _retry_after_seconds(err: RateLimitError) -> float | None:
    try:
        value = err.response.headers.get("retry-after")
        return float(value) if value else None
    except (AttributeError, ValueError):
        return None
