"""Pydantic models: the LLM's structured output schema and the final per-domain record."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Leader(BaseModel):
    name: str = Field(description="Full name of the person, exactly as written on the site.")
    title: str | None = Field(default=None, description="Role or title, e.g. 'Co-founder & CEO'.")
    linkedin_url: str | None = Field(
        default=None,
        description="LinkedIn profile URL only if it appears in the provided content; otherwise null.",
    )

    @field_validator("linkedin_url")
    @classmethod
    def _only_linkedin(cls, v: str | None) -> str | None:
        if v and "linkedin.com/" not in v.lower():
            return None
        return v or None


class LeaderOut(Leader):
    """Leader as written to the output file, with where the LinkedIn URL came from."""

    linkedin_source: str | None = Field(
        default=None, description="'website' if found on the company's site, 'web_search' if found via search."
    )


class CompanyProfile(BaseModel):
    """What the LLM must return. Kept small so it fits strict JSON schema mode."""

    company_name: str = Field(description="The company's name.")
    company_overview: str = Field(description="Exactly two sentences on what the company does.")
    target_audience: str = Field(
        description="Who the product is built for, e.g. 'Developers building backend applications'."
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Generic or public emails that appear verbatim in the content (contact@, sales@...).",
    )
    key_leadership: list[Leader] = Field(
        default_factory=list,
        description="Founders, executives or team members named in the content.",
    )
    data_confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="0.0 to 1.0: how complete and well-supported the extracted data is.",
    )

    @field_validator("contact_emails")
    @classmethod
    def _clean_emails(cls, v: list[str]) -> list[str]:
        seen: list[str] = []
        for e in v:
            e = e.strip().lower().removeprefix("mailto:")
            if "@" in e and e not in seen:
                seen.append(e)
        return seen


class Status(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"  # some pages failed or the LLM step was skipped
    FAILED = "failed"  # nothing usable came back


class PageResult(BaseModel):
    url: str
    status_code: int | None = None
    ok: bool = False
    method: str = "playwright"  # playwright | httpx
    chars: int = 0
    error: str | None = None


class Usage(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class DomainResult(BaseModel):
    domain: str
    status: Status
    company_name: str | None = None
    company_overview: str | None = None
    target_audience: str | None = None
    contact_emails: list[str] = Field(default_factory=list)
    key_leadership: list[LeaderOut] = Field(default_factory=list)
    data_confidence_score: float = 0.0
    confidence_breakdown: dict[str, float] = Field(default_factory=dict)
    pages_crawled: list[PageResult] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    warnings: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
