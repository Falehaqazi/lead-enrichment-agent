"""Settings loaded from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Known OpenAI-compatible endpoints. Ollama runs locally.
PROVIDER_BASE_URLS: dict[str, str | None] = {
    "openai": None,  # SDK default
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "ollama": "http://localhost:11434/v1",
}

PROVIDER_KEY_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "together": "TOGETHER_API_KEY",
    "ollama": "",
}

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "together": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "ollama": "llama3.1",
}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str | None
    tavily_api_key: str
    max_pages_per_domain: int
    page_timeout_seconds: int
    max_chars_per_page: int
    max_context_chars: int
    concurrency: int

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        provider = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
        key_var = PROVIDER_KEY_VARS.get(provider, "LLM_API_KEY")
        api_key = os.getenv(key_var, "").strip() if key_var else ""
        if not api_key:
            api_key = os.getenv("LLM_API_KEY", "").strip()
        if provider == "ollama" and not api_key:
            api_key = "ollama"  # Ollama ignores the key but the SDK needs one
        base_url = os.getenv("LLM_BASE_URL", "").strip() or PROVIDER_BASE_URLS.get(provider)
        return cls(
            llm_provider=provider,
            llm_model=os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS.get(provider, "gpt-4o-mini"),
            llm_api_key=api_key,
            llm_base_url=base_url,
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
            max_pages_per_domain=_int_env("MAX_PAGES_PER_DOMAIN", 6),
            page_timeout_seconds=_int_env("PAGE_TIMEOUT_SECONDS", 25),
            max_chars_per_page=_int_env("MAX_CHARS_PER_PAGE", 6000),
            max_context_chars=_int_env("MAX_CONTEXT_CHARS", 12000),
            concurrency=max(1, _int_env("CONCURRENCY", 3)),
        )

    def validate(self) -> list[str]:
        """Return a list of human-readable config problems (empty if fine)."""
        problems = []
        if self.llm_provider not in PROVIDER_BASE_URLS and not self.llm_base_url:
            problems.append(
                f"Unknown LLM_PROVIDER '{self.llm_provider}'. Use one of "
                f"{', '.join(PROVIDER_BASE_URLS)} or set LLM_BASE_URL."
            )
        if not self.llm_api_key:
            var = PROVIDER_KEY_VARS.get(self.llm_provider) or "LLM_API_KEY"
            problems.append(f"No API key found. Set {var} in your .env file.")
        return problems
