# Lead Enrichment Agent

A Python agent that takes a list of company domains, crawls each company's public website with a headless browser, cleans the pages down to plain text, and uses an LLM to extract structured lead data:

- **Company overview** (two sentences)
- **Target audience / ICP**
- **Public contact emails**
- **Key leadership** (name, title, LinkedIn URL when it can be found)
- **Data confidence score** (0.0 to 1.0)

It is built to keep going when sites misbehave: 404s, bot walls, timeouts and LLM errors are recorded in the output for that domain, and the run moves on to the next one.

## How it works

```
domains ──► crawl homepage (Playwright, headless Chromium)
              │  falls back to plain HTTP if the browser fails or isn't installed
              ▼
         discover subpages ── rank homepage links: team > about > contact > pricing
              │                 second hop: team page linked from the about page
              │                 last resort: try /about, /team, /contact, /pricing
              ▼
         clean each page ──── strip scripts, styles, SVGs, nav, footers, cookie banners
              │                 HTML -> markdown, dedupe repeated lines, cap length
              │                 regex pass for emails (incl. Cloudflare-obfuscated ones)
              │                 and LinkedIn links, before anything is thrown away
              ▼
         LLM extraction ───── JSON mode + Pydantic schema, one repair retry on bad output
              ▼
         verify ───────────── drop emails, people and LinkedIn URLs that don't appear
              │                 in the crawled pages (stops hallucinated data)
              ▼
         enrich (optional) ── web search for founders' LinkedIn profiles (Tavily)
              ▼
         output.json / output.csv  with tokens and estimated cost per domain
```

### Project layout

```
main.py                 CLI entry point
enricher/
  config.py             settings from .env (provider, model, limits)
  crawler.py            Playwright fetcher, HTTP fallback, retries, bot-wall detection
  discovery.py          picks which subpages to visit
  cleaner.py            HTML -> compact text, email/LinkedIn/link extraction
  llm.py                OpenAI-compatible client, structured output, rate-limit handling
  pipeline.py           per-domain agent loop, verification, confidence scoring
  search.py             optional LinkedIn lookup via Tavily
  cost.py               token and cost tracking
  models.py             Pydantic models for LLM output and final records
  output.py             JSON and CSV writers
tests/                  offline tests with a local fake website and a fake LLM
```

## Setup

Python 3.10 or newer.

**macOS / Linux**

```bash
git clone https://github.com/Falehaqazi/lead-enrichment-agent.git
cd lead-enrichment-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/Falehaqazi/lead-enrichment-agent.git
cd lead-enrichment-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
copy .env.example .env
```

### Environment variables (`.env`)

| Variable | Required | What it does |
|---|---|---|
| `LLM_PROVIDER` | yes | `groq` (default), `openai`, `together` or `ollama` |
| `LLM_MODEL` | no | Defaults to `openai/gpt-oss-120b` on Groq, `gpt-4o-mini` on OpenAI |
| `GROQ_API_KEY` / `OPENAI_API_KEY` / `TOGETHER_API_KEY` | yes | Key for the provider you picked. Groq keys are free at console.groq.com |
| `LLM_BASE_URL` | no | Any other OpenAI-compatible endpoint |
| `TAVILY_API_KEY` | no | Turns on the LinkedIn search bonus (free tier at tavily.com) |
| `MAX_PAGES_PER_DOMAIN` | no | Pages per site including the homepage (default 6) |
| `PAGE_TIMEOUT_SECONDS` | no | Per-page timeout (default 25) |
| `MAX_CHARS_PER_PAGE` / `MAX_CONTEXT_CHARS` | no | Text budget per page and per LLM call (6000 / 12000) |
| `CONCURRENCY` | no | Domains processed in parallel (default 3) |

For a fully local run, install Ollama, pull a model, and set `LLM_PROVIDER=ollama` and `LLM_MODEL=llama3.1`.

## Running it

```bash
# the three test domains from the assignment (default)
python main.py --csv output.csv

# your own list
python main.py stripe.com linear.app
python main.py --input domains.txt --out leads.json

# let the LLM decide which subpages to open (agentic navigation)
python main.py --smart-nav

# no headless browser, plain HTTP only
python main.py --no-browser
```

The terminal shows progress per domain and a summary table with pages crawled, leaders and emails found, confidence, tokens and estimated cost.

## Output

`output.json` has run totals and one record per domain (values below only show the shape):

```json
{
  "domain": "example.com",
  "status": "success",
  "company_name": "...",
  "company_overview": "...",
  "target_audience": "...",
  "contact_emails": ["..."],
  "key_leadership": [
    {"name": "...", "title": "...", "linkedin_url": "...", "linkedin_source": "website"}
  ],
  "data_confidence_score": 0.78,
  "confidence_breakdown": {"llm_self_estimate": 0.85, "completeness_check": 0.7, "final": 0.78},
  "pages_crawled": [{"url": "...", "status_code": 200, "ok": true, "method": "playwright", "chars": 3120}],
  "usage": {"llm_calls": 1, "prompt_tokens": 3500, "completion_tokens": 300, "total_tokens": 3800, "estimated_cost_usd": 0.00230},
  "warnings": ["..."],
  "duration_seconds": 14.2
}
```

`status` is `success` when the LLM extraction worked, `partial` when the site was crawled but the LLM step failed (regex-found emails are still returned), and `failed` when the site couldn't be reached at all.

`--csv` writes the same data flattened to one row per domain.

## Design notes

**Token budget.** The model never sees HTML. Each page is reduced to markdown with scripts, styles, SVGs, navigation, footers and cookie banners removed, repeated lines collapsed, and a per-page cap. Pages are packed into the prompt in order of usefulness (homepage, team, about, contact, pricing) up to a total cap, so one call per domain is usually around 3 to 4k input tokens.

**Facts the model doesn't need to guess.** Emails and LinkedIn links are pulled out with a regex pass over the raw HTML before cleaning (mailto links, plain text, and Cloudflare's obfuscated `data-cfemail` addresses) and handed to the model as a signal list.

**Stopping hallucinations.** After extraction, every email has to appear in the crawled text, every person has to be named in it, and every LinkedIn URL has to be one of the links actually found on the site. Anything else is removed and noted in `warnings`. LinkedIn URLs from web search are marked `"linkedin_source": "web_search"`, and are only accepted when the result title has the person's full name and mentions the company.

**Confidence score.** The final score is the average of the model's own estimate and a completeness check computed from what survived verification (overview, audience, emails, leaders, LinkedIn coverage). Both parts are in `confidence_breakdown`.

**Resilience.** Each domain runs inside its own error boundary. Playwright failures fall back to plain HTTP; timeouts and 429/5xx responses get one retry; bot walls (Cloudflare challenge pages, 403s) are detected and reported; missing pages (404) are recorded and skipped. LLM rate limits are retried with the server's `retry-after`, and invalid JSON from the model gets one repair round with the validation errors.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests run offline against a small fake website served locally (including a bot-wall page, a dead domain and obfuscated emails) and a fake LLM that returns made-up emails and people, to check that verification removes them.

## Limitations

- Sites behind aggressive bot protection may still block the headless browser; those domains come back as `failed` with the reason.
- Leadership is only as good as what the site publishes. Many product sites have no team page, so `key_leadership` can be empty without the search bonus.
- Leaders are kept only if they are named on the company's own about or team pages. This keeps out customers quoted in testimonials, but it also drops a founder who is named only on the homepage.
- Cost figures use list prices in `enricher/cost.py` and are estimates.
