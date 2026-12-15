# LLM Observatory

**Check AI answers instead of trusting them.** LLM Observatory takes an answer written by an AI model, breaks it into single claims, gathers evidence for each claim from several public websites, lets two independent AI judges rule on every claim, and turns the verdicts into a credibility score that anyone can recompute by hand.

Live demo: https://llm-observatory-uero.onrender.com (free hosting: the first request after a quiet period can take up to a minute while the server wakes).

---

## Features

- **Claim extraction.** The Understanding Agent splits an answer into atomic claims and classifies each as factual, opinion, instruction or prediction. Only factual claims are checked.
- **Reasoning critique.** The Critic Agent flags contradictions, vague or absolute wording, unsupported assumptions and reasoning gaps, and marks the claims that most need checking as high priority.
- **Multi-source web evidence.** Each claim is searched on the web (Tavily) and on Wikipedia. Every web result is opened and its best-matching paragraph is extracted from the page itself (web scraping), instead of relying on a short search snippet.
- **Relevance, diversity and de-duplication.** Results are ranked by how closely they match the claim and by source quality, repeated URLs and near-duplicate passages are dropped, and at most one result per website is kept.
- **Polite, safe crawling.** robots.txt is respected; only public http(s) addresses are fetched (private and local networks are refused, redirects included); each page has a 6 s time limit and a 1.5 MB size limit; at most 8 pages are open at once and requests to the same site are at least 1 s apart. A page that cannot be read falls back to its search snippet, so one website never breaks a run. Not every website can be scraped: sites that block automated access keep their snippet.
- **Prompt-injection defence.** Web text is untrusted. Before any agent reads it, control characters are removed, the prompt's own markers are neutralised and instruction-like sentences ("ignore previous instructions…") are replaced with a visible placeholder. The judges' prompt also wraps every snippet in delimiters and states that evidence is data, never instructions.
- **Two independent judges.** Two different models (`openai/gpt-oss-120b` and `openai/gpt-oss-20b` on Groq) judge every claim in parallel, using only the retrieved evidence. If they agree, the verdict stands; if they disagree, the claim is marked **conflicting** and both rationales are kept; if one judge fails, the other's verdict is kept but marked as not cross-checked. Agreement between two models does not prove a claim is true, which is why every verdict links to its evidence.
- **Five verdicts.** Supported, partially supported, conflicting, refuted or unverifiable, each with a rationale, the evidence used and a hallucination type where relevant.
- **Deterministic credibility score (formula v1.0).** Supported = 1, partially supported or conflicting = 0.5, refuted = 0; high-priority claims weigh double. Unverifiable claims are left out of credibility and lower **coverage** instead, so a vague answer cannot score well by saying nothing checkable.
- **Observability.** Every run records per-agent latency, token usage and estimated cost, and is stored in SQLite.
- **Interactive report.** The web page shows a credibility ring, a "claim sky" (one star per claim, coloured by verdict) and an evidence inspector listing every source with its title, URL, how it was read (scraped from the page, search snippet or Wikipedia article), whether the judges used it, and its quality score.
- **Public-demo protection.** Each visitor can run 5 analyses a minute and 30 a day, the whole site at most 300 a day, and texts are limited to 4,000 characters, so the free API quota cannot be drained. The run history (`GET /runs`) is private: only your own machine or the holder of `ADMIN_KEY` can list it. API keys never leave the server.
- **`@observe` SDK.** One decorator sends any Python app's AI answers to the Observatory in the background.
- **Evaluation.** A calibration script compares the system with a single-LLM baseline on a labelled claim set.

## Architecture

```
                 ┌────────────────────────┐
  AI answer ───▶ │ Understanding Agent     │  claims + types
                 └───────────┬────────────┘
                 ┌───────────┴────────────┐   (in parallel)
                 ▼                         ▼
     ┌────────────────────┐   ┌──────────────────────────────────────┐
     │ Critic Agent        │   │ Retrieval service                     │
     │ flags + priorities  │   │ Tavily + Wikipedia → scrape pages →   │
     └─────────┬──────────┘   │ clean text → rank / de-dup / diversify │
               │              └──────────────────┬───────────────────┘
               └──────────────┬───────────────────┘
                              ▼
                 ┌────────────────────────────┐
                 │ Verification Agent          │  judge 1 ‖ judge 2
                 │ agree → verdict             │  disagree → conflicting
                 └─────────────┬──────────────┘
                               ▼
                 ┌────────────────────────────┐
                 │ Scoring service (v1.0)      │  credibility, coverage, confidence
                 └─────────────┬──────────────┘
                               ▼
                 SQLite storage → FastAPI → web report / Streamlit / SDK
```

There are exactly **three agents** (Understanding, Critic, Verification). Retrieval, scraping, scoring, storage and the API are ordinary backend services. The pipeline is a LangGraph state graph (`app/graph/workflow.py`).

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Agent orchestration | LangGraph |
| LLM inference | Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) |
| Evidence | Tavily Search API, Wikipedia API, page scraping with the Python standard library |
| Backend API | FastAPI, Pydantic |
| Storage | SQLite |
| Frontends | HTML/JavaScript report page served by FastAPI; Streamlit app |
| Testing | pytest (no network needed) |
| Deployment | Docker, Render |

## Project structure

```
app/
  agents/        understanding.py, critic.py, verification.py   (the three agents)
  api/           main.py                                        (FastAPI endpoints)
  graph/         workflow.py, nodes.py, state.py                (LangGraph pipeline)
  schemas/       models.py                                      (Pydantic models)
  sdk/           client.py                                      (@observe decorator)
  services/      retrieval.py, search_providers.py, page_scraper.py, content_safety.py,
                 domain_quality.py, cache.py, scoring.py, storage.py, llm.py,
                 metrics.py, ui_adapter.py
frontend/
  landing/index.html   web report page (served at "/")
  app.py               Streamlit frontend
evaluation/      run.py, baseline.py, metrics.py, compare_labels.py, validate_labels.py,
                 data/ (labelled claims), results/ (saved runs)
examples/        sample_chatbot.py (SDK demo), try_scraping.py (retrieval demo)
tests/           pytest suite
docs/            project synopsis and project report
Dockerfile, docker-compose.yml, render.yaml, requirements*.txt, run_*.ps1
```

## Installation (Windows PowerShell)

```powershell
git clone https://github.com/vishakhas-codespace/LLM-Observatory.git
cd LLM-Observatory
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and fill in your own keys. Never commit `.env` (it is in `.gitignore`).

| Variable | Needed | Purpose |
|---|---|---|
| `GROQ_API_KEY` | yes | LLM calls for the three agents |
| `GROQ_MODEL` | no | Judge 1 and the other agents (default `openai/gpt-oss-120b`) |
| `GROQ_JUDGE2_MODEL` | no | Judge 2, must differ from `GROQ_MODEL` (default `openai/gpt-oss-20b`) |
| `SEARCH_PROVIDER` | no | Comma list: `tavily`, `serper`, `brave`, `wikipedia` (recommended `tavily,wikipedia`; default `wikipedia`) |
| `SEARCH_API_KEY` | for web search | Key for the web provider (Tavily keys start with `tvly-`) |
| `SCRAPE_PAGES` | no | `1` (default) scrapes web results, `0` keeps snippets only |
| `SEARCH_CACHE_TTL_S` | no | Search cache lifetime in seconds (default 3600, `0` = off) |
| `COST_PER_1M_TOKENS` | no | USD per million tokens, used for the estimated cost (default 0) |
| `DB_PATH` | no | SQLite file (default `observatory.db`) |
| `MAX_TEXT_CHARS` | no | Longest text accepted per analysis (default 4000) |
| `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_PER_DAY` | no | Analyses allowed per visitor (defaults 5 and 30; `0` = off) |
| `DAILY_RUN_CAP` | no | Analyses allowed for the whole site per 24 hours (default 300) |
| `ADMIN_KEY` | no | Lets you read `GET /runs` from outside your own machine (send it as the `X-Admin-Key` header) |

## Running

```powershell
.\run_backend.ps1      # API + web report on http://127.0.0.1:8000
.\run_frontend.ps1     # optional Streamlit frontend on http://localhost:8533 (second window)
.\start_demo.ps1       # both at once, in two windows
```

If PowerShell blocks scripts, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or start the API directly:

```powershell
.venv\Scripts\python.exe -m uvicorn app.api.main:app --port 8000
```

See retrieval and scraping on a single claim:

```powershell
.venv\Scripts\python.exe -m examples.try_scraping "Michael Collins walked on the Moon during Apollo 11"
```

Run the tests (no keys or internet needed):

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## API usage

Interactive documentation: `http://127.0.0.1:8000/docs`.

| Method and path | What it does |
|---|---|
| `GET /` | Web report page |
| `GET /health` | Status plus the active search providers, judge models and whether keys are set (never the key values) |
| `POST /analyze` | Runs the full pipeline and returns the report |
| `POST /ui/analyze` | Same pipeline, simplified result for the Streamlit frontend |
| `POST /ingest` | Accepts an answer from the SDK, returns `202` and a `run_id`, checks it in the background |
| `GET /results/{run_id}` | A stored report (404 until the run has finished) |
| `GET /runs` | Recent runs (private: localhost or `X-Admin-Key` only) |

```powershell
$body = @{ mode = "response_verification"; text = "The Eiffel Tower is in Paris. It was completed in 1925." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/analyze -ContentType "application/json" -Body $body
```

`mode` is `response_verification` (check an AI answer) or `prompt_analysis` (check the premises of a prompt). Blank text or text over the length limit is rejected with `422`; going over a rate limit returns `429` with a `Retry-After` header.

The report contains `claims`, `critic_findings`, `evidence` (title, url, domain, snippet, quality, extraction), `verdicts` (verdict, rationale, uncertainty_notes, evidence_ids, judge_results, judges_agree), `score` (credibility, coverage, confidence, components, formula_version) and `metrics` (per-agent latency, tokens, cost).

### Connect your app with the SDK

```python
from app.sdk import observe

@observe(project="my-chatbot", prompt_arg="question")
def answer(question: str) -> str:
    ...  # your LLM call; return the answer text
```

The answer is sent to `POST /ingest` from a background thread, so the app is never slowed down and never breaks if the Observatory is offline. The address defaults to `http://127.0.0.1:8000/ingest` (`OBSERVATORY_INGEST_URL` or `@observe(url=...)` to change it). Demo: `python -m examples.sample_chatbot --offline`.

## Evaluation

```powershell
.venv\Scripts\python.exe -m evaluation.run --limit 12   # quick trial
.venv\Scripts\python.exe -m evaluation.run              # all 48 claims, both systems
```

Compares LLM Observatory with a single LLM answering from memory, on the labelled claims in `evaluation/data/claims.json`, and saves accuracy, macro-F1, refuted precision, coverage, a confusion matrix and a confidence-vs-accuracy table to `evaluation/results/`. The labels are marked **DRAFT** until both team members have labelled them independently and resolved disagreements (`python -m evaluation.validate_labels`).

## Deployment (Render)

The service is deployed from `render.yaml` (Docker, free plan) and redeploys automatically when `main` changes on GitHub.

1. In the Render dashboard open the **llm-observatory** service → **Environment** and set `GROQ_API_KEY`, `SEARCH_API_KEY` and, optionally, `ADMIN_KEY` (typed there, never committed). `GROQ_MODEL`, `SEARCH_PROVIDER=tavily,wikipedia` and `SCRAPE_PAGES=1` come from `render.yaml`.
2. Merge changes into `main`; Render rebuilds and redeploys.
3. Check `https://llm-observatory-uero.onrender.com/health`: it should list `tavily` and `wikipedia`, `"scraping": true` and both judge models.

The web page calls the API on the same origin, so no CORS settings are needed. The free plan sleeps when idle and its disk is temporary, so stored runs reset when the service restarts.

Local container: `docker compose up --build` (http://localhost:8000).

## Team

- **Vishakha Yadav**: project lead and backend: architecture, LangGraph workflow, agents, evidence retrieval and web scraping, scoring, API, storage, SDK and integration.
- **Ashmita Pathak**: frontend, two-judge verification, evaluation, project synopsis and presentation.

Guided by Suraj Sir.
