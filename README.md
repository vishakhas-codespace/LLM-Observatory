# LLM Observatory

An evidence-backed AI reliability and observability platform. It takes an AI-generated response (or a prompt), breaks it into claims, checks each claim against external evidence, and produces a transparent credibility report.

## Core idea
Understand. Critique. Verify. Measure.

## Three agents
1. Understanding Agent: extracts and classifies claims
2. Critic Agent: flags weak, vague or unsupported statements
3. Verification and Scoring Agent: judges claims against evidence

Evidence retrieval, scoring, storage and the API are backend services, not agents.

## Tech stack
Python, LangGraph, FastAPI, Pydantic, Streamlit, SQLite, Pytest

## Setup
1. python -m venv .venv
2. .venv\Scripts\activate
3. pip install -r requirements.txt
4. Copy .env.example to .env and add your API keys

## Team
- Member A: workflow, API, storage, SDK
- Member B: evidence, verification, dashboard

## Status
In development. Submission: 2 December 2026.

## Connect your app (SDK)

Any Python app can send its AI answers to LLM Observatory with one decorator. The SDK is the single file `app/sdk/client.py` (standard library only).

```python
from app.sdk import observe

@observe(project="my-chatbot", prompt_arg="question")
def answer(question: str) -> str:
    ...  # your LLM call; return the answer text
```

- The answer is sent to `POST /ingest` from a background thread, so your app is never slowed down and never breaks if the Observatory is offline.
- `POST /ingest` replies `202` with a `run_id`. The check runs in the background; read the report from `GET /results/{run_id}` (404 until it finishes) or see `GET /runs`.
- The address defaults to `http://127.0.0.1:8000/ingest`. Change it with the `OBSERVATORY_INGEST_URL` environment variable or `@observe(url=...)`.

Try it with the sample chatbot (backend must be running):

```
python -m examples.sample_chatbot "Tell me about the Eiffel Tower."
python -m examples.sample_chatbot --offline
```

`--offline` uses a canned answer with a planted error (the tower "completed in 1925") and needs no API key.

## Evaluation (calibration check)

Compares LLM Observatory against a single-LLM baseline (one model answering from memory, no evidence) on a labelled claim set in `evaluation/data/claims.json`.

```
python -m evaluation.run --limit 12     # quick trial
python -m evaluation.run                # all claims, both systems
```

Needs `GROQ_API_KEY` in `.env` and internet access (Wikipedia). It reports accuracy, macro-F1, precision of "refuted", coverage, a confusion matrix and a stated-confidence-vs-accuracy table, and saves them to `evaluation/results/`.

The labels in the file are a **DRAFT**. Both team members must label independently, resolve disagreements, then change `"status"` to `"reviewed"` before the numbers are reported as results.

