# LLM Observatory: An Evidence-Backed Reliability Checker for AI-Generated Answers

**Project Synopsis**

| | |
|---|---|
| Programme | B.Sc. Information Technology |
| Team | Vishakha Yadav (project lead, backend), Ashmita Pathak (frontend, verification and evaluation) |
| Guide | Suraj Sir |
| Repository | https://github.com/vishakhas-codespace/LLM-Observatory |

---

## 1. Introduction

Large language models (LLMs) such as ChatGPT, Gemini and Claude are now used to answer questions, write reports and summarise information. Their answers are fluent and confident, but they sometimes contain statements that are false, outdated or not supported by any source. This behaviour is usually called *hallucination*. Because a wrong sentence looks just as convincing as a correct one, a reader cannot tell which parts of an answer to trust without checking each fact by hand.

LLM Observatory is a web application that performs this checking automatically. It takes an AI-generated answer, splits it into individual claims, collects evidence for every claim from public websites, has two independent AI judges compare each claim with the evidence, and reports a credibility score together with the evidence behind every verdict.

## 2. Problem Statement

AI-generated answers mix correct and incorrect statements in the same paragraph, and they rarely show where their information comes from. Manually verifying every sentence is slow, and asking another chatbot whether the answer is correct only replaces one unsupported opinion with another. There is a need for a system that:

- checks an answer sentence by sentence instead of as a whole,
- bases every judgement on retrieved external evidence rather than on a model's memory,
- shows the reader the sources and the reasoning behind each verdict, and
- reports honestly when a claim cannot be verified.

## 3. Objectives

1. Extract atomic, checkable claims from an AI-generated answer and classify them (factual, opinion, instruction, prediction).
2. Identify reasoning weaknesses such as contradictions, vague or absolute wording and unsupported assumptions.
3. Retrieve evidence for each claim from several publicly accessible websites, reading the relevant paragraph from each page while respecting website rules (robots.txt).
4. Verify each claim with two independent AI models and treat their disagreement as a signal of uncertainty.
5. Compute a transparent, reproducible credibility score and a coverage measure.
6. Present the results in an interactive web report and expose them through a REST API and a Python SDK.
7. Record observability data (latency, tokens, cost) for every run and evaluate the system against a single-LLM baseline.

## 4. Proposed Solution

LLM Observatory is a multi-agent pipeline with exactly three AI agents, supported by ordinary backend services:

- **Understanding Agent**: breaks the answer into atomic claims and classifies them.
- **Critic Agent**: flags reasoning problems and marks the claims that most need checking as high priority.
- **Verification Agent**: two judges on two different models rule on each claim using only the retrieved evidence.

The backend services handle evidence retrieval and web scraping, prompt-injection cleaning, scoring, storage and the API. The result is a report in which every claim carries a verdict (supported, partially supported, conflicting, refuted or unverifiable), a rationale and links to its sources.

## 5. Methodology

1. **Input**: the user pastes an AI answer into the web page, or an application sends it through the `@observe` SDK.
2. **Claim extraction**: the Understanding Agent returns claims in a fixed JSON format; only factual claims are marked checkable.
3. **Critique and retrieval in parallel**: the Critic Agent reviews the claims while the retrieval service searches Tavily (web search) and Wikipedia for each checkable claim.
4. **Web scraping**: each web result is downloaded (only public addresses, robots.txt respected, time and size limits), menus and scripts are removed, and the paragraph sharing the most keywords with the claim is kept.
5. **Cleaning and ranking**: retrieved text is cleaned of instruction-like content (prompt-injection defence); results are de-duplicated, limited to one per website and ranked by relevance and source quality.
6. **Two-judge verification**: two different LLMs judge each claim in parallel. Agreement keeps the verdict; disagreement makes the claim *conflicting*.
7. **Scoring**: a deterministic formula converts verdicts into a credibility score (0 to 100) and a coverage percentage.
8. **Reporting and storage**: the report is stored in SQLite and shown in the web report, with per-agent latency, token use and estimated cost.

## 6. System Architecture

```
AI answer → Understanding Agent → ┬→ Critic Agent ─────────────┐
                                  └→ Retrieval + scraping ─────┤
                                                               ▼
                                          Verification Agent (judge 1 ‖ judge 2)
                                                               ▼
                                          Scoring service → SQLite → FastAPI → web report
```

The pipeline is implemented as a LangGraph state graph. The FastAPI backend serves the web report page and the REST endpoints; the same backend is deployed as a Docker container on Render.

## 7. Technology Stack

| Purpose | Technology |
|---|---|
| Programming language | Python |
| Agent orchestration | LangGraph |
| LLM inference | Groq API (openai/gpt-oss-120b and openai/gpt-oss-20b) |
| Evidence sources | Tavily Search API, Wikipedia API, web page scraping |
| Backend | FastAPI, Pydantic |
| Database | SQLite |
| User interface | HTML/JavaScript web report, Streamlit |
| Testing | pytest |
| Deployment | Docker, Render, GitHub |

## 8. Expected Outcomes

- A working web application that turns any AI answer into a claim-by-claim credibility report with visible evidence.
- Evidence drawn from several independent websites rather than a single source.
- Clear marking of uncertain cases: conflicting when the judges disagree, unverifiable when no evidence exists.
- A reproducible score that can be recomputed by hand from the stored verdicts.
- A REST API and SDK so other applications can send answers for checking.
- An automated test suite and an evaluation comparing the system with a single-LLM baseline.
