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
