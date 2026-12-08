"""Minimal in-repo SDK: wrap an LLM call with @observe to send it to POST /ingest."""
from app.sdk.client import observe

__all__ = ["observe"]
