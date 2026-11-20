import os
from datetime import datetime, timezone
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient

from app.schemas.models import Evidence
from app.services.source_quality import score_source

load_dotenv()
_client = None


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        key = os.getenv("TAVILY_API_KEY")
        if not key:
            raise RuntimeError("TAVILY_API_KEY missing. Create .env from .env.example")
        _client = TavilyClient(api_key=key)
    return _client


def retrieve(claim_id: str, claim_text: str, max_results: int = 5) -> list[Evidence]:
    try:
        resp = _get_client().search(query=claim_text[:400], max_results=max_results)
    except Exception as e:
        print(f"[retrieval] failed for {claim_id}: {e}")
        return []

    now = datetime.now(timezone.utc)
    return [
        Evidence(
            claim_id=claim_id,
            title=r.get("title", ""),
            url=r["url"],
            domain=urlparse(r["url"]).netloc.removeprefix("www."),
            snippet=r.get("content", ""),
            quality=score_source(urlparse(r["url"]).netloc.removeprefix("www.")),
        )
        for r in resp.get("results", [])
        if r.get("url")
    ]