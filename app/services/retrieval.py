"""Evidence retrieval from Wikipedia (no API key needed).

Backend service, not an agent: it takes the checkable claims and returns Evidence
objects. A claim with no search result simply gets no evidence, and the
verification step then marks it "unverifiable". Nothing here may crash a run.
"""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from app.schemas.models import Claim, Evidence

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "LLM-Observatory-capstone/0.1 (college project)"
TIMEOUT_S = 8
RESULTS_PER_CLAIM = 2
MAX_CLAIMS = 12  # keeps one run fast; claims beyond this get no evidence
EXTRACT_CHARS = 1200  # intro text kept per page (also keeps the judge prompt small)

# A starting heuristic, not a measurement: Wikipedia is a general encyclopedia,
# so it gets a fixed middle-high quality score.
WIKIPEDIA_QUALITY = 0.7

SearchFn = Callable[[str], list[dict]]


def parse_search_response(data: dict) -> list[dict]:
    """Turn a Wikipedia API response into [{title, url, snippet}], best match first."""
    pages = (data.get("query") or {}).get("pages") or {}
    ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
    results = []
    for page in ordered:
        title = page.get("title")
        url = page.get("fullurl") or page.get("canonicalurl")
        snippet = (page.get("extract") or "").strip()
        if title and url and snippet:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


def search_wikipedia(query: str, limit: int = RESULTS_PER_CLAIM) -> list[dict]:
    """Search Wikipedia once and return page intros. Returns [] on any failure."""
    params = {
        "action": "query", "format": "json", "redirects": "1",
        "generator": "search", "gsrsearch": query, "gsrlimit": str(limit),
        "prop": "extracts|info", "exintro": "1", "explaintext": "1",
        "exchars": str(EXTRACT_CHARS), "inprop": "url",
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            data = json.load(response)
    except Exception as e:  # network down, timeout, bad JSON: never crash the run
        print(f"[retrieval] Wikipedia lookup failed: {e}")
        return []
    return parse_search_response(data)


def _safe_search(search: SearchFn, query: str) -> list[dict]:
    try:
        return search(query)
    except Exception as e:
        print(f"[retrieval] search failed for one claim: {e}")
        return []


def retrieve_evidence(claims: list[Claim], search: Optional[SearchFn] = None) -> list[Evidence]:
    """Look up evidence for each checkable claim (max MAX_CLAIMS), in parallel."""
    search = search or search_wikipedia
    targets = [c for c in claims if c.checkable][:MAX_CLAIMS]
    if not targets:
        return []
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(lambda c: _safe_search(search, c.text), targets))
    evidence: list[Evidence] = []
    for claim, hits in zip(targets, found):
        for hit in hits:
            evidence.append(Evidence(
                claim_id=claim.id,
                title=hit["title"],
                url=hit["url"],
                domain=urllib.parse.urlparse(hit["url"]).netloc,
                snippet=hit["snippet"],
                quality=WIKIPEDIA_QUALITY,
            ))
    return evidence
