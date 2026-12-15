"""Evidence retrieval from Wikipedia (no API key needed).

Backend service, not an agent: it takes the checkable claims and returns Evidence
objects. A claim with no search result simply gets no evidence, and the
verification step then marks it "unverifiable". Nothing here may crash a run.
"""
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from app.schemas.models import Claim, Evidence
from app.services.content_safety import clean_text
from app.services.domain_quality import domain_quality

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "LLM-Observatory-capstone/0.1 (college project)"
TIMEOUT_S = 8
RESULTS_PER_CLAIM = 2
MAX_CLAIMS = 12  # keeps one run fast; claims beyond this get no evidence
EXTRACT_CHARS = 1200  # intro text kept per page (also keeps the judge prompt small)
MAX_ATTEMPTS = 3  # a lookup is tried this many times before it counts as failed
RETRY_STATUS = {429, 500, 502, 503, 504}  # temporary errors worth retrying
MAX_WAIT_S = 10.0

# Counts for the whole process, so a run can report how many lookups failed and why.
lookup_stats: dict = {"failed": 0, "retried": 0, "last_error": None}
_stats_lock = threading.Lock()


def reset_stats() -> None:
    with _stats_lock:
        lookup_stats.update(failed=0, retried=0, last_error=None)

# A starting heuristic, not a measurement: Wikipedia is a general encyclopedia,
# so it gets a fixed middle-high quality score.
WIKIPEDIA_QUALITY = 0.7

SearchFn = Callable[[str], list[dict]]


STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "that", "this", "from",
    "has", "have", "had", "not", "but", "can", "its", "into", "than", "then",
    "they", "their", "which", "about", "also", "been", "will", "would", "could",
}
_WORD = re.compile(r"[a-z0-9]+")
MIN_PARAGRAPH_CHARS = 60  # skips headings and one-line fragments


def keywords(text: str, exclude: frozenset = frozenset()) -> frozenset:
    """Crude stems (first 5 letters) of the meaningful words in `text`, minus `exclude`."""
    stems = {w[:5] for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in STOPWORDS}
    return frozenset(stems - exclude)


def best_passage(full_text: str, claim: str, title: str = "", max_chars: int = EXTRACT_CHARS) -> str:
    """The paragraph of `full_text` sharing the most keywords with `claim`, or "" if none match.

    Words from the page title are ignored: they appear everywhere and would not tell paragraphs apart.
    """
    wanted = keywords(claim, exclude=keywords(title))
    if not wanted:
        return ""
    best, best_score = "", 0
    for paragraph in full_text.split("\n"):
        paragraph = paragraph.strip()
        if len(paragraph) < MIN_PARAGRAPH_CHARS:
            continue
        score = len(wanted & keywords(paragraph))
        if score > best_score:  # strict ">" keeps the earlier paragraph on ties
            best, best_score = paragraph, score
    return best[:max_chars]


def fetch_full_text(title: str) -> str:
    """Plain text of a whole Wikipedia article (raises on network failure; callers handle it)."""
    params = {
        "action": "query", "format": "json", "redirects": "1",
        "prop": "extracts", "explaintext": "1", "titles": title,
    }
    data = _fetch_json(API_URL + "?" + urllib.parse.urlencode(params))
    for page in ((data.get("query") or {}).get("pages") or {}).values():
        return page.get("extract") or ""
    return ""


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


def _retry_after(error: urllib.error.HTTPError) -> float | None:
    try:
        return min(float(error.headers.get("Retry-After")), MAX_WAIT_S)
    except (TypeError, ValueError, AttributeError):
        return None


def _fetch_json(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None) -> dict:
    """Fetch a URL as JSON (GET, or POST when `data` is given). Temporary errors (rate limit, server error, timeout) are retried with a pause."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == MAX_ATTEMPTS:
                raise
            wait = _retry_after(e) or 1.5 * attempt
        except Exception:  # timeout, connection reset, bad JSON
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 1.0 * attempt
        with _stats_lock:
            lookup_stats["retried"] += 1
        time.sleep(min(wait, MAX_WAIT_S))
    raise RuntimeError("unreachable")


def search_wikipedia(query: str, limit: int = RESULTS_PER_CLAIM) -> list[dict]:
    """Search Wikipedia and return page intros. Returns [] on failure (after retries) and counts the failure."""
    params = {
        "action": "query", "format": "json", "redirects": "1",
        "generator": "search", "gsrsearch": query, "gsrlimit": str(limit),
        "prop": "extracts|info", "exintro": "1", "explaintext": "1",
        "exchars": str(EXTRACT_CHARS), "inprop": "url",
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    try:
        data = _fetch_json(url)
    except Exception as e:  # network down, rate limited, bad JSON: never crash the run
        with _stats_lock:
            lookup_stats["failed"] += 1
            lookup_stats["last_error"] = f"{type(e).__name__}: {e}"
        print(f"[retrieval] Wikipedia lookup failed after {MAX_ATTEMPTS} attempts: {type(e).__name__}: {e}")
        return []
    results = parse_search_response(data)
    for hit in results:
        try:
            passage = best_passage(fetch_full_text(hit["title"]), query, hit["title"])
        except Exception:  # keep the lead paragraph; a failed extra fetch must never crash a run
            passage = ""
        if passage and passage not in hit["snippet"]:
            # keep the lead paragraph (it often holds the plain facts) and add the matching passage after it
            hit["snippet"] = hit["snippet"] + "\n\n" + passage
    return results


def _safe_search(search: SearchFn, query: str) -> list[dict]:
    try:
        return search(query)
    except Exception as e:
        print(f"[retrieval] search failed for one claim: {e}")
        return []


def retrieve_evidence(claims: list[Claim], search: Optional[SearchFn] = None) -> list[Evidence]:
    """Look up evidence for each checkable claim (max MAX_CLAIMS), in parallel.

    With no `search` given, the providers named in SEARCH_PROVIDER are used (default: Wikipedia only).
    """
    if search is None:
        from app.services.search_providers import default_search  # imported here: that module imports this one
        search = default_search()
    targets = [c for c in claims if c.checkable][:MAX_CLAIMS]
    if not targets:
        return []
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(lambda c: _safe_search(search, c.text), targets))
    evidence: list[Evidence] = []
    for claim, hits in zip(targets, found):
        for hit in hits:
            domain = urllib.parse.urlparse(hit["url"]).netloc
            snippet = clean_text(hit["snippet"], EXTRACT_CHARS)
            if not snippet:
                continue
            evidence.append(Evidence(
                claim_id=claim.id,
                title=clean_text(hit["title"], 200) or domain,
                url=hit["url"],
                domain=domain,
                snippet=snippet,  # web text is untrusted: cleaned before any agent reads it
                quality=domain_quality(domain),
                extraction=hit.get("source"),
            ))
    return evidence
