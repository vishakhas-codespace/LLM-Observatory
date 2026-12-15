"""Pluggable evidence search: Wikipedia plus optional web-search providers.

SEARCH_PROVIDER is a comma separated list in priority order, e.g. "tavily,wikipedia".
The default is "wikipedia", so nothing changes until you opt in. Web providers read
their key from SEARCH_API_KEY. A provider with no key is skipped with a warning and
Wikipedia is used instead, so a bad setting never crashes a run.

Every provider returns [{title, url, snippet}], best match first, and [] on failure
(the failure is counted in retrieval.lookup_stats). Web hits are then scraped
(page_scraper): each website is opened and its best-matching paragraph replaces the
short search snippet, falling back to the snippet if the page cannot be read.
"""
import json
import logging
import os
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from app.services import page_scraper, retrieval
from app.services.cache import cached
from app.services.domain_quality import domain_quality

logger = logging.getLogger("observatory.search")

SearchFn = Callable[[str], list[dict]]

PER_PROVIDER = 3        # hits requested from each provider for one claim
MAX_HITS_PER_CLAIM = 4  # cap after merging, keeps the judge prompt small
MAX_PER_SITE = 1        # at most one result per website, so evidence comes from different sources

_TAG = re.compile(r"<[^>]+>")


def _clean(text: Optional[str]) -> str:
    return _TAG.sub("", text or "").strip()[: retrieval.EXTRACT_CHARS]


# ---- response parsers (pure functions) -------------------------------------------

def parse_tavily(data: dict) -> list[dict]:
    out = []
    for r in data.get("results") or []:
        title, url, snippet = r.get("title"), r.get("url"), _clean(r.get("content"))
        if title and url and snippet:
            out.append({"title": title, "url": url, "snippet": snippet})
    return out


def parse_serper(data: dict) -> list[dict]:
    out = []
    for r in data.get("organic") or []:
        title, url, snippet = r.get("title"), r.get("link"), _clean(r.get("snippet"))
        if title and url and snippet:
            out.append({"title": title, "url": url, "snippet": snippet})
    return out


def parse_brave(data: dict) -> list[dict]:
    out = []
    for r in (data.get("web") or {}).get("results") or []:
        title, url, snippet = _clean(r.get("title")), r.get("url"), _clean(r.get("description"))
        if title and url and snippet:
            out.append({"title": title, "url": url, "snippet": snippet})
    return out


# ---- provider calls ----------------------------------------------------------------

def _request(provider: str, call: Callable[[], dict], parse: Callable[[dict], list[dict]]) -> list[dict]:
    try:
        return parse(call())
    except Exception as e:  # rate limit, bad key, network, bad JSON: never crash the run
        with retrieval._stats_lock:
            retrieval.lookup_stats["failed"] += 1
            retrieval.lookup_stats["last_error"] = f"{provider}: {type(e).__name__}: {e}"
        logger.warning("%s lookup failed: %s: %s", provider, type(e).__name__, e)
        return []


def _wikipedia_searched_separately() -> bool:
    names = [n.strip().lower() for n in os.getenv("SEARCH_PROVIDER", "").split(",")]
    return "wikipedia" in names


def search_tavily(query: str, key: str, limit: int = PER_PROVIDER) -> list[dict]:
    payload = {"query": query, "max_results": limit, "search_depth": "basic"}
    if _wikipedia_searched_separately():
        # Wikipedia already has its own lookup; ask Tavily for other websites so evidence is varied.
        payload["exclude_domains"] = ["wikipedia.org"]
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    return _request("tavily", lambda: retrieval._fetch_json("https://api.tavily.com/search", body, headers), parse_tavily)


def search_serper(query: str, key: str, limit: int = PER_PROVIDER) -> list[dict]:
    body = json.dumps({"q": query, "num": limit}).encode()
    headers = {"Content-Type": "application/json", "X-API-KEY": key}
    return _request("serper", lambda: retrieval._fetch_json("https://google.serper.dev/search", body, headers), parse_serper)


def search_brave(query: str, key: str, limit: int = PER_PROVIDER) -> list[dict]:
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode({"q": query, "count": limit})
    headers = {"Accept": "application/json", "X-Subscription-Token": key}
    return _request("brave", lambda: retrieval._fetch_json(url, None, headers), parse_brave)


WEB_PROVIDERS: dict[str, Callable[..., list[dict]]] = {
    "tavily": search_tavily, "serper": search_serper, "brave": search_brave,
}


# ---- selection and merging ----------------------------------------------------------

def build_provider(name: str) -> Optional[SearchFn]:
    """A one-argument search function for a provider name, or None if it cannot be used."""
    name = name.strip().lower()
    if name == "wikipedia":
        return cached(lambda q: retrieval.search_wikipedia(q), "wikipedia")
    function = WEB_PROVIDERS.get(name)
    if function is None:
        logger.warning("Unknown SEARCH_PROVIDER %r skipped (use wikipedia, %s)", name, ", ".join(WEB_PROVIDERS))
        return None
    key = os.getenv("SEARCH_API_KEY", "").strip()
    if not key:
        logger.warning("SEARCH_PROVIDER includes %r but SEARCH_API_KEY is not set: provider skipped", name)
        return None
    # The query is the claim text, so each page is scraped for the paragraph that matches it.
    return cached(lambda query: page_scraper.enrich_hits(function(query, key), query), name)


def _site(url: str) -> str:
    host = (urllib.parse.urlsplit(url).hostname or "").lower().removeprefix("www.")
    if host.endswith(".wikipedia.org"):
        return "wikipedia.org"  # en.wikipedia.org and en.m.wikipedia.org are one source
    return host


def _same_text(a: frozenset, b: frozenset) -> bool:
    """Near-duplicate passages (mirrors, syndicated copies): 80%+ of keywords shared."""
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= 0.8


def merge_hits(result_lists: list[list[dict]], limit: int = MAX_HITS_PER_CLAIM, claim: str = "") -> list[dict]:
    """Combine provider results into a short, varied, relevant evidence list.

    - drops repeated URLs and near-duplicate passages,
    - keeps at most MAX_PER_SITE results from one website (source diversity),
    - with `claim` given, ranks by keyword overlap with the claim, then source quality;
      ties keep provider priority order,
    - keeps at most `limit`.
    """
    seen_urls: set[str] = set()
    per_site: dict[str, int] = {}
    texts: list[frozenset] = []
    merged: list[dict] = []
    for hits in result_lists:
        for hit in hits:
            url = hit["url"].rstrip("/")
            site = _site(url)
            words = retrieval.keywords(hit.get("snippet", ""))
            if url in seen_urls or per_site.get(site, 0) >= MAX_PER_SITE:
                continue
            if any(_same_text(words, t) for t in texts):
                continue
            seen_urls.add(url)
            per_site[site] = per_site.get(site, 0) + 1
            texts.append(words)
            merged.append(hit)
    if claim:
        wanted = retrieval.keywords(claim)
        order = {id(h): i for i, h in enumerate(merged)}
        merged.sort(key=lambda h: (-len(wanted & retrieval.keywords(h.get("snippet", ""))),
                                   -domain_quality(h["url"]), order[id(h)]))
    return merged[:limit]


def default_search() -> SearchFn:
    """The search function the pipeline uses, built from SEARCH_PROVIDER at call time."""
    names = [n for n in os.getenv("SEARCH_PROVIDER", "wikipedia").split(",") if n.strip()]
    providers = [fn for fn in (build_provider(n) for n in names) if fn is not None]
    if not providers:
        providers = [build_provider("wikipedia")]
    if len(providers) == 1:
        return providers[0]

    def combined(query: str) -> list[dict]:
        with ThreadPoolExecutor(max_workers=len(providers)) as pool:  # providers searched side by side
            results = list(pool.map(lambda p: p(query), providers))
        return merge_hits(results, claim=query)

    return combined
