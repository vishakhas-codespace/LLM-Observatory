"""Source quality by domain.

A transparent heuristic, not a truth oracle: it says how much weight a kind of
source deserves, never whether a claim is true. Authority is not truth, so the
score only weights evidence in the final calculation. Replace the tables with a
curated or learned list when there is labelled data to justify it.

Pure function, no network, easy to test.
"""
from urllib.parse import urlparse

DEFAULT_QUALITY = 0.5
WIKIPEDIA_QUALITY = 0.7  # kept equal to the earlier fixed score so old results stay comparable

# Domain (or parent domain) -> quality. The most specific match wins.
_KNOWN: dict[str, float] = {
    # reference and primary scientific sources
    "britannica.com": 0.85, "nature.com": 0.9, "science.org": 0.9, "springer.com": 0.85,
    "who.int": 0.9, "un.org": 0.85, "worldbank.org": 0.85, "arxiv.org": 0.75,
    # general encyclopedia
    "wikipedia.org": WIKIPEDIA_QUALITY,
    # established news organisations
    "reuters.com": 0.8, "apnews.com": 0.8, "bbc.com": 0.8, "bbc.co.uk": 0.8,
    "nytimes.com": 0.8, "theguardian.com": 0.8, "washingtonpost.com": 0.8,
    "thehindu.com": 0.8, "indianexpress.com": 0.75,
    # user-generated or self-published content
    "reddit.com": 0.3, "quora.com": 0.3, "medium.com": 0.35, "substack.com": 0.35,
    "blogspot.com": 0.3, "wordpress.com": 0.3, "tumblr.com": 0.3, "fandom.com": 0.35,
    "facebook.com": 0.25, "x.com": 0.25, "twitter.com": 0.25, "tiktok.com": 0.2,
    "pinterest.com": 0.2,
}

# Institutional suffixes: governments, universities, intergovernmental bodies.
_INSTITUTIONAL_SUFFIXES = (".gov", ".edu", ".mil", ".int")
_INSTITUTIONAL_LABELS = (".gov.", ".edu.", ".ac.")
INSTITUTIONAL_QUALITY = 0.9


def _hostname(domain_or_url: str) -> str:
    value = (domain_or_url or "").strip().lower()
    if "//" in value:
        value = urlparse(value).hostname or ""
    return value.split(":")[0].removeprefix("www.")


def domain_quality(domain_or_url: str) -> float:
    """Quality weight in [0, 1] for a domain or URL. Unknown domains get a neutral 0.5."""
    host = _hostname(domain_or_url)
    if not host:
        return DEFAULT_QUALITY
    parts = host.split(".")
    for i in range(len(parts) - 1):  # most specific parent domain first
        candidate = ".".join(parts[i:])
        if candidate in _KNOWN:
            return _KNOWN[candidate]
    if host.endswith(_INSTITUTIONAL_SUFFIXES) or any(label in host for label in _INSTITUTIONAL_LABELS):
        return INSTITUTIONAL_QUALITY
    return DEFAULT_QUALITY
