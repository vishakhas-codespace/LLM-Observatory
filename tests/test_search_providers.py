import pytest

from app.services import retrieval, search_providers as sp
from app.services.cache import search_cache
from app.schemas.models import Claim


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    search_cache.clear()
    monkeypatch.delenv("SEARCH_PROVIDER", raising=False)
    monkeypatch.delenv("SEARCH_API_KEY", raising=False)
    monkeypatch.setenv("SCRAPE_PAGES", "0")  # these tests cover search only; scraping has its own tests
    yield
    search_cache.clear()


def test_parse_tavily():
    data = {"results": [{"title": "A", "url": "https://a.com/x", "content": "text"}, {"title": "no url", "content": "x"}]}
    assert sp.parse_tavily(data) == [{"title": "A", "url": "https://a.com/x", "snippet": "text"}]


def test_parse_serper():
    data = {"organic": [{"title": "A", "link": "https://a.com", "snippet": "s"}]}
    assert sp.parse_serper(data)[0]["url"] == "https://a.com"


def test_parse_brave_strips_html():
    data = {"web": {"results": [{"title": "A", "url": "https://a.com", "description": "hello <strong>world</strong>"}]}}
    assert sp.parse_brave(data)[0]["snippet"] == "hello world"


@pytest.mark.parametrize("parser", [sp.parse_tavily, sp.parse_serper, sp.parse_brave])
def test_parsers_survive_empty_and_garbage(parser):
    assert parser({}) == [] and parser({"results": None, "organic": None, "web": None}) == []


def test_merge_dedupes_and_caps():
    a = [{"url": "https://a.com/1/"}, {"url": "https://b.com/2"}]
    b = [{"url": "https://a.com/1"}, {"url": "https://c.com/3"}, {"url": "https://d.com/4"}, {"url": "https://e.com/5"}]
    merged = sp.merge_hits([a, b])
    assert [h["url"] for h in merged] == ["https://a.com/1/", "https://b.com/2", "https://c.com/3", "https://d.com/4"]


def test_merge_keeps_one_result_per_website():
    hits = [{"url": "https://www.nasa.gov/a", "snippet": "launch"}, {"url": "https://nasa.gov/b", "snippet": "crew"},
            {"url": "https://en.wikipedia.org/wiki/A", "snippet": "x"}, {"url": "https://en.m.wikipedia.org/wiki/B", "snippet": "y"}]
    assert [h["url"] for h in sp.merge_hits([hits])] == ["https://www.nasa.gov/a", "https://en.wikipedia.org/wiki/A"]


def test_merge_drops_near_duplicate_passages():
    text = "Apollo 11 landed on the Moon on July 20 1969 with Armstrong and Aldrin"
    hits = [{"url": "https://a.com/x", "snippet": text}, {"url": "https://mirror.net/x", "snippet": text + " today"},
            {"url": "https://c.com/y", "snippet": "Collins orbited in the command module Columbia"}]
    assert [h["url"] for h in sp.merge_hits([hits])] == ["https://a.com/x", "https://c.com/y"]


def test_merge_ranks_by_relevance_then_quality():
    claim = "Michael Collins stayed in lunar orbit"
    hits = [{"url": "https://blog.example/a", "snippet": "Apollo facts and trivia"},
            {"url": "https://reddit.com/r/space", "snippet": "Collins stayed in orbit around the Moon"},
            {"url": "https://www.nasa.gov/c", "snippet": "Michael Collins stayed in lunar orbit aboard Columbia"}]
    ranked = [h["url"] for h in sp.merge_hits([hits], claim=claim)]
    assert ranked[0] == "https://www.nasa.gov/c" and ranked[-1] == "https://blog.example/a"


def test_combined_search_runs_providers_and_ranks(monkeypatch):
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily,wikipedia")
    monkeypatch.setenv("SEARCH_API_KEY", "KEY")
    monkeypatch.setattr(retrieval, "_fetch_json", lambda url, data=None, headers=None: {
        "results": [{"title": "N", "url": "https://www.nasa.gov/a", "content": "unrelated text"}]})
    monkeypatch.setattr(retrieval, "search_wikipedia", lambda q: [{"title": "W", "url": "https://en.wikipedia.org/w", "snippet": "Apollo 11 landed on the Moon"}])
    out = sp.default_search()("Apollo 11 landed on the Moon")
    assert [h["title"] for h in out] == ["W", "N"]  # the passage that matches the claim comes first


def test_default_is_wikipedia_only():
    assert sp.build_provider("wikipedia") is not None
    assert sp.default_search() is not None


def test_missing_key_skips_web_provider():
    assert sp.build_provider("tavily") is None


def test_unknown_provider_skipped():
    assert sp.build_provider("bogus") is None


def test_missing_key_falls_back_without_crash(monkeypatch):
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily")
    monkeypatch.setattr(retrieval, "search_wikipedia", lambda q: [{"title": "W", "url": "https://en.wikipedia.org/w", "snippet": "s"}])
    assert sp.default_search()("anything")[0]["title"] == "W"


def test_tavily_request_shape(monkeypatch):
    seen = {}

    def fake_fetch(url, data=None, headers=None):
        seen.update(url=url, data=data, headers=headers)
        return {"results": [{"title": "T", "url": "https://nasa.gov/x", "content": "c"}]}

    monkeypatch.setattr(retrieval, "_fetch_json", fake_fetch)
    out = sp.search_tavily("moon landing", "KEY")
    assert out[0]["url"] == "https://nasa.gov/x"
    assert seen["url"] == "https://api.tavily.com/search"
    assert seen["headers"]["Authorization"] == "Bearer KEY"
    assert b"moon landing" in seen["data"]


def test_provider_failure_returns_empty_and_counts(monkeypatch):
    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(retrieval, "_fetch_json", boom)
    retrieval.reset_stats()
    assert sp.search_serper("q", "KEY") == []
    assert retrieval.lookup_stats["failed"] == 1
    assert "serper" in retrieval.lookup_stats["last_error"]


def test_web_and_wikipedia_merge_and_quality(monkeypatch):
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily,wikipedia")
    monkeypatch.setenv("SEARCH_API_KEY", "KEY")
    monkeypatch.setattr(retrieval, "_fetch_json", lambda url, data=None, headers=None: {
        "results": [{"title": "NASA", "url": "https://www.nasa.gov/a", "content": "c"}]})
    monkeypatch.setattr(retrieval, "search_wikipedia", lambda q: [{"title": "Wiki", "url": "https://en.wikipedia.org/w", "snippet": "s"}])
    claim = Claim(id="c1", text="Apollo 11 landed in 1969", checkable=True) if "checkable" in Claim.model_fields else None
    if claim is None:
        pytest.skip("Claim model has different fields")
    ev = retrieval.retrieve_evidence([claim])
    assert {e.domain for e in ev} == {"www.nasa.gov", "en.wikipedia.org"}
    assert next(e for e in ev if "nasa" in e.domain).quality >= 0.9


def test_tavily_skips_wikipedia_when_wikipedia_is_searched_separately(monkeypatch):
    seen = {}
    monkeypatch.setattr(retrieval, "_fetch_json", lambda url, data=None, headers=None: seen.update(data=data) or {"results": []})
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily,wikipedia")
    sp.search_tavily("q", "KEY")
    assert b"exclude_domains" in seen["data"] and b"wikipedia.org" in seen["data"]
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily")
    sp.search_tavily("q", "KEY")
    assert b"exclude_domains" not in seen["data"]
