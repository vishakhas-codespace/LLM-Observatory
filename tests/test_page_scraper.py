"""Tests for web scraping of evidence pages. No network: every fetch is faked."""
import io

import pytest

from app.services import page_scraper as ps, retrieval, search_providers as sp
from app.services.cache import search_cache
from app.schemas.models import Claim

ARTICLE = """
<html><head><title>Apollo 11</title><style>p{color:red}</style>
<script>var p = "<p>not evidence</p>";</script></head>
<body>
<nav><p>Home | News | Subscribe to our newsletter today for updates</p></nav>
<header><p>Breaking: sign up now and get the latest space stories delivered</p></header>
<article>
<h1>Apollo 11</h1>
<p>Apollo 11 was the American spaceflight that first landed humans on the Moon in July 1969.</p>
<p>Michael Collins stayed in lunar orbit aboard the command module <b>Columbia</b> while
   Armstrong and Aldrin walked on the surface.</p>
<ul><li>The lunar module was named Eagle and landed in the Sea of Tranquility.</li></ul>
</article>
<footer><p>Copyright 2026 Example Space News. All rights reserved worldwide.</p></footer>
</body></html>
"""


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    search_cache.clear()
    ps._robots.clear()
    for key in ps.scrape_stats:
        ps.scrape_stats[key] = 0
    monkeypatch.delenv("SCRAPE_PAGES", raising=False)
    yield
    search_cache.clear()


# ---- HTML parsing -----------------------------------------------------------------

def test_extract_keeps_article_text_and_drops_boilerplate():
    paragraphs = ps.extract_paragraphs(ARTICLE)
    text = " ".join(paragraphs)
    assert "first landed humans on the Moon" in text
    assert "command module Columbia while Armstrong" in text  # inline tags and newlines joined
    assert "named Eagle" in text  # list items count
    for junk in ("newsletter", "sign up", "Copyright", "not evidence", "color:red"):
        assert junk not in text


def test_extract_survives_broken_html():
    assert ps.extract_paragraphs("<p>unclosed <b>tags here <p>second") == ["unclosed tags here", "second"]
    assert ps.extract_paragraphs("<ul><li>one<li>two</ul>") == ["one", "two"]
    assert ps.extract_paragraphs("") == []


def test_best_paragraph_is_chosen_for_the_claim():
    page = "\n".join(ps.extract_paragraphs(ARTICLE))
    passage = retrieval.best_passage(page, "Michael Collins walked on the lunar surface", "Apollo 11")
    assert passage.startswith("Michael Collins stayed in lunar orbit")


# ---- safety -------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://127.0.0.1/admin", "http://localhost:8000/", "http://10.0.0.5/x", "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data", "ftp://example.com/file", "file:///etc/passwd", "not a url",
])
def test_private_and_non_http_urls_are_refused(url):
    assert ps.is_public_http_url(url) is False


def test_public_address_is_allowed(monkeypatch):
    monkeypatch.setattr(ps.socket, "getaddrinfo", lambda host, port: [(2, 1, 6, "", ("93.184.216.34", port))])
    assert ps.is_public_http_url("https://example.com/page") is True


def test_robots_disallow_blocks_scraping(monkeypatch):
    monkeypatch.setattr(ps, "is_public_http_url", lambda url: True)
    robots = ps.urllib.robotparser.RobotFileParser()
    robots.parse(["User-agent: *", "Disallow: /private"])
    monkeypatch.setattr(ps, "_load_robots", lambda root: robots)
    fetched = []
    monkeypatch.setattr(ps, "fetch_html", lambda url: fetched.append(url) or ARTICLE)
    assert ps.scrape_passage("https://site.com/private/page", "Apollo 11 Moon landing") == ""
    assert fetched == [] and ps.scrape_stats["blocked"] == 1
    assert ps.scrape_passage("https://site.com/public/page", "Apollo 11 landed humans on the Moon")
    assert fetched == ["https://site.com/public/page"]


def test_unreachable_robots_means_no_scraping(monkeypatch):
    monkeypatch.setattr(ps, "is_public_http_url", lambda url: True)
    monkeypatch.setattr(ps, "_load_robots", lambda root: None)
    assert ps.allowed_by_robots("https://site.com/a") is False


def test_robots_is_fetched_once_per_site(monkeypatch):
    calls = []
    def fake_load(root):
        calls.append(root)
        parser = ps.urllib.robotparser.RobotFileParser()
        parser.allow_all = True
        return parser
    monkeypatch.setattr(ps, "_load_robots", fake_load)
    assert ps.allowed_by_robots("https://site.com/a") and ps.allowed_by_robots("https://site.com/b")
    assert calls == ["https://site.com"]


# ---- fetching -----------------------------------------------------------------------

class _FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, content_type: str):
        super().__init__(body)
        self.headers = ps.urllib.request.Request("http://x").headers  # placeholder, replaced below
        import email.message
        self.headers = email.message.Message()
        self.headers["Content-Type"] = content_type

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_fetch_html_rejects_non_html(monkeypatch):
    monkeypatch.setattr(ps._opener, "open", lambda req, timeout: _FakeResponse(b"%PDF-1.7", "application/pdf"))
    with pytest.raises(ValueError):
        ps.fetch_html("https://site.com/report.pdf")


def test_fetch_html_decodes_charset_and_caps_size(monkeypatch):
    body = ("<p>café</p>" + "x" * (ps.MAX_PAGE_BYTES * 2)).encode("latin-1")
    monkeypatch.setattr(ps._opener, "open", lambda req, timeout: _FakeResponse(body, "text/html; charset=latin-1"))
    html = ps.fetch_html("https://site.com/")
    assert html.startswith("<p>café</p>") and len(html) == ps.MAX_PAGE_BYTES


def test_redirect_to_private_address_is_blocked():
    handler = ps._SafeRedirects()
    req = ps.urllib.request.Request("https://site.com/")
    with pytest.raises(ps.urllib.error.URLError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1/admin")


def test_network_failure_gives_empty_passage(monkeypatch):
    monkeypatch.setattr(ps, "is_public_http_url", lambda url: True)
    monkeypatch.setattr(ps, "allowed_by_robots", lambda url: True)
    def boom(url):
        raise TimeoutError("slow site")
    monkeypatch.setattr(ps, "fetch_html", boom)
    assert ps.scrape_passage("https://slow.com/", "anything about Apollo") == ""
    assert ps.scrape_stats["failed"] == 1


# ---- enriching search hits ------------------------------------------------------------

HITS = [
    {"title": "Apollo 11 - Space News", "url": "https://news.example/apollo", "snippet": "Apollo 11 ... read more"},
    {"title": "Apollo 11", "url": "https://en.wikipedia.org/wiki/Apollo_11", "snippet": "wiki intro"},
]


def test_enrich_replaces_snippet_with_scraped_paragraph(monkeypatch):
    monkeypatch.setattr(ps, "scrape_passage", lambda url, claim, title="": "Michael Collins stayed in lunar orbit while Armstrong and Aldrin walked on the surface.")
    out = ps.enrich_hits(HITS, "Michael Collins walked on the lunar surface")
    assert out[0]["source"] == "page" and out[0]["snippet"].startswith("Michael Collins")
    assert out[1] == {**HITS[1], "source": "snippet"}  # Wikipedia is not scraped again
    assert HITS[0]["snippet"] == "Apollo 11 ... read more"  # input not mutated


def test_enrich_keeps_snippet_when_scrape_fails_or_is_worse(monkeypatch):
    monkeypatch.setattr(ps, "scrape_passage", lambda url, claim, title="": "")
    assert ps.enrich_hits(HITS[:1], "Collins walked on the Moon")[0]["source"] == "snippet"
    monkeypatch.setattr(ps, "scrape_passage", lambda url, claim, title="": "Cookie policy and terms of service for this website.")
    hit = {"title": "T", "url": "https://x.com", "snippet": "Collins never walked on the Moon"}
    assert ps.enrich_hits([hit], "Collins walked on the Moon")[0]["snippet"] == hit["snippet"]


def test_scraping_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("SCRAPE_PAGES", "0")
    monkeypatch.setattr(ps, "scrape_passage", lambda *a, **k: pytest.fail("must not scrape"))
    assert [h["source"] for h in ps.enrich_hits(HITS, "claim")] == ["snippet", "snippet"]


def test_pipeline_records_scraped_evidence(monkeypatch):
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily,wikipedia")
    monkeypatch.setenv("SEARCH_API_KEY", "KEY")
    monkeypatch.setattr(retrieval, "_fetch_json", lambda url, data=None, headers=None: {
        "results": [{"title": "Apollo 11 - NASA", "url": "https://www.nasa.gov/apollo11", "content": "short snippet"}]})
    monkeypatch.setattr(retrieval, "search_wikipedia", lambda q: [{"title": "Apollo 11", "url": "https://en.wikipedia.org/wiki/Apollo_11", "snippet": "intro"}])
    monkeypatch.setattr(ps, "is_public_http_url", lambda url: True)
    monkeypatch.setattr(ps, "allowed_by_robots", lambda url: True)
    monkeypatch.setattr(ps, "fetch_html", lambda url: ARTICLE)
    claim = Claim(id="c1", text="The lunar module was named Eagle", checkable=True)
    evidence = retrieval.retrieve_evidence([claim])
    nasa = next(e for e in evidence if "nasa" in e.domain)
    assert nasa.extraction == "page" and "named Eagle" in nasa.snippet
    assert len({e.domain for e in evidence}) == 2  # evidence from more than one website


def test_requests_to_one_site_are_spaced_out():
    ps._host_next.clear()
    now = [100.0]
    slept = []
    clock = lambda: now[0]
    sleep = lambda s: slept.append(round(s, 2))
    ps._wait_for_host("https://site.com/a", clock, sleep)
    ps._wait_for_host("https://site.com/b", clock, sleep)
    ps._wait_for_host("https://other.org/c", clock, sleep)
    assert slept == [ps.MIN_HOST_INTERVAL_S]  # only the second request to site.com waits
