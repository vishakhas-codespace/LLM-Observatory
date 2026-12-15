"""Web scraping for evidence: open each search hit and keep its best paragraph.

Search APIs (Tavily, Serper, Brave) return only a short snippet per website. This
module downloads the page itself, strips menus, scripts and other boilerplate, and
keeps the paragraph that shares the most keywords with the claim, using the same
`best_passage` rule as the Wikipedia retrieval.

It is careful by design:
- only http(s) pages, never private, local or internal addresses
- robots.txt is respected (a site that disallows us is not scraped)
- a time limit and a size limit per page; only HTML is parsed
- at most MAX_CONCURRENT_PAGES pages at once, and a pause between requests to one site
- any failure falls back to the original snippet, so a run never breaks

Set SCRAPE_PAGES=0 to turn scraping off and keep snippets only.
"""
import ipaddress
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from typing import Optional

from app.services import retrieval

logger = logging.getLogger("observatory.scraper")

PAGE_TIMEOUT_S = 6
MAX_PAGE_BYTES = 1_500_000  # stop reading after ~1.5 MB
MAX_WORKERS = 4             # pages scraped in parallel for one claim
MAX_CONCURRENT_PAGES = 8    # pages open at once across the whole run
MIN_HOST_INTERVAL_S = 1.0   # politeness: at least this long between requests to one website
USER_AGENT = retrieval.USER_AGENT

# Text inside these tags is never evidence.
_SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form",
              "svg", "button", "select", "template", "iframe"}
# These tags hold the readable text of an article.
_TEXT_TAGS = {"p", "li", "blockquote", "td", "dd", "h1", "h2", "h3"}
_SPACE = re.compile(r"\s+")

scrape_stats = {"pages": 0, "scraped": 0, "blocked": 0, "failed": 0}
_stats_lock = threading.Lock()


def _count(key: str) -> None:
    with _stats_lock:
        scrape_stats[key] += 1


def scraping_enabled() -> bool:
    return os.getenv("SCRAPE_PAGES", "1").strip().lower() not in {"0", "false", "no", "off"}


# ---- HTML to paragraphs (pure, no network) ----------------------------------------

class _ParagraphParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self._skip_depth = 0
        self._text_depth = 0
        self._buffer: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _TEXT_TAGS:
            if self._text_depth and tag in ("p", "li"):
                self._flush()  # a new <p>/<li> ends the previous one, even if it was never closed
                return
            if self._text_depth == 0:
                self._buffer = []
            self._text_depth += 1
        elif tag == "br" and self._text_depth:
            self._buffer.append(" ")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in _TEXT_TAGS and self._text_depth:
            self._text_depth -= 1
            if self._text_depth == 0:
                self._flush()

    def handle_data(self, data):
        if self._text_depth and not self._skip_depth:
            self._buffer.append(data)

    def _flush(self) -> None:
        text = _SPACE.sub(" ", "".join(self._buffer)).strip()
        if text:
            self.paragraphs.append(text)
        self._buffer = []


def extract_paragraphs(html: str) -> list[str]:
    """Readable paragraphs of an HTML page, in page order, boilerplate removed."""
    parser = _ParagraphParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # badly broken HTML: keep what was parsed so far
        pass
    parser._flush()  # text of a paragraph that was never closed
    return parser.paragraphs


# ---- safety checks ----------------------------------------------------------------

def is_public_http_url(url: str) -> bool:
    """True only for http(s) URLs whose host resolves to public internet addresses."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except (socket.gaierror, UnicodeError, OSError):
        return False
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%")[0])
        if not address.is_global:
            return False
    return True


_robots: dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
_robots_lock = threading.Lock()


def _load_robots(root: str) -> Optional[urllib.robotparser.RobotFileParser]:
    parser = urllib.robotparser.RobotFileParser()
    request = urllib.request.Request(root + "/robots.txt", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=PAGE_TIMEOUT_S) as response:
            parser.parse(response.read(200_000).decode("utf-8", "replace").splitlines())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            parser.disallow_all = True
        else:  # 404 and similar: no rules, everything allowed
            parser.allow_all = True
    except Exception:
        return None  # robots.txt unreachable: be cautious, do not scrape
    return parser


def allowed_by_robots(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    with _robots_lock:
        known = root in _robots
        parser = _robots.get(root)
    if not known:
        parser = _load_robots(root)
        with _robots_lock:
            _robots[root] = parser
    return parser is not None and parser.can_fetch(USER_AGENT, url)


# ---- rate limits -----------------------------------------------------------------------

_page_slots = threading.BoundedSemaphore(MAX_CONCURRENT_PAGES)
_host_next: dict[str, float] = {}
_host_lock = threading.Lock()


def _wait_for_host(url: str, clock=time.monotonic, sleep=time.sleep) -> None:
    """Space out requests to the same website by MIN_HOST_INTERVAL_S."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    with _host_lock:
        now = clock()
        start = max(now, _host_next.get(host, 0.0))
        _host_next[host] = start + MIN_HOST_INTERVAL_S
    if start > now:
        sleep(start - now)


# ---- fetching -----------------------------------------------------------------------

class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only if its target is also a public http(s) address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_public_http_url(newurl):
            raise urllib.error.URLError(f"redirect to a non-public address blocked: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SafeRedirects)

def fetch_html(url: str) -> str:
    """Download a page as text. Raises ValueError if it is not HTML; network errors propagate."""
    request = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"})
    with _opener.open(request, timeout=PAGE_TIMEOUT_S) as response:
        content_type = response.headers.get("Content-Type", "")
        if "html" not in content_type.lower():
            raise ValueError(f"not an HTML page ({content_type or 'unknown type'})")
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read(MAX_PAGE_BYTES).decode(charset, "replace")


def scrape_passage(url: str, claim: str, title: str = "") -> str:
    """Best-matching paragraph of the page at `url` for `claim`, or "" if it cannot be scraped."""
    _count("pages")
    if not is_public_http_url(url) or not allowed_by_robots(url):
        _count("blocked")
        return ""
    try:
        with _page_slots:
            _wait_for_host(url)
            html = fetch_html(url)
        paragraphs = extract_paragraphs(html)
    except Exception as e:
        _count("failed")
        logger.info("scrape failed for %s: %s: %s", url, type(e).__name__, e)
        return ""
    passage = retrieval.best_passage("\n".join(paragraphs), claim, title)
    if passage:
        _count("scraped")
    return passage


def _is_wikipedia(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host == "wikipedia.org" or host.endswith(".wikipedia.org")


def _better(passage: str, snippet: str, claim: str, title: str) -> bool:
    """Use the scraped paragraph only if it matches the claim at least as well as the snippet."""
    if not passage:
        return False
    wanted = retrieval.keywords(claim, exclude=retrieval.keywords(title))
    return len(wanted & retrieval.keywords(passage)) >= len(wanted & retrieval.keywords(snippet))


def enrich_hits(hits: list[dict], claim: str) -> list[dict]:
    """Replace each web hit's snippet with the best paragraph scraped from its page.

    Wikipedia hits are left alone (retrieval already reads the full article). Each
    returned hit gets `source`: "page" if its text was scraped, else "snippet".
    """
    if not hits:
        return hits
    if not scraping_enabled():
        return [{**h, "source": h.get("source", "snippet")} for h in hits]

    def one(hit: dict) -> dict:
        if _is_wikipedia(hit["url"]):
            return {**hit, "source": hit.get("source", "snippet")}
        passage = scrape_passage(hit["url"], claim, hit.get("title", ""))
        if _better(passage, hit.get("snippet", ""), claim, hit.get("title", "")):
            return {**hit, "snippet": passage, "source": "page"}
        return {**hit, "source": "snippet"}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(one, hits))
