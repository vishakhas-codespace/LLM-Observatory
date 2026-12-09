from app.services.cache import TTLCache, cached, normalise_query


def test_hit_and_miss_counts():
    calls = []
    cache = TTLCache(maxsize=10, ttl_s=60)

    def search(q):
        calls.append(q)
        return [{"title": "t", "url": "u", "snippet": "s"}]

    fn = cached(search, "x", cache)
    fn("Paris capital"); fn("  paris   CAPITAL ")
    assert len(calls) == 1
    assert (cache.hits, cache.misses) == (1, 1)


def test_empty_results_not_cached():
    calls = []
    fn = cached(lambda q: calls.append(q) or [], "x", TTLCache())
    fn("a"); fn("a")
    assert len(calls) == 2


def test_ttl_expiry():
    now = [0.0]
    cache = TTLCache(ttl_s=10, clock=lambda: now[0])
    cache.set(("k",), [{"url": "u"}])
    assert cache.get(("k",))
    now[0] = 11
    assert cache.get(("k",)) is None


def test_lru_eviction():
    cache = TTLCache(maxsize=2, ttl_s=60)
    cache.set(("a",), [1]); cache.set(("b",), [2])
    cache.get(("a",))
    cache.set(("c",), [3])
    assert cache.get(("b",)) is None and cache.get(("a",))


def test_zero_ttl_disables_cache():
    calls = []
    fn = cached(lambda q: calls.append(q) or [{"url": "u"}], "x", TTLCache(ttl_s=0))
    fn("a"); fn("a")
    assert len(calls) == 2


def test_namespaces_do_not_collide():
    cache = TTLCache()
    a = cached(lambda q: [{"url": "a"}], "a", cache)
    b = cached(lambda q: [{"url": "b"}], "b", cache)
    assert a("q")[0]["url"] == "a" and b("q")[0]["url"] == "b"


def test_normalise_query():
    assert normalise_query("  Hello   World ") == "hello world"
