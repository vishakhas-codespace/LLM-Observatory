"""Small in-memory TTL + LRU cache for search results.

It saves repeated lookups (the same claim, or a re-run of the same text) and keeps
us under provider rate limits. It lives inside one process: with several workers
each has its own copy, which is why the scaling plan moves it to Redis later.

Only non-empty results are cached. An empty list can mean "nothing exists" or
"the lookup failed", and caching the second kind would hide a temporary outage.
"""
import os
import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

SearchFn = Callable[[str], list[dict]]


class TTLCache:
    def __init__(self, maxsize: int = 1024, ttl_s: float = 3600.0, clock: Callable[[], float] = time.monotonic):
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self._clock = clock
        self._data: "OrderedDict[tuple, tuple[float, list[dict]]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> Optional[list[dict]]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None or entry[0] < self._clock():
                if entry is not None:
                    del self._data[key]  # expired
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return entry[1]

    def set(self, key: tuple, value: list[dict]) -> None:
        with self._lock:
            self._data[key] = (self._clock() + self.ttl_s, value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)  # drop the least recently used

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0

    def __len__(self) -> int:
        return len(self._data)


def _settings() -> tuple[int, float]:
    try:
        size = int(os.getenv("SEARCH_CACHE_SIZE", "1024"))
        ttl = float(os.getenv("SEARCH_CACHE_TTL_S", "3600"))
    except ValueError:
        size, ttl = 1024, 3600.0
    return size, ttl


_size, _ttl = _settings()
search_cache = TTLCache(maxsize=_size, ttl_s=_ttl)


def normalise_query(query: str) -> str:
    return " ".join(query.lower().split())


def cached(search: SearchFn, namespace: str, cache: Optional[TTLCache] = None) -> SearchFn:
    """Wrap a search function. The namespace (provider name) keeps providers' results apart."""
    store = cache if cache is not None else search_cache

    def wrapper(query: str) -> list[dict]:
        if store.ttl_s <= 0:  # SEARCH_CACHE_TTL_S=0 turns caching off
            return search(query)
        key = (namespace, normalise_query(query))
        hit = store.get(key)
        if hit is not None:
            return hit
        result = search(query)
        if result:
            store.set(key, result)
        return result

    return wrapper


def cache_stats() -> dict:
    return {"hits": search_cache.hits, "misses": search_cache.misses, "size": len(search_cache)}
