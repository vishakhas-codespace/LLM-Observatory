"""Abuse protection for the public demo: per-visitor and whole-site limits on analyses.

Every analysis costs LLM and search quota, so a public link needs limits:
- per visitor: RATE_LIMIT_PER_MINUTE (default 5) and RATE_LIMIT_PER_DAY (default 30),
- whole site: DAILY_RUN_CAP (default 300) analyses per rolling 24 hours.

Requests from the machine itself (localhost, no proxy) are not limited, so local
development and tests are unaffected. Counters live in memory: a restart resets them,
which is acceptable for a single small server. Set a limit to 0 to switch it off.
"""
import ipaddress
import os
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Optional

MINUTE, DAY = 60.0, 86_400.0
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except ValueError:
        return default


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._visitor: dict[str, deque] = defaultdict(deque)
        self._site: deque = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _prune(events: deque, now: float, window: float) -> None:
        while events and events[0] <= now - window:
            events.popleft()

    def check(self, visitor: str) -> Optional[tuple[str, int]]:
        """Record one analysis for `visitor`. Returns None if allowed, else (message, retry_after_s)."""
        per_minute = _limit("RATE_LIMIT_PER_MINUTE", 5)
        per_day = _limit("RATE_LIMIT_PER_DAY", 30)
        site_cap = _limit("DAILY_RUN_CAP", 300)
        now = self._clock()
        with self._lock:
            mine = self._visitor[visitor]
            self._prune(mine, now, DAY)
            self._prune(self._site, now, DAY)
            last_minute = [t for t in mine if t > now - MINUTE]
            if per_minute and len(last_minute) >= per_minute:
                return ("Too many analyses in a minute. Please wait a moment and try again.",
                        max(1, int(last_minute[0] + MINUTE - now) + 1))
            if per_day and len(mine) >= per_day:
                return ("You have reached today's limit for this free demo. Please come back tomorrow.",
                        max(1, int(mine[0] + DAY - now) + 1))
            if site_cap and len(self._site) >= site_cap:
                return ("The demo has reached its daily limit. Please come back tomorrow.",
                        max(1, int(self._site[0] + DAY - now) + 1))
            mine.append(now)
            self._site.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._visitor.clear()
            self._site.clear()


limiter = RateLimiter()


def _public(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_global
    except ValueError:
        return False


def client_id(forwarded_for: Optional[str], peer: Optional[str], true_client_ip: Optional[str] = None) -> str:
    """The visitor's address.

    Render runs behind Cloudflare, which sets True-Client-IP to the real visitor address
    (a client cannot fake it); Render's own support recommends reading it. Without it,
    X-Forwarded-For is read right to left, skipping private proxy addresses: Render only
    appends to that header, so its left-most entries can be faked by the client.
    """
    if true_client_ip and true_client_ip.strip():
        return true_client_ip.strip()
    if forwarded_for:
        parts = [p.strip() for p in forwarded_for.split(",") if p.strip()]
        for address in reversed(parts):
            if _public(address):
                return address
        if parts:
            return parts[0]
    return peer or "unknown"


def is_local(forwarded_for: Optional[str], peer: Optional[str], true_client_ip: Optional[str] = None) -> bool:
    return not forwarded_for and not true_client_ip and (peer or "") in LOCAL_HOSTS
