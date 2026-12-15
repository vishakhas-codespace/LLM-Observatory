"""Public-demo protection: rate limits, text length limit and private run history."""
import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.schemas.models import Report
from app.services.rate_limit import RateLimiter, client_id, is_local, limiter


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    limiter.reset()
    for name in ("RATE_LIMIT_PER_MINUTE", "RATE_LIMIT_PER_DAY", "DAILY_RUN_CAP", "ADMIN_KEY", "MAX_TEXT_CHARS"):
        monkeypatch.delenv(name, raising=False)
    yield
    limiter.reset()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "run_pipeline", lambda req, run_id=None: Report(mode=req.mode, input_text=req.text))
    return TestClient(main.app)


def visitor(ip):
    return {"X-Forwarded-For": ip}


def test_per_minute_limit_then_recovers():
    now = [0.0]
    rl = RateLimiter(clock=lambda: now[0])
    assert all(rl.check("a") is None for _ in range(5))
    refused = rl.check("a")
    assert refused and "minute" in refused[0] and refused[1] >= 1
    assert rl.check("b") is None  # other visitors are not affected
    now[0] = 61
    assert rl.check("a") is None


def test_per_day_and_site_caps(monkeypatch):
    now = [0.0]
    rl = RateLimiter(clock=lambda: now[0])
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("RATE_LIMIT_PER_DAY", "3")
    monkeypatch.setenv("DAILY_RUN_CAP", "4")
    assert [rl.check("a") for _ in range(3)] == [None, None, None]
    assert "today" in rl.check("a")[0]
    assert rl.check("b") is None
    assert "demo has reached its daily limit" in rl.check("c")[0]
    now[0] = 86_401
    assert rl.check("a") is None


def test_visitor_address_on_render():
    # Cloudflare's True-Client-IP wins: it cannot be faked by the visitor
    assert client_id("6.6.6.6, 9.9.9.9, 10.1.2.3", "10.0.0.1", "9.9.9.9") == "9.9.9.9"
    # otherwise the right-most public X-Forwarded-For entry; private proxy hops are skipped
    assert client_id("6.6.6.6, 9.9.9.9, 10.1.2.3", "10.0.0.1") == "9.9.9.9"
    assert client_id(None, "5.6.7.8") == "5.6.7.8"
    assert is_local(None, "127.0.0.1") and not is_local("1.2.3.4", "127.0.0.1")
    assert not is_local(None, "127.0.0.1", "9.9.9.9")


def test_visitors_behind_the_same_proxy_get_separate_limits(client):
    body = {"mode": "response_verification", "text": "The sky is blue."}
    for _ in range(5):
        client.post("/analyze", json=body, headers={"True-Client-IP": "3.3.3.3", "X-Forwarded-For": "3.3.3.3, 10.0.0.9"})
    assert client.post("/analyze", json=body, headers={"True-Client-IP": "4.4.4.4", "X-Forwarded-For": "4.4.4.4, 10.0.0.9"}).status_code == 200
    assert client.post("/analyze", json=body, headers={"True-Client-IP": "3.3.3.3", "X-Forwarded-For": "3.3.3.3, 10.0.0.9"}).status_code == 429


def test_analyze_returns_429_with_retry_after(client):
    body = {"mode": "response_verification", "text": "The sky is blue."}
    codes = [client.post("/analyze", json=body, headers=visitor("8.8.8.8")).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]
    r = client.post("/analyze", json=body, headers=visitor("8.8.8.8"))
    assert r.headers["Retry-After"] and "wait" in r.json()["detail"]
    assert client.post("/analyze", json=body, headers=visitor("1.1.1.1")).status_code == 200


def test_local_requests_are_not_limited(client):
    body = {"mode": "response_verification", "text": "The sky is blue."}
    assert all(client.post("/analyze", json=body).status_code == 200 for _ in range(8))


def test_ingest_and_ui_analyze_are_limited_too(client):
    for _ in range(5):
        client.post("/ingest", json={"response": "x"}, headers=visitor("7.7.7.7"))
    assert client.post("/ui/analyze", json={"text": "x"}, headers=visitor("7.7.7.7")).status_code == 429


def test_overlong_text_is_rejected(client, monkeypatch):
    monkeypatch.setenv("MAX_TEXT_CHARS", "50")
    r = client.post("/analyze", json={"mode": "response_verification", "text": "a" * 51})
    assert r.status_code == 422 and "too long" in r.text
    assert client.post("/analyze", json={"mode": "response_verification", "text": "a" * 50}).status_code == 200


def test_run_history_is_private_from_the_internet(client, monkeypatch):
    assert client.get("/runs", headers=visitor("8.8.8.8")).status_code == 403
    monkeypatch.setenv("ADMIN_KEY", "correct-horse")
    assert client.get("/runs", headers={**visitor("8.8.8.8"), "X-Admin-Key": "wrong"}).status_code == 403
    assert client.get("/runs", headers={**visitor("8.8.8.8"), "X-Admin-Key": "correct-horse"}).status_code == 200
    assert client.get("/runs").status_code == 200  # localhost (your own machine) is allowed
