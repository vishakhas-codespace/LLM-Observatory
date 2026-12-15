import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import main
from app.schemas.models import AnalyzeRequest, InputMode

BLANKS = ["", " ", "   \n\t  "]


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_text_is_rejected_by_the_schema(blank):
    with pytest.raises(ValidationError):
        AnalyzeRequest(mode=InputMode.RESPONSE_VERIFICATION, text=blank)


def test_real_text_is_kept_exactly_as_sent():
    req = AnalyzeRequest(mode=InputMode.RESPONSE_VERIFICATION, text="  Paris is in France.  ")
    assert req.text == "  Paris is in France.  "


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_ingest_response_is_rejected(blank):
    with pytest.raises(ValidationError):
        main.IngestRequest(response=blank)


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_ui_text_is_rejected(blank):
    with pytest.raises(ValidationError):
        main.UIAnalyzeRequest(text=blank)


@pytest.mark.parametrize(
    "path,body",
    [
        ("/analyze", {"mode": "response_verification", "text": "   "}),
        ("/ui/analyze", {"text": "   "}),
        ("/ingest", {"response": "   "}),
    ],
)
def test_blank_input_returns_422_and_runs_nothing(monkeypatch, path, body):
    calls = []
    monkeypatch.setattr(main, "run_pipeline", lambda *a, **k: calls.append(a))
    resp = TestClient(main.app).post(path, json=body)
    assert resp.status_code == 422
    assert calls == []


def test_health_reports_setup_without_secrets(monkeypatch):
    from fastapi.testclient import TestClient
    from app.api.main import app
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily,wikipedia")
    monkeypatch.setenv("SEARCH_API_KEY", "FAKE-TEST-KEY-123")
    body = TestClient(app).get("/health").json()
    assert body["status"] == "ok" and body["search_providers"] == ["tavily", "wikipedia"]
    assert body["web_search_key_set"] is True and len(body["judges"]) == 2
    assert "FAKE-TEST-KEY-123" not in str(body)
