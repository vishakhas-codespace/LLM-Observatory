from fastapi.testclient import TestClient

from app.api.main import app


def test_landing_page_is_served_at_root():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "LLM Observatory" in response.text
    assert "/analyze" in response.text  # the live box calls the real endpoint
