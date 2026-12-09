import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from app.sdk import client, observe


def capture(monkeypatch):
    sent = []
    monkeypatch.setattr(client, "send_in_background", lambda url, payload: sent.append((url, payload)))
    return sent


def test_returns_the_original_answer_and_sends_it(monkeypatch):
    sent = capture(monkeypatch)

    @observe(project="demo", model_name="m1", prompt_arg="question", url="http://x/ingest")
    def bot(question):
        return "Paris is in France."

    assert bot("Where is Paris?") == "Paris is in France."
    assert sent == [("http://x/ingest", {
        "response": "Paris is in France.", "prompt": "Where is Paris?",
        "project": "demo", "model_name": "m1",
    })]


def test_bare_decorator_and_first_string_fallback(monkeypatch):
    sent = capture(monkeypatch)

    @observe
    def bot(user_text, temperature=0.2):
        return "An answer."

    bot("hello", temperature=0.5)
    assert sent[0][1]["prompt"] == "hello"
    assert sent[0][1]["project"] is None


def test_non_text_result_is_not_sent(monkeypatch):
    sent = capture(monkeypatch)

    @observe
    def bot(prompt):
        return {"answer": "a dict, not text"}

    assert bot("hi") == {"answer": "a dict, not text"}
    assert sent == []


def test_works_on_async_functions(monkeypatch):
    sent = capture(monkeypatch)

    @observe(prompt_arg="q")
    async def bot(q):
        return "Async answer."

    assert asyncio.run(bot("hi")) == "Async answer."
    assert sent[0][1]["prompt"] == "hi"


def test_app_is_unaffected_when_the_observatory_is_down():
    @observe(url="http://127.0.0.1:9/ingest")  # nothing listens on port 9
    def bot(prompt):
        return "Still works."

    assert bot("hi") == "Still works."
    for thread in threading.enumerate():  # let the failed send finish quietly
        if thread.name == "observatory-ingest":
            thread.join(timeout=10)


def test_payload_really_arrives_over_http():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(json.loads(body))
            self.send_response(202)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/ingest"
        client.send_in_background(url, {"response": "R", "prompt": "P", "project": None, "model_name": None}).join(timeout=10)
    finally:
        server.shutdown()
    assert received == [{"response": "R", "prompt": "P", "project": None, "model_name": None}]
