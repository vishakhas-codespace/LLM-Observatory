import pytest
from fastapi import BackgroundTasks
from pydantic import ValidationError

from app.api import main
from app.schemas.models import InputMode


def test_ingest_returns_run_id_and_queues_a_verification(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "run_pipeline", lambda req, run_id=None: calls.append((req, run_id)))

    tasks = BackgroundTasks()
    reply = main.ingest(
        main.IngestRequest(response="It was completed in 1925.", prompt="When?", project="demo", model_name="m1"),
        tasks,
    )

    assert reply.status == "accepted" and reply.run_id.startswith("run_")
    assert len(tasks.tasks) == 1 and calls == []  # nothing has run yet: it is queued

    task = tasks.tasks[0]
    task.func(*task.args, **task.kwargs)

    (req, run_id), = calls
    assert run_id == reply.run_id  # the id handed to the caller is the id the report is saved under
    assert req.mode == InputMode.RESPONSE_VERIFICATION
    assert (req.text, req.prompt, req.project, req.model_name) == ("It was completed in 1925.", "When?", "demo", "m1")


def test_background_failure_is_swallowed(monkeypatch):
    def boom(req, run_id=None):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(main, "run_pipeline", boom)
    req = main.AnalyzeRequest(mode=InputMode.RESPONSE_VERIFICATION, text="x")
    main.run_ingest_in_background(req, "run_test")  # must not raise


def test_empty_response_is_rejected():
    with pytest.raises(ValidationError):
        main.IngestRequest(response="")
