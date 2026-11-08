from app.schemas.models import InputMode, Report
from app.services import storage


def test_save_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", str(tmp_path / "test.db"))
    storage.init_db()
    report = Report(mode=InputMode.RESPONSE_VERIFICATION, input_text="hello world")
    storage.save_report(report, project="demo")

    loaded = storage.get_report(report.run_id)
    assert loaded is not None and loaded.input_text == "hello world"
    assert storage.list_runs()[0]["run_id"] == report.run_id
    assert storage.get_report("missing") is None
