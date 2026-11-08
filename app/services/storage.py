import json
import os
import sqlite3
from contextlib import contextmanager
from typing import Optional

from app.schemas.models import Report

DB_PATH = os.getenv("DB_PATH", "observatory.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL,
    project TEXT,
    input_preview TEXT,
    claim_count INTEGER,
    credibility REAL,
    coverage REAL,
    report_json TEXT NOT NULL
)
"""


@contextmanager
def _conn():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with _conn() as con:
        con.execute(SCHEMA)


def save_report(report: Report, project: Optional[str] = None) -> None:
    score = report.score
    with _conn() as con:
        con.execute(
            "INSERT OR REPLACE INTO runs (run_id, created_at, mode, project, input_preview, "
            "claim_count, credibility, coverage, report_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                report.run_id,
                report.created_at.isoformat(),
                report.mode.value,
                project,
                report.input_text[:120],
                len(report.claims),
                score.credibility if score else None,
                score.coverage if score else None,
                report.model_dump_json(),
            ),
        )


def get_report(run_id: str) -> Optional[Report]:
    with _conn() as con:
        row = con.execute("SELECT report_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return Report.model_validate_json(row["report_json"]) if row else None


def list_runs(limit: int = 50) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT run_id, created_at, mode, project, input_preview, claim_count, credibility, coverage "
            "FROM runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
