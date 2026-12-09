import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from validate_labels import agreement, validate  # noqa: E402


def row(cid, verdict, htype=""):
    return {
        "claim_id": cid, "response_id": "r1", "claim_text": "x",
        "verdict_label": verdict, "hallucination_type": htype,
        "evidence_url": "", "labeller": "A", "is_shared_subset": "yes", "notes": "",
    }


def test_clean_rows_pass():
    rows = [row("c1", "Supported"), row("c2", "Refuted", "Fabricated fact")]
    assert validate(rows) == []


def test_failed_verdict_needs_type_and_duplicates_caught():
    errors = validate([row("c1", "Refuted"), row("c1", "Supported")])
    assert any("needs a valid hallucination_type" in e for e in errors)
    assert any("duplicate" in e for e in errors)


def test_agreement_lists_disagreements():
    a = [row("c1", "Supported"), row("c2", "Refuted", "Fabricated fact")]
    b = [row("c1", "Supported"), row("c2", "Conflicting", "Outdated information")]
    n, obs, _, diffs = agreement(a, b)
    assert n == 2 and obs == 0.5 and diffs == [("c2", "Refuted", "Conflicting")]
