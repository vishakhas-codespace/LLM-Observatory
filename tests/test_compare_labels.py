import csv
import json

import pytest

from evaluation import compare_labels as cl


def write_csv(path, rows, column="your_label"):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "claim", column, "notes"])
        for cid, label in rows:
            w.writerow([cid, f"claim {cid}", label, ""])


@pytest.fixture
def claims(tmp_path):
    p = tmp_path / "claims.json"
    p.write_text(json.dumps({"status": "DRAFT", "note": "", "claims": [
        {"id": "c1", "claim": "x", "label": "supported"},
        {"id": "c2", "claim": "y", "label": "refuted"},
        {"id": "c3", "claim": "z", "label": "conflicting"}]}))
    return p


def test_check_reports_every_problem(tmp_path):
    f = tmp_path / "a.csv"
    write_csv(f, [("c1", "Supported "), ("c2", ""), ("c3", "true")])
    with pytest.raises(ValueError) as e:
        cl.read_labels(f)
    assert "c2: no label" in str(e.value) and "c3: 'true'" in str(e.value)


def test_check_normalises_case_and_whitespace(tmp_path):
    f = tmp_path / "a.csv"
    write_csv(f, [("c1", " Supported ")])
    assert cl.read_labels(f)["c1"][1] == "supported"


def test_compare_and_apply(tmp_path, claims):
    a, b, final = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "final.csv"
    write_csv(a, [("c1", "supported"), ("c2", "refuted"), ("c3", "conflicting")])
    write_csv(b, [("c1", "supported"), ("c2", "partially_supported"), ("c3", "conflicting")])
    r = cl.compare(a, b, final, claims)
    assert r["agreed"] == 2 and [d["id"] for d in r["disagreements"]] == ["c2"]
    with pytest.raises(ValueError):  # c2 is unresolved
        cl.apply_final(final, claims)
    rows = list(csv.DictReader(open(final, encoding="utf-8-sig")))
    for row in rows:
        if row["id"] == "c2":
            row["final_label"] = "partially_supported"
    with open(final, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    assert cl.apply_final(final, claims) == 1
    data = json.loads(claims.read_text())
    assert data["status"] == "reviewed"
    assert {c["id"]: c["label"] for c in data["claims"]}["c2"] == "partially_supported"


def test_different_claim_sets_rejected(tmp_path, claims):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_csv(a, [("c1", "supported")])
    write_csv(b, [("c2", "supported")])
    with pytest.raises(ValueError):
        cl.compare(a, b, tmp_path / "f.csv", claims)


def test_kappa_perfect_and_chance():
    assert cl.cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert cl.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
