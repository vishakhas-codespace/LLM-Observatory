import pytest

from evaluation import metrics
from evaluation.run import DATA_PATH, evaluate, load_claims, summarise_rows

GOLD = ["supported", "supported", "refuted", "refuted", "unverifiable", "partially_supported"]
PRED = ["supported", "refuted", "refuted", "supported", "unverifiable", "supported"]


def test_accuracy_and_coverage():
    assert metrics.accuracy(GOLD, PRED) == pytest.approx(3 / 6)
    assert metrics.coverage(PRED) == pytest.approx(5 / 6)  # one unverifiable out of six


def test_per_class_precision_recall_f1():
    classes = metrics.per_class(GOLD, PRED)
    assert classes["supported"]["precision"] == pytest.approx(1 / 3)   # 1 right of 3 predicted
    assert classes["supported"]["recall"] == pytest.approx(1 / 2)
    assert classes["refuted"]["precision"] == pytest.approx(1 / 2)
    assert classes["partially_supported"]["f1"] == 0.0                 # present but never found
    assert classes["conflicting"]["f1"] is None                        # absent from the human labels
    assert classes["conflicting"]["precision"] is None                 # and never predicted


def test_macro_f1_ignores_labels_absent_from_the_human_labels():
    # supported 0.4, refuted 0.5, partially 0.0, unverifiable 1.0 -> mean of those four
    assert metrics.macro_f1(GOLD, PRED) == pytest.approx((0.4 + 0.5 + 0.0 + 1.0) / 4)


def test_confusion_matrix_counts():
    matrix = metrics.confusion_matrix(GOLD, PRED)
    assert matrix["supported"]["refuted"] == 1
    assert matrix["partially_supported"]["supported"] == 1
    assert sum(sum(row.values()) for row in matrix.values()) == len(GOLD)


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError):
        metrics.accuracy(["supported"], ["maybe"])


def test_calibration_bins():
    rows = metrics.calibration([0.95, 0.92, 0.5, None, 0.7], [True, False, False, True, True])
    by_bin = {r["bin"]: r for r in rows}
    assert by_bin["0.90-1.00"]["n"] == 2 and by_bin["0.90-1.00"]["accuracy"] == 0.5
    assert by_bin["<0.60"]["n"] == 1
    assert by_bin["0.60-0.79"]["accuracy"] == 1.0
    assert sum(r["n"] for r in rows) == 4  # the claim without a confidence is skipped


def test_markdown_report_contains_the_tables():
    text = metrics.format_markdown({"System A": metrics.summarise(GOLD, PRED, [0.9] * 6)})
    assert "| System A | 6 |" in text and "confusion matrix" in text and "stated confidence vs accuracy" in text


def test_evaluate_retries_then_records_errors():
    attempts = {"flaky": 0}

    def judge(text):
        if text == "boom":
            raise RuntimeError("rate limited")
        if text == "flaky":
            attempts["flaky"] += 1
            if attempts["flaky"] < 2:
                raise RuntimeError("try again")
        return {"verdict": "supported", "confidence": 0.9}

    items = [{"id": "a", "claim": "ok", "label": "supported"},
             {"id": "b", "claim": "flaky", "label": "supported"},
             {"id": "c", "claim": "boom", "label": "refuted"}]
    rows = evaluate(items, judge, sleep=lambda s: None)

    assert [r["pred"] for r in rows] == ["supported", "supported", None]
    assert rows[2]["error"].startswith("RuntimeError")
    summary = summarise_rows(rows)
    assert summary["n"] == 2 and summary["errors"] == 1  # the failed claim is left out, not counted wrong


def test_dataset_file_is_valid_and_covers_all_five_verdicts():
    data = load_claims(DATA_PATH)
    assert data["status"] in ("DRAFT", "reviewed")
    labels = [c["label"] for c in data["claims"]]
    assert set(labels) == set(metrics.LABELS)
    assert len(labels) >= 40
