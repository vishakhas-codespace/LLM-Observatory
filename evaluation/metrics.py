"""Metrics for the calibration check. Pure Python, no network, easy to test.

Gold = the human label. Pred = what the system said. Both use the five verdict names.
"""
from __future__ import annotations

from typing import Optional, Sequence

LABELS = ["supported", "refuted", "partially_supported", "conflicting", "unverifiable"]
# (low, high) with low <= confidence < high. The last bin is closed at 1.0.
CONFIDENCE_BINS = [(0.0, 0.6, "<0.60"), (0.6, 0.8, "0.60-0.79"), (0.8, 0.9, "0.80-0.89"), (0.9, 1.01, "0.90-1.00")]


def _check(gold: Sequence[str], pred: Sequence[str]) -> None:
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    for label in list(gold) + list(pred):
        if label not in LABELS:
            raise ValueError(f"Unknown verdict label: {label!r}")


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    _check(gold, pred)
    return sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else 0.0


def confusion_matrix(gold: Sequence[str], pred: Sequence[str]) -> dict[str, dict[str, int]]:
    """matrix[human_label][predicted_label] = count"""
    _check(gold, pred)
    matrix = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        matrix[g][p] += 1
    return matrix


def per_class(gold: Sequence[str], pred: Sequence[str]) -> dict[str, dict]:
    """Precision, recall, F1 and support for each verdict.

    precision is None when the system never predicted the label;
    recall and f1 are None when no claim has that human label.
    """
    _check(gold, pred)
    result = {}
    for label in LABELS:
        true_pos = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        predicted = sum(1 for p in pred if p == label)
        actual = sum(1 for g in gold if g == label)
        precision: Optional[float] = true_pos / predicted if predicted else None
        recall: Optional[float] = true_pos / actual if actual else None
        if not actual:
            f1: Optional[float] = None
        elif not true_pos:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)  # type: ignore[operator]
        result[label] = {"precision": precision, "recall": recall, "f1": f1, "support": actual}
    return result


def macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Average F1 over the verdicts that actually appear in the human labels."""
    scores = [c["f1"] for c in per_class(gold, pred).values() if c["f1"] is not None]
    return sum(scores) / len(scores) if scores else 0.0


def coverage(pred: Sequence[str]) -> float:
    """Share of claims that received a defensible verdict (anything except unverifiable)."""
    return sum(p != "unverifiable" for p in pred) / len(pred) if pred else 0.0


def calibration(confidences: Sequence[Optional[float]], correct: Sequence[bool]) -> list[dict]:
    """Does stated confidence match how often the verdict is right? Claims without a confidence are skipped."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    rows = []
    for low, high, name in CONFIDENCE_BINS:
        hits = [ok for c, ok in zip(confidences, correct) if c is not None and low <= c < high]
        scores = [c for c in confidences if c is not None and low <= c < high]
        if hits:
            rows.append({"bin": name, "n": len(hits), "accuracy": sum(hits) / len(hits),
                         "mean_confidence": sum(scores) / len(scores)})
    return rows


def summarise(gold: Sequence[str], pred: Sequence[str], confidences: Optional[Sequence[Optional[float]]] = None) -> dict:
    classes = per_class(gold, pred)
    correct = [g == p for g, p in zip(gold, pred)]
    return {
        "n": len(gold),
        "accuracy": accuracy(gold, pred) if gold else None,
        "macro_f1": macro_f1(gold, pred) if gold else None,
        "refuted_precision": classes["refuted"]["precision"],
        "coverage": coverage(pred) if pred else None,
        "per_class": classes,
        "confusion": confusion_matrix(gold, pred),
        "calibration": calibration(confidences, correct) if confidences is not None else [],
    }


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_markdown(summaries: dict[str, dict]) -> str:
    """Tables ready to paste into the report."""
    lines = ["| System | Claims | Accuracy | Macro-F1 | Refuted precision | Coverage |", "|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        lines.append(f"| {name} | {s['n']} | {_pct(s['accuracy'])} | {_pct(s['macro_f1'])} | "
                     f"{_pct(s['refuted_precision'])} | {_pct(s['coverage'])} |")
    for name, s in summaries.items():
        lines += ["", f"### {name}: per verdict", "", "| Verdict | Precision | Recall | F1 | Claims |", "|---|---|---|---|---|"]
        for label in LABELS:
            c = s["per_class"][label]
            lines.append(f"| {label} | {_pct(c['precision'])} | {_pct(c['recall'])} | {_pct(c['f1'])} | {c['support']} |")
        lines += ["", f"### {name}: confusion matrix (rows = human label, columns = predicted)", "",
                  "| human / predicted | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
        for g in LABELS:
            lines.append(f"| {g} | " + " | ".join(str(s["confusion"][g][p]) for p in LABELS) + " |")
        if s["calibration"]:
            lines += ["", f"### {name}: stated confidence vs accuracy", "",
                      "| Stated confidence | Claims | Accuracy | Mean confidence |", "|---|---|---|---|"]
            for row in s["calibration"]:
                lines.append(f"| {row['bin']} | {row['n']} | {_pct(row['accuracy'])} | {_pct(row['mean_confidence'])} |")
    return "\n".join(lines)
