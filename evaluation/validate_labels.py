"""Validate human-labelled claim CSVs and measure labeller agreement."""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

VERDICTS = {"Supported", "Refuted", "Partially supported", "Conflicting", "Unverifiable"}
FAILED_VERDICTS = {"Refuted", "Partially supported", "Conflicting"}
HALLUCINATION_TYPES = {
    "Fabricated fact",
    "Outdated information",
    "Unsupported inference",
    "Contradicted by evidence",
}
REQUIRED_COLUMNS = [
    "claim_id", "response_id", "claim_text", "verdict_label",
    "hallucination_type", "evidence_url", "labeller",
    "is_shared_subset", "notes",
]


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def validate(rows: list[dict[str, str]]) -> list[str]:
    """Return a list of human-readable problems (empty list = clean)."""
    errors: list[str] = []
    if not rows:
        return ["File has no rows."]
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        return [f"Missing columns: {', '.join(missing)}"]

    seen: set[str] = set()
    for i, row in enumerate(rows, start=2):  # row 1 is the header
        cid = row["claim_id"]
        if not cid:
            errors.append(f"Row {i}: empty claim_id")
        elif cid in seen:
            errors.append(f"Row {i}: duplicate claim_id '{cid}'")
        seen.add(cid)

        verdict = row["verdict_label"]
        htype = row["hallucination_type"]
        if verdict not in VERDICTS:
            errors.append(f"Row {i}: invalid verdict '{verdict}'")
        elif verdict in FAILED_VERDICTS and htype not in HALLUCINATION_TYPES:
            errors.append(f"Row {i}: '{verdict}' needs a valid hallucination_type, got '{htype}'")
        elif verdict not in FAILED_VERDICTS and htype:
            errors.append(f"Row {i}: '{verdict}' should have an empty hallucination_type")
    return errors


def agreement(rows_a: list[dict[str, str]], rows_b: list[dict[str, str]]):
    """Compare two labellers on claim_ids they both labelled.

    Returns (n_shared, raw_agreement, kappa, disagreements).
    """
    a = {r["claim_id"]: r["verdict_label"] for r in rows_a}
    b = {r["claim_id"]: r["verdict_label"] for r in rows_b}
    shared = sorted(set(a) & set(b))
    if not shared:
        return 0, 0.0, 0.0, []

    n = len(shared)
    observed = sum(a[c] == b[c] for c in shared) / n
    count_a = Counter(a[c] for c in shared)
    count_b = Counter(b[c] for c in shared)
    expected = sum((count_a[v] / n) * (count_b[v] / n) for v in VERDICTS)
    kappa = 1.0 if expected == 1 else (observed - expected) / (1 - expected)
    disagreements = [(c, a[c], b[c]) for c in shared if a[c] != b[c]]
    return n, observed, kappa, disagreements


def main(argv: list[str]) -> int:
    if not argv or len(argv) > 2:
        print("Usage: python -m evaluation.validate_labels <labels.csv> [other_labeller.csv]")
        return 2

    rows = load_rows(Path(argv[0]))
    errors = validate(rows)
    if errors:
        print(f"{len(errors)} problem(s) found:")
        for e in errors:
            print(" -", e)
        return 1

    print(f"OK: {len(rows)} claims, no problems.")
    for verdict, n in Counter(r["verdict_label"] for r in rows).most_common():
        print(f"  {verdict}: {n}")
    for v in sorted(VERDICTS - {r["verdict_label"] for r in rows}):
        print(f"  WARNING: no claims labelled '{v}' yet")

    if len(argv) == 2:
        other = load_rows(Path(argv[1]))
        other_errors = validate(other)
        if other_errors:
            print("Second file has problems:", *other_errors, sep="\n - ")
            return 1
        n, obs, kappa, diffs = agreement(rows, other)
        print(f"\nShared claims: {n} | agreement: {obs:.0%} | Cohen's kappa: {kappa:.2f}")
        for cid, va, vb in diffs:
            print(f"  DISAGREE {cid}: you='{va}' vs her='{vb}'")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))