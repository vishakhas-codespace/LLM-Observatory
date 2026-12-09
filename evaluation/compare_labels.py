"""Compare two people's independent labels, resolve disagreements, and finalise claims.json.

Workflow (from the project root):

  1. Each person fills `your_label` in their OWN copy of claims_to_label.csv.
  2. python -m evaluation.compare_labels check  my_labels.csv
  3. python -m evaluation.compare_labels compare vishakha.csv ashmita.csv
       -> prints agreement and every disagreement, writes evaluation/data/final_labels.csv
  4. Together, fill `final_label` for the rows left blank (the disagreements).
  5. python -m evaluation.compare_labels apply
       -> copies the agreed labels into claims.json and sets its status to "reviewed".

The Claude-drafted label in claims.json is shown only at step 3, after both people have labelled.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from evaluation.metrics import LABELS

DATA_DIR = Path(__file__).parent / "data"
CLAIMS_PATH = DATA_DIR / "claims.json"
FINAL_PATH = DATA_DIR / "final_labels.csv"


def read_labels(path: Path, column: str = "your_label") -> dict[str, tuple[str, str]]:
    """Return {id: (claim, label)}. Raises ValueError listing every problem, not just the first."""
    problems: list[str] = []
    out: dict[str, tuple[str, str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or column not in reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"{path.name}: needs columns 'id' and '{column}', found {reader.fieldnames}")
        for row in reader:
            cid, label = row["id"].strip(), (row[column] or "").strip().lower()
            if not label:
                problems.append(f"{cid}: no label")
            elif label not in LABELS:
                problems.append(f"{cid}: '{label}' is not one of {', '.join(LABELS)}")
            if cid in out:
                problems.append(f"{cid}: appears twice")
            out[cid] = (row.get("claim", ""), label)
    if problems:
        raise ValueError(f"{path.name} has {len(problems)} problem(s):\n  " + "\n  ".join(problems))
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement beyond chance. 1 = perfect, 0 = no better than guessing."""
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def compare(path_a: Path, path_b: Path, final_path: Path = FINAL_PATH, claims_path: Path = CLAIMS_PATH) -> dict:
    a, b = read_labels(path_a), read_labels(path_b)
    if set(a) != set(b):
        raise ValueError(f"The two files cover different claims: only in A {sorted(set(a) - set(b))}, only in B {sorted(set(b) - set(a))}")
    draft = {c["id"]: c["label"] for c in json.loads(claims_path.read_text(encoding="utf-8"))["claims"]}
    missing = sorted(set(a) - set(draft))
    if missing:
        raise ValueError(f"Claims not in claims.json: {missing}")
    ids = sorted(a)
    rows, disagreements = [], []
    for cid in ids:
        la, lb = a[cid][1], b[cid][1]
        agreed = la == lb
        rows.append({"id": cid, "claim": a[cid][0], "label_a": la, "label_b": lb, "draft": draft[cid],
                     "final_label": la if agreed else ""})
        if not agreed:
            disagreements.append(rows[-1])
    with open(final_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "claim", "label_a", "label_b", "draft", "final_label"])
        w.writeheader()
        w.writerows(rows)
    return {
        "total": len(ids),
        "agreed": len(ids) - len(disagreements),
        "kappa": cohen_kappa([a[i][1] for i in ids], [b[i][1] for i in ids]),
        "disagreements": disagreements,
        "a_matches_draft": sum(a[i][1] == draft[i] for i in ids),
        "b_matches_draft": sum(b[i][1] == draft[i] for i in ids),
    }


def apply_final(final_path: Path = FINAL_PATH, claims_path: Path = CLAIMS_PATH) -> int:
    """Write the agreed labels into claims.json and mark it reviewed. Refuses if anything is unresolved."""
    final = read_labels(final_path, column="final_label")  # raises on blanks or typos
    data = json.loads(claims_path.read_text(encoding="utf-8"))
    ids = {c["id"] for c in data["claims"]}
    if set(final) != ids:
        raise ValueError(f"final_labels.csv and claims.json cover different claims: {sorted(set(final) ^ ids)}")
    changed = 0
    for c in data["claims"]:
        new = final[c["id"]][1]
        changed += c["label"] != new
        c["label"] = new
    data["status"] = "reviewed"
    data["note"] = "Labelled independently by both team members, disagreements resolved together."
    claims_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").add_argument("csv", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("csv_a", type=Path)
    c.add_argument("csv_b", type=Path)
    sub.add_parser("apply")
    args = p.parse_args(argv)
    try:
        if args.cmd == "check":
            n = len(read_labels(args.csv))
            print(f"OK: {n} claims, every label is valid.")
        elif args.cmd == "compare":
            r = compare(args.csv_a, args.csv_b)
            print(f"Agreed on {r['agreed']} of {r['total']} ({r['agreed'] / r['total']:.0%}); Cohen's kappa {r['kappa']:.2f}")
            print(f"Matches the Claude draft: A {r['a_matches_draft']}, B {r['b_matches_draft']} of {r['total']}\n")
            for d in r["disagreements"]:
                print(f"{d['id']}: {d['claim']}\n    A={d['label_a']}   B={d['label_b']}   draft={d['draft']}")
            print(f"\nWrote {FINAL_PATH}. Fill final_label for the blank rows, then run: python -m evaluation.compare_labels apply")
        else:
            n = apply_final()
            print(f"claims.json is now 'reviewed' ({n} labels changed from the draft).")
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
