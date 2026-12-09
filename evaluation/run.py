"""Run the calibration check: LLM Observatory vs a single-LLM baseline on the labelled claims.

From the project root, with GROQ_API_KEY in .env and internet access:

    python -m evaluation.run                 # all claims, both systems
    python -m evaluation.run --limit 12      # quick trial on a random sample
    python -m evaluation.run --skip-baseline

Observatory = real retrieval (Wikipedia) + the real Verification agent, on each claim by itself
(the Understanding and Critic agents are bypassed so this measures verdict quality only).
Baseline    = one LLM answering from memory with no evidence.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from evaluation.metrics import LABELS, format_markdown, summarise

DATA_PATH = Path(__file__).parent / "data" / "claims.json"
RESULTS_DIR = Path(__file__).parent / "results"

Judge = Callable[[str], dict]


def load_claims(path: Path = DATA_PATH) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    for item in data["claims"]:
        if item["label"] not in LABELS:
            raise ValueError(f"{item['id']}: unknown label {item['label']!r}")
        if item["id"] in seen:
            raise ValueError(f"Duplicate claim id {item['id']}")
        seen.add(item["id"])
    return data


def evaluate(items: list[dict], judge: Judge, retries: int = 2, delay_s: float = 0.0,
             sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Judge every claim. A claim that keeps failing is recorded with an error and left out of the metrics."""
    rows = []
    for number, item in enumerate(items, 1):
        row = {"id": item["id"], "claim": item["claim"], "gold": item["label"],
               "pred": None, "confidence": None, "error": None}
        for attempt in range(retries + 1):
            try:
                out = judge(item["claim"])
                row.update(pred=out["verdict"], confidence=out.get("confidence"),
                           evidence_found=out.get("evidence_found"), error=None)
                break
            except Exception as exc:  # noqa: BLE001 - rate limits, timeouts, bad JSON
                row["error"] = f"{type(exc).__name__}: {exc}"
                if attempt < retries:
                    sleep(2.0 * (attempt + 1))
        rows.append(row)
        print(f"  [{number}/{len(items)}] {item['id']} gold={row['gold']} pred={row['pred'] or 'ERROR'}")
        if delay_s:
            sleep(delay_s)
    return rows


def summarise_rows(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["pred"] is not None]
    summary = summarise([r["gold"] for r in ok], [r["pred"] for r in ok], [r["confidence"] for r in ok])
    summary["errors"] = len(rows) - len(ok)
    return summary


def observatory_judge(claim_text: str) -> dict:
    """The real retrieval service and the real Verification agent, on one claim."""
    from app.agents.verification import run_verification
    from app.schemas.models import Claim
    from app.services.retrieval import retrieve_evidence

    claim = Claim(text=claim_text)
    evidence = retrieve_evidence([claim])
    verdict = run_verification([claim], evidence)["verdicts"][0]
    confidence: Optional[float] = verdict.judge_results[0].confidence if verdict.judge_results else None
    return {"verdict": verdict.verdict.value, "confidence": confidence, "evidence_found": len(evidence)}


def preflight() -> None:
    """Stop early with a clear message, so a broken setup is not mistaken for 'unverifiable'."""
    from app.services.llm import get_client
    from app.services.retrieval import search_wikipedia

    try:
        get_client()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Cannot start: {exc}")
    if not search_wikipedia("Eiffel Tower", 1):
        raise SystemExit("Cannot start: Wikipedia returned nothing. Check your internet connection, then try again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Observatory calibration check")
    parser.add_argument("--limit", type=int, help="random sample of this many claims (seeded, repeatable)")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds to wait between claims (be polite to Wikipedia and Groq)")
    args = parser.parse_args()

    data = load_claims()
    items = data["claims"]
    if args.limit:
        items = random.Random(0).sample(items, min(args.limit, len(items)))
    if data["status"] != "reviewed":
        print("WARNING: the labels are still a DRAFT and not human-verified. "
              "Use these numbers to test the harness, not to report results.\n")

    preflight()
    from app.services import retrieval

    retrieval.reset_stats()
    results = {}
    print("Running LLM Observatory (retrieval + verification)...")
    results["LLM Observatory"] = evaluate(items, observatory_judge, delay_s=args.delay)
    retrieval_report = dict(retrieval.lookup_stats)
    retrieval_report["claims_without_evidence"] = sum(1 for r in results["LLM Observatory"] if r.get("evidence_found") == 0)
    if not args.skip_baseline:
        from evaluation.baseline import baseline_judge

        print("\nRunning baseline (single LLM, no evidence)...")
        results["Baseline: single LLM"] = evaluate(items, baseline_judge, delay_s=args.delay)

    summaries = {name: summarise_rows(rows) for name, rows in results.items()}
    report = format_markdown(summaries)
    errors = {name: s["errors"] for name, s in summaries.items() if s["errors"]}
    if errors:
        report += f"\n\nClaims that failed after retries and were left out: {errors}"
    report += (f"\n\nWikipedia lookups: {retrieval_report['failed']} failed after retries, "
               f"{retrieval_report['retried']} needed a retry. Claims left with no evidence: "
               f"{retrieval_report['claims_without_evidence']} of {len(items)}.")
    if retrieval_report["last_error"]:
        report += f"\nLast lookup error: {retrieval_report['last_error']}"
    print("\n" + report)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (RESULTS_DIR / f"eval_{stamp}.json").write_text(
        json.dumps({"label_status": data["status"], "retrieval": retrieval_report, "rows": results, "summaries": summaries}, indent=2), encoding="utf-8")
    (RESULTS_DIR / f"eval_{stamp}.md").write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved to evaluation/results/eval_{stamp}.json and .md")


if __name__ == "__main__":
    main()
