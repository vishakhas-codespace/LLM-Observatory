"""Deterministic scoring service (formula version 1.0).

No LLM and no randomness: the same verdicts always give the same score,
so a score can be recomputed from stored data.
"""

FORMULA_VERSION = "1.0"

# Value of each verdict. "unverifiable" is deliberately missing: those claims
# are left out of the credibility score and only lower coverage.
VERDICT_VALUES: dict[str, float] = {
    "supported": 1.0,
    "partially_supported": 0.5,
    "conflicting": 0.5,
    "refuted": 0.0,
}

HIGH_PRIORITY_WEIGHT = 2
NORMAL_WEIGHT = 1


def compute_score(
    verdicts: list[tuple[str, bool]],
    checkable_total: int,
) -> dict[str, float | None]:
    """Return credibility (0-100, or None) and coverage (0-1).

    verdicts: one (verdict_name, is_high_priority) pair per claim.
    checkable_total: how many claims in the run were checkable.
    """
    weighted_sum = 0.0
    weight_total = 0
    adjudicated = 0

    for name, is_high in verdicts:
        value = VERDICT_VALUES.get(name)
        if value is None:  # unverifiable or unknown label: skip
            continue
        weight = HIGH_PRIORITY_WEIGHT if is_high else NORMAL_WEIGHT
        weighted_sum += weight * value
        weight_total += weight
        adjudicated += 1

    credibility = round(100 * weighted_sum / weight_total, 1) if weight_total else None
    coverage = min(1.0, round(adjudicated / checkable_total, 3)) if checkable_total else 0.0
    return {"credibility": credibility, "coverage": coverage}

def confidence_label(
    coverage: float,
    avg_quality: float | None,
    judges_agree: bool,
) -> str:
    """Return "high", "medium" or "low".

    Starting thresholds for formula 1.0. They are choices, not measurements,
    and should be tuned after the calibration run.
    """
    if coverage < 0.5:
        return "low"
    if coverage >= 0.8 and judges_agree and avg_quality is not None and avg_quality >= 0.7:
        return "high"
    return "medium"