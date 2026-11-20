from app.schemas.models import (
    Claim, ConfidenceLabel, CriticFinding, Evidence, Priority,
    ScoreComponent, ScoreReport, Verdict, VerdictLabel,
)

FORMULA_VERSION = "1.0"

VALUE = {
    VerdictLabel.SUPPORTED: 1.0,
    VerdictLabel.PARTIALLY_SUPPORTED: 0.5,
    VerdictLabel.CONFLICTING: 0.5,
    VerdictLabel.REFUTED: 0.0,
}  # unverifiable is excluded from credibility, counted in coverage


def _confidence(verdicts: list[Verdict], evidence: list[Evidence]) -> ConfidenceLabel:
    adjudicated = [v for v in verdicts if v.verdict != VerdictLabel.UNVERIFIABLE]
    if not adjudicated:
        return ConfidenceLabel.LOW

    agree_rate = sum(v.judges_agree for v in adjudicated) / len(adjudicated)
    ev_by_id = {e.id: e for e in evidence}
    qualities = [
        ev_by_id[i].quality or 0.5
        for v in adjudicated for i in v.evidence_ids if i in ev_by_id
    ]
    avg_quality = sum(qualities) / len(qualities) if qualities else 0.5

    if agree_rate >= 0.9 and avg_quality >= 0.65:
        return ConfidenceLabel.HIGH
    if agree_rate >= 0.7 and avg_quality >= 0.45:
        return ConfidenceLabel.MEDIUM
    return ConfidenceLabel.LOW


def compute_score(
    claims: list[Claim],
    verdicts: list[Verdict],
    findings: list[CriticFinding],
    evidence: list[Evidence],
) -> ScoreReport:
    high_priority = {c.id for c in claims if c.priority == Priority.HIGH}
    for f in findings:
        if f.severity == Priority.HIGH:
            high_priority.update(f.claim_ids)

    components = []
    for v in verdicts:
        if v.verdict not in VALUE:
            continue
        components.append(ScoreComponent(
            claim_id=v.claim_id,
            value=VALUE[v.verdict],
            weight=2 if v.claim_id in high_priority else 1,
        ))

    total_w = sum(c.weight for c in components)
    credibility = (
        100 * sum(c.weight * c.value for c in components) / total_w if total_w else 0.0
    )

    checkable = [c for c in claims if c.checkable]
    coverage = 100 * len(components) / len(checkable) if checkable else 0.0

    return ScoreReport(
        credibility=round(credibility, 1),
        coverage=round(coverage, 1),
        confidence=_confidence(verdicts, evidence),
        components=components,
        formula_version=FORMULA_VERSION,
    )