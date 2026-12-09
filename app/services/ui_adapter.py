"""Converts a stored Report into the plain dict that the Streamlit frontend reads.

Pure functions, no LLM and no network, so they are easy to test. The frontend only
knows three claim verdicts (supported, questionable, refuted), so partially
supported, conflicting and unverifiable all show as "questionable".
"""
from app.schemas.models import Evidence, InputMode, Report, VerdictLabel

HIGH_QUALITY = 0.8    # at or above: counted as "High" source quality
MEDIUM_QUALITY = 0.5  # at or above: "Medium"; below: "Low"

UI_VERDICT = {
    VerdictLabel.SUPPORTED: "supported",
    VerdictLabel.REFUTED: "refuted",
    VerdictLabel.PARTIALLY_SUPPORTED: "questionable",
    VerdictLabel.CONFLICTING: "questionable",
    VerdictLabel.UNVERIFIABLE: "questionable",
}


def parse_ui_mode(value: str) -> InputMode:
    """Accepts the frontend's names ("Analyse Prompt") and the API's names ("prompt_analysis")."""
    if "prompt" in value.lower():
        return InputMode.PROMPT_ANALYSIS
    return InputMode.RESPONSE_VERIFICATION


def score_label(score: int, coverage: float) -> str:
    if coverage == 0:
        return "Not enough evidence"
    if score >= 75:
        return "Mostly Reliable"
    if score >= 50:
        return "Needs Review"
    return "Unreliable"


def source_quality(evidence: list[Evidence]) -> dict[str, int]:
    """Share of evidence items in each quality band, as whole percentages."""
    qualities = [e.quality for e in evidence if e.quality is not None]
    if not qualities:
        return {"High": 0, "Medium": 0, "Low": 0}
    high = sum(1 for q in qualities if q >= HIGH_QUALITY)
    medium = sum(1 for q in qualities if MEDIUM_QUALITY <= q < HIGH_QUALITY)
    high_pct = round(100 * high / len(qualities))
    medium_pct = round(100 * medium / len(qualities))
    return {"High": high_pct, "Medium": medium_pct, "Low": 100 - high_pct - medium_pct}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def build_summary(report: Report, counts: dict[str, int], total: int, skipped: int,
                  coverage_pct: int, confidence: str) -> str:
    parts = []
    if total == 0:
        parts.append("No checkable factual claims were found in this text.")
    else:
        parts.append(
            f"{counts['supported']} of {_plural(total, 'checkable claim')} were supported by the "
            f"retrieved evidence, {counts['refuted']} refuted and {counts['questionable']} could not be confirmed."
        )
    if skipped:
        parts.append(f"Not scored: {_plural(skipped, 'statement')} (opinions, instructions or predictions).")
    if report.critic_findings:
        first = report.critic_findings[0].explanation.strip()[:160]
        parts.append(f"The Critic flagged {_plural(len(report.critic_findings), 'issue')}, for example: {first}")
    domains = sorted({e.domain for e in report.evidence})
    parts.append(
        f"Evidence coverage: {coverage_pct}% of checkable claims; confidence: {confidence}. "
        f"Evidence sources: {', '.join(domains) if domains else 'none found'}."
    )
    return " ".join(parts)


def to_ui_result(report: Report) -> dict:
    verdict_by_claim = {v.claim_id: v for v in report.verdicts}
    checkable = [c for c in report.claims if c.checkable]
    skipped = len(report.claims) - len(checkable)

    counts = {"supported": 0, "questionable": 0, "refuted": 0}
    claims = []
    for claim in checkable:
        v = verdict_by_claim.get(claim.id)
        kind = UI_VERDICT.get(v.verdict, "questionable") if v else "questionable"
        counts[kind] += 1
        why = v.rationale if v and v.rationale else "No verdict was produced for this claim."
        if v and v.hallucination_type and kind != "supported":
            why += f" [{v.hallucination_type.value.replace('_', ' ')}]"
        if v and v.evidence_ids:
            why += f" ({_plural(len(v.evidence_ids), 'source')})"
        claims.append({"text": claim.text, "verdict": kind, "why": why})

    checkable_ids = {c.id for c in checkable}
    evidence = [e for e in report.evidence if e.claim_id in checkable_ids]

    score = report.score
    credibility = int(round(score.credibility)) if score else 0
    coverage = score.coverage if score else 0.0
    confidence = score.confidence.value if score else "low"

    return {
        "score": credibility,
        "label": score_label(credibility, coverage),
        "summary": build_summary(report, counts, len(checkable), skipped, int(round(coverage * 100)), confidence),
        "counts": counts,
        "source_quality": source_quality(evidence),
        "claims": claims,
        "run_id": report.run_id,
        "coverage": coverage,
        "confidence": confidence,
        "metrics": {
            "latency_s": report.metrics.agent_latency_s,
            "tokens": report.metrics.tokens,
            "cost_usd": report.metrics.cost_usd,
        },
    }
