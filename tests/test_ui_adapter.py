import json

from app.schemas.models import (
    Claim, ConfidenceLabel, CriticFinding, Evidence, HallucinationType, InputMode,
    Report, RunMetrics, ScoreReport, Verdict, VerdictLabel,
)
from app.services.ui_adapter import parse_ui_mode, to_ui_result


def _evidence(claim, quality=0.7):
    return Evidence(claim_id=claim.id, title="Eiffel Tower",
                    url="https://en.wikipedia.org/wiki/Eiffel_Tower",
                    domain="en.wikipedia.org", snippet="Intro text.", quality=quality)


def _report():
    c1 = Claim(text="The Eiffel Tower is in Paris.")
    c2 = Claim(text="It was completed in 1925.")
    c3 = Claim(text="It is a lovely tower.", checkable=False)
    e1, e2 = _evidence(c1), _evidence(c2)
    return Report(
        mode=InputMode.RESPONSE_VERIFICATION,
        input_text="The Eiffel Tower is in Paris. It was completed in 1925. It is a lovely tower.",
        claims=[c1, c2, c3],
        critic_findings=[CriticFinding(category="vague", explanation="The wording is vague.", claim_ids=[c2.id])],
        evidence=[e1, e2],
        verdicts=[
            Verdict(claim_id=c1.id, verdict=VerdictLabel.SUPPORTED, rationale="Matches the source.",
                    evidence_ids=[e1.id]),
            Verdict(claim_id=c2.id, verdict=VerdictLabel.REFUTED,
                    hallucination_type=HallucinationType.CONTRADICTED_BY_EVIDENCE,
                    rationale="The source says 1889.", evidence_ids=[e2.id]),
        ],
        score=ScoreReport(credibility=50.0, coverage=1.0, confidence=ConfidenceLabel.MEDIUM),
        metrics=RunMetrics(agent_latency_s={"total": 3.5}, tokens=1200, cost_usd=0.0),
    )


def test_result_has_exactly_what_the_frontend_reads():
    result = to_ui_result(_report())
    for key in ("score", "label", "summary", "counts", "source_quality", "claims"):
        assert key in result
    assert result["score"] == 50
    assert result["label"] == "Needs Review"
    assert result["counts"] == {"supported": 1, "questionable": 0, "refuted": 1}
    assert len(result["claims"]) == 2  # the opinion is not listed
    assert {c["verdict"] for c in result["claims"]} <= {"supported", "questionable", "refuted"}
    assert "refuted" in result["claims"][1]["why"] or "1889" in result["claims"][1]["why"]
    assert "1 of 2" in result["summary"] and "Not scored: 1 statement" in result["summary"]
    json.dumps(result)  # must be JSON-serialisable


def test_source_quality_percentages_add_up_to_100():
    quality = to_ui_result(_report())["source_quality"]
    assert sum(quality.values()) == 100
    assert quality["Medium"] == 100  # Wikipedia's fixed 0.7 sits in the medium band


def test_unverifiable_claims_show_as_questionable_and_no_evidence_gives_a_clear_label():
    claim = Claim(text="Nobody wrote about this.")
    report = Report(
        mode=InputMode.RESPONSE_VERIFICATION, input_text="x", claims=[claim],
        verdicts=[Verdict(claim_id=claim.id, verdict=VerdictLabel.UNVERIFIABLE,
                          rationale="No evidence was found for this claim.")],
        score=ScoreReport(credibility=0.0, coverage=0.0, confidence=ConfidenceLabel.LOW),
    )
    result = to_ui_result(report)
    assert result["counts"] == {"supported": 0, "questionable": 1, "refuted": 0}
    assert result["label"] == "Not enough evidence"
    assert result["source_quality"] == {"High": 0, "Medium": 0, "Low": 0}


def test_ui_mode_names_map_to_api_modes():
    assert parse_ui_mode("Verify AI Response") == InputMode.RESPONSE_VERIFICATION
    assert parse_ui_mode("Analyse Prompt") == InputMode.PROMPT_ANALYSIS
    assert parse_ui_mode("response_verification") == InputMode.RESPONSE_VERIFICATION
    assert parse_ui_mode("prompt_analysis") == InputMode.PROMPT_ANALYSIS
