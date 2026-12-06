from app.graph.nodes import scoring_node
from app.schemas.models import Claim, Priority, Verdict, VerdictLabel
from app.services.scoring import compute_score, confidence_label


def test_all_supported_gives_100_and_full_coverage():
    result = compute_score([("supported", False), ("supported", False)], checkable_total=2)
    assert result == {"credibility": 100.0, "coverage": 1.0}


def test_one_refuted_of_three_equal_claims():
    verdicts = [("supported", False), ("supported", False), ("refuted", False)]
    result = compute_score(verdicts, checkable_total=3)
    assert result["credibility"] == 66.7


def test_high_priority_claims_count_double():
    result = compute_score([("refuted", True), ("supported", False)], checkable_total=2)
    assert result["credibility"] == 33.3


def test_partial_and_conflicting_count_half():
    result = compute_score([("partially_supported", False), ("conflicting", False)], checkable_total=2)
    assert result["credibility"] == 50.0


def test_unverifiable_is_excluded_but_lowers_coverage():
    result = compute_score([("supported", False), ("unverifiable", False)], checkable_total=3)
    assert result["credibility"] == 100.0
    assert result["coverage"] == 0.333


def test_no_adjudicated_claims_gives_no_credibility():
    assert compute_score([("unverifiable", False)], checkable_total=1) == {"credibility": None, "coverage": 0.0}
    assert compute_score([], checkable_total=0) == {"credibility": None, "coverage": 0.0}


def test_confidence_is_low_when_little_was_verified():
    assert confidence_label(0.3, 0.9, True) == "low"


def test_confidence_is_high_only_with_good_coverage_quality_and_agreement():
    assert confidence_label(0.9, 0.8, True) == "high"
    assert confidence_label(0.9, 0.8, False) == "medium"
    assert confidence_label(0.9, None, True) == "medium"


def test_scoring_node_builds_a_real_score_report():
    c1 = Claim(text="A", priority=Priority.HIGH)
    c2 = Claim(text="B")
    c3 = Claim(text="C is a matter of taste", checkable=False)
    state = {
        "claims": [c1, c2, c3],
        "verdicts": [
            Verdict(claim_id=c1.id, verdict=VerdictLabel.REFUTED),
            Verdict(claim_id=c2.id, verdict=VerdictLabel.SUPPORTED),
        ],
        "evidence": [],
    }
    score = scoring_node(state)["score"]
    assert score.credibility == 33.3
    assert score.coverage == 1.0
    assert [c.weight for c in score.components] == [2, 1]
    assert score.confidence.value == "medium"
