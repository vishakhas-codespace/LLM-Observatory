from app.services.scoring import compute_score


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