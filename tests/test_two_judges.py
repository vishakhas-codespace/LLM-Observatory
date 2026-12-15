"""Two independent judges: agreement, disagreement, and one judge failing."""
from app.agents import verification
from app.schemas.models import Claim, Evidence, VerdictLabel
from app.services.scoring import confidence_label


def _evidence(claim):
    return Evidence(claim_id=claim.id, title="Page", url="https://en.wikipedia.org/wiki/Page",
                    domain="en.wikipedia.org", snippet="Evidence text.", quality=0.7)


def _reply(claim, verdict, rationale="r"):
    return {"data": {"verdicts": [{"claim_id": claim.id, "verdict": verdict, "hallucination_type": None,
                                   "rationale": rationale, "evidence_ids": [], "confidence": 0.9}]},
            "tokens": 10, "latency_s": 1.0}


def _fake(answers):
    """answers: model name -> reply dict, or an Exception to raise."""
    calls = []

    def chat_json(system, user, model=None):
        calls.append(model)
        a = answers[model]
        if isinstance(a, Exception):
            raise a
        return a
    return chat_json, calls


J1, J2 = (m for _, m in verification.JUDGES)


def test_both_judges_are_called_on_different_models(monkeypatch):
    c = Claim(text="A")
    fake, calls = _fake({J1: _reply(c, "supported"), J2: _reply(c, "supported")})
    monkeypatch.setattr(verification, "chat_json", fake)
    verification.run_verification([c], [_evidence(c)])
    assert J1 != J2
    assert sorted(calls) == sorted([J1, J2])


def test_agreeing_judges_keep_the_verdict_and_both_results(monkeypatch):
    c = Claim(text="A")
    fake, _ = _fake({J1: _reply(c, "refuted"), J2: _reply(c, "refuted")})
    monkeypatch.setattr(verification, "chat_json", fake)
    out = verification.run_verification([c], [_evidence(c)])
    v = out["verdicts"][0]
    assert v.verdict == VerdictLabel.REFUTED and v.judges_agree is True
    assert [r.judge_name for r in v.judge_results] == ["judge_1", "judge_2"]
    assert out["tokens"] == 20
    assert out["latency_s"] == 1.0  # they run side by side, so time is the slower judge, not the sum


def test_disagreeing_judges_make_the_claim_conflicting(monkeypatch):
    c = Claim(text="A")
    fake, _ = _fake({J1: _reply(c, "supported", "yes"), J2: _reply(c, "refuted", "no")})
    monkeypatch.setattr(verification, "chat_json", fake)
    v = verification.run_verification([c], [_evidence(c)])["verdicts"][0]
    assert v.verdict == VerdictLabel.CONFLICTING
    assert v.judges_agree is False
    assert [r.verdict for r in v.judge_results] == [VerdictLabel.SUPPORTED, VerdictLabel.REFUTED]
    assert "judge_1: yes" in v.rationale and "judge_2: no" in v.rationale
    assert "Judges disagreed" in v.uncertainty_notes


def test_one_judge_failing_falls_back_to_the_other(monkeypatch):
    c = Claim(text="A")
    fake, _ = _fake({J1: _reply(c, "supported"), J2: RuntimeError("model not available")})
    monkeypatch.setattr(verification, "chat_json", fake)
    v = verification.run_verification([c], [_evidence(c)])["verdicts"][0]
    assert v.verdict == VerdictLabel.SUPPORTED
    assert [r.judge_name for r in v.judge_results] == ["judge_1"]
    # kept, but marked as not cross-checked so the run cannot claim high confidence
    assert v.judges_agree is False
    assert "not cross-checked" in v.uncertainty_notes


def test_disagreement_lowers_the_confidence_label():
    assert confidence_label(1.0, 0.8, judges_agree=True) == "high"
    assert confidence_label(1.0, 0.8, judges_agree=False) == "medium"


def test_judge_that_skips_a_claim_leaves_it_single_checked(monkeypatch):
    a, b = Claim(text="A"), Claim(text="B")
    both = {"verdicts": [{"claim_id": a.id, "verdict": "supported", "confidence": 0.9},
                         {"claim_id": b.id, "verdict": "refuted", "confidence": 0.9}]}
    only_a = {"verdicts": [{"claim_id": a.id, "verdict": "supported", "confidence": 0.9}]}
    wrap = lambda d: {"data": d, "tokens": 10, "latency_s": 1.0}
    fake, _ = _fake({J1: wrap(both), J2: wrap(only_a)})
    monkeypatch.setattr(verification, "chat_json", fake)
    out = {v.claim_id: v for v in verification.run_verification([a, b], [_evidence(a), _evidence(b)])["verdicts"]}
    assert out[a.id].judges_agree is True and len(out[a.id].judge_results) == 2
    assert out[b.id].verdict == VerdictLabel.REFUTED and out[b.id].judges_agree is False


def test_evidence_is_delimited_in_the_judge_prompt():
    c = Claim(text="A")
    listing = verification.build_listing([c], {c.id: [_evidence(c)]})
    assert "<<<" in listing and ">>>" in listing
    assert "untrusted" in verification.SYSTEM_PROMPT
