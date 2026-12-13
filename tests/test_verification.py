import app.graph.nodes as nodes
from app.agents import verification
from app.schemas.models import Claim, Evidence, HallucinationType, VerdictLabel


def _evidence(claim, text="Evidence text."):
    return Evidence(claim_id=claim.id, title="Page", url="https://en.wikipedia.org/wiki/Page",
                    domain="en.wikipedia.org", snippet=text, quality=0.7)


def test_maps_judge_output_to_verdicts(monkeypatch):
    c1, c2 = Claim(text="A is true"), Claim(text="B is true")
    e1, e2 = _evidence(c1), _evidence(c2)
    reply = {"data": {"verdicts": [
        {"claim_id": c1.id, "verdict": "supported", "hallucination_type": None,
         "rationale": "Matches.", "evidence_ids": [e1.id], "confidence": 0.9},
        {"claim_id": c2.id, "verdict": "refuted", "hallucination_type": "contradicted_by_evidence",
         "rationale": "Says otherwise.", "evidence_ids": [e2.id], "confidence": 0.8},
    ]}, "tokens": 10, "latency_s": 0.1}
    monkeypatch.setattr(verification, "chat_json", lambda system, user, model=None: reply)

    out = verification.run_verification([c1, c2], [e1, e2])
    v1, v2 = out["verdicts"]
    assert v1.verdict == VerdictLabel.SUPPORTED and v1.evidence_ids == [e1.id]
    assert v2.verdict == VerdictLabel.REFUTED
    assert v2.hallucination_type == HallucinationType.CONTRADICTED_BY_EVIDENCE
    assert v2.judge_results[0].confidence == 0.8
    assert out["tokens"] == 20  # two judges, 10 tokens each


def test_claim_without_evidence_is_unverifiable_and_costs_no_llm_call(monkeypatch):
    def must_not_run(system, user, model=None):
        raise AssertionError("the LLM should not be called when there is no evidence")

    monkeypatch.setattr(verification, "chat_json", must_not_run)
    out = verification.run_verification([Claim(text="No sources for this")], [])
    assert out["verdicts"][0].verdict == VerdictLabel.UNVERIFIABLE
    assert out["tokens"] == 0


def test_bad_judge_output_is_cleaned_up(monkeypatch):
    c1, c2 = Claim(text="A"), Claim(text="B")
    e1, e2 = _evidence(c1), _evidence(c2)
    reply = {"data": {"verdicts": [
        {"claim_id": c1.id, "verdict": "definitely_true", "hallucination_type": "made_up",
         "evidence_ids": [e2.id, "evd_nope"], "confidence": "high"},
        {"claim_id": "clm_unknown", "verdict": "supported"},
    ]}, "tokens": 5, "latency_s": 0.1}
    monkeypatch.setattr(verification, "chat_json", lambda system, user, model=None: reply)

    v1, v2 = verification.run_verification([c1, c2], [e1, e2])["verdicts"]
    assert v1.verdict == VerdictLabel.UNVERIFIABLE      # unknown label becomes unverifiable
    assert v1.hallucination_type is None                # unknown tag dropped
    assert v1.evidence_ids == []                        # ids from other claims are dropped
    assert v1.judge_results[0].confidence == 0.5        # unreadable confidence falls back to 0.5
    assert v2.verdict == VerdictLabel.UNVERIFIABLE      # the judge skipped this claim
    assert "did not return" in v2.rationale


def test_hallucination_type_is_only_kept_for_refuted_or_partial(monkeypatch):
    claim = Claim(text="A")
    e = _evidence(claim)
    reply = {"data": {"verdicts": [
        {"claim_id": claim.id, "verdict": "supported", "hallucination_type": "fabricated_fact",
         "evidence_ids": [e.id], "confidence": 0.7},
    ]}, "tokens": 5, "latency_s": 0.1}
    monkeypatch.setattr(verification, "chat_json", lambda system, user, model=None: reply)

    assert verification.run_verification([claim], [e])["verdicts"][0].hallucination_type is None


def test_verification_node_survives_a_judge_failure(monkeypatch):
    def boom(system, user, model=None):
        raise RuntimeError("groq down")

    monkeypatch.setattr(verification, "chat_json", boom)
    claim = Claim(text="A")
    opinion = Claim(text="B is nice", checkable=False)
    out = nodes.verification_node({"claims": [claim, opinion], "evidence": [_evidence(claim)]})
    assert [v.verdict for v in out["verdicts"]] == [VerdictLabel.UNVERIFIABLE]
