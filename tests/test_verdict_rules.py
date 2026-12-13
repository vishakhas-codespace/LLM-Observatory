"""Verdict rules: refuted vs partially_supported vs conflicting vs unverifiable.

The live judge is an LLM, so these tests cannot prove what it will say. They check what the
backend controls: the rules written in the judge prompt, that every claim is judged only on its own
evidence, that the backend never rewrites a verdict, and what each verdict does to the score.
"""
import app.graph.nodes as nodes
from app.agents import verification
from app.agents.verification import SYSTEM_PROMPT, build_listing
from app.schemas.models import Claim, Evidence, VerdictLabel


def _line(label):
    return next(l for l in SYSTEM_PROMPT.splitlines() if l.startswith(f"- {label}:"))


def test_prompt_sends_a_different_value_to_refuted_not_partial():
    refuted, partial = _line("refuted"), _line("partially_supported")
    assert "different date, number, name, place, material or outcome" in refuted
    assert "DIFFERENT value" in partial and "refuted" in partial
    assert "different number or date" not in partial  # the old rule that caused the bug


def test_prompt_requires_real_disagreement_for_conflicting():
    conflicting = _line("conflicting")
    assert "disagree with each other" in conflicting
    assert "Several sources that agree are not conflicting" in conflicting
    assert "incomplete evidence is not conflicting" in conflicting


def test_prompt_keeps_unverifiable_for_evidence_that_does_not_address_the_claim():
    assert "does not address the claim" in _line("unverifiable")


def test_each_claim_is_listed_with_only_its_own_evidence():
    a, b = Claim(text="Claim A"), Claim(text="Claim B")
    ea = Evidence(claim_id=a.id, title="PageA", url="https://x.org/a", domain="x.org", snippet="about A", quality=0.7)
    eb = Evidence(claim_id=b.id, title="PageB", url="https://x.org/b", domain="x.org", snippet="about B", quality=0.7)
    listing = build_listing([a, b], {a.id: [ea], b.id: [eb]})
    block_a, block_b = listing.split("\n\n")
    assert "about A" in block_a and "about B" not in block_a
    assert "about B" in block_b and "about A" not in block_b


def _evd(claim, text="Some evidence."):
    return Evidence(claim_id=claim.id, title="Page", url="https://en.wikipedia.org/wiki/P",
                    domain="en.wikipedia.org", snippet=text, quality=0.7)


def test_backend_keeps_each_verdict_independent_and_unchanged(monkeypatch):
    true_c, false_c = Claim(text="True claim"), Claim(text="False claim")
    split_c, thin_c, none_c = Claim(text="Split claim"), Claim(text="Thin claim"), Claim(text="No evidence claim")
    evidence = [_evd(true_c), _evd(false_c), _evd(split_c), _evd(split_c), _evd(thin_c)]

    def item(claim, verdict):
        return {"claim_id": claim.id, "verdict": verdict, "hallucination_type": None,
                "rationale": "r", "evidence_ids": [], "confidence": 0.9}

    reply = {"data": {"verdicts": [item(true_c, "supported"), item(false_c, "refuted"),
                                   item(split_c, "conflicting"), item(thin_c, "unverifiable")]},
             "tokens": 1, "latency_s": 0.0}
    monkeypatch.setattr(verification, "chat_json", lambda system, user, model=None: reply)

    out = verification.run_verification([true_c, false_c, split_c, thin_c, none_c], evidence)
    labels = [v.verdict for v in out["verdicts"]]
    assert labels == [VerdictLabel.SUPPORTED, VerdictLabel.REFUTED, VerdictLabel.CONFLICTING,
                      VerdictLabel.UNVERIFIABLE, VerdictLabel.UNVERIFIABLE]
    assert "No evidence" in out["verdicts"][4].rationale  # no evidence: never judged, never forced to refuted


def test_scores_for_true_false_conflicting_and_unverifiable_claims():
    def score(labels):
        claims = [Claim(text=f"c{i}") for i in range(len(labels))]
        verdicts = [verification._unverifiable(c.id, "x").model_copy(update={"verdict": VerdictLabel(l)})
                    for c, l in zip(claims, labels)]
        return nodes.scoring_node({"claims": claims, "verdicts": verdicts, "evidence": []})["score"]

    assert score(["supported"]).credibility == 100
    assert score(["refuted"]).credibility == 0
    assert score(["supported", "supported", "refuted", "refuted"]).credibility == 50
    s = score(["supported", "unverifiable"])
    assert s.credibility == 100 and s.coverage == 0.5  # unverifiable lowers coverage, not credibility
    assert score(["conflicting"]).credibility == 50  # why a false claim marked conflicting inflates the score
