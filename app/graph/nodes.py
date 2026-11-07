from app.agents.critic import run_critic
from app.agents.understanding import run_understanding
from app.graph.state import GraphState
from app.schemas.models import (
    Claim, Evidence, Verdict, VerdictLabel, ScoreReport, ConfidenceLabel,
)


def understanding_node(state: GraphState) -> dict:
    # REAL: Agent 1 using Groq. Falls back to a sentence splitter if the call fails.
    try:
        result = run_understanding(state["request"])
        return {"claims": result["claims"]}
    except Exception as e:
        print(f"[understanding] failed, using fallback: {e}")
        text = state["request"].text.replace("?", ".").replace("!", ".")
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        return {"claims": [Claim(text=s) for s in sentences]}


def critic_node(state: GraphState) -> dict:
    # REAL: Agent 2 using Groq. If it fails, the pipeline continues with no findings.
    claims = state.get("claims", [])
    try:
        result = run_critic(state["request"], claims)
        return {"critic_findings": result["findings"], "claims": result["claims"]}
    except Exception as e:
        print(f"[critic] failed, continuing without findings: {e}")
        return {"critic_findings": []}


def retrieval_node(state: GraphState) -> dict:
    # FAKE: one placeholder source per claim. Real retrieval is Member B's job.
    evidence = [
        Evidence(claim_id=c.id, title="Placeholder source", url="https://example.com",
                 domain="example.com", snippet="Placeholder evidence.", quality=0.5)
        for c in state.get("claims", [])
    ]
    return {"evidence": evidence}


def verification_node(state: GraphState) -> dict:
    # FAKE: marks everything supported. Real Agent 3 is Member B's job.
    evidence = state.get("evidence", [])
    verdicts = [
        Verdict(claim_id=c.id, verdict=VerdictLabel.SUPPORTED, rationale="FAKE verdict.",
                evidence_ids=[e.id for e in evidence if e.claim_id == c.id])
        for c in state.get("claims", [])
    ]
    return {"verdicts": verdicts}


def scoring_node(state: GraphState) -> dict:
    # FAKE: fixed score. Real scoring service comes later.
    return {"score": ScoreReport(credibility=100.0, coverage=1.0, confidence=ConfidenceLabel.MEDIUM)}
