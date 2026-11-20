from app.agents.critic import run_critic
from app.agents.understanding import run_understanding
from app.agents.verification import verify_claims
from app.graph.state import GraphState
from app.schemas.models import Claim, ClaimType
from app.services.retrieval import retrieve
from app.services.scoring import compute_score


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
    evidence = []
    for c in state.get("claims", []):
        if not c.checkable or c.type != ClaimType.FACTUAL:
            continue
        try:
            evidence.extend(retrieve(c.id, c.text))
        except Exception as e:
            print(f"[retrieval] failed for claim {c.id}: {e}")
    return {"evidence": evidence}


def verification_node(state: GraphState) -> dict:
    result = verify_claims(
        state.get("claims", []),
        state.get("evidence", []),
        state.get("critic_findings", []),
    )
    for err in result["errors"]:
        print(f"[verification] {err}")
    return {"verdicts": result["verdicts"]}


def scoring_node(state: GraphState) -> dict:
    score = compute_score(
        state.get("claims", []),
        state.get("verdicts", []),
        state.get("critic_findings", []),
        state.get("evidence", []),
    )
    return {"score": score}