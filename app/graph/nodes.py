from app.agents.critic import run_critic
from app.agents.understanding import run_understanding
from app.agents.verification import run_verification
from app.graph.state import GraphState
from app.schemas.models import (
    Claim, ConfidenceLabel, Evidence, Priority, ScoreComponent, ScoreReport,
    Verdict, VerdictLabel,
)
from app.services.scoring import (
    FORMULA_VERSION, HIGH_PRIORITY_WEIGHT, NORMAL_WEIGHT, VERDICT_VALUES,
    compute_score, confidence_label,
)
from app.services.retrieval import retrieve_evidence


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
    # REAL: web search (SEARCH_PROVIDER, e.g. Tavily + Wikipedia) with page scraping.
    # Claims without a result get no evidence and are marked unverifiable later. Never raises.
    try:
        return {"evidence": retrieve_evidence(state.get("claims", []))}
    except Exception as e:
        print(f"[retrieval] failed, continuing without evidence: {e}")
        return {"evidence": []}


def verification_node(state: GraphState) -> dict:
    # REAL: two independent judges (two Groq models) compare each checkable claim with
    # its evidence. Claims with no evidence are "unverifiable". If both judges fail,
    # every claim is marked unverifiable instead of crashing the run.
    claims = [c for c in state.get("claims", []) if c.checkable]
    evidence = state.get("evidence", [])
    try:
        return {"verdicts": run_verification(claims, evidence)["verdicts"]}
    except Exception as e:
        print(f"[verification] failed, marking claims unverifiable: {e}")
        return {"verdicts": [
            Verdict(claim_id=c.id, verdict=VerdictLabel.UNVERIFIABLE,
                    rationale="Verification failed, so this claim was not checked.")
            for c in claims
        ]}


def scoring_node(state: GraphState) -> dict:
    # REAL: deterministic score from the verdicts (formula 1.0). No LLM involved.
    claims = state.get("claims", [])
    verdicts = state.get("verdicts", [])
    evidence = state.get("evidence", [])

    # Only checkable claims are scored (opinions, instructions, predictions are not).
    checkable = {c.id: c for c in claims if c.checkable}

    pairs: list[tuple[str, bool]] = []
    components: list[ScoreComponent] = []
    for v in verdicts:
        claim = checkable.get(v.claim_id)
        if claim is None:
            continue
        name = v.verdict.value
        is_high = claim.priority == Priority.HIGH
        pairs.append((name, is_high))
        if name in VERDICT_VALUES:  # unverifiable claims are not part of the score
            components.append(ScoreComponent(
                claim_id=v.claim_id,
                value=VERDICT_VALUES[name],
                weight=HIGH_PRIORITY_WEIGHT if is_high else NORMAL_WEIGHT,
            ))

    result = compute_score(pairs, checkable_total=len(checkable))
    credibility = result["credibility"]
    coverage = result["coverage"]

    qualities = [e.quality for e in evidence if e.claim_id in checkable and e.quality is not None]
    avg_quality = sum(qualities) / len(qualities) if qualities else None
    judges_agree = all(v.judges_agree for v in verdicts)

    label = confidence_label(coverage, avg_quality, judges_agree)
    return {"score": ScoreReport(
        credibility=0.0 if credibility is None else credibility,
        coverage=coverage,
        confidence=ConfidenceLabel(label),
        components=components,
        formula_version=FORMULA_VERSION,
    )}
