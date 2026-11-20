import os
import time

from app.schemas.models import (
    Claim, ClaimType, CriticFinding, Evidence, HallucinationType,
    JudgeResult, Verdict, VerdictLabel,
)
from app.services.llm import MAIN_MODEL, chat_json

# Judge 2 must be a DIFFERENT model (blueprint requirement).
JUDGES = [
    ("judge_1", MAIN_MODEL),
    ("judge_2", os.getenv("GROQ_JUDGE2_MODEL", "llama-3.3-70b-versatile")),
]
MAX_EVIDENCE = 5

SYSTEM = """You are a strict fact-verification judge.
Decide whether a claim is supported by the EVIDENCE provided. Use ONLY that evidence, never your own knowledge.

Verdicts:
- supported: reliable evidence supports the claim
- refuted: reliable evidence directly contradicts the claim
- partially_supported: some parts supported, others not
- conflicting: credible evidence disagrees with each other
- unverifiable: evidence is insufficient or irrelevant

Rules:
- "refuted" needs direct contradiction from reliable evidence. If unsure, use unverifiable.
- Weigh source quality (0 to 1) and published_date (old sources matter for time-sensitive claims).
- hallucination_type is ONLY for refuted, partially_supported or conflicting. Allowed values:
  fabricated_fact, outdated_information, unsupported_inference, contradicted_by_evidence.
  For supported or unverifiable, use null.
- evidence_ids must come from the provided evidence ids.

Return JSON only:
{"verdict": "...", "confidence": 0.0-1.0, "hallucination_type": "..." or null,
 "rationale": "1-2 sentences", "uncertainty_notes": "what is uncertain, or empty string",
 "evidence_ids": ["evd_..."]}"""


def _build_prompt(claim: Claim, evidence: list[Evidence], findings: list[CriticFinding]) -> str:
    lines = [f"CLAIM: {claim.text}", ""]
    notes = [f"- {f.category}: {f.explanation}" for f in findings if claim.id in f.claim_ids]
    if notes:
        lines += ["CRITIC NOTES:", *notes, ""]
    lines.append("EVIDENCE:")
    for e in evidence:
        lines.append(
            f"[{e.id}] domain={e.domain} quality={e.quality} "
            f"published={e.published_date or 'unknown'}\n{e.snippet[:700]}\n"
        )
    return "\n".join(lines)


def _run_judge(name: str, model: str, prompt: str, valid_ids: set[str]) -> dict:
    out = chat_json(SYSTEM, prompt, model=model)
    d = out["data"]
    verdict = VerdictLabel(d.get("verdict", "unverifiable"))
    htype = d.get("hallucination_type")
    try:
        htype = HallucinationType(htype) if htype else None
    except ValueError:
        htype = None
    if verdict in (VerdictLabel.SUPPORTED, VerdictLabel.UNVERIFIABLE):
        htype = None
    return {
        "result": JudgeResult(
            judge_name=name,
            verdict=verdict,
            confidence=max(0.0, min(1.0, float(d.get("confidence", 0.5)))),
        ),
        "htype": htype,
        "rationale": str(d.get("rationale", "")),
        "notes": str(d.get("uncertainty_notes", "")),
        "ids": [i for i in d.get("evidence_ids", []) if i in valid_ids],
        "tokens": out["tokens"],
    }


def _verdict_for_claim(claim, evidence, findings, errors) -> tuple[Verdict, int]:
    if not evidence:
        return Verdict(
            claim_id=claim.id,
            verdict=VerdictLabel.UNVERIFIABLE,
            rationale="No evidence was retrieved for this claim.",
            uncertainty_notes="Retrieval returned no sources.",
        ), 0

    prompt = _build_prompt(claim, evidence, findings)
    valid_ids = {e.id for e in evidence}
    runs, tokens = [], 0
    for name, model in JUDGES:
        try:
            r = _run_judge(name, model, prompt, valid_ids)
            runs.append(r)
            tokens += r["tokens"]
        except Exception as e:
            errors.append(f"{name} failed on {claim.id}: {e}")

    if not runs:
        return Verdict(
            claim_id=claim.id,
            verdict=VerdictLabel.UNVERIFIABLE,
            rationale="Judges failed to return a verdict.",
            uncertainty_notes="Judge error. See run errors.",
        ), tokens

    results = [r["result"] for r in runs]
    agree = len({x.verdict for x in results}) == 1

    if agree:
        final = results[0].verdict
        rationale = runs[0]["rationale"]
        notes = runs[0]["notes"]
    else:
        final = VerdictLabel.CONFLICTING
        rationale = " | ".join(f"{r['result'].judge_name}: {r['rationale']}" for r in runs)
        notes = "Judges disagreed: " + ", ".join(
            f"{x.judge_name}={x.verdict.value}" for x in results
        )

    htype = next((r["htype"] for r in runs if r["htype"]), None)
    if final == VerdictLabel.REFUTED and htype is None:
        htype = HallucinationType.CONTRADICTED_BY_EVIDENCE
    if final in (VerdictLabel.SUPPORTED, VerdictLabel.UNVERIFIABLE):
        htype = None

    ids = list(dict.fromkeys(i for r in runs for i in r["ids"]))
    return Verdict(
        claim_id=claim.id,
        verdict=final,
        hallucination_type=htype,
        rationale=rationale,
        uncertainty_notes=notes,
        evidence_ids=ids,
        judge_results=results,
        judges_agree=agree,
    ), tokens


def verify_claims(
    claims: list[Claim],
    evidence: list[Evidence],
    findings: list[CriticFinding],
) -> dict:
    """Returns {"verdicts": [...], "tokens": int, "latency_s": float, "errors": [...]}"""
    start = time.time()
    errors: list[str] = []
    total_tokens = 0
    verdicts: list[Verdict] = []

    for claim in claims:
        if not claim.checkable or claim.type != ClaimType.FACTUAL:
            continue  # opinions/instructions/predictions are not scored
        ev = sorted(
            (e for e in evidence if e.claim_id == claim.id),
            key=lambda e: e.quality or 0,
            reverse=True,
        )[:MAX_EVIDENCE]
        v, t = _verdict_for_claim(claim, ev, findings, errors)
        verdicts.append(v)
        total_tokens += t

    return {
        "verdicts": verdicts,
        "tokens": total_tokens,
        "latency_s": round(time.time() - start, 2),
        "errors": errors,
    }