from app.schemas.models import AnalyzeRequest, Claim, CriticFinding, InputMode, Priority
from app.services.llm import chat_json

VALID_CATEGORIES = {
    "contradiction", "unsupported_assumption", "vague", "absolute",
    "reasoning_gap", "needs_deeper_check", "ambiguous",
}

RULES = """Look for:
- contradiction: statements that conflict with each other
- unsupported_assumption: conclusions or premises stated without support
- vague: wording too imprecise to check (for example "many", "recently", "some experts")
- absolute: overconfident wording such as "always", "never", "everyone", "proven"
- reasoning_gap: a conclusion that does not follow from the facts given
- ambiguous: unclear wording that could mean different things
- needs_deeper_check: a risky or surprising factual claim that deserves careful verification

Rules:
- You are NOT a fact-checker. Do not decide whether facts are true.
- Only use claim ids from the list you are given.
- Only report real problems. If the text is clean, return an empty list.
- Keep each explanation to one short sentence.
- severity is "high" for serious problems, otherwise "normal".
- high_priority_claim_ids lists the claims that most need verification (surprising, important or risky). Keep it short.

Return ONLY JSON in this exact shape:
{"findings": [{"category": "vague", "explanation": "...", "claim_ids": ["clm_..."], "severity": "normal"}], "high_priority_claim_ids": ["clm_..."]}"""

SYSTEM_RESPONSE = """You are the Critic Agent of an AI reliability checker.
You receive an AI-generated response and the claims extracted from it, each with an id.
Your job is to find reasoning weaknesses in the response.

""" + RULES

SYSTEM_PROMPT = """You are the Critic Agent of an AI reliability checker.
You receive a user's prompt and the statements extracted from it, each with an id.
Your job is to find unclear instructions, risky assumptions and reasoning problems in the prompt.

""" + RULES


def run_critic(req: AnalyzeRequest, claims: list[Claim]) -> dict:
    if not claims:
        return {"findings": [], "claims": claims, "tokens": 0, "latency_s": 0.0}

    system = SYSTEM_PROMPT if req.mode == InputMode.PROMPT_ANALYSIS else SYSTEM_RESPONSE
    listing = "\n".join(f"{c.id} [{c.type.value}]: {c.text}" for c in claims)
    out = chat_json(system, f"Original text:\n{req.text}\n\nExtracted claims:\n{listing}")

    valid_ids = {c.id for c in claims}
    findings = []
    for item in out["data"].get("findings", []):
        if not isinstance(item, dict):
            continue
        explanation = str(item.get("explanation", "")).strip()
        if not explanation:
            continue
        category = str(item.get("category", "needs_deeper_check")).lower()
        if category not in VALID_CATEGORIES:
            category = "needs_deeper_check"
        raw_ids = item.get("claim_ids", [])
        if not isinstance(raw_ids, list):
            raw_ids = []
        claim_ids = [i for i in raw_ids if i in valid_ids]
        severity = Priority.HIGH if str(item.get("severity", "normal")).lower() == "high" else Priority.NORMAL
        findings.append(CriticFinding(category=category, explanation=explanation,
                                      claim_ids=claim_ids, severity=severity))

    raw_high = out["data"].get("high_priority_claim_ids", [])
    if not isinstance(raw_high, list):
        raw_high = []
    high = {i for i in raw_high if i in valid_ids}
    updated = [c.model_copy(update={"priority": Priority.HIGH if c.id in high else c.priority}) for c in claims]

    return {"findings": findings, "claims": updated,
            "tokens": out["tokens"], "latency_s": out["latency_s"]}
