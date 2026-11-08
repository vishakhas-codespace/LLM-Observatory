from app.schemas.models import AnalyzeRequest, Claim, ClaimType, InputMode
from app.services.llm import chat_json

SYSTEM_RESPONSE = """You are the Understanding Agent of an AI reliability checker.
Read an AI-generated response and break it into atomic claims.

Rules:
- Each claim is ONE idea, short, and understandable on its own. Replace pronouns such as "it" or "he" with the real name.
- Keep the original meaning. Do not add facts. Do not correct mistakes.
- Classify each claim as exactly one of: factual, opinion, instruction, prediction.
- "checkable" is true only for factual claims that could be verified with evidence.
- "source_sentence" is the sentence from the original text that the claim came from, copied word for word.
- Skip greetings and filler.

Return ONLY JSON in this exact shape:
{"claims": [{"text": "...", "source_sentence": "...", "type": "factual", "checkable": true}]}"""

SYSTEM_PROMPT = """You are the Understanding Agent of an AI reliability checker.
Read a user's prompt. List the factual premises the prompt assumes to be true, and classify any other statements in it.

Rules:
- Each item is ONE idea, short, and understandable on its own.
- Factual premises (things the prompt states as true) are type "factual" and checkable.
- Questions and requests are type "instruction" and not checkable.
- Do not add facts and do not correct mistakes.
- Classify each item as exactly one of: factual, opinion, instruction, prediction.
- "source_sentence" is the sentence from the original text that the item came from, copied word for word.

Return ONLY JSON in this exact shape:
{"claims": [{"text": "...", "source_sentence": "...", "type": "factual", "checkable": true}]}"""

VALID_TYPES = {t.value for t in ClaimType}


def run_understanding(req: AnalyzeRequest) -> dict:
    system = SYSTEM_PROMPT if req.mode == InputMode.PROMPT_ANALYSIS else SYSTEM_RESPONSE
    out = chat_json(system, "Text to analyse:\n" + req.text)

    claims = []
    for item in out["data"].get("claims", []):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        ctype = str(item.get("type", "factual")).lower()
        if ctype not in VALID_TYPES:
            ctype = "factual"
        ctype = ClaimType(ctype)
        checkable = bool(item.get("checkable", True)) and ctype == ClaimType.FACTUAL
        source = str(item.get("source_sentence", "")).strip()
        if source and source not in req.text:
            source = ""  # the model changed the wording, so do not trust it
        claims.append(Claim(text=text, type=ctype, checkable=checkable,
                            source_sentence=source or None))

    return {"claims": claims, "tokens": out["tokens"], "latency_s": out["latency_s"]}
