import os
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:8]}"


def max_text_chars() -> int:
    try:
        return max(1, int(os.getenv("MAX_TEXT_CHARS", "4000")))
    except ValueError:
        return 4000


def require_text(value: str) -> str:
    """Reject empty, whitespace-only or overly long text. The text itself is returned unchanged."""
    if not value.strip():
        raise ValueError("text must not be empty")
    limit = max_text_chars()
    if len(value) > limit:
        raise ValueError(f"text is too long ({len(value)} characters); the limit is {limit}")
    return value


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class InputMode(str, Enum):
    PROMPT_ANALYSIS = "prompt_analysis"
    RESPONSE_VERIFICATION = "response_verification"


class ClaimType(str, Enum):
    FACTUAL = "factual"
    OPINION = "opinion"
    INSTRUCTION = "instruction"
    PREDICTION = "prediction"


class Priority(str, Enum):
    HIGH = "high"
    NORMAL = "normal"


class VerdictLabel(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONFLICTING = "conflicting"
    UNVERIFIABLE = "unverifiable"


class HallucinationType(str, Enum):
    FABRICATED_FACT = "fabricated_fact"
    OUTDATED_INFORMATION = "outdated_information"
    UNSUPPORTED_INFERENCE = "unsupported_inference"
    CONTRADICTED_BY_EVIDENCE = "contradicted_by_evidence"


class ConfidenceLabel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class AnalyzeRequest(BaseModel):
    mode: InputMode
    text: str
    prompt: Optional[str] = None
    project: Optional[str] = None
    model_name: Optional[str] = None

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        return require_text(v)


class Claim(BaseModel):
    id: str = Field(default_factory=lambda: new_id("clm"))
    text: str
    source_sentence: Optional[str] = None   # NEW (1): original sentence, for highlighting
    type: ClaimType = ClaimType.FACTUAL
    priority: Priority = Priority.NORMAL
    checkable: bool = True


class CriticFinding(BaseModel):
    category: str
    explanation: str
    claim_ids: list[str] = []
    severity: Priority = Priority.NORMAL


class Evidence(BaseModel):
    id: str = Field(default_factory=lambda: new_id("evd"))
    claim_id: str
    title: str
    url: str
    domain: str
    snippet: str
    published_date: Optional[str] = None    # NEW (5): for recency / outdated check
    retrieved_at: datetime = Field(default_factory=utc_now)
    quality: Optional[float] = None
    extraction: Optional[str] = None        # "page" = scraped from the website, "snippet" = search-result text


class JudgeResult(BaseModel):
    judge_name: str
    verdict: VerdictLabel
    confidence: float = 0.5


class Verdict(BaseModel):
    claim_id: str
    verdict: VerdictLabel
    hallucination_type: Optional[HallucinationType] = None
    rationale: str = ""
    uncertainty_notes: str = ""             # NEW (2): required by PDF section 8
    evidence_ids: list[str] = []
    judge_results: list[JudgeResult] = []
    judges_agree: bool = True


class ScoreComponent(BaseModel):            # NEW (3): whole class is new
    claim_id: str
    value: float                            # 1.0, 0.5 or 0.0
    weight: int                             # 1 or 2


class ScoreReport(BaseModel):
    credibility: float
    coverage: float
    confidence: ConfidenceLabel
    components: list[ScoreComponent] = []   # NEW (3): so score can be recomputed
    formula_version: str = "1.0"


class RunMetrics(BaseModel):
    agent_latency_s: dict[str, float] = {}
    tokens: int = 0
    cost_usd: float = 0.0
    errors: list[str] = []


class Report(BaseModel):
    run_id: str = Field(default_factory=lambda: new_id("run"))
    created_at: datetime = Field(default_factory=utc_now)
    mode: InputMode
    input_text: str
    prompt: Optional[str] = None            # NEW (4)
    project: Optional[str] = None           # NEW (4)
    model_name: Optional[str] = None        # NEW (4)
    claims: list[Claim] = []
    critic_findings: list[CriticFinding] = []
    evidence: list[Evidence] = []
    verdicts: list[Verdict] = []
    score: Optional[ScoreReport] = None
    metrics: RunMetrics = Field(default_factory=RunMetrics) 