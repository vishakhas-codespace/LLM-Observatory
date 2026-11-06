from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:8]}"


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
    text: str                          # the response, or the prompt in prompt mode
    prompt: Optional[str] = None       # original prompt, if available
    project: Optional[str] = None      # set by the SDK
    model_name: Optional[str] = None   # which LLM produced the answer


class Claim(BaseModel):
    id: str = Field(default_factory=lambda: new_id("clm"))
    text: str
    type: ClaimType = ClaimType.FACTUAL
    priority: Priority = Priority.NORMAL
    checkable: bool = True


class CriticFinding(BaseModel):
    category: str                      # e.g. vague, absolute, contradiction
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
    retrieved_at: datetime = Field(default_factory=utc_now)
    quality: Optional[float] = None    # 0 to 1 source-quality signal


class JudgeResult(BaseModel):
    judge_name: str                    # which model gave this verdict
    verdict: VerdictLabel
    confidence: float = 0.5


class Verdict(BaseModel):
    claim_id: str
    verdict: VerdictLabel
    hallucination_type: Optional[HallucinationType] = None
    rationale: str = ""
    evidence_ids: list[str] = []
    judge_results: list[JudgeResult] = []
    judges_agree: bool = True


class ScoreReport(BaseModel):
    credibility: float                 # 0 to 100
    coverage: float                    # 0 to 1
    confidence: ConfidenceLabel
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
    claims: list[Claim] = []
    critic_findings: list[CriticFinding] = []
    evidence: list[Evidence] = []
    verdicts: list[Verdict] = []
    score: Optional[ScoreReport] = None
    metrics: RunMetrics = Field(default_factory=RunMetrics)