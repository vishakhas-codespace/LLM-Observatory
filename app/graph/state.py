from typing import TypedDict

from app.schemas.models import (
    AnalyzeRequest, Claim, CriticFinding, Evidence, Verdict, ScoreReport,
)


class GraphState(TypedDict, total=False):
    request: AnalyzeRequest
    claims: list[Claim]
    critic_findings: list[CriticFinding]
    evidence: list[Evidence]
    verdicts: list[Verdict]
    score: ScoreReport
