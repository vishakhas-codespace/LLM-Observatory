from typing import Annotated, TypedDict

from app.schemas.models import (
    AnalyzeRequest, Claim, CriticFinding, Evidence, Verdict, ScoreReport,
)


def merge_metrics(left, right):
    return {**(left or {}), **(right or {})}


class GraphState(TypedDict, total=False):
    request: AnalyzeRequest
    claims: list[Claim]
    critic_findings: list[CriticFinding]
    evidence: list[Evidence]
    verdicts: list[Verdict]
    score: ScoreReport
    metrics: Annotated[dict, merge_metrics]
