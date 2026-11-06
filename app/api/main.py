from fastapi import FastAPI

from app.graph.workflow import build_graph
from app.schemas.models import AnalyzeRequest, Report

app = FastAPI(title="LLM Observatory")
graph = build_graph()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=Report)
def analyze(req: AnalyzeRequest):
    result = graph.invoke({"request": req})
    return Report(
        mode=req.mode,
        input_text=req.text,
        claims=result.get("claims", []),
        critic_findings=result.get("critic_findings", []),
        evidence=result.get("evidence", []),
        verdicts=result.get("verdicts", []),
        score=result.get("score"),
    )
