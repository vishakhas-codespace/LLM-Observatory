import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.graph.workflow import build_graph
from app.schemas.models import AnalyzeRequest, Report, RunMetrics
from app.services import storage
from app.services.ui_adapter import parse_ui_mode, to_ui_result


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    yield


app = FastAPI(title="LLM Observatory", lifespan=lifespan)
graph = build_graph()


def build_metrics(raw: dict, total_s: float) -> RunMetrics:
    rate = float(os.getenv("COST_PER_1M_TOKENS", "0") or 0)
    tokens = sum(v.get("tokens", 0) for v in raw.values())
    latency = {k: v.get("latency_s", 0.0) for k, v in raw.items()}
    latency["total"] = round(total_s, 3)
    return RunMetrics(agent_latency_s=latency, tokens=tokens,
                      cost_usd=round(tokens * rate / 1_000_000, 6))


@app.get("/health")
def health():
    return {"status": "ok"}


def run_pipeline(req: AnalyzeRequest) -> Report:
    start = time.time()
    result = graph.invoke({"request": req})
    report = Report(
        mode=req.mode,
        input_text=req.text,
        prompt=req.prompt,
        project=req.project,
        model_name=req.model_name,
        claims=result.get("claims", []),
        critic_findings=result.get("critic_findings", []),
        evidence=result.get("evidence", []),
        verdicts=result.get("verdicts", []),
        score=result.get("score"),
        metrics=build_metrics(result.get("metrics", {}), time.time() - start),
    )
    storage.save_report(report, project=req.project)
    return report


@app.post("/analyze", response_model=Report)
def analyze(req: AnalyzeRequest):
    return run_pipeline(req)


class UIAnalyzeRequest(BaseModel):
    text: str = Field(min_length=1)
    mode: str = "Verify AI Response"


@app.post("/ui/analyze")
def ui_analyze(req: UIAnalyzeRequest):
    """Same pipeline as /analyze, but returns the simplified shape the Streamlit frontend reads."""
    report = run_pipeline(AnalyzeRequest(mode=parse_ui_mode(req.mode), text=req.text))
    return to_ui_result(report)


@app.get("/results/{run_id}", response_model=Report)
def get_result(run_id: str):
    report = storage.get_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return report


@app.get("/runs")
def list_runs(limit: int = 50):
    return storage.list_runs(limit)
