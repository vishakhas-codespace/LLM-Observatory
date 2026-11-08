from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.graph.workflow import build_graph
from app.schemas.models import AnalyzeRequest, Report
from app.services import storage


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    yield


app = FastAPI(title="LLM Observatory", lifespan=lifespan)
graph = build_graph()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=Report)
def analyze(req: AnalyzeRequest):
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
    )
    storage.save_report(report, project=req.project)
    return report


@app.get("/results/{run_id}", response_model=Report)
def get_result(run_id: str):
    report = storage.get_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return report


@app.get("/runs")
def list_runs(limit: int = 50):
    return storage.list_runs(limit)
