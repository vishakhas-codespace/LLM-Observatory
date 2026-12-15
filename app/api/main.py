import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import hmac

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from app.graph.workflow import build_graph
from app.schemas.models import AnalyzeRequest, InputMode, Report, RunMetrics, new_id, require_text
from app.services import storage
from app.services.rate_limit import client_id, is_local, limiter
from app.services.ui_adapter import parse_ui_mode, to_ui_result


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    yield


logger = logging.getLogger("observatory.api")

app = FastAPI(title="LLM Observatory", lifespan=lifespan)
graph = build_graph()


def build_metrics(raw: dict, total_s: float) -> RunMetrics:
    rate = float(os.getenv("COST_PER_1M_TOKENS", "0") or 0)
    tokens = sum(v.get("tokens", 0) for v in raw.values())
    latency = {k: v.get("latency_s", 0.0) for k, v in raw.items()}
    latency["total"] = round(total_s, 3)
    return RunMetrics(agent_latency_s=latency, tokens=tokens,
                      cost_usd=round(tokens * rate / 1_000_000, 6))


def limit_analyses(request: Request) -> None:
    """Per-visitor and whole-site limits on analyses (each one costs LLM and search quota)."""
    forwarded = request.headers.get("x-forwarded-for")
    true_ip = request.headers.get("true-client-ip")
    peer = request.client.host if request.client else None
    if is_local(forwarded, peer, true_ip):
        return
    refused = limiter.check(client_id(forwarded, peer, true_ip))
    if refused:
        message, retry_after = refused
        raise HTTPException(status_code=429, detail=message, headers={"Retry-After": str(retry_after)})


def require_admin(request: Request, x_admin_key: Optional[str] = Header(default=None)) -> None:
    """Run history holds other people's text: only localhost or the ADMIN_KEY holder may list it."""
    forwarded = request.headers.get("x-forwarded-for")
    if is_local(forwarded, request.client.host if request.client else None, request.headers.get("true-client-ip")):
        return
    expected = os.getenv("ADMIN_KEY", "").strip()
    if not expected or not x_admin_key or not hmac.compare_digest(x_admin_key.strip(), expected):
        raise HTTPException(status_code=403, detail="Run history is private.")


LANDING_PAGE = Path(__file__).resolve().parents[2] / "frontend" / "landing" / "index.html"


@app.get("/", include_in_schema=False)
def landing_page():
    """The landing page + live frontend. It calls POST /analyze on this same server."""
    if not LANDING_PAGE.is_file():
        raise HTTPException(status_code=404, detail="Landing page not found")
    return FileResponse(LANDING_PAGE, media_type="text/html")


@app.get("/health")
def health():
    """Liveness plus the active retrieval and judge set-up. Never includes key values."""
    from app.agents.verification import JUDGES
    from app.services import page_scraper
    from app.services.search_providers import WEB_PROVIDERS

    names = [n.strip().lower() for n in os.getenv("SEARCH_PROVIDER", "wikipedia").split(",") if n.strip()]
    key_set = bool(os.getenv("SEARCH_API_KEY", "").strip())
    active = [n for n in names if n == "wikipedia" or (n in WEB_PROVIDERS and key_set)] or ["wikipedia"]
    return {
        "status": "ok",
        "search_providers": active,
        "web_search_key_set": key_set,
        "scraping": page_scraper.scraping_enabled() and any(n in WEB_PROVIDERS for n in active),
        "judges": [model for _, model in JUDGES],
        "llm_key_set": bool(os.getenv("GROQ_API_KEY", "").strip()),
    }


def run_pipeline(req: AnalyzeRequest, run_id: Optional[str] = None) -> Report:
    start = time.time()
    result = graph.invoke({"request": req})
    report = Report(
        run_id=run_id or new_id("run"),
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


@app.post("/analyze", response_model=Report, dependencies=[Depends(limit_analyses)])
def analyze(req: AnalyzeRequest):
    return run_pipeline(req)


class UIAnalyzeRequest(BaseModel):
    text: str = Field(min_length=1)
    mode: str = "Verify AI Response"

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        return require_text(v)


class IngestRequest(BaseModel):
    """What the @observe SDK sends: an AI answer, plus optional context."""
    response: str = Field(min_length=1)
    prompt: Optional[str] = None
    project: Optional[str] = None
    model_name: Optional[str] = None

    @field_validator("response")
    @classmethod
    def response_not_blank(cls, v: str) -> str:
        return require_text(v)


class IngestAccepted(BaseModel):
    run_id: str
    status: str = "accepted"


def run_ingest_in_background(req: AnalyzeRequest, run_id: str) -> None:
    """Runs after the response is sent. A failure is logged and never reaches the caller."""
    try:
        run_pipeline(req, run_id=run_id)
    except Exception:  # noqa: BLE001
        logger.exception("Ingest run %s failed", run_id)


@app.post("/ingest", status_code=202, response_model=IngestAccepted, dependencies=[Depends(limit_analyses)])
def ingest(req: IngestRequest, background_tasks: BackgroundTasks):
    """Accept an answer from a connected app and verify it in the background.

    Returns a run_id immediately. Read the report later from GET /results/{run_id}
    (it returns 404 until the run has finished).
    """
    run_id = new_id("run")
    analyze_req = AnalyzeRequest(
        mode=InputMode.RESPONSE_VERIFICATION,
        text=req.response,
        prompt=req.prompt,
        project=req.project,
        model_name=req.model_name,
    )
    background_tasks.add_task(run_ingest_in_background, analyze_req, run_id)
    return IngestAccepted(run_id=run_id)


@app.post("/ui/analyze", dependencies=[Depends(limit_analyses)])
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


@app.get("/runs", dependencies=[Depends(require_admin)])
def list_runs(limit: int = 50):
    return storage.list_runs(limit)
