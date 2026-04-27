"""FastAPI app: 4 endpoints from the brief + a campaigns lister + a trajectory
replay endpoint, all wired against the engine, agent, and shared state.

Endpoints:
  GET  /campaigns                     for the left rail
  POST /scan                          run detector + engine, push snapshots
  POST /chat                          SSE-streamed agent reply
  POST /escalate                      return EscalationPayload for a campaign
  POST /reset                         re-seed DB + clear in-memory state
  GET  /trajectory/{trajectory_id}    replay full event list for a chat run

The agent suggests fixes via the diagnosis but never applies them — the
advertiser is the one who changes campaign config in their own console.

Shared state (initialized at startup, threaded into per-request Tools):
  - sqlite connection
  - DiagnosticEngine + AnomalyDetector
  - recent_reports     campaign_id  -> last DiagnosisReport
  - snapshot_store     snapshot_id  -> CampaignSnapshot
  - trajectory_logger  trajectory_id -> [EventTrace]

Static files: frontend/ is served at /.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.agent import Agent
from backend.detector import AnomalyDetector
from backend.domain import (
    Anomaly,
    CampaignSnapshot,
    DiagnosisReport,
    Mode,
    RunConfig,
)
from backend.engine import DiagnosticEngine, default_rules
from backend.storage import db
from backend.storage.seed import seed
from backend.tools import Tools, to_dict
from backend.trajectory import TrajectoryLogger


DB_PATH = os.environ.get("BIDDING_DB", "bidding.db")
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
DEFAULT_MODE = Mode(os.environ.get("BIDDING_MODE", Mode.DEBUG.value))


# ---------------------------------------------------------------------------
# Lifespan: open DB, seed if missing, build engine + state
# ---------------------------------------------------------------------------


class AppState:
    def __init__(self) -> None:
        self.conn = None  # type: ignore[assignment]
        self.engine: DiagnosticEngine | None = None
        self.scan_detector: AnomalyDetector | None = None
        self.recent_reports: dict[str, DiagnosisReport] = {}
        self.snapshot_store: dict[str, CampaignSnapshot] = {}
        self.trajectory_logger = TrajectoryLogger()
        self.config = RunConfig(mode=DEFAULT_MODE, db_path=DB_PATH)


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(DB_PATH):
        seed(DB_PATH, fresh=True)
    state.conn = db.connect(DB_PATH)
    state.engine = DiagnosticEngine(default_rules())
    state.scan_detector = AnomalyDetector()
    yield
    state.conn.close()


app = FastAPI(title="Sierra Bidding Assistant", lifespan=lifespan)

# Loose CORS for local dev. Frontend is served from same origin in prod use.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class ScanRequest(BaseModel):
    campaign_ids: list[str] | None = None
    reset_dedup: bool = True   # demo convenience: each click of "Run Scan" re-evaluates


class ChatMessage(BaseModel):
    role: str        # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    snapshot_id: str
    message: str
    history: list[ChatMessage] = []


class EscalateRequest(BaseModel):
    campaign_id: str
    reason: str
    trajectory_id: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _new_tools(trajectory_id: str | None = None) -> Tools:
    return Tools(
        conn=state.conn,
        engine=state.engine,
        detector=AnomalyDetector(),    # tool-side detector: no dedup; never shared
        recent_reports=state.recent_reports,
        trajectory_logger=state.trajectory_logger,
        trajectory_id=trajectory_id,
    )


def _headline_metrics(campaign, latest, baseline) -> dict[str, Any]:
    out: dict[str, Any] = {
        "spend_24h": round(latest.spend, 2),
        "conversions_24h": latest.conversions,
        "cpa": round(latest.cpa, 2) if latest.cpa is not None else None,
        "win_rate": round(latest.win_rate, 3),
        "baseline_cpa": round(baseline.cpa, 2) if baseline.cpa else None,
        "baseline_win_rate": round(baseline.win_rate, 3),
    }
    if campaign.target_cpa and latest.cpa is not None:
        out["target_cpa"] = campaign.target_cpa
        out["vs_target_pct"] = round((latest.cpa / campaign.target_cpa - 1.0) * 100.0, 1)
    return out


def _build_snapshot_context(snapshot: CampaignSnapshot) -> dict[str, Any]:
    """Headline-only context. The full diagnosis is intentionally NOT inlined —
    the agent must call run_diagnostic to fetch it. That keeps the engine's
    output as the single source of truth and gives every conversation a real
    tool-call trajectory the user can inspect."""
    return {
        "snapshot_id": snapshot.snapshot_id,
        "campaign_id": snapshot.campaign_id,
        "campaign_name": snapshot.campaign_name,
        "headline_metrics": snapshot.headline_metrics,
        "anomaly_kinds": [a.kind for a in snapshot.anomalies],
        "anomaly_count": len(snapshot.anomalies),
        "should_escalate": bool(snapshot.diagnosis and snapshot.diagnosis.should_escalate),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/campaigns")
def list_campaigns() -> dict[str, Any]:
    rows = db.list_campaigns(state.conn)
    return {"campaigns": [to_dict(c) for c in rows]}


@app.post("/reset")
def reset() -> dict[str, Any]:
    """Reset to a clean demo state: re-seed the DB and clear all in-memory caches.

    Wipes the actions audit log, recent_reports cache, snapshot_store, dedup
    state, and trajectory logger. The frontend should also clear its local
    chat / trajectory state — see the Reset button handler in app.js."""
    state.conn.close()
    seed(DB_PATH, fresh=True)
    state.conn = db.connect(DB_PATH)
    state.recent_reports.clear()
    state.snapshot_store.clear()
    state.trajectory_logger = TrajectoryLogger()
    state.scan_detector = AnomalyDetector()
    return {"status": "reset", "db_path": DB_PATH}


@app.post("/scan")
def scan(req: ScanRequest) -> dict[str, Any]:
    if req.reset_dedup:
        state.scan_detector.reset_dedup()

    snapshots: list[dict[str, Any]] = []
    candidates = (
        [db.get_campaign(state.conn, cid) for cid in req.campaign_ids]
        if req.campaign_ids
        else db.list_campaigns(state.conn)
    )

    for c in candidates:
        if c is None:
            continue
        latest = db.get_latest_metrics(state.conn, c.id)
        baseline = db.get_baseline_metrics(state.conn, c.id)
        if latest is None or baseline is None:
            continue
        changes = db.get_recent_changes(state.conn, c.id)

        anomalies: list[Anomaly] = state.scan_detector.scan(c, latest, baseline)
        diagnosis = None
        if anomalies:
            diagnosis = state.engine.diagnose(c, latest, changes, anomalies)
            state.recent_reports[c.id] = diagnosis

        snapshot = CampaignSnapshot(
            snapshot_id=uuid4().hex[:12],
            campaign_id=c.id,
            campaign_name=c.name,
            timestamp=datetime.now(timezone.utc),
            headline_metrics=_headline_metrics(c, latest, baseline),
            anomalies=anomalies,
            diagnosis=diagnosis,
            escalation_available=bool(diagnosis and diagnosis.should_escalate),
        )
        state.snapshot_store[snapshot.snapshot_id] = snapshot
        snapshots.append(to_dict(snapshot))

    return {"snapshots": snapshots}


@app.post("/chat")
async def chat(req: ChatRequest):
    snapshot = state.snapshot_store.get(req.snapshot_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"unknown snapshot_id {req.snapshot_id!r}")

    trajectory_id = state.trajectory_logger.new_trajectory()
    tools = _new_tools(trajectory_id=trajectory_id)
    agent = Agent(state.config, tools)
    snapshot_ctx = _build_snapshot_context(snapshot)
    history = [{"role": m.role, "content": m.content} for m in req.history]

    async def event_stream():
        # First line: hand back the trajectory_id so the frontend can wire
        # apply/escalate calls + reload the trajectory panel later.
        yield f"data: {json.dumps({'type': 'meta', 'trajectory_id': trajectory_id})}\n\n"
        try:
            async for event in agent.run_turn(
                req.message,
                history=history,
                snapshot_context=snapshot_ctx,
            ):
                yield f"data: {json.dumps(event.to_dict(), default=str)}\n\n"
        except Exception as exc:
            err = {"type": "error", "summary": f"{type(exc).__name__}: {exc}"}
            yield f"data: {json.dumps(err)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/escalate")
def escalate(req: EscalateRequest) -> dict[str, Any]:
    tools = _new_tools(trajectory_id=req.trajectory_id)
    return tools.handle(
        "escalate",
        {"campaign_id": req.campaign_id, "reason": req.reason},
    )


@app.get("/trajectory/{trajectory_id}")
def get_trajectory(trajectory_id: str) -> dict[str, Any]:
    events = state.trajectory_logger.get(trajectory_id)
    if not events:
        raise HTTPException(status_code=404, detail=f"unknown trajectory {trajectory_id!r}")
    return {"trajectory_id": trajectory_id, "events": [e.to_dict() for e in events]}


# ---------------------------------------------------------------------------
# Static frontend (mounted last so it doesn't shadow API routes)
# ---------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
