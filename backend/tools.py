"""Tool definitions exposed to the agent.

Owns:
  - SCHEMAS: Anthropic-format tool schemas (class-level)
  - Tools: per-request wrapper holding the DB connection, engine, detector,
    a *shared* recent_reports cache, the trajectory logger, and the active
    trajectory_id

The Tools instance is constructed per /chat call (so trajectory_id is known)
but the underlying caches (`recent_reports`, the connection) are owned by the
FastAPI app and threaded in. That's how /scan can populate a diagnosis and a
later /chat or /escalate can ground its narrative on it.

Design note: the agent only DIAGNOSES and SUGGESTS — it does not apply fixes.
Each suggested_fix surfaces a `requires_human` flag the agent passes through
to the user as guidance. The advertiser is the only one who actually changes
campaign config, in their own console. That keeps blast radius tiny and the
demo's narrative honest: engine decides, LLM explains, human acts.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from backend.detector import AnomalyDetector
from backend.engine import DiagnosticEngine
from backend.storage import db
from backend.domain import (
    DiagnosisReport,
    EscalationPayload,
    Hypothesis,
)
from backend.trajectory import TrajectoryLogger


# ---------------------------------------------------------------------------
# Anthropic tool schemas
# ---------------------------------------------------------------------------

SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_campaign",
        "description": (
            "Fetch a campaign's configuration: goal, bid strategy, target_cpa, "
            "daily budget, status, days running, conversion event."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string"},
            },
            "required": ["campaign_id"],
        },
    },
    {
        "name": "get_campaign_metrics",
        "description": (
            "Fetch a rolled-up metrics window for a campaign. Use window_hours=24 "
            "for the latest day, or window_hours=168 for the 7-day baseline. "
            "Returns spend, conversions, CPA (derived), CTR, CVR, win rate, and "
            "hourly delivery shape."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string"},
                "window_hours": {
                    "type": "integer",
                    "description": "24 = current day, 168 = 7-day baseline. Defaults to 24.",
                },
            },
            "required": ["campaign_id"],
        },
    },
    {
        "name": "get_recent_changes",
        "description": (
            "List recent advertiser-side configuration changes (creative, bid, "
            "audience, attribution, etc.). Recent changes often explain symptoms."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string"},
            },
            "required": ["campaign_id"],
        },
    },
    {
        "name": "run_diagnostic",
        "description": (
            "Re-run the rule-based diagnostic engine on a campaign. Returns "
            "ranked hypotheses with evidence and a tagged suggested fix per "
            "hypothesis. Each suggested_fix has a requires_human flag — pass "
            "this through to the user as guidance; you never apply fixes "
            "yourself. Always call this before recommending a change."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string"},
            },
            "required": ["campaign_id"],
        },
    },
    {
        "name": "escalate",
        "description": (
            "Hand off to a human specialist. Builds a structured EscalationPayload "
            "(symptoms, hypotheses considered, hypotheses ruled out, full "
            "trajectory_id). Use when the engine's most recent diagnosis returned "
            "should_escalate=True, or when the request is outside the agent's scope."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["campaign_id", "reason"],
        },
    },
]


# ---------------------------------------------------------------------------
# Serializers — dataclass → JSON-safe dict
# ---------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(x) for x in obj]
    return obj


def to_dict(dc: Any) -> dict[str, Any]:
    """asdict + jsonable in one pass. Handles nested dataclasses (Anomaly,
    Hypothesis, Evidence, SuggestedFix, …)."""
    return _jsonable(asdict(dc))


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class Tools:
    """Per-request tool runtime. The shared state (`recent_reports`, the DB
    connection, the trajectory logger) is passed in so /scan, /chat, /apply,
    and /escalate all see the same world."""

    SCHEMAS = SCHEMAS

    def __init__(
        self,
        *,
        conn: sqlite3.Connection,
        engine: DiagnosticEngine,
        detector: AnomalyDetector,
        recent_reports: dict[str, DiagnosisReport],
        trajectory_logger: TrajectoryLogger,
        trajectory_id: str | None = None,
    ):
        self.conn = conn
        self.engine = engine
        self.detector = detector
        self.recent_reports = recent_reports
        self.trajectory_logger = trajectory_logger
        self.trajectory_id = trajectory_id

    # --------------------------------------------------------------- dispatch

    def handle(self, name: str, inp: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"_h_{name}", None)
        if handler is None:
            return {"error": f"unknown tool: {name}"}
        try:
            return handler(inp)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    # --------------------------------------------------------------- handlers

    def _h_get_campaign(self, inp: dict[str, Any]) -> dict[str, Any]:
        c = db.get_campaign(self.conn, inp["campaign_id"])
        if c is None:
            return {"error": f"campaign {inp['campaign_id']!r} not found"}
        return to_dict(c)

    def _h_get_campaign_metrics(self, inp: dict[str, Any]) -> dict[str, Any]:
        window = int(inp.get("window_hours", 24))
        m = db.get_metrics(self.conn, inp["campaign_id"], window)
        if m is None:
            return {
                "error": (
                    f"no metrics for {inp['campaign_id']!r} at window_hours={window} "
                    f"(try 24 or 168)"
                )
            }
        return to_dict(m)

    def _h_get_recent_changes(self, inp: dict[str, Any]) -> dict[str, Any]:
        changes = db.get_recent_changes(self.conn, inp["campaign_id"])
        return {
            "campaign_id": inp["campaign_id"],
            "changes": [to_dict(ch) for ch in changes],
        }

    def _h_run_diagnostic(self, inp: dict[str, Any]) -> dict[str, Any]:
        campaign_id = inp["campaign_id"]
        c = db.get_campaign(self.conn, campaign_id)
        if c is None:
            return {"error": f"campaign {campaign_id!r} not found"}
        latest = db.get_latest_metrics(self.conn, campaign_id)
        baseline = db.get_baseline_metrics(self.conn, campaign_id)
        if latest is None or baseline is None:
            return {"error": f"missing metrics rollups for {campaign_id!r}"}
        changes = db.get_recent_changes(self.conn, campaign_id)
        anomalies = self.detector.scan(c, latest, baseline, dedup=False)
        report = self.engine.diagnose(c, latest, changes, anomalies)
        self.recent_reports[campaign_id] = report
        return to_dict(report)

    def _h_escalate(self, inp: dict[str, Any]) -> dict[str, Any]:
        campaign_id = inp["campaign_id"]
        reason = inp["reason"]
        report = self.recent_reports.get(campaign_id)
        considered: list[Hypothesis] = report.hypotheses if report else []
        ruled_out = [h for h in considered if h.confidence < 0.5]
        symptoms = report.triggering_anomalies if report else []
        next_steps = self._next_steps(considered)

        payload = EscalationPayload(
            campaign_id=campaign_id,
            timestamp=datetime.now(timezone.utc),
            symptoms=symptoms,
            hypotheses_considered=considered,
            hypotheses_ruled_out=ruled_out,
            suggested_next_steps=next_steps,
            full_trajectory_id=self.trajectory_id or "",
        )
        action_id = db.log_action(
            self.conn,
            campaign_id=campaign_id,
            kind="escalate",
            status="simulated",
            payload={"reason": reason, "trajectory_id": self.trajectory_id},
            timestamp=datetime.now(timezone.utc),
        )
        self.conn.commit()
        return {
            "escalated": True,
            "action_id": action_id,
            "reason": reason,
            "payload": to_dict(payload),
        }

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _next_steps(hypotheses: list[Hypothesis]) -> list[str]:
        steps: list[str] = []
        for h in hypotheses:
            if h.suggested_fix is None:
                continue
            steps.append(
                f"[{h.name} · {h.confidence:.2f}] {h.suggested_fix.action}: "
                f"{h.suggested_fix.rationale}"
            )
        if not steps:
            steps.append("No playbook hypotheses fired with high confidence; manual investigation needed.")
        return steps
