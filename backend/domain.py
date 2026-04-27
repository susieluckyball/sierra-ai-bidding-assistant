"""Domain types for the autobidding diagnostic assistant.

Single source of truth for shapes shared across storage, anomaly detector,
diagnostic engine, agent, and API layers. Keep dependency-free — no I/O,
no LLM, no FastAPI imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


# =============================================================================
# Enums
# =============================================================================


class BidStrategy(Enum):
    MAX_CONVERSIONS = "max_conversions"
    TARGET_CPA = "target_cpa"
    TARGET_ROAS = "target_roas"
    MANUAL_CPC = "manual_cpc"


class CampaignStatus(Enum):
    LEARNING = "learning"
    ACTIVE = "active"
    BUDGET_LIMITED = "budget_limited"
    PAUSED = "paused"


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Mode(Enum):
    DEMO = "demo"
    DEBUG = "debug"


# Model selection lives in domain so agent + anywhere else import from one place.
MODEL_BY_MODE: dict[Mode, str] = {
    Mode.DEMO: "claude-sonnet-4-6",
    Mode.DEBUG: "claude-haiku-4-5-20251001",
}


# =============================================================================
# Campaign-side types — populated by storage
# =============================================================================


@dataclass
class Campaign:
    id: str
    name: str
    advertiser_id: str
    goal: str
    bid_strategy: BidStrategy
    target_cpa: float | None
    daily_budget: float
    status: CampaignStatus
    conversion_event: str
    days_running: int
    # Optional — only populated for target_roas strategies. Default keeps
    # existing fixtures + seed code compatible.
    target_roas: float | None = None
    attribution_window_days: int = 7


@dataclass
class CampaignMetrics:
    """Rolled-up metrics over a window. cpa/cvr/roas are None when their
    denominators are zero (conversions / clicks / spend respectively)."""

    campaign_id: str
    window_hours: int
    spend: float
    conversions: int
    cpa: float | None                # spend / conversions
    impressions: int
    clicks: int
    ctr: float
    cvr: float | None
    win_rate: float
    delivery_shape: list[float]
    timestamp: datetime
    # ROAS-side fields default to neutral so existing fixtures don't need
    # updating; populated by the row→dataclass converter from DB rows.
    conversion_value: float = 0.0
    roas: float | None = None

    @property
    def window_days(self) -> float:
        return self.window_hours / 24.0


@dataclass
class CampaignChange:
    """An advertiser-side change. Recent changes often explain symptoms."""

    campaign_id: str
    timestamp: datetime
    field_changed: str
    old_value: str
    new_value: str


# =============================================================================
# Detector + engine output
# =============================================================================


@dataclass
class Anomaly:
    """Output of AnomalyDetector. Cheap, threshold-based."""

    campaign_id: str
    kind: str  # "cpa_spike", "conversions_dropped", "win_rate_drop"
    severity: Severity
    metric_name: str
    current_value: float
    baseline_value: float
    deviation_pct: float
    description: str


@dataclass
class Evidence:
    description: str
    data_points: dict


@dataclass
class SuggestedFix:
    """Concrete action proposed by a hypothesis."""

    action: str
    params: dict
    rationale: str
    risk_level: Severity
    requires_human: bool
    expected_outcome: str | None = None


@dataclass
class Hypothesis:
    """A possible explanation produced by a Rule."""

    name: str
    summary: str
    confidence: float  # 0.0–1.0
    evidence: list[Evidence]
    suggested_fix: SuggestedFix | None


# Confidence below this on every hypothesis means the engine escalates.
ESCALATION_THRESHOLD: float = 0.6


@dataclass
class DiagnosisReport:
    """Output of DiagnosticEngine."""

    campaign_id: str
    triggering_anomalies: list[Anomaly]
    hypotheses: list[Hypothesis]  # ranked, highest confidence first
    overall_confidence: float
    should_escalate: bool


@dataclass
class CampaignSnapshot:
    """The artifact pushed to the advertiser. Renders as a card in the UI."""

    snapshot_id: str
    campaign_id: str
    campaign_name: str
    timestamp: datetime
    headline_metrics: dict
    anomalies: list[Anomaly]
    diagnosis: DiagnosisReport | None
    escalation_available: bool


@dataclass
class EscalationPayload:
    """Structured handoff to a human. Machine-readable, not a chat message."""

    campaign_id: str
    timestamp: datetime
    symptoms: list[Anomaly]
    hypotheses_considered: list[Hypothesis]
    hypotheses_ruled_out: list[Hypothesis]
    suggested_next_steps: list[str]
    full_trajectory_id: str


# =============================================================================
# Run config
# =============================================================================


@dataclass
class RunConfig:
    mode: Mode = Mode.DEBUG
    db_path: str = "bidding.db"

    @property
    def model(self) -> str:
        return MODEL_BY_MODE[self.mode]
