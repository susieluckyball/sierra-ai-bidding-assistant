"""SQLite storage layer.

Tables:
  campaigns             one row per campaign (config)
  metrics_snapshots     rolled-up windows; we use two rows per campaign in
                        the demo: (window_hours=24) = current, (window_hours=168) = baseline.
                        In production this would be one row per hour and the
                        engine would aggregate; for the demo, pre-rolled is enough.
  recent_changes        advertiser-side changes (creative, bid, audience, …)
  actions               audit log: every escalation (and any future writes)

Derived metrics (CPA, CTR, CVR) are computed in the row→dataclass converters,
never stored. That way they can never disagree with their inputs.

All accessors take an open `sqlite3.Connection`; `connect(path)` is the only
function that opens a file.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any

from backend.domain import (
    BidStrategy,
    Campaign,
    CampaignChange,
    CampaignMetrics,
    CampaignStatus,
)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS campaigns (
    id                       TEXT PRIMARY KEY,
    name                     TEXT NOT NULL,
    advertiser_id            TEXT NOT NULL,
    goal                     TEXT NOT NULL,
    bid_strategy             TEXT NOT NULL,
    target_cpa               REAL,
    target_roas              REAL,
    daily_budget             REAL NOT NULL,
    status                   TEXT NOT NULL,
    conversion_event         TEXT NOT NULL,
    days_running             INTEGER NOT NULL,
    attribution_window_days  INTEGER NOT NULL DEFAULT 7
);

CREATE TABLE IF NOT EXISTS metrics_snapshots (
    campaign_id        TEXT NOT NULL,
    window_hours       INTEGER NOT NULL,
    spend              REAL NOT NULL,
    conversions        INTEGER NOT NULL,
    conversion_value   REAL NOT NULL DEFAULT 0,
    impressions        INTEGER NOT NULL,
    clicks             INTEGER NOT NULL,
    win_rate           REAL NOT NULL,
    delivery_shape     TEXT NOT NULL,  -- json list[float]
    timestamp          TEXT NOT NULL,
    PRIMARY KEY (campaign_id, window_hours),
    FOREIGN KEY (campaign_id) REFERENCES campaigns(id)
);

CREATE TABLE IF NOT EXISTS recent_changes (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id        TEXT NOT NULL,
    timestamp          TEXT NOT NULL,
    field_changed      TEXT NOT NULL,
    old_value          TEXT NOT NULL,
    new_value          TEXT NOT NULL,
    FOREIGN KEY (campaign_id) REFERENCES campaigns(id)
);

CREATE TABLE IF NOT EXISTS actions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id        TEXT,
    kind               TEXT NOT NULL,    -- "escalate" (extensible)
    status             TEXT NOT NULL,    -- "simulated", "rejected_policy"
    payload            TEXT NOT NULL,    -- json
    timestamp          TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


def connect(path: str) -> sqlite3.Connection:
    # check_same_thread=False: FastAPI dispatches sync handlers across a
    # thread pool. Our writes are serialized (one DB, low traffic in demo),
    # and SQLite has its own internal lock, so cross-thread use is safe.
    conn = sqlite3.connect(
        path, detect_types=sqlite3.PARSE_DECLTYPES, check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


# ---------------------------------------------------------------------------
# Row → dataclass converters (compute derived metrics here, not in storage)
# ---------------------------------------------------------------------------


def _row_to_campaign(row: sqlite3.Row) -> Campaign:
    keys = row.keys()
    return Campaign(
        id=row["id"],
        name=row["name"],
        advertiser_id=row["advertiser_id"],
        goal=row["goal"],
        bid_strategy=BidStrategy(row["bid_strategy"]),
        target_cpa=row["target_cpa"],
        target_roas=row["target_roas"] if "target_roas" in keys else None,
        daily_budget=row["daily_budget"],
        status=CampaignStatus(row["status"]),
        conversion_event=row["conversion_event"],
        days_running=row["days_running"],
        attribution_window_days=(
            row["attribution_window_days"] if "attribution_window_days" in keys else 7
        ),
    )


def _row_to_metrics(row: sqlite3.Row) -> CampaignMetrics:
    spend = row["spend"]
    conversions = row["conversions"]
    conversion_value = row["conversion_value"] if "conversion_value" in row.keys() else 0.0
    impressions = row["impressions"]
    clicks = row["clicks"]
    cpa = (spend / conversions) if conversions > 0 else None
    roas = (conversion_value / spend) if spend > 0 and conversion_value > 0 else None
    ctr = (clicks / impressions) if impressions > 0 else 0.0
    cvr = (conversions / clicks) if clicks > 0 else None
    return CampaignMetrics(
        campaign_id=row["campaign_id"],
        window_hours=row["window_hours"],
        spend=spend,
        conversions=conversions,
        conversion_value=conversion_value,
        cpa=cpa,
        roas=roas,
        impressions=impressions,
        clicks=clicks,
        ctr=ctr,
        cvr=cvr,
        win_rate=row["win_rate"],
        delivery_shape=json.loads(row["delivery_shape"]),
        timestamp=datetime.fromisoformat(row["timestamp"]),
    )


def _row_to_change(row: sqlite3.Row) -> CampaignChange:
    return CampaignChange(
        campaign_id=row["campaign_id"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        field_changed=row["field_changed"],
        old_value=row["old_value"],
        new_value=row["new_value"],
    )


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def list_campaigns(conn: sqlite3.Connection) -> list[Campaign]:
    rows = conn.execute("SELECT * FROM campaigns ORDER BY id").fetchall()
    return [_row_to_campaign(r) for r in rows]


def get_campaign(conn: sqlite3.Connection, campaign_id: str) -> Campaign | None:
    row = conn.execute(
        "SELECT * FROM campaigns WHERE id = ?", (campaign_id,)
    ).fetchone()
    return _row_to_campaign(row) if row else None


def get_metrics(
    conn: sqlite3.Connection, campaign_id: str, window_hours: int
) -> CampaignMetrics | None:
    row = conn.execute(
        "SELECT * FROM metrics_snapshots WHERE campaign_id = ? AND window_hours = ?",
        (campaign_id, window_hours),
    ).fetchone()
    return _row_to_metrics(row) if row else None


def get_latest_metrics(
    conn: sqlite3.Connection, campaign_id: str
) -> CampaignMetrics | None:
    """Most recent rollup. Demo seed uses window_hours=24."""
    return get_metrics(conn, campaign_id, 24)


def get_baseline_metrics(
    conn: sqlite3.Connection, campaign_id: str
) -> CampaignMetrics | None:
    """7-day baseline rollup. Demo seed uses window_hours=168."""
    return get_metrics(conn, campaign_id, 168)


def get_recent_changes(
    conn: sqlite3.Connection, campaign_id: str
) -> list[CampaignChange]:
    rows = conn.execute(
        "SELECT * FROM recent_changes WHERE campaign_id = ? "
        "ORDER BY timestamp DESC",
        (campaign_id,),
    ).fetchall()
    return [_row_to_change(r) for r in rows]


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def upsert_campaign(conn: sqlite3.Connection, c: Campaign) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO campaigns
            (id, name, advertiser_id, goal, bid_strategy, target_cpa, target_roas,
             daily_budget, status, conversion_event, days_running, attribution_window_days)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            c.id,
            c.name,
            c.advertiser_id,
            c.goal,
            c.bid_strategy.value,
            c.target_cpa,
            c.target_roas,
            c.daily_budget,
            c.status.value,
            c.conversion_event,
            c.days_running,
            c.attribution_window_days,
        ),
    )


def upsert_metrics(conn: sqlite3.Connection, m: CampaignMetrics) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO metrics_snapshots
            (campaign_id, window_hours, spend, conversions, conversion_value,
             impressions, clicks, win_rate, delivery_shape, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            m.campaign_id,
            m.window_hours,
            m.spend,
            m.conversions,
            m.conversion_value,
            m.impressions,
            m.clicks,
            m.win_rate,
            json.dumps(m.delivery_shape),
            m.timestamp.isoformat(),
        ),
    )


def insert_change(conn: sqlite3.Connection, ch: CampaignChange) -> None:
    conn.execute(
        """
        INSERT INTO recent_changes
            (campaign_id, timestamp, field_changed, old_value, new_value)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            ch.campaign_id,
            ch.timestamp.isoformat(),
            ch.field_changed,
            ch.old_value,
            ch.new_value,
        ),
    )


def log_action(
    conn: sqlite3.Connection,
    *,
    campaign_id: str | None,
    kind: str,
    status: str,
    payload: dict[str, Any],
    timestamp: datetime,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO actions (campaign_id, kind, status, payload, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        (campaign_id, kind, status, json.dumps(payload, default=str), timestamp.isoformat()),
    )
    return cur.lastrowid
