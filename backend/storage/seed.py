"""Seed three demo campaigns into a fresh SQLite DB.

These three are load-bearing — they exercise each path through the engine:

  A. search_brand_calm           healthy → routine snapshot, no diagnosis
  B. display_acquisition_misbid  the meat → 2 hypotheses fire, suggested fix
  C. shopping_pixel_broken       escalation → 1 hyp at 0.5, should_escalate=True

If you change a campaign here, update tests/test_engine.py.

Run:
  python -m backend.storage.seed [--db-path bidding.db] [--fresh]
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone

from backend.storage import db
from backend.domain import (
    BidStrategy,
    Campaign,
    CampaignChange,
    CampaignMetrics,
    CampaignStatus,
)


_NOW = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _campaign_a() -> tuple[Campaign, list[CampaignMetrics], list[CampaignChange]]:
    """Healthy: TARGET_CPA, on-target metrics, no recent changes."""
    c = Campaign(
        id="search_brand_calm",
        name="Search · Brand · Calm",
        advertiser_id="adv_001",
        goal="Steady brand-search conversions at $30 CPA.",
        bid_strategy=BidStrategy.TARGET_CPA,
        target_cpa=30.0,
        daily_budget=300.0,
        status=CampaignStatus.ACTIVE,
        conversion_event="purchase",
        days_running=60,
    )
    baseline = CampaignMetrics(
        campaign_id=c.id,
        window_hours=168,
        spend=1400.0,
        conversions=50,
        cpa=None,            # derived on read
        impressions=42000,
        clicks=2100,
        ctr=0.0,
        cvr=None,
        win_rate=0.55,
        delivery_shape=_even_shape(),
        timestamp=_NOW - timedelta(hours=1),
    )
    current = CampaignMetrics(
        campaign_id=c.id,
        window_hours=24,
        spend=205.0,
        conversions=7,
        cpa=None,
        impressions=6100,
        clicks=302,
        ctr=0.0,
        cvr=None,
        win_rate=0.54,
        delivery_shape=_even_shape(),
        timestamp=_NOW,
    )
    return c, [baseline, current], []


def _campaign_b() -> tuple[Campaign, list[CampaignMetrics], list[CampaignChange]]:
    """The meat: MANUAL_CPC under a high-volume goal, win-rate collapsed,
    creative refreshed 36h ago. Should fire BidStrategyMismatch (high) and
    RecentChangeImpact (medium).
    """
    c = Campaign(
        id="display_acquisition_misbid",
        name="Display · New-Customer Acquisition",
        advertiser_id="adv_001",
        goal="Drive maximum new customer acquisitions across the display network.",
        bid_strategy=BidStrategy.MANUAL_CPC,
        target_cpa=None,
        daily_budget=500.0,
        status=CampaignStatus.ACTIVE,
        conversion_event="signup",
        days_running=14,
    )
    baseline = CampaignMetrics(
        campaign_id=c.id,
        window_hours=168,
        spend=1500.0,
        conversions=50,
        cpa=None,
        impressions=120_000,
        clicks=4800,
        ctr=0.0,
        cvr=None,
        win_rate=0.62,
        delivery_shape=_even_shape(),
        timestamp=_NOW - timedelta(hours=1),
    )
    current = CampaignMetrics(
        campaign_id=c.id,
        window_hours=24,
        spend=420.0,
        conversions=6,
        cpa=None,
        impressions=11_000,    # CTR drops noticeably with new creative
        clicks=240,
        ctr=0.0,
        cvr=None,
        win_rate=0.28,
        delivery_shape=_even_shape(),
        timestamp=_NOW,
    )
    changes = [
        CampaignChange(
            campaign_id=c.id,
            timestamp=_NOW - timedelta(hours=36),
            field_changed="creative",
            old_value="creative_v3",
            new_value="creative_v4_holiday",
        ),
    ]
    return c, [baseline, current], changes


def _campaign_c() -> tuple[Campaign, list[CampaignMetrics], list[CampaignChange]]:
    """Pixel-broken-shaped: conversions = 0, but spend / impressions / CTR
    track baseline. Only ConversionPixelLikelyBroken fires at 0.5; engine
    sets should_escalate = True.
    """
    c = Campaign(
        id="shopping_pixel_broken",
        name="Shopping · Core Catalog",
        advertiser_id="adv_002",
        goal="Hit $50 CPA across the core shopping catalog.",
        bid_strategy=BidStrategy.TARGET_CPA,
        target_cpa=50.0,
        daily_budget=250.0,
        status=CampaignStatus.ACTIVE,
        conversion_event="purchase",
        days_running=20,
    )
    # Daily baseline = spend 214, conv 4.3, impressions ~1700, clicks ~71.
    baseline = CampaignMetrics(
        campaign_id=c.id,
        window_hours=168,
        spend=1500.0,
        conversions=30,
        cpa=None,
        impressions=12_000,
        clicks=500,
        ctr=0.0,
        cvr=None,
        win_rate=0.50,
        delivery_shape=_even_shape(),
        timestamp=_NOW - timedelta(hours=1),
    )
    current = CampaignMetrics(
        campaign_id=c.id,
        window_hours=24,
        spend=205.0,
        conversions=0,           # the symptom
        cpa=None,
        impressions=1700,        # CTR matches baseline (~0.042)
        clicks=72,
        ctr=0.0,
        cvr=None,
        win_rate=0.49,
        delivery_shape=_even_shape(),
        timestamp=_NOW,
    )
    return c, [baseline, current], []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _even_shape() -> list[float]:
    """Healthy 24-bucket hourly delivery — slight midday lift, otherwise flat."""
    base = [0.9] * 24
    for h in range(8, 20):
        base[h] = 1.1
    return base


def _front_loaded_shape() -> list[float]:
    """Budget-constrained shape: spend exhausted by mid-afternoon."""
    shape = [1.5, 1.5, 1.5, 1.4, 1.3, 1.2, 1.0, 0.8, 0.5, 0.2, 0.1, 0.0] + [0.0] * 12
    return shape


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def seed(db_path: str = "bidding.db", *, fresh: bool = False) -> None:
    if fresh and os.path.exists(db_path):
        os.remove(db_path)

    conn = db.connect(db_path)
    try:
        for builder in (_campaign_a, _campaign_b, _campaign_c):
            campaign, metrics, changes = builder()
            db.upsert_campaign(conn, campaign)
            for m in metrics:
                db.upsert_metrics(conn, m)
            for ch in changes:
                db.insert_change(conn, ch)
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Seed the demo SQLite DB.")
    p.add_argument("--db-path", default="bidding.db")
    p.add_argument("--fresh", action="store_true", help="Delete and rebuild the DB.")
    args = p.parse_args()
    seed(args.db_path, fresh=args.fresh)
    print(f"seeded {args.db_path}")


if __name__ == "__main__":
    main()
