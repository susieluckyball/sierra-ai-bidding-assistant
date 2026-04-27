"""Engine + rule tests. No LLM, no DB.

These are the tests we'll show in code review: each rule is independently
exercised against hand-built fixtures, plus engine-level checks for ranking
and the escalation threshold.

Run:
  .venv/bin/pytest backend/tests/test_engine.py -v
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backend.detector import AnomalyDetector
from backend.domain import (
    Anomaly,
    BidStrategy,
    Campaign,
    CampaignChange,
    CampaignMetrics,
    CampaignStatus,
    Severity,
)
from backend.engine import (
    AttributionWindowChangeRule,
    BudgetExhaustedEarlyRule,
    BudgetThrottlingBidsRule,
    ConversionTrackingChangeRule,
    DiagnosticEngine,
    InventoryConstrainedRule,
    PerformanceWithinToleranceRule,
    RecentBidChangeReactionRule,
    StillInLearningPhaseRule,
    StrategyContractMismatchRule,
    TargetTooAggressiveRule,
    default_rules,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

NOW = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)


def make_campaign(
    *,
    id: str = "test_campaign",
    goal: str = "Hit a steady $30 CPA on brand search.",
    bid_strategy: BidStrategy = BidStrategy.TARGET_CPA,
    status: CampaignStatus = CampaignStatus.ACTIVE,
    daily_budget: float = 300.0,
    target_cpa: float | None = 30.0,
    target_roas: float | None = None,
    days_running: int = 30,
    conversion_event: str = "purchase",
    attribution_window_days: int = 7,
) -> Campaign:
    return Campaign(
        id=id,
        name=id.replace("_", " ").title(),
        advertiser_id="adv_test",
        goal=goal,
        bid_strategy=bid_strategy,
        target_cpa=target_cpa,
        target_roas=target_roas,
        daily_budget=daily_budget,
        status=status,
        conversion_event=conversion_event,
        days_running=days_running,
        attribution_window_days=attribution_window_days,
    )


def make_metrics(
    *,
    campaign_id: str = "test_campaign",
    window_hours: int = 168,
    spend: float = 1500.0,
    conversions: int = 50,
    conversion_value: float = 0.0,
    impressions: int = 60_000,
    clicks: int = 3_000,
    win_rate: float = 0.55,
    delivery_shape: list[float] | None = None,
    timestamp: datetime = NOW,
) -> CampaignMetrics:
    cpa = (spend / conversions) if conversions > 0 else None
    roas = (conversion_value / spend) if spend > 0 and conversion_value > 0 else None
    return CampaignMetrics(
        campaign_id=campaign_id,
        window_hours=window_hours,
        spend=spend,
        conversions=conversions,
        cpa=cpa,
        impressions=impressions,
        clicks=clicks,
        ctr=(clicks / impressions) if impressions > 0 else 0.0,
        cvr=(conversions / clicks) if clicks > 0 else None,
        win_rate=win_rate,
        delivery_shape=delivery_shape or [1.0] * 24,
        timestamp=timestamp,
        conversion_value=conversion_value,
        roas=roas,
    )


def make_change(
    *,
    campaign_id: str = "test_campaign",
    field_changed: str = "creative",
    hours_ago: float = 36.0,
    old_value: str = "v_old",
    new_value: str = "v_new",
) -> CampaignChange:
    return CampaignChange(
        campaign_id=campaign_id,
        timestamp=NOW - timedelta(hours=hours_ago),
        field_changed=field_changed,
        old_value=old_value,
        new_value=new_value,
    )


def make_anomaly(
    kind: str = "cpa_spike",
    *,
    campaign_id: str = "test_campaign",
    severity: Severity = Severity.CRITICAL,
) -> Anomaly:
    return Anomaly(
        campaign_id=campaign_id,
        kind=kind,
        severity=severity,
        metric_name=kind,
        current_value=0.0,
        baseline_value=1.0,
        deviation_pct=-100.0,
        description="test",
    )


# ===========================================================================
# Performance within tolerance (CPA / ROAS within ±20%)
# ===========================================================================


def test_tolerance_fires_when_cpa_within_20pct():
    rule = PerformanceWithinToleranceRule()
    campaign = make_campaign(target_cpa=50.0)
    metrics = make_metrics(spend=1500, conversions=27)   # cpa ≈ 55.5 → +11%
    h = rule.evaluate(campaign, metrics, [])
    assert h is not None
    assert h.confidence >= 0.8
    assert h.suggested_fix.action == "no_action"
    assert h.suggested_fix.requires_human is False


def test_tolerance_does_not_fire_outside_20pct():
    rule = PerformanceWithinToleranceRule()
    campaign = make_campaign(target_cpa=50.0)
    metrics = make_metrics(spend=1500, conversions=20)   # cpa = 75 → +50%
    assert rule.evaluate(campaign, metrics, []) is None


# ===========================================================================
# Strategy contract mismatch (manual_cpc with conversion-quality complaint)
# ===========================================================================


def test_contract_mismatch_fires_on_manual_cpc():
    rule = StrategyContractMismatchRule()
    campaign = make_campaign(bid_strategy=BidStrategy.MANUAL_CPC, target_cpa=None)
    h = rule.evaluate(campaign, make_metrics(), [])
    assert h is not None
    assert h.suggested_fix.action == "switch_bid_strategy"
    assert h.suggested_fix.requires_human is True


def test_contract_mismatch_silent_on_target_cpa():
    rule = StrategyContractMismatchRule()
    campaign = make_campaign(bid_strategy=BidStrategy.TARGET_CPA)
    assert rule.evaluate(campaign, make_metrics(), []) is None


# ===========================================================================
# Still in learning phase
# ===========================================================================


def test_learning_phase_fires_on_young_campaign():
    rule = StillInLearningPhaseRule()
    campaign = make_campaign(status=CampaignStatus.LEARNING, days_running=3)
    metrics = make_metrics(conversions=8)
    h = rule.evaluate(campaign, metrics, [])
    assert h is not None
    assert h.confidence >= 0.8
    assert h.suggested_fix.action == "wait"


def test_learning_phase_silent_on_mature_campaign():
    rule = StillInLearningPhaseRule()
    campaign = make_campaign(status=CampaignStatus.ACTIVE, days_running=60)
    metrics = make_metrics(conversions=200)
    assert rule.evaluate(campaign, metrics, []) is None


def test_learning_phase_medium_when_only_one_signal():
    """Mature days but few conversions, OR vice versa → MEDIUM, not HIGH."""
    rule = StillInLearningPhaseRule()
    campaign = make_campaign(status=CampaignStatus.ACTIVE, days_running=60)
    metrics = make_metrics(conversions=8)              # under threshold
    h = rule.evaluate(campaign, metrics, [])
    assert h is not None
    assert 0.4 <= h.confidence <= 0.7


# ===========================================================================
# Recent bid change reaction
# ===========================================================================


def test_recent_bid_change_fires_within_24h():
    rule = RecentBidChangeReactionRule()
    h = rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(field_changed="target_cpa", hours_ago=12)],
    )
    assert h is not None
    assert h.confidence >= 0.8


def test_recent_bid_change_medium_within_48h():
    rule = RecentBidChangeReactionRule()
    h = rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(field_changed="target_cpa", hours_ago=40)],
    )
    assert h is not None
    assert 0.4 <= h.confidence <= 0.7


def test_recent_bid_change_silent_outside_48h():
    rule = RecentBidChangeReactionRule()
    assert rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(field_changed="target_cpa", hours_ago=96)],
    ) is None


def test_recent_bid_change_silent_on_creative_change():
    """Creative changes don't hit the bid formula directly — different rule territory."""
    rule = RecentBidChangeReactionRule()
    assert rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(field_changed="creative", hours_ago=12)],
    ) is None


# ===========================================================================
# Target too aggressive (target_cpa low / target_roas high)
# ===========================================================================


def test_target_too_aggressive_fires_on_target_cpa_low_win_rate():
    rule = TargetTooAggressiveRule()
    campaign = make_campaign(bid_strategy=BidStrategy.TARGET_CPA, target_cpa=20.0)
    metrics = make_metrics(win_rate=0.15)
    h = rule.evaluate(campaign, metrics, [])
    assert h is not None
    assert h.suggested_fix.action == "raise_target_cpa"
    assert h.confidence >= 0.8


def test_target_too_aggressive_silent_on_manual_cpc():
    rule = TargetTooAggressiveRule()
    campaign = make_campaign(bid_strategy=BidStrategy.MANUAL_CPC, target_cpa=None)
    assert rule.evaluate(campaign, make_metrics(win_rate=0.15), []) is None


def test_target_too_aggressive_silent_when_win_rate_healthy():
    rule = TargetTooAggressiveRule()
    campaign = make_campaign(bid_strategy=BidStrategy.TARGET_CPA, target_cpa=30.0)
    assert rule.evaluate(campaign, make_metrics(win_rate=0.55), []) is None


# ===========================================================================
# Budget exhausted early
# ===========================================================================


def test_budget_exhausted_early_fires_on_max_conversions():
    rule = BudgetExhaustedEarlyRule()
    campaign = make_campaign(bid_strategy=BidStrategy.MAX_CONVERSIONS, target_cpa=None)
    front_loaded = [3.0] * 8 + [0.2] * 16
    metrics = make_metrics(win_rate=0.65, delivery_shape=front_loaded)
    h = rule.evaluate(campaign, metrics, [])
    assert h is not None
    assert h.suggested_fix.action == "increase_daily_budget"


def test_budget_exhausted_early_silent_when_delivery_even():
    rule = BudgetExhaustedEarlyRule()
    campaign = make_campaign(bid_strategy=BidStrategy.MAX_CONVERSIONS, target_cpa=None)
    metrics = make_metrics(win_rate=0.65, delivery_shape=[1.0] * 24)
    assert rule.evaluate(campaign, metrics, []) is None


# ===========================================================================
# Budget throttling bids
# ===========================================================================


def test_budget_throttling_fires_on_tight_target_cpa_budget():
    rule = BudgetThrottlingBidsRule()
    # daily_budget $60 vs target_cpa $50 → 1.2× target, well under 3× threshold
    campaign = make_campaign(
        bid_strategy=BidStrategy.TARGET_CPA, target_cpa=50.0, daily_budget=60.0,
    )
    metrics = make_metrics(win_rate=0.20)
    h = rule.evaluate(campaign, metrics, [])
    assert h is not None
    assert h.suggested_fix.action == "increase_daily_budget"


def test_budget_throttling_silent_on_loose_budget():
    rule = BudgetThrottlingBidsRule()
    campaign = make_campaign(
        bid_strategy=BidStrategy.TARGET_CPA, target_cpa=50.0, daily_budget=500.0,
    )
    metrics = make_metrics(win_rate=0.20)
    assert rule.evaluate(campaign, metrics, []) is None


# ===========================================================================
# Inventory constrained
# ===========================================================================


def test_inventory_constrained_fires_on_high_win_rate_low_spend():
    rule = InventoryConstrainedRule()
    campaign = make_campaign(bid_strategy=BidStrategy.MAX_CONVERSIONS, target_cpa=None)
    # 7-day budget = 7 × 500 = 3500; spent only 1000 = 29%
    metrics = make_metrics(win_rate=0.97, spend=1000.0)
    h = rule.evaluate(campaign, metrics, [])
    assert h is not None
    assert h.suggested_fix.action == "expand_targeting"


def test_inventory_constrained_silent_when_budget_consumed():
    rule = InventoryConstrainedRule()
    campaign = make_campaign(bid_strategy=BidStrategy.MAX_CONVERSIONS, target_cpa=None)
    metrics = make_metrics(win_rate=0.97, spend=2900.0)   # ~83% of weekly budget
    assert rule.evaluate(campaign, metrics, []) is None


# ===========================================================================
# Attribution window change
# ===========================================================================


def test_attribution_change_fires_when_window_shrunk():
    rule = AttributionWindowChangeRule()
    h = rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(
            field_changed="attribution_window_days",
            hours_ago=24,
            old_value="7", new_value="1",
        )],
    )
    assert h is not None
    assert h.confidence >= 0.8


def test_attribution_change_medium_when_widened():
    rule = AttributionWindowChangeRule()
    h = rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(
            field_changed="attribution_window_days",
            hours_ago=24,
            old_value="1", new_value="7",
        )],
    )
    assert h is not None
    assert 0.4 <= h.confidence < 0.8


def test_attribution_change_silent_outside_lookback():
    rule = AttributionWindowChangeRule()
    assert rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(
            field_changed="attribution_window_days",
            hours_ago=24 * 30,
            old_value="7", new_value="1",
        )],
    ) is None


# ===========================================================================
# Conversion tracking change
# ===========================================================================


def test_tracking_change_fires_within_7d():
    rule = ConversionTrackingChangeRule()
    h = rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(
            field_changed="conversion_tracking_id",
            hours_ago=24 * 3,
            old_value="px_1", new_value="px_2",
        )],
    )
    assert h is not None
    assert h.confidence >= 0.8


def test_tracking_change_silent_after_14d():
    rule = ConversionTrackingChangeRule()
    assert rule.evaluate(
        make_campaign(),
        make_metrics(),
        [make_change(
            field_changed="conversion_tracking_id",
            hours_ago=24 * 21,
            old_value="px_1", new_value="px_2",
        )],
    ) is None


# ===========================================================================
# Engine-level
# ===========================================================================


def test_engine_ranks_hypotheses_by_confidence():
    """Multiple rules fire → hypotheses returned in confidence-descending order."""
    engine = DiagnosticEngine(default_rules())
    campaign = make_campaign(
        bid_strategy=BidStrategy.MANUAL_CPC, target_cpa=None,
        goal="Drive maximum acquisitions",
        status=CampaignStatus.ACTIVE, days_running=30,
    )
    metrics = make_metrics(win_rate=0.20, spend=400, conversions=6)
    changes = [make_change(field_changed="bid", hours_ago=20)]
    anomalies = [make_anomaly("win_rate_drop"), make_anomaly("cpa_spike")]
    report = engine.diagnose(campaign, metrics, changes, anomalies)
    assert len(report.hypotheses) >= 2
    confidences = [h.confidence for h in report.hypotheses]
    assert confidences == sorted(confidences, reverse=True)


def test_engine_no_anomalies_no_hypotheses():
    engine = DiagnosticEngine(default_rules())
    report = engine.diagnose(make_campaign(), make_metrics(), [], [])
    assert report.hypotheses == []
    assert report.overall_confidence == 0.0
    assert report.should_escalate is False


def test_engine_escalates_when_no_high_confidence():
    """A campaign with anomalies but no rule firing strongly → should_escalate."""
    engine = DiagnosticEngine([])     # rules list is empty → no hypothesis can fire
    campaign = make_campaign()
    metrics = make_metrics(conversions=0)
    report = engine.diagnose(campaign, metrics, [], [make_anomaly("conversions_dropped")])
    assert report.hypotheses == []
    assert report.should_escalate is True


def test_anomaly_detector_dedup_within_24h():
    detector = AnomalyDetector()
    campaign = make_campaign(bid_strategy=BidStrategy.MANUAL_CPC, target_cpa=None)
    base = make_metrics(window_hours=168, spend=1500, conversions=50,
                        impressions=120000, clicks=4800, win_rate=0.62)
    cur = make_metrics(window_hours=24, spend=420, conversions=6,
                       impressions=11000, clicks=240, win_rate=0.28)
    first = detector.scan(campaign, cur, base)
    second = detector.scan(campaign, cur, base)
    assert len(first) > 0
    assert second == []
    detector.reset_dedup()
    third = detector.scan(campaign, cur, base)
    assert len(third) == len(first)


# ===========================================================================
# Detector — realized vs target / budget checks
# ===========================================================================


def test_detector_cpa_above_target_fires_outside_band():
    """Realized CPA $80 vs target $50 = +60% — well outside the ±20% tolerance."""
    detector = AnomalyDetector()
    campaign = make_campaign(bid_strategy=BidStrategy.TARGET_CPA, target_cpa=50.0)
    cur = make_metrics(window_hours=24, spend=800, conversions=10)   # cpa = $80
    base = make_metrics(window_hours=168, spend=2400, conversions=30)  # cpa = $80 (no spike)
    kinds = {a.kind for a in detector.scan(campaign, cur, base, dedup=False)}
    assert "cpa_above_target" in kinds
    # Period-over-period CPA didn't change — that anomaly should NOT fire.
    assert "cpa_spike" not in kinds


def test_detector_cpa_above_target_silent_within_band():
    """Realized CPA $55 vs target $50 = +10%, inside tolerance band."""
    detector = AnomalyDetector()
    campaign = make_campaign(bid_strategy=BidStrategy.TARGET_CPA, target_cpa=50.0)
    cur = make_metrics(window_hours=24, spend=550, conversions=10)
    base = make_metrics(window_hours=168, spend=3850, conversions=70)
    kinds = {a.kind for a in detector.scan(campaign, cur, base, dedup=False)}
    assert "cpa_above_target" not in kinds


def test_detector_cpa_above_target_silent_on_manual_cpc():
    """manual_cpc has no target_cpa contract — never fires this kind."""
    detector = AnomalyDetector()
    campaign = make_campaign(bid_strategy=BidStrategy.MANUAL_CPC, target_cpa=None)
    cur = make_metrics(window_hours=24, spend=800, conversions=10)
    base = make_metrics(window_hours=168, spend=5600, conversions=70)
    kinds = {a.kind for a in detector.scan(campaign, cur, base, dedup=False)}
    assert "cpa_above_target" not in kinds


def test_detector_roas_below_target_fires_outside_band():
    """Realized ROAS 2.0 vs target 6.0 — way below the 80% floor."""
    detector = AnomalyDetector()
    campaign = make_campaign(
        bid_strategy=BidStrategy.TARGET_ROAS, target_cpa=None, target_roas=6.0,
    )
    cur = make_metrics(window_hours=24, spend=200, conversion_value=400)  # roas = 2.0
    base = make_metrics(window_hours=168, spend=1400, conversion_value=2800)
    kinds = {a.kind for a in detector.scan(campaign, cur, base, dedup=False)}
    assert "roas_below_target" in kinds


def test_detector_roas_below_target_silent_within_band():
    detector = AnomalyDetector()
    campaign = make_campaign(
        bid_strategy=BidStrategy.TARGET_ROAS, target_cpa=None, target_roas=4.0,
    )
    cur = make_metrics(window_hours=24, spend=200, conversion_value=720)  # roas = 3.6 (-10%)
    base = make_metrics(window_hours=168, spend=1400, conversion_value=5040)
    kinds = {a.kind for a in detector.scan(campaign, cur, base, dedup=False)}
    assert "roas_below_target" not in kinds


def test_detector_spend_under_budget_fires_for_max_conversions():
    """max_conversions with $300/day budget consuming only ~25% of weekly budget."""
    detector = AnomalyDetector()
    campaign = make_campaign(
        bid_strategy=BidStrategy.MAX_CONVERSIONS, target_cpa=None, daily_budget=300.0,
    )
    cur = make_metrics(window_hours=168, spend=500, conversions=10)        # $500 vs $2100 expected
    base = make_metrics(window_hours=168, spend=500, conversions=10)
    kinds = {a.kind for a in detector.scan(campaign, cur, base, dedup=False)}
    assert "spend_under_budget" in kinds


def test_detector_spend_under_budget_silent_for_target_cpa():
    """target_cpa strategies don't bind budget the same way — under-spend isn't a signal."""
    detector = AnomalyDetector()
    campaign = make_campaign(
        bid_strategy=BidStrategy.TARGET_CPA, target_cpa=50.0, daily_budget=300.0,
    )
    cur = make_metrics(window_hours=168, spend=500, conversions=10)
    base = make_metrics(window_hours=168, spend=500, conversions=10)
    kinds = {a.kind for a in detector.scan(campaign, cur, base, dedup=False)}
    assert "spend_under_budget" not in kinds
