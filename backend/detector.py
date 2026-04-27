"""AnomalyDetector — cheap, threshold-based pre-filter.

Runs on every /scan; emits zero or more Anomaly objects per campaign.
No LLM, no DB queries — takes already-fetched dataclasses.

Two families of checks:

  Period-over-period (current vs 7-day baseline)
    cpa_spike          current CPA / baseline CPA > 1.3
    conversions_dropped current conv-rate < 0.5 × baseline AND
                       current spend-rate ≈ baseline (>0.7×)
    win_rate_drop      current win_rate < 0.5 × baseline win_rate

  Realized vs target / budget (the "are we hitting our number?" checks)
    cpa_above_target   target_cpa strategies, realized CPA > target × 1.20
                       (just outside the engine's ±20% tolerance band)
    roas_below_target  target_roas strategies, realized ROAS < target × 0.80
    spend_under_budget binding-budget strategies (max_conversions, manual_cpc),
                       spend < 0.5 × (daily_budget × window_days)

Plus a 24h dedup: don't re-alert on the same (campaign_id, kind) within 24h.
In-memory dict, fine for the demo. In production this is a Redis key with TTL.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from backend.domain import Anomaly, BidStrategy, Campaign, CampaignMetrics, Severity

# ---------------------------------------------------------------------------
# Period-over-period thresholds
# ---------------------------------------------------------------------------

CPA_SPIKE_RATIO: float = 1.3
WIN_RATE_DROP_RATIO: float = 0.5            # current / baseline below this fires
CONVERSION_DROP_RATIO: float = 0.5          # per-hour rate ratio
SPEND_NEAR_BASELINE_RATIO: float = 0.7      # current spend rate >= this × baseline

# ---------------------------------------------------------------------------
# Target / budget thresholds (the "vs target" family)
# ---------------------------------------------------------------------------

# These bracket the engine's PerformanceWithinTolerance band (±20%) — the
# detector fires just outside, so the band rule has nothing to mute.
TARGET_CPA_TOLERANCE: float = 0.20          # realized CPA > target × 1.20 fires
TARGET_ROAS_TOLERANCE: float = 0.20         # realized ROAS < target × 0.80 fires
SPEND_UNDER_BUDGET_RATIO: float = 0.5       # spend / (budget × days) below this fires

# Strategies for which daily_budget is *meant* to be consumed each day.
# target_cpa / target_roas usually have very loose budgets, so under-spend
# isn't a signal there.
BINDING_BUDGET_STRATEGIES = {BidStrategy.MAX_CONVERSIONS, BidStrategy.MANUAL_CPC}

# ---------------------------------------------------------------------------
# Severity
# ---------------------------------------------------------------------------

CRITICAL_DEVIATION_PCT: float = 50.0
WARNING_DEVIATION_PCT: float = 20.0

DEDUP_WINDOW = timedelta(hours=24)


def _per_hour(value: float, window_hours: int) -> float:
    return value / window_hours if window_hours > 0 else 0.0


def _severity_from_deviation(pct: float) -> Severity:
    pct = abs(pct)
    if pct >= CRITICAL_DEVIATION_PCT:
        return Severity.CRITICAL
    if pct >= WARNING_DEVIATION_PCT:
        return Severity.WARNING
    return Severity.INFO


class AnomalyDetector:
    """Stateful only for dedup. The actual checks are pure."""

    def __init__(self) -> None:
        self._last_emitted: dict[tuple[str, str], datetime] = {}

    def scan(
        self,
        campaign: Campaign,
        latest: CampaignMetrics,
        baseline: CampaignMetrics,
        *,
        dedup: bool = True,
    ) -> list[Anomaly]:
        """Returns all firing anomalies. With dedup=True (default), suppresses
        any (campaign_id, kind) emitted in the last 24h — used by /scan to
        avoid spamming the snapshot feed. Pass dedup=False when an LLM tool
        call needs a fresh re-evaluation regardless of history."""
        candidates: list[Anomaly] = []
        # Period-over-period: need baseline.
        for check in (
            self._check_cpa_spike,
            self._check_conversion_drop,
            self._check_win_rate_drop,
        ):
            anomaly = check(campaign, latest, baseline)
            if anomaly:
                candidates.append(anomaly)
        # Realized-vs-target: need only campaign + latest.
        for check in (
            self._check_cpa_above_target,
            self._check_roas_below_target,
            self._check_spend_under_budget,
        ):
            anomaly = check(campaign, latest)
            if anomaly:
                candidates.append(anomaly)
        if not dedup:
            return candidates
        return [a for a in candidates if self._record_or_drop(a)]

    # ====== Period-over-period checks ======================================

    def _check_cpa_spike(
        self, c: Campaign, latest: CampaignMetrics, baseline: CampaignMetrics
    ) -> Anomaly | None:
        if latest.cpa is None or baseline.cpa is None or baseline.cpa <= 0:
            return None
        ratio = latest.cpa / baseline.cpa
        if ratio <= CPA_SPIKE_RATIO:
            return None
        deviation_pct = (ratio - 1.0) * 100.0
        return Anomaly(
            campaign_id=c.id,
            kind="cpa_spike",
            severity=_severity_from_deviation(deviation_pct),
            metric_name="cpa",
            current_value=latest.cpa,
            baseline_value=baseline.cpa,
            deviation_pct=deviation_pct,
            description=(
                f"CPA spiked to ${latest.cpa:.2f} vs ${baseline.cpa:.2f} baseline "
                f"({deviation_pct:+.0f}%)."
            ),
        )

    def _check_conversion_drop(
        self, c: Campaign, latest: CampaignMetrics, baseline: CampaignMetrics
    ) -> Anomaly | None:
        cur_conv_rate = _per_hour(latest.conversions, latest.window_hours)
        base_conv_rate = _per_hour(baseline.conversions, baseline.window_hours)
        if base_conv_rate <= 0:
            return None
        if cur_conv_rate >= base_conv_rate * CONVERSION_DROP_RATIO:
            return None
        cur_spend_rate = _per_hour(latest.spend, latest.window_hours)
        base_spend_rate = _per_hour(baseline.spend, baseline.window_hours)
        if base_spend_rate <= 0 or cur_spend_rate < base_spend_rate * SPEND_NEAR_BASELINE_RATIO:
            return None
        deviation_pct = ((cur_conv_rate / base_conv_rate) - 1.0) * 100.0
        return Anomaly(
            campaign_id=c.id,
            kind="conversions_dropped",
            severity=_severity_from_deviation(deviation_pct),
            metric_name="conversions_per_hour",
            current_value=cur_conv_rate,
            baseline_value=base_conv_rate,
            deviation_pct=deviation_pct,
            description=(
                f"Conversion rate dropped to {cur_conv_rate:.2f}/hr vs "
                f"{base_conv_rate:.2f}/hr baseline; spend roughly unchanged."
            ),
        )

    def _check_win_rate_drop(
        self, c: Campaign, latest: CampaignMetrics, baseline: CampaignMetrics
    ) -> Anomaly | None:
        if baseline.win_rate <= 0:
            return None
        if latest.win_rate >= baseline.win_rate * WIN_RATE_DROP_RATIO:
            return None
        deviation_pct = ((latest.win_rate / baseline.win_rate) - 1.0) * 100.0
        return Anomaly(
            campaign_id=c.id,
            kind="win_rate_drop",
            severity=_severity_from_deviation(deviation_pct),
            metric_name="win_rate",
            current_value=latest.win_rate,
            baseline_value=baseline.win_rate,
            deviation_pct=deviation_pct,
            description=(
                f"Auction win rate fell to {latest.win_rate:.0%} vs "
                f"{baseline.win_rate:.0%} baseline."
            ),
        )

    # ====== Realized-vs-target checks ======================================

    def _check_cpa_above_target(
        self, c: Campaign, latest: CampaignMetrics
    ) -> Anomaly | None:
        if c.bid_strategy != BidStrategy.TARGET_CPA:
            return None
        if c.target_cpa is None or c.target_cpa <= 0 or latest.cpa is None:
            return None
        gap = (latest.cpa / c.target_cpa) - 1.0
        if gap <= TARGET_CPA_TOLERANCE:
            return None
        deviation_pct = gap * 100.0
        return Anomaly(
            campaign_id=c.id,
            kind="cpa_above_target",
            severity=_severity_from_deviation(deviation_pct),
            metric_name="cpa_vs_target_cpa",
            current_value=latest.cpa,
            baseline_value=c.target_cpa,
            deviation_pct=deviation_pct,
            description=(
                f"Realized CPA ${latest.cpa:.2f} is {deviation_pct:+.0f}% over "
                f"the customer-set target of ${c.target_cpa:.2f}."
            ),
        )

    def _check_roas_below_target(
        self, c: Campaign, latest: CampaignMetrics
    ) -> Anomaly | None:
        if c.bid_strategy != BidStrategy.TARGET_ROAS:
            return None
        if c.target_roas is None or c.target_roas <= 0 or latest.roas is None:
            return None
        gap = (latest.roas / c.target_roas) - 1.0
        if gap >= -TARGET_ROAS_TOLERANCE:
            return None
        deviation_pct = gap * 100.0
        return Anomaly(
            campaign_id=c.id,
            kind="roas_below_target",
            severity=_severity_from_deviation(deviation_pct),
            metric_name="roas_vs_target_roas",
            current_value=latest.roas,
            baseline_value=c.target_roas,
            deviation_pct=deviation_pct,
            description=(
                f"Realized ROAS {latest.roas:.2f} is {deviation_pct:+.0f}% off "
                f"the customer-set target of {c.target_roas:.2f}."
            ),
        )

    def _check_spend_under_budget(
        self, c: Campaign, latest: CampaignMetrics
    ) -> Anomaly | None:
        if c.bid_strategy not in BINDING_BUDGET_STRATEGIES:
            return None
        expected = c.daily_budget * latest.window_days
        if expected <= 0:
            return None
        fraction = latest.spend / expected
        if fraction >= SPEND_UNDER_BUDGET_RATIO:
            return None
        deviation_pct = (fraction - 1.0) * 100.0
        return Anomaly(
            campaign_id=c.id,
            kind="spend_under_budget",
            severity=_severity_from_deviation(deviation_pct),
            metric_name="spend_vs_budget",
            current_value=latest.spend,
            baseline_value=expected,
            deviation_pct=deviation_pct,
            description=(
                f"Only spent ${latest.spend:,.0f} of ~${expected:,.0f} expected "
                f"over the last {latest.window_days:.0f}d ({fraction:.0%} of budget)."
            ),
        )

    # ====== Dedup ==========================================================

    def _record_or_drop(self, anomaly: Anomaly) -> bool:
        key = (anomaly.campaign_id, anomaly.kind)
        now = datetime.now(timezone.utc)
        last = self._last_emitted.get(key)
        if last is not None and now - last < DEDUP_WINDOW:
            return False
        self._last_emitted[key] = now
        return True

    def reset_dedup(self) -> None:
        """For the demo's Re-scan button — show the same anomalies again."""
        self._last_emitted.clear()
