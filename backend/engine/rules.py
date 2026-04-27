"""Diagnostic rules — ported from bidding-diagnose-agent's reactive playbook
to this project's proactive (anomaly-driven) shape.

Each rule is small and independently testable. The contract is:

  name                          stable identifier
  applicable_anomaly_kinds      set of anomaly kinds this rule cares about
                                (cheap pre-filter; see applies_to)
  applies_to(anomaly)           True if anomaly.kind is in applicable_anomaly_kinds
  evaluate(campaign, metrics,
           changes)             returns Hypothesis | None

Rules MUST NOT call each other or share mutable state. They MUST NOT make LLM
calls or DB queries. Add a new rule by adding a class here and listing it in
default_rules() at the bottom.

Tunable thresholds live at the top of the file so reviewers can find them.
The bid mechanics encoded here come straight from the reference playbook:
  bid ≈ target_cpa × pCVR              (target_cpa)
  bid ≈ predicted_value × pCVR / target_roas  (target_roas)
  manual_cpc honors the daily budget; no conversion/value contract.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from backend.domain import (
    Anomaly,
    BidStrategy,
    Campaign,
    CampaignChange,
    CampaignMetrics,
    CampaignStatus,
    Evidence,
    Hypothesis,
    Severity,
    SuggestedFix,
)


# ---------------------------------------------------------------------------
# Tunable thresholds
# ---------------------------------------------------------------------------

# Tolerance band — within ±20% of target is normal day-to-day variance.
CPA_TOLERANCE_FRACTION: float = 0.20
ROAS_TOLERANCE_FRACTION: float = 0.20

# Learning phase — under either threshold the bidder is still ramping pCVR.
LEARNING_CONVERSIONS_THRESHOLD: int = 50
LEARNING_DAYS_THRESHOLD: int = 14

# Recent target / bid changes re-enter learning — 5–7d to settle.
RECENT_BID_CHANGE_HIGH_HOURS: int = 24
RECENT_BID_CHANGE_MEDIUM_HOURS: int = 48

# Target out of reach — autobidder strategy with low win rate but no budget cap.
TARGET_TOO_AGGRESSIVE_WIN_RATE_MAX: float = 0.30

# Budget exhausted early — competitive bid burns budget before end-of-day.
BUDGET_EXHAUSTED_WIN_RATE_MIN: float = 0.55
BUDGET_EXHAUSTED_FIRST_8H_FRAC: float = 0.60

# Budget too tight — strategy preemptively lowers bids.
BUDGET_THROTTLE_WIN_RATE_MAX: float = 0.30
BUDGET_THROTTLE_TARGET_CPA_MULTIPLIER: float = 3.0
BUDGET_THROTTLE_TARGET_ROAS_SPEND_FRACTION_MAX: float = 0.50

# Inventory bottleneck — winning ~everything, spend well under budget.
INVENTORY_CONSTRAINED_WIN_RATE_MIN: float = 0.95
INVENTORY_CONSTRAINED_SPEND_FRACTION_MAX: float = 0.80

# Setup-change family.
ATTRIBUTION_CHANGE_LOOKBACK_DAYS: int = 14
TRACKING_CHANGE_HIGH_DAYS: int = 7
TRACKING_CHANGE_MEDIUM_DAYS: int = 14

# Float confidence levels (mapped from reference HIGH/MEDIUM/LOW enum).
CONFIDENCE_HIGH: float = 0.85
CONFIDENCE_MEDIUM: float = 0.55
CONFIDENCE_LOW: float = 0.30


# ---------------------------------------------------------------------------
# Anomaly-kind groupings — used by each rule's applicable_anomaly_kinds set
# so we don't repeat the same kind tuples across the file.
# ---------------------------------------------------------------------------

# "Quality" — the campaign isn't hitting its CPA / ROAS / volume target.
QUALITY_ANOMALIES: set[str] = {
    "cpa_spike",
    "cpa_above_target",
    "roas_below_target",
    "conversions_dropped",
    "win_rate_drop",
}

# "Delivery" — the campaign isn't seeing / spending what it should.
DELIVERY_ANOMALIES: set[str] = {
    "conversions_dropped",
    "win_rate_drop",
    "spend_under_budget",
}

ALL_ANOMALIES: set[str] = QUALITY_ANOMALIES | DELIVERY_ANOMALIES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_for(metrics: CampaignMetrics) -> datetime:
    """Use metrics.timestamp as 'now' so engine output is deterministic when
    replayed against stored rollups."""
    return metrics.timestamp


def _changes_to_field(
    changes: list[CampaignChange], field_name: str
) -> list[CampaignChange]:
    return [c for c in changes if c.field_changed == field_name]


def _facts_to_evidence(facts: list[str], metrics_referenced: list[str]) -> list[Evidence]:
    """Convert reference's (facts, metrics_referenced) to my list[Evidence].
    metrics_referenced is preserved in data_points for audit/replay."""
    if not facts:
        return []
    out = [Evidence(description=facts[0], data_points={"metrics_referenced": list(metrics_referenced)})]
    out.extend(Evidence(description=f, data_points={}) for f in facts[1:])
    return out


# ---------------------------------------------------------------------------
# Rule — Performance is within tolerance band
# ---------------------------------------------------------------------------


class PerformanceWithinToleranceRule:
    """Realized CPA/ROAS is within ±20% of target — normal day-to-day variance,
    not a real symptom. Fires HIGH and recommends no_action; changing the target
    inside the band would just reset learning."""

    name = "performance_within_tolerance"
    applicable_anomaly_kinds = QUALITY_ANOMALIES

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        if (
            campaign.bid_strategy == BidStrategy.TARGET_CPA
            and campaign.target_cpa is not None
            and metrics.cpa is not None
        ):
            target = campaign.target_cpa
            realized = metrics.cpa
            gap = abs(realized - target) / target
            if gap > CPA_TOLERANCE_FRACTION:
                return None
            facts = [
                f"target CPA is ${target:.2f}",
                f"realized CPA over the last {metrics.window_days:.0f} days is ${realized:.2f}",
                f"gap is {gap:.0%} (tolerance band is ±{CPA_TOLERANCE_FRACTION:.0%})",
            ]
            metrics_referenced = ["cpa", "target_cpa"]
            outcome = "Realized CPA stays within the expected ±20% band; no action needed."
        elif (
            campaign.bid_strategy == BidStrategy.TARGET_ROAS
            and campaign.target_roas is not None
            and metrics.roas is not None
        ):
            target = campaign.target_roas
            realized = metrics.roas
            gap = abs(realized - target) / target
            if gap > ROAS_TOLERANCE_FRACTION:
                return None
            facts = [
                f"target ROAS is {target:.2f}",
                f"realized ROAS over the last {metrics.window_days:.0f} days is {realized:.2f}",
                f"gap is {gap:.0%} (tolerance band is ±{ROAS_TOLERANCE_FRACTION:.0%})",
            ]
            metrics_referenced = ["roas", "target_roas"]
            outcome = "Realized ROAS stays within the expected ±20% band; no action needed."
        else:
            return None

        return Hypothesis(
            name=self.name,
            summary="Performance is within the normal tolerance band.",
            confidence=CONFIDENCE_HIGH,
            evidence=_facts_to_evidence(facts, metrics_referenced),
            suggested_fix=SuggestedFix(
                action="no_action",
                params={},
                rationale=(
                    "Day-to-day variance of ±20% on CPA/ROAS is expected. Changing the "
                    "target now would re-enter learning and likely make things less "
                    "stable, not more."
                ),
                risk_level=Severity.INFO,
                requires_human=False,
                expected_outcome=outcome,
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Strategy contract mismatch (manual_cpc complaints about quality)
# ---------------------------------------------------------------------------


class StrategyContractMismatchRule:
    """manual_cpc honors the daily budget. It promises NO conversion volume,
    CPA, or ROAS. Conversion-quality complaints on manual_cpc are out-of-contract
    and need a strategy switch."""

    name = "strategy_contract_mismatch"
    applicable_anomaly_kinds = QUALITY_ANOMALIES

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        if campaign.bid_strategy != BidStrategy.MANUAL_CPC:
            return None
        facts = [
            "campaign uses manual_cpc — the advertiser sets a fixed bid per click",
            "manual_cpc honors the daily budget but makes no promise about conversion volume, CPA, or ROAS",
            "any conversion-side guarantee requires an autobidding strategy",
        ]
        return Hypothesis(
            name=self.name,
            summary="manual_cpc has no conversion-quality contract.",
            confidence=CONFIDENCE_HIGH,
            evidence=_facts_to_evidence(facts, ["bid_strategy"]),
            suggested_fix=SuggestedFix(
                action="switch_bid_strategy",
                params={"to": "max_conversions or target_cpa"},
                rationale=(
                    "manual_cpc only controls click cost. To get a CPA, ROAS, or "
                    "conversion-volume contract, switch to an autobidding strategy: "
                    "max_conversions for volume, target_cpa for CPA, or target_roas "
                    "for value optimization."
                ),
                risk_level=Severity.WARNING,
                requires_human=True,
                expected_outcome=(
                    "After switching strategies and a 5–7 day learning period, the "
                    "selected target should be honored within ±20%."
                ),
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Still in learning phase
# ---------------------------------------------------------------------------


class StillInLearningPhaseRule:
    """Campaign is still in the learning phase — hasn't accumulated enough
    conversions or days for the bidder to be reliable. CPA/ROAS/volume noise is
    expected; changing the target now resets learning and prolongs it."""

    name = "still_in_learning_phase"
    applicable_anomaly_kinds = ALL_ANOMALIES

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        in_learning_status = campaign.status == CampaignStatus.LEARNING
        under_threshold = (
            campaign.days_running < LEARNING_DAYS_THRESHOLD
            or metrics.conversions < LEARNING_CONVERSIONS_THRESHOLD
        )
        if not (in_learning_status or under_threshold):
            return None

        confidence = (
            CONFIDENCE_HIGH
            if in_learning_status and under_threshold
            else CONFIDENCE_MEDIUM
        )
        facts = [
            f"campaign has been running {campaign.days_running} days",
            f"only {metrics.conversions} conversions in the last {metrics.window_days:.0f} days",
            f"learning threshold is {LEARNING_CONVERSIONS_THRESHOLD} conversions or {LEARNING_DAYS_THRESHOLD} days of stable history",
            f"campaign status is '{campaign.status.value}'",
        ]
        return Hypothesis(
            name=self.name,
            summary="Campaign is still in the learning phase.",
            confidence=confidence,
            evidence=_facts_to_evidence(facts, ["days_running", "conversions", "status"]),
            suggested_fix=SuggestedFix(
                action="wait",
                params={"min_days": 5, "max_days": 7},
                rationale=(
                    "Performance volatility is expected during the learning phase. "
                    "Changing the target now will reset learning and prolong the "
                    "unstable period."
                ),
                risk_level=Severity.INFO,
                requires_human=False,
                expected_outcome=(
                    f"Performance should stabilize within 5–7 more days as the model "
                    f"accumulates ~{LEARNING_CONVERSIONS_THRESHOLD} conversions."
                ),
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Recent bid / target change re-entered learning
# ---------------------------------------------------------------------------


class RecentBidChangeReactionRule:
    """A target_cpa / target_roas / bid change directly hits the bid formula
    (bid = target × pCVR), forcing the model to re-ramp pCVR — both factors
    move at once, so a 5–7 day reset is normal."""

    name = "recent_bid_change_reaction"
    applicable_anomaly_kinds = ALL_ANOMALIES
    BID_FIELDS = {"bid", "target_cpa", "target_roas", "bid_strategy"}

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        bid_changes = [c for c in recent_changes if c.field_changed in self.BID_FIELDS]
        if not bid_changes:
            return None
        most_recent = max(bid_changes, key=lambda c: c.timestamp)
        age = _now_for(metrics) - most_recent.timestamp

        if age <= timedelta(hours=RECENT_BID_CHANGE_HIGH_HOURS):
            confidence = CONFIDENCE_HIGH
        elif age <= timedelta(hours=RECENT_BID_CHANGE_MEDIUM_HOURS):
            confidence = CONFIDENCE_MEDIUM
        else:
            return None

        hours_ago = age.total_seconds() / 3600
        facts = [
            f"{most_recent.field_changed} changed {hours_ago:.0f}h ago: "
            f"{most_recent.old_value!r} → {most_recent.new_value!r}",
            "the bid formula is bid = target × pCVR — a target change moves both factors at once "
            "(target directly, pCVR via re-ramp)",
            f"{len(bid_changes)} bid-side change(s) in recent history",
        ]
        return Hypothesis(
            name=self.name,
            summary="Recent target change put the campaign back into learning.",
            confidence=confidence,
            evidence=_facts_to_evidence(facts, ["recent_changes"]),
            suggested_fix=SuggestedFix(
                action="wait",
                params={"min_days": 5, "max_days": 7},
                rationale=(
                    "Stacking another change now will re-extend learning. Wait at least "
                    "5–7 days before evaluating the impact of the prior change."
                ),
                risk_level=Severity.INFO,
                requires_human=False,
                expected_outcome="Performance should stabilize within 5–7 days post-change.",
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Target is too aggressive (target_cpa too low / target_roas too high)
# ---------------------------------------------------------------------------


class TargetTooAggressiveRule:
    """Customer-set target is out of reach for the auction.
       target_cpa: bid ≈ target_cpa × pCVR — low target_cpa means low bid.
       target_roas: bid ≈ predicted_value × pCVR / target_roas — high target_roas
       means low bid. Either way: low win rate, not enough volume."""

    name = "target_too_aggressive"
    applicable_anomaly_kinds = QUALITY_ANOMALIES

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        if campaign.bid_strategy not in (BidStrategy.TARGET_CPA, BidStrategy.TARGET_ROAS):
            return None
        if metrics.win_rate >= TARGET_TOO_AGGRESSIVE_WIN_RATE_MAX:
            return None

        confidence = CONFIDENCE_HIGH if metrics.win_rate < 0.20 else CONFIDENCE_MEDIUM

        if campaign.bid_strategy == BidStrategy.TARGET_CPA:
            summary = "Target CPA is set too low — bid is below the auction clearing price."
            target_str = (
                f"target CPA is ${campaign.target_cpa:.2f}"
                if campaign.target_cpa
                else "target CPA is unset"
            )
            formula = "bid ≈ target_cpa × pCVR"
            action = "raise_target_cpa"
            rationale = (
                "Low win rate alongside an autobidding strategy with no budget "
                "constraint indicates the target_cpa itself is too low for the "
                "auctions this campaign competes in. Raising the target lifts the "
                "bid linearly."
            )
            outcome = (
                "Win rate and conversion volume should rise; realized CPA may rise "
                "toward the new target."
            )
        else:  # TARGET_ROAS
            summary = "Target ROAS is set too high — bid is below the auction clearing price."
            target_str = (
                f"target ROAS is {campaign.target_roas:.2f}"
                if campaign.target_roas
                else "target ROAS is unset"
            )
            formula = "bid ≈ predicted_value × pCVR / target_roas"
            action = "lower_target_roas"
            rationale = (
                "Low win rate alongside target_roas indicates the target is too "
                "demanding for the auction landscape. Bid scales as 1/target_roas, "
                "so lowering the target raises the bid."
            )
            outcome = (
                "Win rate and conversion volume should rise; realized ROAS may move "
                "toward the new target."
            )

        facts = [
            f"win rate is {metrics.win_rate:.0%} (below {TARGET_TOO_AGGRESSIVE_WIN_RATE_MAX:.0%} threshold)",
            target_str,
            formula,
        ]
        return Hypothesis(
            name=self.name,
            summary=summary,
            confidence=confidence,
            evidence=_facts_to_evidence(facts, ["win_rate", "target_cpa", "target_roas"]),
            suggested_fix=SuggestedFix(
                action=action,
                params={},
                rationale=rationale,
                risk_level=Severity.WARNING,
                requires_human=True,
                expected_outcome=outcome,
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Budget exhausted early (campaign is competitive but runs out of money)
# ---------------------------------------------------------------------------


class BudgetExhaustedEarlyRule:
    """Campaign wins most auctions early in the day and runs out before
    end-of-day. Raising bid wouldn't help — budget is the cap."""

    name = "budget_exhausted_early"
    applicable_anomaly_kinds = {"conversions_dropped", "win_rate_drop"}

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        if campaign.bid_strategy not in (BidStrategy.MAX_CONVERSIONS, BidStrategy.MANUAL_CPC):
            return None
        if metrics.win_rate < BUDGET_EXHAUSTED_WIN_RATE_MIN:
            return None
        if len(metrics.delivery_shape) < 8:
            return None
        total = sum(metrics.delivery_shape) or 1.0
        first_8h_fraction = sum(metrics.delivery_shape[:8]) / total
        if first_8h_fraction < BUDGET_EXHAUSTED_FIRST_8H_FRAC:
            return None

        facts = [
            f"win rate is {metrics.win_rate:.0%} (above {BUDGET_EXHAUSTED_WIN_RATE_MIN:.0%} threshold)",
            f"{first_8h_fraction:.0%} of daily spend lands in the first 8 hours — front-loaded delivery",
            f"daily budget is ${campaign.daily_budget:,.0f}",
        ]
        return Hypothesis(
            name=self.name,
            summary="Daily budget is exhausting early in the day.",
            confidence=CONFIDENCE_HIGH,
            evidence=_facts_to_evidence(facts, ["win_rate", "delivery_shape", "daily_budget"]),
            suggested_fix=SuggestedFix(
                action="increase_daily_budget",
                params={
                    "current_daily_budget": campaign.daily_budget,
                    "proposed_daily_budget": round(campaign.daily_budget * 1.25, 2),
                },
                rationale=(
                    "High win rate with front-loaded delivery means the campaign could "
                    "win more auctions later in the day if budget weren't exhausted. "
                    "Raising the bid would not unlock more impressions."
                ),
                risk_level=Severity.WARNING,
                requires_human=True,
                expected_outcome="Spend distributes more evenly through the day; volume increases.",
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Budget too tight, strategy is throttling bids
# ---------------------------------------------------------------------------


class BudgetThrottlingBidsRule:
    """Tight budget makes the strategy preemptively lower bids so it doesn't
    burn the budget early. Symptom: low win rate with budget that's binding.
    Three sub-cases by strategy."""

    name = "budget_throttling_bids"
    applicable_anomaly_kinds = ALL_ANOMALIES

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        if metrics.win_rate >= BUDGET_THROTTLE_WIN_RATE_MAX:
            return None

        budget_for_window = campaign.daily_budget * metrics.window_days
        spend_fraction = (
            metrics.spend / budget_for_window if budget_for_window > 0 else 1.0
        )

        summary: str
        rationale: str
        if campaign.bid_strategy == BidStrategy.MAX_CONVERSIONS:
            summary = "Daily budget is throttling bids on max_conversions."
            rationale = (
                "max_conversions lowers its bid when the budget is tight relative to "
                "demand, to avoid burning the daily cap before end-of-day. Low win rate "
                "is the signature. Raising the budget lets the strategy bid more "
                "aggressively."
            )
        elif campaign.bid_strategy == BidStrategy.TARGET_CPA:
            if (
                campaign.target_cpa is None
                or campaign.daily_budget
                >= BUDGET_THROTTLE_TARGET_CPA_MULTIPLIER * campaign.target_cpa
            ):
                return None
            summary = (
                "Daily budget is too tight for target_cpa to bid the customer-set target."
            )
            rationale = (
                f"When daily_budget is small relative to target_cpa (under "
                f"{BUDGET_THROTTLE_TARGET_CPA_MULTIPLIER:.0f}× target), the bidder lowers "
                "its effective target internally to avoid exhausting budget early. The "
                "result is a lower bid and lower win rate. Raise the budget so the "
                "customer-set target_cpa governs."
            )
        elif campaign.bid_strategy == BidStrategy.TARGET_ROAS:
            if spend_fraction >= BUDGET_THROTTLE_TARGET_ROAS_SPEND_FRACTION_MAX:
                return None
            summary = (
                "Daily budget is too tight for target_roas to bid the customer-set target."
            )
            rationale = (
                "When the budget binds, target_roas raises its effective target "
                "internally to avoid burning budget on lower-value auctions. The "
                "result is a lower bid and lower win rate. Raise the budget so the "
                "customer-set target_roas governs."
            )
        elif campaign.bid_strategy == BidStrategy.MANUAL_CPC:
            summary = "Manual CPC bid is too low for the auction landscape."
            rationale = (
                "manual_cpc holds the bid fixed — when the auction's clearing price "
                "rises above the manual bid, win rate falls. Raise the max_cpc bid "
                "to compete."
            )
        else:
            return None

        facts = [
            f"win rate is {metrics.win_rate:.0%} (below {BUDGET_THROTTLE_WIN_RATE_MAX:.0%} threshold)",
            f"daily budget is ${campaign.daily_budget:,.0f}",
            f"spent ${metrics.spend:,.0f} of ${budget_for_window:,.0f} budget over "
            f"{metrics.window_days:.0f} days ({spend_fraction:.0%})",
        ]
        if campaign.target_cpa is not None:
            facts.append(f"target CPA is ${campaign.target_cpa:.2f}")
        if campaign.target_roas is not None:
            facts.append(f"target ROAS is {campaign.target_roas:.2f}")

        action = (
            "raise_max_cpc"
            if campaign.bid_strategy == BidStrategy.MANUAL_CPC
            else "increase_daily_budget"
        )
        return Hypothesis(
            name=self.name,
            summary=summary,
            confidence=CONFIDENCE_HIGH,
            evidence=_facts_to_evidence(
                facts, ["win_rate", "daily_budget", "spend", "target_cpa", "target_roas"]
            ),
            suggested_fix=SuggestedFix(
                action=action,
                params={
                    "current_daily_budget": campaign.daily_budget,
                    "proposed_daily_budget": round(campaign.daily_budget * 1.5, 2),
                },
                rationale=rationale,
                risk_level=Severity.WARNING,
                requires_human=True,
                expected_outcome=(
                    "Win rate should rise toward the strategy's natural level and "
                    "volume should follow."
                ),
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Inventory constrained (winning everything we bid on)
# ---------------------------------------------------------------------------


class InventoryConstrainedRule:
    """Win rate near 100% with spend well under budget means the campaign is
    out of inventory in its current targeting. Expanding targeting unlocks more
    auctions; raising the bid would not."""

    name = "inventory_constrained"
    applicable_anomaly_kinds = {"conversions_dropped", "spend_under_budget"}

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        if campaign.bid_strategy not in (BidStrategy.MAX_CONVERSIONS, BidStrategy.MANUAL_CPC):
            return None
        if metrics.win_rate < INVENTORY_CONSTRAINED_WIN_RATE_MIN:
            return None
        budget_for_window = campaign.daily_budget * metrics.window_days
        spend_fraction = (
            metrics.spend / budget_for_window if budget_for_window > 0 else 1.0
        )
        if spend_fraction >= INVENTORY_CONSTRAINED_SPEND_FRACTION_MAX:
            return None

        facts = [
            f"win rate is {metrics.win_rate:.0%} (above {INVENTORY_CONSTRAINED_WIN_RATE_MIN:.0%} "
            "threshold — campaign wins almost every auction it enters)",
            f"spent ${metrics.spend:,.0f} of ${budget_for_window:,.0f} budget over "
            f"{metrics.window_days:.0f} days ({spend_fraction:.0%})",
            "high win rate + low spend means there are not enough matching auctions to fill the budget",
        ]
        return Hypothesis(
            name=self.name,
            summary="Inventory is the bottleneck — targeting is too narrow.",
            confidence=CONFIDENCE_HIGH,
            evidence=_facts_to_evidence(facts, ["win_rate", "spend", "daily_budget"]),
            suggested_fix=SuggestedFix(
                action="expand_targeting",
                params={"areas": ["keywords", "geo", "audiences"]},
                rationale=(
                    "Winning nearly every auction with budget left over means the campaign "
                    "isn't seeing enough matching auctions. Expand targeting (add keywords, "
                    "broaden geo, layer in similar audiences) to unlock more inventory. "
                    "Raising the bid wouldn't help — there's nothing left to win."
                ),
                risk_level=Severity.WARNING,
                requires_human=True,
                expected_outcome="Auction volume rises, spend approaches budget, conversions/clicks scale up.",
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Attribution window change masquerading as conversion drop
# ---------------------------------------------------------------------------


class AttributionWindowChangeRule:
    """Shrinking the attribution window mechanically reduces reported
    conversions/value even when underlying performance is unchanged. Forces the
    conversion model to re-learn against the new distribution."""

    name = "attribution_window_change"
    applicable_anomaly_kinds = QUALITY_ANOMALIES

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        attribution_changes = _changes_to_field(recent_changes, "attribution_window_days")
        if not attribution_changes:
            return None
        most_recent = max(attribution_changes, key=lambda c: c.timestamp)
        age = _now_for(metrics) - most_recent.timestamp
        if age > timedelta(days=ATTRIBUTION_CHANGE_LOOKBACK_DAYS):
            return None

        try:
            old_window = int(most_recent.old_value)
            new_window = int(most_recent.new_value)
            shrunk = new_window < old_window
        except (TypeError, ValueError):
            shrunk = False

        confidence = CONFIDENCE_HIGH if shrunk else CONFIDENCE_MEDIUM
        days_ago = max(int(age.total_seconds() // 86400), 0)
        facts = [
            f"attribution window changed {days_ago}d ago: "
            f"{most_recent.old_value} → {most_recent.new_value}",
            "shrinking the window reduces measured conversions even when behavior is unchanged — "
            "the bidder must re-learn pCVR against the new distribution",
        ]
        return Hypothesis(
            name=self.name,
            summary="Attribution window change is forcing the conversion model to re-ramp.",
            confidence=confidence,
            evidence=_facts_to_evidence(facts, ["recent_changes", "attribution_window_days"]),
            suggested_fix=SuggestedFix(
                action="explain_artifact_and_wait",
                params={"min_window_cycles": 1},
                rationale=(
                    "Part of the drop is a measurement artifact (shorter window captures "
                    "fewer conversions) and part is the bidder relearning pCVR against the "
                    "new distribution. Wait until at least one full new-window cycle has "
                    "elapsed before judging."
                ),
                risk_level=Severity.INFO,
                requires_human=False,
                expected_outcome=(
                    "Apparent conversion volume should stabilize once the comparison window "
                    "is fully inside the new attribution setting."
                ),
            ),
        )


# ---------------------------------------------------------------------------
# Rule — Conversion tracking change forces model re-ramp
# ---------------------------------------------------------------------------


class ConversionTrackingChangeRule:
    """A new conversion tracking id or event redefines the conversion signal.
    Historical training data no longer applies — model re-ramps for ~5–10 days.
    Same mechanism family as attribution-window changes."""

    name = "conversion_tracking_change"
    applicable_anomaly_kinds = QUALITY_ANOMALIES
    TRACKING_FIELDS = {"conversion_tracking_id", "conversion_event"}

    def applies_to(self, anomaly: Anomaly) -> bool:
        return anomaly.kind in self.applicable_anomaly_kinds

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        recent_changes: list[CampaignChange],
    ) -> Hypothesis | None:
        tracking_changes = [
            c for c in recent_changes if c.field_changed in self.TRACKING_FIELDS
        ]
        if not tracking_changes:
            return None
        most_recent = max(tracking_changes, key=lambda c: c.timestamp)
        age = _now_for(metrics) - most_recent.timestamp
        if age <= timedelta(days=TRACKING_CHANGE_HIGH_DAYS):
            confidence = CONFIDENCE_HIGH
        elif age <= timedelta(days=TRACKING_CHANGE_MEDIUM_DAYS):
            confidence = CONFIDENCE_MEDIUM
        else:
            return None

        days_ago = max(int(age.total_seconds() // 86400), 0)
        facts = [
            f"{most_recent.field_changed} changed {days_ago}d ago: "
            f"{most_recent.old_value!r} → {most_recent.new_value!r}",
            "the bidding model treats a new conversion id as a fresh signal — "
            "historical training data no longer applies",
            "expect 5–10 days of elevated CPA / lower volume while the model re-learns",
        ]
        return Hypothesis(
            name=self.name,
            summary="Conversion tracking change is forcing the bidding model to re-ramp.",
            confidence=confidence,
            evidence=_facts_to_evidence(facts, ["recent_changes", "conversion_event"]),
            suggested_fix=SuggestedFix(
                action="wait",
                params={"min_days": 5, "max_days": 10},
                rationale=(
                    "The model is re-learning against the new conversion signal. "
                    "Changing bids on top of this will compound the instability."
                ),
                risk_level=Severity.INFO,
                requires_human=False,
                expected_outcome="Performance should recover within 5–10 days of the tracking change.",
            ),
        )


# ---------------------------------------------------------------------------
# Default rule set
# ---------------------------------------------------------------------------


def default_rules() -> list:
    """Order matters for human readability of the resulting hypothesis list,
    but the engine sorts by confidence so the order doesn't change outcomes.
    "False alarm" / contract checks come first so the demo's framing matches
    what an experienced media-buyer would say first."""
    return [
        # False-alarm / contract checks
        PerformanceWithinToleranceRule(),
        StrategyContractMismatchRule(),
        # Phase / setup-change family
        StillInLearningPhaseRule(),
        RecentBidChangeReactionRule(),
        # Strategy-specific bid/budget mechanics
        TargetTooAggressiveRule(),
        BudgetExhaustedEarlyRule(),
        BudgetThrottlingBidsRule(),
        InventoryConstrainedRule(),
        # Conversion model setup changes
        AttributionWindowChangeRule(),
        ConversionTrackingChangeRule(),
    ]
