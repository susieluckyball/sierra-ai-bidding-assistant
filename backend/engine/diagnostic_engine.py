"""DiagnosticEngine — pure orchestration over a list of rules.

Takes dataclasses in, returns a structured DiagnosisReport. No LLM, no DB,
no logging. The engine is the audit boundary: deterministic, replayable,
unit-tested independently of the LLM.

Logic:
  1. Filter rules by `applies_to(anomaly)` against any of the triggering anomalies.
  2. Evaluate each applicable rule once.
  3. Sort firing hypotheses by confidence, descending.
  4. should_escalate = no hypothesis crosses ESCALATION_THRESHOLD.
  5. overall_confidence = max hypothesis confidence (or 0).
"""

from __future__ import annotations

from typing import Protocol

from backend.domain import (
    Anomaly,
    Campaign,
    CampaignChange,
    CampaignMetrics,
    DiagnosisReport,
    ESCALATION_THRESHOLD,
    Hypothesis,
)


class Rule(Protocol):
    name: str

    def applies_to(self, anomaly: Anomaly) -> bool: ...

    def evaluate(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        changes: list[CampaignChange],
    ) -> Hypothesis | None: ...


class DiagnosticEngine:
    def __init__(self, rules: list[Rule]):
        self.rules = rules

    def diagnose(
        self,
        campaign: Campaign,
        metrics: CampaignMetrics,
        changes: list[CampaignChange],
        anomalies: list[Anomaly],
    ) -> DiagnosisReport:
        # A rule is applicable if it claims relevance to ANY triggering anomaly.
        applicable = [
            r for r in self.rules
            if any(r.applies_to(a) for a in anomalies)
        ] if anomalies else []

        hypotheses: list[Hypothesis] = []
        for rule in applicable:
            h = rule.evaluate(campaign, metrics, changes)
            if h is not None:
                hypotheses.append(h)

        hypotheses.sort(key=lambda h: h.confidence, reverse=True)

        overall_confidence = max((h.confidence for h in hypotheses), default=0.0)
        should_escalate = bool(anomalies) and overall_confidence < ESCALATION_THRESHOLD

        return DiagnosisReport(
            campaign_id=campaign.id,
            triggering_anomalies=anomalies,
            hypotheses=hypotheses,
            overall_confidence=overall_confidence,
            should_escalate=should_escalate,
        )
