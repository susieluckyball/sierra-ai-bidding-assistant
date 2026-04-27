"""Pure diagnostic engine + the rules it orchestrates.

Re-exports the public API so callers can do:
    from backend.engine import DiagnosticEngine, default_rules, Rule
"""

from backend.engine.diagnostic_engine import DiagnosticEngine, Rule
from backend.engine.rules import (
    AttributionWindowChangeRule,
    BudgetExhaustedEarlyRule,
    BudgetThrottlingBidsRule,
    ConversionTrackingChangeRule,
    InventoryConstrainedRule,
    PerformanceWithinToleranceRule,
    RecentBidChangeReactionRule,
    StillInLearningPhaseRule,
    StrategyContractMismatchRule,
    TargetTooAggressiveRule,
    default_rules,
)

__all__ = [
    "DiagnosticEngine",
    "Rule",
    "default_rules",
    "AttributionWindowChangeRule",
    "BudgetExhaustedEarlyRule",
    "BudgetThrottlingBidsRule",
    "ConversionTrackingChangeRule",
    "InventoryConstrainedRule",
    "PerformanceWithinToleranceRule",
    "RecentBidChangeReactionRule",
    "StillInLearningPhaseRule",
    "StrategyContractMismatchRule",
    "TargetTooAggressiveRule",
]
