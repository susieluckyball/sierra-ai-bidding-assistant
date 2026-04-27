# Autobidding Diagnostic Assistant

Proactive monitoring assistant for ad-campaign autobidding.

The system scans campaigns, detects anomalies via cheap threshold checks, runs
a deterministic rule-based **diagnostic engine** that returns ranked hypotheses
with cited evidence and a tagged suggested fix, then either explains the
recommendation conversationally or escalates with a structured payload.

The agent diagnoses and suggests; **the advertiser applies the fix themselves**
in their own console. That keeps blast radius tiny and the user in control.

The LLM is a thin presenter and tool-orchestrator on top of the engine. The
engine itself is **pure** — no LLM, no I/O — so the same campaign shape always
produces the same ranked hypotheses, regardless of how the advertiser phrases
the question. That's the trust story.

## Quick start

Requires Python 3.11+.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"

export ANTHROPIC_API_KEY=sk-...
.venv/bin/uvicorn backend.main:app --reload --port 8000
```

Open <http://localhost:8000>. The DB seeds itself on first run.

## Run the engine tests (no API key needed)

```bash
.venv/bin/pytest backend/tests/ -v
```

13 tests cover all 4 rules and the engine's ranking + escalation behavior.

## Demo walkthrough

1. **Run Scan.** Three snapshot cards push into the feed:
   - **`search_brand_calm`** (green) — "All metrics on target." No diagnosis.
     *The agent doesn't cry wolf.*
   - **`display_acquisition_misbid`** (red) — CPA $70 vs $30 baseline (+133%),
     win rate 28% vs 62%. Two hypotheses fire:
     - `BidStrategyMismatch` · 0.76 · suggested fix `switch_bid_strategy` ·
       *advertiser-side* (you can do this in the campaign console).
     - `RecentChangeImpact` · 0.48 · suggested fix `revert_change` ·
       *needs verification* (you should confirm before reverting).
   - **`shopping_pixel_broken`** (yellow) — conversions = 0 with normal spend
     and CTR. Only `ConversionPixelLikelyBroken` fires at 0.50 — below the
     0.6 threshold, so the engine sets `should_escalate=True`. **[Escalate]**.
2. **Click Discuss in chat** on any card. Type *"why this hypothesis?"* —
   the agent calls `run_diagnostic` and walks through the engine's evidence,
   then tells you what change to make. The trajectory panel on the right
   populates live: #1 user → #2 assistant_text → #3 tool_call → #4
   tool_result → #5 assistant_text → #6 done. *Engine decides, LLM explains.*
3. **Click Escalate** on Campaign C → returns a structured `EscalationPayload`
   with symptoms, hypotheses considered, ruled-out hypotheses, suggested next
   steps, and a `trajectory_id` linking to the full agent reasoning trace.
   *That's what a human reads — not a chat log.*
4. **Click Reset** to wipe state and start fresh for the next demo run.

## Architecture

```
backend/
  main.py                       FastAPI: /campaigns /scan /chat (SSE) /escalate /reset /trajectory
  domain.py                     dataclasses + enums (single source of shape truth)
  agent.py                      async streaming tool-call loop
  tools.py                      Anthropic tool schemas + handlers (suggest-only — no apply)
  trajectory.py                 EventTrace + per-run logger (referenced from EscalationPayload)
  detector.py                   cheap pre-filter, runs every scan
  engine/                       ← the showpiece
    __init__.py                 re-exports DiagnosticEngine + default_rules
    diagnostic_engine.py        pure rule orchestration
    rules.py                    4 independently testable rule classes
  storage/
    __init__.py
    db.py                       SQLite + typed accessors; derived metrics computed on read
    seed.py                     3 demo campaigns (load-bearing fixtures)
  tests/test_engine.py          13 tests, no LLM
frontend/
  index.html                    3-pane layout
  app.js                        vanilla DOM + SSE reader
  style.css
```

### Talking points for code review

1. **The engine is pure — here are the unit tests.** Open
   `backend/tests/test_engine.py`. The rules are exercised against
   hand-built fixtures with no LLM involvement. This is the trust story.
2. **Detection and diagnosis are separated.** `AnomalyDetector` is cheap
   threshold checks that run continuously. `DiagnosticEngine` is the
   expensive rule evaluation that only runs when triggered. Same pattern as
   monitoring → paging → on-call.
3. **The escalation payload is structured.** See `EscalationPayload` in
   `domain.py` and the `/escalate` handler in `tools.py`. In production, a
   human reads this in their tool of choice. The `trajectory_id` links to
   the full agent reasoning trace for debugging.
4. **The agent explains; the engine decides.** The LLM doesn't second-guess
   the rule outputs — its job is to translate them into plain English and
   ask clarifying questions. The agent never applies fixes — the advertiser
   does, in their own console. Each suggested_fix surfaces a `requires_human`
   flag the agent passes through as guidance ("you can do this directly" vs
   "this needs verification first").

## Notes for production

- `/scan` becomes a scheduled job reading from a real metrics pipeline
  (Kafka → warehouse), not a SQLite snapshot.
- Notification delivery: Slack/email/in-product, not just chat.
- Anomaly dedup: Redis with TTL, not an in-memory dict.
- Rules: hot-reloadable, version-controlled, A/B-able. New rules go through
  shadow mode first.
- Eval harness: replay historical campaigns through the engine; LLM-judge the
  agent's explanations against a rubric. Required before prompt or rule
  changes.
- If/when an `apply` capability is reintroduced, gate it behind a separate
  service with idempotency keys, confirmation capture, and a per-tenant
  feature flag. The current design intentionally leaves writes to the
  advertiser's console.
- Observability: every snapshot, diagnosis, and tool call ships to a trace
  store keyed by `trajectory_id`.
