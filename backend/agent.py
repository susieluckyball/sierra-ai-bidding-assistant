"""Async streaming tool-call agent.

`Agent.run_turn(user_message, history, snapshot_context)` is an async generator
yielding EventTrace objects. The events are simultaneously appended to the
shared TrajectoryLogger (so /escalate can reference a full trajectory_id) and
streamed to the frontend via SSE.

Stateless across turns — the FastAPI layer owns the message history and passes
it in. That makes the agent trivially horizontally scalable in production.

The system prompt is fixed; per-turn snapshot context is injected as the first
user-role message before the user's actual message. That keeps the SYSTEM
prompt cacheable in production and makes context grounding explicit.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import anthropic

from backend.domain import RunConfig
from backend.tools import Tools
from backend.trajectory import EventTrace, new_event

MAX_TOKENS = 2048
MAX_TOOL_LOOPS = 8


SYSTEM_PROMPT = """\
You are an Autobidding Diagnostic Assistant. The user is an advertiser looking
at a campaign snapshot you just generated. Your job is to explain the snapshot,
answer follow-up questions, and tell the advertiser what fix to apply (or to
escalate). You do NOT apply fixes yourself — the advertiser makes the change
in their own console. That keeps blast radius tiny and the user in control.

# Hard rules

1. The diagnostic engine is the source of truth, not your own reasoning. The
   system prompt only contains a snapshot summary (anomaly kinds and headline
   metrics) — the full diagnosis lives behind the run_diagnostic tool. Call it
   on the first turn of every conversation, and again whenever the user asks
   about hypotheses, evidence, or fixes. Do not invent evidence. Do not
   contradict the engine.

2. Quote evidence facts and hypothesis names verbatim from tool results. The
   exact wording is load-bearing for trust.

3. Each suggested_fix carries a `requires_human` flag. Pass it through clearly:
     - requires_human=False → "you can do this directly in the campaign console"
     - requires_human=True  → "this needs verification we can't do from here"
   Either way, give the advertiser the concrete steps; do not try to apply.

4. When run_diagnostic returns should_escalate=True, summarize what's known
   and call escalate to hand off to a human specialist.

# Style

- Brief, plain English. The advertiser is operational, not technical.
- Lead with the answer in one sentence, then the evidence, then the next step.
- Never invent metrics. If you need a number, fetch it via a tool.
- When two hypotheses are tied at high confidence, ask the advertiser ONE
  clarifying question that would disambiguate them, before recommending.
"""


def _build_system_prompt(snapshot_context: dict | None) -> str:
    if not snapshot_context:
        return SYSTEM_PROMPT
    return (
        SYSTEM_PROMPT
        + "\n# Current focus\n\n"
        + "The user is viewing this snapshot:\n```json\n"
        + json.dumps(snapshot_context, indent=2, default=str)
        + "\n```\n"
    )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class Agent:
    def __init__(self, config: RunConfig, tools: Tools):
        self.config = config
        self.tools = tools
        self.client = anthropic.AsyncAnthropic()

    async def run_turn(
        self,
        user_message: str,
        *,
        history: list[dict] | None = None,
        snapshot_context: dict | None = None,
    ) -> AsyncIterator[EventTrace]:
        messages: list[dict] = list(history or [])
        messages.append({"role": "user", "content": user_message})
        system = _build_system_prompt(snapshot_context)

        yield self._emit(
            "user", summary=user_message[:120], payload={"text": user_message}
        )

        try:
            async for ev in self._tool_loop(messages, system):
                yield ev
        except Exception as exc:
            yield self._emit(
                "error",
                summary=f"{type(exc).__name__}: {exc}",
                payload={"exception": repr(exc)},
            )
            raise

    # ------------------------------------------------------------------ loop

    async def _tool_loop(
        self, messages: list[dict], system: str
    ) -> AsyncIterator[EventTrace]:
        for _ in range(MAX_TOOL_LOOPS):
            assistant_text, tool_uses = "", []
            async for ev, payload in self._stream_one(messages, system):
                if ev is not None:
                    yield ev
                if payload is not None:
                    assistant_text, tool_uses = payload

            if not tool_uses:
                yield self._emit(
                    "done", summary="turn complete", payload={"text": assistant_text}
                )
                return

            tool_results: list[dict[str, Any]] = []
            for tu in tool_uses:
                yield self._emit(
                    "tool_call",
                    summary=_summarize_call(tu["name"], tu["input"]),
                    payload={"id": tu["id"], "name": tu["name"], "input": tu["input"]},
                )
                result = self.tools.handle(tu["name"], tu["input"])
                yield self._emit(
                    "tool_result",
                    summary=_summarize_result(tu["name"], result),
                    payload={"id": tu["id"], "name": tu["name"], "result": result},
                )
                if tu["name"] == "escalate":
                    yield self._emit(
                        "escalation",
                        summary=f"escalated: {tu['input'].get('reason', '')[:80]}",
                        payload={
                            "reason": tu["input"].get("reason"),
                            "campaign_id": tu["input"].get("campaign_id"),
                        },
                    )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": json.dumps(result, default=str),
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        yield self._emit(
            "error",
            summary=f"hit MAX_TOOL_LOOPS={MAX_TOOL_LOOPS}",
            payload={"message": "agent exceeded tool-use loop cap"},
        )

    # ------------------------------------------------------------------ stream

    async def _stream_one(
        self, messages: list[dict], system: str
    ) -> AsyncIterator[tuple[EventTrace | None, tuple[str, list[dict]] | None]]:
        """Streams one model call. Yields (event, None) for live deltas /
        finished text blocks, and finally (None, (assistant_text, tool_uses))
        once the message closes."""
        async with self.client.messages.stream(
            model=self.config.model,
            max_tokens=MAX_TOKENS,
            system=system,
            tools=Tools.SCHEMAS,
            messages=messages,
        ) as stream:
            async for event in stream:
                if (
                    event.type == "content_block_delta"
                    and getattr(event.delta, "type", None) == "text_delta"
                ):
                    yield (self._emit_delta(event.delta.text), None)
            final = await stream.get_final_message()

        text_parts: list[str] = []
        tool_uses: list[dict] = []
        history_blocks: list[dict] = []
        for block in final.content:
            if block.type == "text":
                text_parts.append(block.text)
                history_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_uses.append({"id": block.id, "name": block.name, "input": block.input})
                history_blocks.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )

        assistant_text = "".join(text_parts).strip()
        if assistant_text:
            yield (
                self._emit(
                    "assistant_text",
                    summary=assistant_text[:120],
                    payload={"text": assistant_text},
                ),
                None,
            )
        # Append the assistant turn to messages so the next loop iteration
        # has full context (this mutates the caller's list — that's what we want).
        messages.append({"role": "assistant", "content": history_blocks})
        yield (None, (assistant_text, tool_uses))

    # ------------------------------------------------------------------ utils

    def _emit(self, kind: str, *, summary: str, payload: dict[str, Any]) -> EventTrace:
        """Emit a canonical, sequenced, logged event."""
        tid = self.tools.trajectory_id
        seq = self.tools.trajectory_logger.next_seq(tid) if tid else None
        ev = new_event(kind, summary=summary, payload=payload, seq=seq)
        if tid:
            self.tools.trajectory_logger.append(tid, ev)
        return ev

    @staticmethod
    def _emit_delta(text: str) -> EventTrace:
        """Streaming text delta — purely transient. Not seqed (seq=0), not
        appended to the trajectory log. The canonical record of assistant text
        is the assistant_text event emitted once the block closes."""
        return EventTrace(
            seq=0,
            type="assistant_delta",
            timestamp=datetime.now(timezone.utc),
            summary="",
            payload={"delta": text},
        )


# ---------------------------------------------------------------------------
# Side-panel summarizers
# ---------------------------------------------------------------------------


def _summarize_call(name: str, inp: dict) -> str:
    if name == "run_diagnostic":
        return f"run_diagnostic({inp.get('campaign_id')})"
    if name == "get_campaign":
        return f"get_campaign({inp.get('campaign_id')})"
    if name == "get_campaign_metrics":
        return f"get_campaign_metrics({inp.get('campaign_id')}, window_hours={inp.get('window_hours', 24)})"
    if name == "get_recent_changes":
        return f"get_recent_changes({inp.get('campaign_id')})"
    if name == "escalate":
        return f"escalate({inp.get('campaign_id')}: {inp.get('reason', '')[:60]})"
    return f"{name}(...)"


def _summarize_result(name: str, result: dict) -> str:
    if "error" in result:
        return f"{name} → error: {result['error'][:80]}"
    if name == "run_diagnostic":
        n = len(result.get("hypotheses", []))
        esc = result.get("should_escalate")
        if esc:
            return f"diagnostic: should_escalate (overall_conf={result.get('overall_confidence')})"
        if n == 0:
            return "diagnostic: no anomalies"
        top = result["hypotheses"][0]
        return f"diagnostic: {n} hyp, top={top['name']}({top['confidence']})"
    if name == "escalate":
        return f"escalated (action_id={result.get('action_id')})"
    if name == "get_campaign":
        return f"campaign: {result.get('id')} status={result.get('status')}"
    if name == "get_campaign_metrics":
        return (
            f"metrics: window={result.get('window_hours')}h spend={result.get('spend')} "
            f"conv={result.get('conversions')} cpa={result.get('cpa')}"
        )
    if name == "get_recent_changes":
        return f"{len(result.get('changes', []))} change(s)"
    return f"{name} ok"
