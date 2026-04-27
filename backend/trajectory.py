"""Trajectory event log.

`EventTrace` is the unit emitted by the agent loop and consumed by the SSE
stream + frontend trajectory panel. `TrajectoryLogger` is an in-memory store
keyed by `trajectory_id` so the EscalationPayload can reference a specific run.

Event types:
  user            advertiser message into a turn
  assistant_delta a single text delta from the streaming model
  assistant_text  the full text block once it finishes
  tool_call       the model invoked a tool
  tool_result     the tool returned (raw result attached)
  escalation      escalate_to_human was invoked (also surfaces a tool_result)
  done            turn complete (stop_reason == end_turn)
  error           caught exception in the loop
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import count
from typing import Any, Literal
from uuid import uuid4

EventType = Literal[
    "user",
    "assistant_delta",
    "assistant_text",
    "tool_call",
    "tool_result",
    "escalation",
    "done",
    "error",
]


# Fallback global counter for events emitted outside any trajectory context
# (rare — the agent always runs under a trajectory_id). Per-trajectory seq
# numbering happens via TrajectoryLogger.next_seq below.
_global_counter = count(1)


@dataclass
class EventTrace:
    seq: int
    type: EventType
    timestamp: datetime
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "type": self.type,
            "timestamp": self.timestamp.isoformat(),
            "summary": self.summary,
            "payload": self.payload,
        }


def new_event(
    type: EventType,
    summary: str,
    payload: dict[str, Any] | None = None,
    *,
    seq: int | None = None,
) -> EventTrace:
    return EventTrace(
        seq=seq if seq is not None else next(_global_counter),
        type=type,
        timestamp=datetime.now(timezone.utc),
        summary=summary,
        payload=payload or {},
    )


class TrajectoryLogger:
    """In-memory store of EventTrace lists keyed by trajectory_id.

    Each trajectory has its own monotonic seq counter starting at 1, so a
    fresh chat turn always shows #1 user → #2 assistant_text → #3 tool_call …
    in the panel, independent of how many turns came before.

    The agent appends here as it streams; /escalate references the id; the
    frontend trajectory panel reads via /trajectory/{id} for replay.
    """

    def __init__(self) -> None:
        self._runs: dict[str, list[EventTrace]] = {}
        self._counters: dict[str, int] = {}

    def new_trajectory(self) -> str:
        tid = uuid4().hex[:12]
        self._runs[tid] = []
        self._counters[tid] = 0
        return tid

    def next_seq(self, trajectory_id: str) -> int:
        """Increment and return the next 1-based seq for this trajectory."""
        self._counters[trajectory_id] = self._counters.get(trajectory_id, 0) + 1
        return self._counters[trajectory_id]

    def append(self, trajectory_id: str, event: EventTrace) -> None:
        self._runs.setdefault(trajectory_id, []).append(event)

    def get(self, trajectory_id: str) -> list[EventTrace]:
        return list(self._runs.get(trajectory_id, []))

    def all_ids(self) -> list[str]:
        return list(self._runs.keys())
