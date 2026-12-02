"""Shared action-chunk validation and event-interruption logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .knowledge import KnowledgeBase


@dataclass(frozen=True)
class GateSnapshot:
    action_mask: tuple[bool, bool, bool]
    urgent_count: int
    terminal_mode: bool
    primary_threat_side: int


def _primary_threat_side(observation: Sequence[float], urgent_count: int) -> int:
    if urgent_count <= 0:
        return 0
    values = [float(value) for value in observation]
    present = []
    for slot in range(8):
        token = values[6 + 9 * slot : 15 + 9 * slot]
        if token[0] > 0.5:
            present.append((token[1], token[7], token[6], abs(token[2]), token[2]))
    if not present:
        return 0
    bearing_sin = min(present) [-1]
    if bearing_sin > 0.05:
        return 1
    if bearing_sin < -0.05:
        return -1
    return 0


def gate_snapshot(
    observation: Sequence[float], action_mask: Sequence[bool], knowledge: KnowledgeBase
) -> GateSnapshot:
    mask = tuple(bool(value) for value in action_mask)
    if len(mask) != 3 or not any(mask):
        raise ValueError("action_mask must contain three values and one legal action")
    decision = knowledge.decide(observation)
    return GateSnapshot(
        action_mask=mask,  # type: ignore[arg-type]
        urgent_count=decision.urgent_count,
        terminal_mode=decision.terminal_mode,
        primary_threat_side=_primary_threat_side(
            observation, decision.urgent_count
        ),
    )


def interruption_reason(previous: GateSnapshot, current: GateSnapshot) -> str | None:
    if previous.action_mask != current.action_mask:
        return "action_mask_changed"
    if previous.terminal_mode != current.terminal_mode:
        return "terminal_mode_changed"
    if previous.urgent_count != current.urgent_count:
        return "urgent_count_changed"
    if previous.primary_threat_side != current.primary_threat_side:
        return "primary_threat_side_changed"
    return None


def validate_chunk(actions: Sequence[int], horizon: int) -> tuple[int, ...]:
    values = tuple(int(action) for action in actions)
    if len(values) != int(horizon):
        raise ValueError(f"expected {horizon} actions, got {len(values)}")
    if any(action not in (0, 1, 2) for action in values):
        raise ValueError("chunk actions must be in {0,1,2}")
    return values


def deterministic_fallback(action_mask: Sequence[bool]) -> int:
    mask = np.asarray(action_mask, dtype=np.bool_)
    allowed = np.flatnonzero(mask).tolist()
    if not allowed:
        raise RuntimeError("native motion mask has no legal action")
    return 1 if 1 in allowed else int(allowed[0])
