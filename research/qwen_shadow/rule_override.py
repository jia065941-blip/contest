"""Experimental online rule policy for native full-simulator diagnosis."""

from __future__ import annotations

import atexit
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .knowledge import KnowledgeBase


_INSTALLED = False
_KNOWLEDGE = KnowledgeBase()
_WRITERS: dict[tuple[int, str], int] = {}


def _close_writers() -> None:
    for descriptor in tuple(_WRITERS.values()):
        try:
            os.close(descriptor)
        except OSError:
            pass
    _WRITERS.clear()


atexit.register(_close_writers)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_writers)


def _write(row: dict[str, Any]) -> None:
    root = os.environ.get("QWEN_RULE_OVERRIDE_DIR")
    if not root:
        raise RuntimeError("QWEN_RULE_OVERRIDE_DIR is required")
    folder = Path(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"trace-{os.getpid()}.jsonl"
    data = (
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")
    key = (os.getpid(), str(path))
    descriptor = _WRITERS.get(key)
    if descriptor is None:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        _WRITERS[key] = descriptor
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        view = view[written:]


def install(base_agents: Any) -> None:
    """Replace only policy.select_action while retaining Motion action plumbing."""

    global _INSTALLED
    if _INSTALLED:
        return
    motion_class = base_agents.Motion
    original_action = motion_class.action

    def rule_action(self: Any, agent: Any, goal: Any):
        captured: dict[str, Any] = {}
        original_select = self.policy.select_action

        def select(observation: np.ndarray, action_mask: np.ndarray) -> int:
            values = np.asarray(observation, dtype=np.float32)
            mask = np.asarray(action_mask, dtype=np.bool_)
            decision = _KNOWLEDGE.decide(values.tolist())
            requested = int(decision.action)
            if mask[requested]:
                selected = requested
                fallback = False
            else:
                allowed = np.flatnonzero(mask).tolist()
                if not allowed:
                    raise RuntimeError("native motion mask has no legal action")
                selected = 1 if 1 in allowed else int(allowed[0])
                fallback = True
            captured.update(
                observation=values.copy(),
                action_mask=mask.copy(),
                requested_action=requested,
                selected_action=selected,
                fallback=fallback,
                reasons=decision.reasons,
                urgent_count=decision.urgent_count,
                terminal_mode=decision.terminal_mode,
            )
            return selected

        self.policy.select_action = select
        try:
            result = original_action(self, agent, goal)
        finally:
            self.policy.select_action = original_select
        observation = captured["observation"].tolist()
        state_bytes = json.dumps(
            observation, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        latest = agent.latest_observation or {}
        own = latest.get("self") or {}
        _write(
            {
                "schema_version": "native-rule-override-v1",
                "knowledge_version": _KNOWLEDGE.version,
                "knowledge_sha256": _KNOWLEDGE.sha256,
                "state_sha256": hashlib.sha256(state_bytes).hexdigest(),
                "pid": os.getpid(),
                "arm": os.environ.get("RSI_ARM", "unknown"),
                "step": int(latest.get("step", -1)),
                "agent_id": int(agent.agent_id),
                "entity_id": int(agent.entity_id),
                "entity_type": int(own.get("type", -1)),
                "observation": observation,
                "action_mask": captured["action_mask"].astype(int).tolist(),
                "requested_rule_action": captured["requested_action"],
                "executed_action": captured["selected_action"],
                "mask_fallback": captured["fallback"],
                "knowledge_reasons": list(captured["reasons"]),
                "urgent_count": captured["urgent_count"],
                "terminal_mode": captured["terminal_mode"],
                "executed_acc": float(result[2]),
                "ppo_select_action_called": False,
            }
        )
        return result

    motion_class.action = rule_action
    _INSTALLED = True

