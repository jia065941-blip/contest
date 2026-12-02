from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
import atexit

import numpy as np

from . import SCHEMA_VERSION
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


def _write_row(row: dict[str, Any]) -> None:
    root = os.environ.get("QWEN_SHADOW_DURABLE_DIR")
    if not root:
        return
    folder = Path(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"trace-{os.getpid()}.jsonl"
    payload = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = (payload + "\n").encode("utf-8")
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
    """Capture PPO inputs and outputs while preserving the original action path."""

    global _INSTALLED
    if _INSTALLED:
        return
    motion_class = base_agents.Motion
    original_action = motion_class.action

    def shadow_action(self: Any, agent: Any, goal: Any):
        captured: dict[str, Any] = {}
        original_select = self.policy.select_action

        def select(observation: np.ndarray, action_mask: np.ndarray) -> int:
            selected = int(original_select(observation, action_mask))
            captured.update(
                observation=np.asarray(observation, dtype=np.float32).copy(),
                action_mask=np.asarray(action_mask, dtype=np.bool_).copy(),
                ppo_action=selected,
            )
            return selected

        self.policy.select_action = select
        try:
            result = original_action(self, agent, goal)
        finally:
            self.policy.select_action = original_select
        observation = captured.get("observation")
        action_mask = captured.get("action_mask")
        # Keep every Motion call.  One-hot masks are not useful for single-step
        # policy agreement, but they are essential for reconstructing a legal,
        # contiguous teacher action chunk.
        if observation is not None:
            observation = np.asarray(observation, dtype=np.float32).tolist()
            decision = _KNOWLEDGE.decide(observation)
            state_bytes = json.dumps(
                observation, separators=(",", ":"), allow_nan=False
            ).encode("ascii")
            own = (agent.latest_observation or {}).get("self") or {}
            row = {
                "schema_version": SCHEMA_VERSION,
                "knowledge_version": _KNOWLEDGE.version,
                "knowledge_sha256": _KNOWLEDGE.sha256,
                "state_sha256": hashlib.sha256(state_bytes).hexdigest(),
                "pid": os.getpid(),
                "arm": os.environ.get("RSI_ARM", "unknown"),
                "step": int((agent.latest_observation or {}).get("step", -1)),
                "agent_id": int(agent.agent_id),
                "entity_id": int(agent.entity_id),
                "entity_type": int(own.get("type", -1)),
                "goal": [float(goal[0]), float(goal[1])],
                "observation": observation,
                "action_mask": np.asarray(action_mask, dtype=np.bool_)
                .astype(int)
                .tolist(),
                "legal_action_count": int(np.count_nonzero(action_mask)),
                "forced_action": int(np.count_nonzero(action_mask)) == 1,
                "ppo_action": int(captured["ppo_action"]),
                "knowledge_action": decision.action,
                "knowledge_reasons": list(decision.reasons),
                "urgent_count": decision.urgent_count,
                "terminal_mode": decision.terminal_mode,
                "executed_acc": float(result[2]),
            }
            _write_row(row)
        return result

    motion_class.action = shadow_action
    _INSTALLED = True

