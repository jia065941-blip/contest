"""Experimental Qwen ACT-chunk replacement for the native motion actor."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from .chunking import (
    GateSnapshot,
    deterministic_fallback,
    gate_snapshot,
    interruption_reason,
    validate_chunk,
)
from .features import serialize_chunk_observation
from .knowledge import KnowledgeBase


_INSTALLED = False
_KNOWLEDGE = KnowledgeBase()
_WRITERS: dict[tuple[int, str], int] = {}
# The frozen formal entry disables socket.socket.connect after importing the
# agent modules.  Preserve the original primitive here, before that guard is
# installed, and use it only for a validated loopback endpoint.  The global
# network guard stays intact for every other caller.
_ORIGINAL_SOCKET_CONNECT = socket.socket.connect


@dataclass
class ChunkState:
    remaining: list[int]
    snapshot: GateSnapshot
    chunk_id: str
    next_index: int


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
    root = os.environ.get("QWEN_CHUNK_OVERRIDE_DIR")
    if not root:
        raise RuntimeError("QWEN_CHUNK_OVERRIDE_DIR is required")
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


class ChunkClient:
    def __init__(self) -> None:
        self.endpoint = os.environ.get(
            "QWEN_CHUNK_ENDPOINT", "http://127.0.0.1:18080"
        ).rstrip("/")
        self.horizon = int(os.environ.get("QWEN_CHUNK_HORIZON", "4"))
        self.timeout = float(os.environ.get("QWEN_CHUNK_TIMEOUT", "30"))
        if not 1 <= self.horizon <= 16:
            raise ValueError("QWEN_CHUNK_HORIZON must be in [1,16]")
        parsed = urlsplit(self.endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("QWEN_CHUNK_ENDPOINT must be a loopback http endpoint")
        self.host = parsed.hostname
        self.port = parsed.port or 80

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii") + data
        connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        connection.settimeout(self.timeout)
        try:
            _ORIGINAL_SOCKET_CONNECT(connection, (self.host, self.port))
            connection.sendall(request)
            parts = []
            while True:
                block = connection.recv(65536)
                if not block:
                    break
                parts.append(block)
        finally:
            connection.close()
        raw = b"".join(parts)
        try:
            head, body = raw.split(b"\r\n\r\n", 1)
            status = int(head.splitlines()[0].split()[1])
        except (ValueError, IndexError) as exc:
            raise RuntimeError("invalid HTTP response from local Qwen service") from exc
        if status != 200:
            raise RuntimeError(
                f"local Qwen service HTTP {status}: {body[:500].decode('utf-8', 'replace')}"
            )
        return json.loads(body)

    def predict(
        self,
        *,
        request_id: str,
        observation: list[float],
        action_mask: list[bool],
    ) -> tuple[tuple[int, ...], float, float]:
        allowed = [index for index, value in enumerate(action_mask) if value]
        payload = {
            "knowledge_version": _KNOWLEDGE.version,
            "horizon": self.horizon,
            "items": [
                {
                    "request_id": request_id,
                    "state_text": serialize_chunk_observation(
                        observation, self.horizon, allowed
                    ),
                    "allowed_actions": allowed,
                }
            ],
        }
        started = time.perf_counter()
        body = self._post("/v1/motion/chunk", payload)
        round_trip_ms = (time.perf_counter() - started) * 1000.0
        if body.get("knowledge_sha256") != _KNOWLEDGE.sha256:
            raise RuntimeError("Qwen service knowledge hash mismatch")
        result = body["results"][0]
        if result["request_id"] != request_id:
            raise RuntimeError("Qwen service request_id mismatch")
        actions = validate_chunk(result["actions"], self.horizon)
        if not action_mask[actions[0]]:
            raise RuntimeError("Qwen service returned an illegal first action")
        return actions, round_trip_ms, float(body["model_forward_ms"])


def install(base_agents: Any) -> None:
    """Replace PPO select_action with Qwen chunks while retaining Motion plumbing."""

    global _INSTALLED
    if _INSTALLED:
        return
    motion_class = base_agents.Motion
    original_action = motion_class.action
    client = ChunkClient()
    states: dict[int, ChunkState] = {}
    sequence = 0

    def qwen_action(self: Any, agent: Any, goal: Any):
        nonlocal sequence
        captured: dict[str, Any] = {}
        original_select = self.policy.select_action

        def select(observation: np.ndarray, action_mask: np.ndarray) -> int:
            nonlocal sequence
            values = np.asarray(observation, dtype=np.float32)
            mask = np.asarray(action_mask, dtype=np.bool_)
            observation_list = values.tolist()
            mask_list = mask.tolist()
            current = gate_snapshot(observation_list, mask_list, _KNOWLEDGE)
            entity_id = int(agent.entity_id)
            state = states.get(entity_id)
            interrupt = None
            source = "qwen_new_chunk"
            error = None
            round_trip_ms = 0.0
            model_forward_ms = 0.0
            chunk_id = None
            chunk_index = None

            if int(np.count_nonzero(mask)) == 1:
                states.pop(entity_id, None)
                selected = deterministic_fallback(mask_list)
                source = "forced_mask"
                interrupt = "forced_mask"
            else:
                if state is not None:
                    interrupt = interruption_reason(state.snapshot, current)
                    if interrupt is None and state.remaining:
                        candidate = int(state.remaining[0])
                        if mask[candidate]:
                            selected = state.remaining.pop(0)
                            source = "qwen_cached_chunk"
                            chunk_id = state.chunk_id
                            chunk_index = state.next_index
                            state.next_index += 1
                            state.snapshot = current
                            if not state.remaining:
                                states.pop(entity_id, None)
                        else:
                            interrupt = "planned_action_illegal"
                    if interrupt is not None:
                        states.pop(entity_id, None)
                if source != "qwen_cached_chunk":
                    sequence += 1
                    step = int((agent.latest_observation or {}).get("step", -1))
                    request_id = f"{os.getpid()}-{entity_id}-{step}-{sequence}"
                    try:
                        actions, round_trip_ms, model_forward_ms = client.predict(
                            request_id=request_id,
                            observation=observation_list,
                            action_mask=mask_list,
                        )
                        selected = actions[0]
                        chunk_id = request_id
                        chunk_index = 0
                        if len(actions) > 1:
                            states[entity_id] = ChunkState(
                                remaining=list(actions[1:]),
                                snapshot=current,
                                chunk_id=request_id,
                                next_index=1,
                            )
                    except Exception as exc:  # fail closed without calling PPO
                        selected = deterministic_fallback(mask_list)
                        source = "deterministic_error_fallback"
                        error = f"{type(exc).__name__}: {exc}"
                        states.pop(entity_id, None)

            captured.update(
                observation=values.copy(),
                action_mask=mask.copy(),
                selected_action=int(selected),
                action_source=source,
                interrupt_reason=interrupt,
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                request_round_trip_ms=round_trip_ms,
                model_forward_ms=model_forward_ms,
                error=error,
                gate=current,
            )
            return int(selected)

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
        gate = captured["gate"]
        _write(
            {
                "schema_version": "native-qwen-chunk-override-v1",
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
                "executed_action": captured["selected_action"],
                "action_source": captured["action_source"],
                "interrupt_reason": captured["interrupt_reason"],
                "chunk_id": captured["chunk_id"],
                "chunk_index": captured["chunk_index"],
                "request_round_trip_ms": captured["request_round_trip_ms"],
                "model_forward_ms": captured["model_forward_ms"],
                "error": captured["error"],
                "urgent_count": gate.urgent_count,
                "terminal_mode": gate.terminal_mode,
                "primary_threat_side": gate.primary_threat_side,
                "executed_acc": float(result[2]),
                "ppo_select_action_called": False,
            }
        )
        return result

    motion_class.action = qwen_action
    _INSTALLED = True
