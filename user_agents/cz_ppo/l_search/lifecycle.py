"""Legal-observation lifecycle transitions for L search units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class LifecycleTransition:
    unit_key: str
    step: int
    phase: str
    reason: str
    x_m: float
    remaining_life_s: int


class LSearchLifecycle:
    """Release individual L units after they reach the public forward boundary.

    This skill consumes only own public position, task state, remaining lifetime,
    and the public map rectangle.  It does not protect other lane members and
    never reads hidden nests or evaluator truth.
    """

    def __init__(self, adapter, *, enabled: bool = False, boundary_margin_m: float = 3000.0):
        self.adapter = adapter
        self.enabled = bool(enabled)
        self.boundary_margin_m = float(boundary_margin_m)
        self.forward_threshold_m = float(adapter.x_max) - self.boundary_margin_m
        self.strike_ready_keys: set[str] = set()
        self.events: list[LifecycleTransition] = []
        self.metrics = {
            "observe_calls": 0,
            "boundary_transitions": 0,
        }

    def observe(self, step: int, reports: Mapping[str, Mapping]) -> frozenset[str]:
        if not self.enabled:
            return frozenset()
        self.metrics["observe_calls"] += 1
        for key, report in reports.items():
            if not key.startswith("L") or key in self.strike_ready_keys:
                continue
            task = report.get("task") or {}
            if task.get("kind") != "search" or task.get("target_id") is not None:
                continue
            position = report.get("position")
            if position is None:
                continue
            public_position = report.get('public_position_m')
            x_m = (public_position[0] if public_position is not None
                   else self.adapter.to_new_point(position[:2])[0])
            budget_ready = (report.get('ultra_flight_budget') or {}).get('strike_ready', False)
            if float(x_m) < self.forward_threshold_m and not budget_ready:
                continue
            self.strike_ready_keys.add(key)
            reason = ('flight_range_reserve' if budget_ready
                      else 'public_forward_boundary_reached')
            metric = 'budget_transitions' if budget_ready else 'boundary_transitions'
            self.metrics[metric] = self.metrics.get(metric, 0)+1
            self.events.append(LifecycleTransition(
                unit_key=key,
                step=int(step),
                phase="strike_ready",
                reason=reason,
                x_m=float(x_m),
                remaining_life_s=int(report.get("remaining_life_s", 0)),
            ))
        return frozenset(self.strike_ready_keys)

    def audit(self) -> dict:
        return {
            "enabled": self.enabled,
            "scope": "individual L own public position and task only",
            "uses_hidden_target_truth": False,
            "boundary_margin_m": self.boundary_margin_m,
            "forward_threshold_m": self.forward_threshold_m,
            "strike_ready_keys": sorted(self.strike_ready_keys),
            "metrics": dict(self.metrics),
            "events": [event.__dict__ for event in self.events],
        }
