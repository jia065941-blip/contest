"""Component-local guard that preserves one active L searcher per lane.

The guard consumes only the frozen plan plus the current communication
component reports already available to ``step_group``.  It does not inspect
hidden objectives, engine truth, health outside the component, or evaluator
state.  It only prevents a new hidden-target handoff from consuming the last
searching L in a lane.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LaneGuardDecision:
    """Searchers protected in one current communication component."""

    protected_keys: frozenset[str]
    active_lanes: tuple[int, ...]
    searcher_count: int
    borrowable_keys: frozenset[str] = frozenset()


class LaneSearchGuard:
    """Keep one search-capable L per represented lane in each component."""

    def __init__(self, plan: dict, *, enabled: bool = False, release_completed=False, distance_fn=None):
        self.enabled = bool(enabled)
        self.release_completed = release_completed
        self.distance_fn = distance_fn
        self.finished_routes = set()
        self.lane_count = int(plan.get("search", {}).get("lane_count", 0))
        self._unit = {}
        for unit in plan["units"]:
            if unit["role"] != "L":
                continue
            task = unit["task"]
            lane = task.get("lane")
            if lane is None:
                raise ValueError(f"L search unit lacks lane metadata: {unit['unit_key']}")
            index_text = unit["unit_key"][1:]
            index = int(index_text) if index_text.isdigit() else 0
            wave = index // max(1, self.lane_count)
            self._unit[unit["unit_key"]] = {
                "lane": int(lane),
                "static_keeper": bool(task.get("search_keeper", False)),
                "wave": wave,
            }
        self.metrics = {
            "calls": 0,
            "protected_lane_slots": 0,
            "filtered_attack_orders": 0,
            "prior_eligibility_blocks": 0,
            "prior_replacement_blocks": 0,
            "borrowable_keeper_slots": 0,
        }

    def decision(self, current: dict[str, dict]) -> LaneGuardDecision:
        """Select one current searcher per lane without crossing components."""

        if not self.enabled:
            return LaneGuardDecision(frozenset(), (), 0)
        by_lane: dict[int, list[tuple[tuple, str]]] = {}
        searcher_count = 0
        for key, report in current.items():
            metadata = self._unit.get(key)
            if metadata is None:
                continue
            if not report.get("visible", True) or report.get("health", 1) <= 0:
                continue
            task = report.get("task") or {}
            if task.get("kind") != "search" or task.get("target_id") is not None:
                continue
            lane = int(task.get("lane", metadata["lane"]))
            if self.release_completed:
                points = task.get('l_search_original_waypoints') or task.get('waypoints') or []
                if (points and not task.get('l_search_gap_repair')
                    and int(task.get('waypoint_index',0)) >= len(points)-1
                    and self.distance_fn(report['position'][:2],points[-1]) <= 2000):
                    self.finished_routes.add(key)
                if key in self.finished_routes or task.get('l_search_gap_repair'):
                    continue
            # Prefer the original wave-0 keeper, then the earliest surviving
            # same-lane wave.  The stable key makes component reunion deterministic.
            rank = (
                not bool(task.get("search_keeper", metadata["static_keeper"])),
                metadata["wave"],
                key,
            )
            by_lane.setdefault(lane, []).append((rank, key))
            searcher_count += 1
        protected = frozenset(min(rows)[1] for rows in by_lane.values())
        # A keeper is safely borrowable only when another currently visible,
        # uncommitted searcher in the same lane can take over immediately.
        borrowable = frozenset(min(rows)[1] for rows in by_lane.values() if len(rows) >= 2)
        self.metrics["calls"] += 1
        self.metrics["protected_lane_slots"] += len(protected)
        self.metrics["borrowable_keeper_slots"] += len(borrowable)
        return LaneGuardDecision(
            protected_keys=protected,
            active_lanes=tuple(sorted(by_lane)),
            searcher_count=searcher_count,
            borrowable_keys=borrowable,
        )

    def filter_orders(
        self,
        response: dict,
        current: dict[str, dict],
    ) -> tuple[dict, LaneGuardDecision]:
        """Compute protection without shrinking a frozen three-L proposal.

        The prior receives the protected roles as ineligible and may select
        legal redundant roles.  Removing an original role here can turn a
        three-unit primary wave into a two-unit partial proposal, which the
        frozen planner intentionally defers.
        """

        decision = self.decision(current)
        if not decision.protected_keys:
            return response, decision
        nominated = {
            key
            for key, order in response.get("orders", {}).items()
            if key in decision.protected_keys and order.get("kind") == "attack"
        }
        self.metrics["filtered_attack_orders"] += 0
        # Keep the count auditable without changing the stable audit schema.
        self.metrics.setdefault("protected_attack_nominations", 0)
        self.metrics["protected_attack_nominations"] += len(nominated)
        return response, decision

    def prior_eligible(self, key: str, available: bool, decision: LaneGuardDecision) -> bool:
        """Apply the same protection to prior replacement-role selection."""

        if available and key in decision.protected_keys:
            self.metrics["prior_eligibility_blocks"] += 1
            return False
        return available

    def allow_replacement(self, key: str, decision: LaneGuardDecision) -> bool:
        """Final defensive check before committing a native handoff."""

        if key in decision.protected_keys:
            self.metrics["prior_replacement_blocks"] += 1
            return False
        return True

    def audit(self) -> dict:
        return {
            "enabled": self.enabled,
            "scope": "current communication component L lanes only",
            "lane_count": self.lane_count,
            "policy": "protect one current searcher per represented lane",
            "uses_engine_truth": False,
            "release_completed_routes": self.release_completed,
            "finished_routes": sorted(self.finished_routes),
            "metrics": dict(self.metrics),
        }
