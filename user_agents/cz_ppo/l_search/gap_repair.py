"""Legal-observation coverage-gap repair for the frozen L search formation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, hypot, sqrt


@dataclass(frozen=True)
class GapRepairAssignment:
    unit_key: str
    component_size: int
    hole_cells: int
    entry_cell: tuple[int, int]
    exit_cell: tuple[int, int]
    old_waypoints: tuple[tuple[float, float], ...]
    assigned_step: int
    deadline_step: int
    route_distance_m: float


class ComponentGapRepair:
    """Assign a few feasible searchers to short, observed coverage gaps.

    The policy never reads hidden objectives. Coverage remains a per-unit
    ledger and is only unioned inside the current communication component.
    Assignment is gated by normalized front progress, heading, remaining
    lifetime and a caller-supplied attack reserve.
    """

    def __init__(
        self,
        adapter,
        *,
        enabled: bool = False,
        cell_size_m: float = 1000.0,
        trigger_step: int = 300,
        trigger_progress: float = 0.55,
        evaluation_interval_steps: int = 25,
        assignment_timeout_steps: int = 150,
        max_assignments: int = 12,
        assignments_per_component: int = 3,
        minimum_component_searchers: int = 10,
        max_hole_cells: int = 500,
        max_hole_width_m: float = 25_000.0,
        max_hole_height_m: float = 15_000.0,
        max_route_distance_m: float = 22_000.0,
        conservative_coverage: bool = False,
        reserved_keys: frozenset[str] = frozenset(),
        repeat_components: bool = False,
        repeat_cooldown_steps: int = 50,
        split_oversized_holes: bool = False,
        powered_deadline_step: int | None = None,
        powered_turn_reserve_steps: int = 20,
        extraction_corridor_priority: bool = False,
        extraction_priority_steps: int = 250,
    ):
        self.enabled = bool(enabled)
        self.adapter = adapter
        self.cell_size_m = float(cell_size_m)
        self.trigger_step = int(trigger_step)
        self.trigger_progress = float(trigger_progress)
        self.evaluation_interval_steps = max(1, int(evaluation_interval_steps))
        self.assignment_timeout_steps = int(assignment_timeout_steps)
        self.max_assignments = int(max_assignments)
        self.assignments_per_component = int(assignments_per_component)
        self.minimum_component_searchers = int(minimum_component_searchers)
        self.max_hole_cells = int(max_hole_cells)
        self.max_hole_width_m = float(max_hole_width_m)
        self.max_hole_height_m = float(max_hole_height_m)
        self.max_route_distance_m = float(max_route_distance_m)
        self.conservative_coverage = bool(conservative_coverage)
        self.reserved_keys = frozenset(str(key) for key in reserved_keys)
        self.repeat_components = bool(repeat_components)
        self.repeat_cooldown_steps = max(1, int(repeat_cooldown_steps))
        self.split_oversized_holes = bool(split_oversized_holes)
        self.powered_deadline_step = (
            None if powered_deadline_step is None else int(powered_deadline_step)
        )
        self.powered_turn_reserve_steps = max(0, int(powered_turn_reserve_steps))
        self.extraction_corridor_priority = bool(extraction_corridor_priority)
        self.extraction_priority_steps = max(1, int(extraction_priority_steps))
        self.x_min, self.x_max = float(adapter.x_min), float(adapter.x_max)
        self.y_min, self.y_max = float(adapter.y_min), float(adapter.y_max)
        self.nx = max(1, int((self.x_max - self.x_min) // self.cell_size_m))
        self.ny = max(1, int((self.y_max - self.y_min) // self.cell_size_m))
        if self.conservative_coverage:
            self.nx = max(1, ceil((self.x_max - self.x_min) / self.cell_size_m))
            self.ny = max(1, ceil((self.y_max - self.y_min) / self.cell_size_m))
        self.covered_by_unit: dict[str, set[tuple[int, int]]] = {}
        self.latest_xy: dict[str, tuple[float, float]] = {}
        self.previous_sample: dict[str, tuple[int, float, float]] = {}
        self.latest_sample: dict[str, tuple[int, float, float]] = {}
        self.assignments: dict[str, GapRepairAssignment] = {}
        self.assignment_history: list[GapRepairAssignment] = []
        self.completed: set[str] = set()
        self.timed_out: set[str] = set()
        self._triggered_components: set[tuple[str, ...]] = set()
        self._last_trigger_step: dict[tuple[str, ...], int] = {}
        self.extraction_corridors: list[dict] = []
        self.metrics = {
            "observation_calls": 0,
            "covered_cell_writes": 0,
            "assignment_calls": 0,
            "assignments": 0,
            "largest_hole_cells": 0,
            "holes_rejected_geometry": 0,
            "candidates_rejected_heading": 0,
            "candidates_rejected_reachability": 0,
            "budget_limited": 0,
            "completed": 0,
            "timed_out": 0,
            "reserved_candidate_blocks": 0,
            "oversized_holes_split": 0,
            "powered_deadline_rejections": 0,
            "repeat_component_triggers": 0,
            "search_extractions": 0,
            "extraction_corridor_cells": 0,
            "extraction_corridor_prioritized_assignments": 0,
        }

    def observe(self, step: int, current: dict[str, dict]) -> None:
        if not self.enabled:
            return
        self.metrics["observation_calls"] += 1
        for key, report in current.items():
            if not key.startswith("L"):
                continue
            if self.conservative_coverage and (
                not report.get("visible", True) or report.get("health", 1) <= 0
            ):
                continue
            position = report.get("position")
            if position is None:
                continue
            x, y = self.adapter.to_new_point(position[:2])
            x, y = float(x), float(y)
            previous = self.latest_sample.get(key)
            if previous is not None and previous[0] < int(step):
                self.previous_sample[key] = previous
            if previous is None or previous[0] <= int(step):
                self.latest_sample[key] = (int(step), x, y)
            z = float(position[2]) if len(position) > 2 else 0.0
            radius = sqrt(max(0.0, 3000.0 ** 2 - z ** 2))
            self.latest_xy[key] = (x, y)
            if radius <= 0.0:
                continue
            cells = self.covered_by_unit.setdefault(key, set())
            before = len(cells)
            ix0 = max(0, int((x - radius - self.x_min) // self.cell_size_m))
            ix1 = min(self.nx - 1, int((x + radius - self.x_min) // self.cell_size_m))
            iy0 = max(0, int((y - radius - self.y_min) // self.cell_size_m))
            iy1 = min(self.ny - 1, int((y + radius - self.y_min) // self.cell_size_m))
            for ix in range(ix0, ix1 + 1):
                cx, _ = self._center((ix, 0))
                for iy in range(iy0, iy1 + 1):
                    _, cy = self._center((0, iy))
                    if self.conservative_coverage:
                        left = self.x_min + ix * self.cell_size_m
                        bottom = self.y_min + iy * self.cell_size_m
                        dx = max(abs(left-x), abs(min(left+self.cell_size_m,self.x_max)-x))
                        dy = max(abs(bottom-y), abs(min(bottom+self.cell_size_m,self.y_max)-y))
                        inside = dx*dx + dy*dy <= radius*radius
                    else:
                        inside = (cx - x) ** 2 + (cy - y) ** 2 <= radius ** 2
                    if inside:
                        cells.add((ix, iy))
            self.metrics["covered_cell_writes"] += len(cells) - before

    def note_search_extraction(
        self,
        step: int,
        unit_key: str,
        position,
        waypoints,
        waypoint_index: int = 0,
    ) -> None:
        """Record the remaining legal search corridor when an L is retasked.

        The corridor is only a priority mask.  A cell is repairable only when
        the normal per-unit swept-coverage ledger still proves it unseen.
        """

        if not self.enabled or not self.extraction_corridor_priority:
            return
        remaining = list(waypoints or [])[max(0, int(waypoint_index)):]
        old_points = [list(position[:2])] + [list(point[:2]) for point in remaining]
        if len(old_points) < 2:
            return
        points = [self.adapter.to_new_point(point)[:2] for point in old_points]
        cells: set[tuple[int, int]] = set()
        half_step = max(1.0, self.cell_size_m / 2.0)
        corridor_radius_cells = max(1, int(2000.0 // self.cell_size_m))
        for first, second in zip(points, points[1:]):
            x0, y0 = float(first[0]), float(first[1])
            x1, y1 = float(second[0]), float(second[1])
            samples = max(1, int(ceil(hypot(x1 - x0, y1 - y0) / half_step)))
            for index in range(samples + 1):
                ratio = index / samples
                x = x0 + (x1 - x0) * ratio
                y = y0 + (y1 - y0) * ratio
                ix = int((x - self.x_min) // self.cell_size_m)
                iy = int((y - self.y_min) // self.cell_size_m)
                for dx in range(-corridor_radius_cells, corridor_radius_cells + 1):
                    for dy in range(-corridor_radius_cells, corridor_radius_cells + 1):
                        cell = (ix + dx, iy + dy)
                        if 0 <= cell[0] < self.nx and 0 <= cell[1] < self.ny:
                            cells.add(cell)
        if not cells:
            return
        self.extraction_corridors.append({
            "step": int(step),
            "unit_key": str(unit_key),
            "cells": cells,
        })
        self.metrics["search_extractions"] += 1
        self.metrics["extraction_corridor_cells"] += len(cells)

    def _active_extraction_debt(self, step: int) -> set[tuple[int, int]]:
        if not self.extraction_corridor_priority:
            return set()
        cutoff = int(step) - self.extraction_priority_steps
        self.extraction_corridors = [
            row for row in self.extraction_corridors if int(row["step"]) >= cutoff
        ]
        debt: set[tuple[int, int]] = set()
        for row in self.extraction_corridors:
            debt.update(row["cells"])
        covered: set[tuple[int, int]] = set()
        for cells in self.covered_by_unit.values():
            covered.update(cells)
        return debt - covered

    def _hole_priority(
        self,
        step: int,
        cells: list[tuple[int, int]],
        debt: set[tuple[int, int]] | None = None,
    ):
        if not self.extraction_corridor_priority:
            return (-len(cells), min(cells))
        if debt is None:
            debt = self._active_extraction_debt(step)
        overlap = sum(cell in debt for cell in cells)
        return (
            overlap == 0,
            -overlap,
            -max(cell[0] for cell in cells),
            -len(cells),
            min(cells),
        )

    def assign(
        self,
        step: int,
        current: dict[str, dict],
        protected_keys: frozenset[str],
        repair_budget: int | None = None,
    ) -> tuple[GapRepairAssignment, ...]:
        if not self.enabled or step < self.trigger_step:
            return ()
        if (int(step) - self.trigger_step) % self.evaluation_interval_steps:
            return ()
        remaining_global = self.max_assignments - len(self.assignment_history)
        if remaining_global <= 0:
            return ()
        if repair_budget is not None:
            remaining_global = min(remaining_global, max(0, int(repair_budget)))
            if remaining_global <= 0:
                self.metrics["budget_limited"] += 1
                return ()

        component_keys = sorted(key for key in current if key.startswith("L"))
        component_signature = tuple(component_keys)
        if component_signature in self._triggered_components:
            if not self.repeat_components:
                return ()
            last_trigger = self._last_trigger_step.get(component_signature, -10**9)
            if int(step) - last_trigger < self.repeat_cooldown_steps:
                return ()
        candidates = [
            key for key in component_keys
            if (current[key].get("task") or {}).get("kind") == "search"
            and (current[key].get("task") or {}).get("target_id") is None
            and key not in protected_keys
            and key not in self.reserved_keys
            and (
                key not in self.assignments
                or key in self.completed
                or key in self.timed_out
            )
            and key in self.latest_xy
        ]
        self.metrics["reserved_candidate_blocks"] += sum(
            key in self.reserved_keys
            and (current[key].get("task") or {}).get("kind") == "search"
            and (current[key].get("task") or {}).get("target_id") is None
            for key in component_keys
        )
        if len(candidates) < self.minimum_component_searchers:
            return ()

        xs = sorted(self.latest_xy[key][0] for key in component_keys if key in self.latest_xy)
        if not xs:
            return ()
        front_x = xs[int(0.65 * (len(xs) - 1))] - 3000.0
        progress = (front_x - self.x_min) / max(1.0, self.x_max - self.x_min)
        if progress < self.trigger_progress:
            return ()

        covered: set[tuple[int, int]] = set()
        for key in component_keys:
            covered.update(self.covered_by_unit.get(key, ()))
        unseen = {
            (ix, iy)
            for ix in range(self.nx)
            for iy in range(self.ny)
            if self._center((ix, iy))[0] <= front_x and (ix, iy) not in covered
        }
        holes = self._components(unseen)
        holes.sort(key=lambda cells: (-len(cells), min(cells)))
        if holes:
            self.metrics["largest_hole_cells"] = max(
                self.metrics["largest_hole_cells"], len(holes[0])
            )
        feasible_holes = []
        for hole in holes:
            if self._valid_geometry(hole):
                feasible_holes.append(hole)
            elif self.split_oversized_holes:
                pieces = self._split_hole(hole)
                feasible_holes.extend(pieces)
                self.metrics["oversized_holes_split"] += int(bool(pieces))
            else:
                self.metrics["holes_rejected_geometry"] += 1
        extraction_debt = self._active_extraction_debt(step)
        feasible_holes.sort(
            key=lambda cells: self._hole_priority(step, cells, extraction_debt)
        )
        if not feasible_holes:
            return ()

        self.metrics["assignment_calls"] += 1
        limit = min(self.assignments_per_component, remaining_global)
        created: list[GapRepairAssignment] = []
        available = set(candidates)
        for hole in feasible_holes:
            if len(created) >= limit or not available:
                break
            options = []
            for key in sorted(available):
                route = self._route_for(step, key, hole, current[key])
                if route is not None:
                    options.append((route[2], key, route))
            if not options:
                continue
            _, key, (entry, exit_cell, route_distance) = min(options)
            old_waypoints = []
            for cell in (entry, exit_cell):
                x, y = self._center(cell)
                old = self.adapter.to_old_point([x, y, 0.0])
                point = (float(old[0]), float(old[1]))
                if not old_waypoints or point != old_waypoints[-1]:
                    old_waypoints.append(point)
            assignment = GapRepairAssignment(
                unit_key=key,
                component_size=len(component_keys),
                hole_cells=len(hole),
                entry_cell=entry,
                exit_cell=exit_cell,
                old_waypoints=tuple(old_waypoints),
                assigned_step=int(step),
                deadline_step=int(step) + self.assignment_timeout_steps,
                route_distance_m=float(route_distance),
            )
            self.assignments[key] = assignment
            self.assignment_history.append(assignment)
            self.completed.discard(key)
            self.timed_out.discard(key)
            created.append(assignment)
            if self.extraction_corridor_priority:
                if any(cell in extraction_debt for cell in hole):
                    self.metrics["extraction_corridor_prioritized_assignments"] += 1
            available.remove(key)
        if created:
            if component_signature in self._triggered_components:
                self.metrics["repeat_component_triggers"] += 1
            self._triggered_components.add(component_signature)
            self._last_trigger_step[component_signature] = int(step)
        self.metrics["assignments"] += len(created)
        return tuple(created)

    def protected_keys(self, current: dict[str, dict]) -> frozenset[str]:
        if not self.enabled:
            return frozenset()
        protected = set()
        for key, assignment in self.assignments.items():
            if key not in current or key in self.completed or key in self.timed_out:
                continue
            if (current[key].get('ultra_flight_budget') or {}).get('strike_ready'):
                self.timed_out.add(key)
                self.metrics['flight_budget_releases'] = self.metrics.get('flight_budget_releases', 0)+1
                continue
            latest_step = self.latest_sample.get(key, (assignment.assigned_step, 0.0, 0.0))[0]
            xy = self.latest_xy.get(key)
            exit_xy = self._center(assignment.exit_cell)
            if xy is not None and hypot(xy[0] - exit_xy[0], xy[1] - exit_xy[1]) <= 2500.0:
                self.completed.add(key)
                self.metrics["completed"] += 1
                continue
            if latest_step >= assignment.deadline_step:
                self.timed_out.add(key)
                self.metrics["timed_out"] += 1
                continue
            task = current[key].get("task") or {}
            if task.get("kind") == "search" and task.get("target_id") is None:
                protected.add(key)
        return frozenset(protected)

    def _valid_geometry(self, cells: list[tuple[int, int]]) -> bool:
        if not cells or len(cells) > self.max_hole_cells:
            return False
        xs = [cell[0] for cell in cells]
        ys = [cell[1] for cell in cells]
        return (
            (max(xs) - min(xs) + 1) * self.cell_size_m <= self.max_hole_width_m
            and (max(ys) - min(ys) + 1) * self.cell_size_m <= self.max_hole_height_m
        )

    def _route_for(self, step, key, cells, report):
        """Return an eastbound entry/exit pair only when the unit can reach it."""

        sample = self.latest_sample.get(key)
        previous = self.previous_sample.get(key)
        if sample is None or previous is None or sample[0] <= previous[0]:
            self.metrics["candidates_rejected_heading"] += 1
            return None
        _, x, y = sample
        dt = sample[0] - previous[0]
        vx, vy = (x - previous[1]) / dt, (y - previous[2]) / dt
        speed = hypot(vx, vy)
        if speed < 10.0:
            self.metrics["candidates_rejected_heading"] += 1
            return None

        mean_y = sum(cell[1] for cell in cells) / len(cells)
        ahead = [cell for cell in cells if self._center(cell)[0] >= x]
        if not ahead:
            self.metrics["candidates_rejected_heading"] += 1
            return None
        entry_x = min(cell[0] for cell in ahead)
        entry = min(
            (cell for cell in ahead if cell[0] == entry_x),
            key=lambda cell: (abs(cell[1] - mean_y), cell),
        )
        exit_x = max(cell[0] for cell in cells)
        exit_cell = min(
            (cell for cell in cells if cell[0] == exit_x),
            key=lambda cell: (abs(cell[1] - entry[1]), cell),
        )
        ex, ey = self._center(entry)
        xx, xy = self._center(exit_cell)
        to_x, to_y = ex - x, ey - y
        if vx * to_x + vy * to_y <= 0.35 * speed * max(1.0, hypot(to_x, to_y)):
            self.metrics["candidates_rejected_heading"] += 1
            return None
        approach = hypot(to_x, to_y)
        route_distance = approach + hypot(xx - ex, xy - ey)
        remaining_life = float(report.get("remaining_life_s", 0.0))
        required_time = route_distance / max(50.0, speed) + 120.0
        if route_distance > self.max_route_distance_m or remaining_life < required_time:
            self.metrics["candidates_rejected_reachability"] += 1
            return None
        if self.powered_deadline_step is not None:
            powered_arrival = (
                int(step)
                + route_distance / max(50.0, speed)
                + self.powered_turn_reserve_steps
            )
            if powered_arrival > self.powered_deadline_step:
                self.metrics["powered_deadline_rejections"] += 1
                return None
        return entry, exit_cell, route_distance

    def _split_hole(self, cells: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        """Split a large legal coverage component into bounded scan tiles."""

        if not cells:
            return []
        width_cells = max(1, int(self.max_hole_width_m // self.cell_size_m))
        height_cells = max(1, int(self.max_hole_height_m // self.cell_size_m))
        buckets: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for cell in cells:
            bucket = (cell[0] // width_cells, cell[1] // height_cells)
            buckets.setdefault(bucket, set()).add(cell)
        pieces = []
        for bucket in sorted(buckets):
            for piece in self._components(buckets[bucket]):
                if self._valid_geometry(piece):
                    pieces.append(piece)
                else:
                    self.metrics["holes_rejected_geometry"] += 1
        return pieces

    def _center(self, cell: tuple[int, int]) -> tuple[float, float]:
        if self.conservative_coverage:
            left = self.x_min + cell[0] * self.cell_size_m
            bottom = self.y_min + cell[1] * self.cell_size_m
            return ((left + min(left+self.cell_size_m,self.x_max))/2,
                    (bottom + min(bottom+self.cell_size_m,self.y_max))/2)
        return (
            self.x_min + (cell[0] + 0.5) * self.cell_size_m,
            self.y_min + (cell[1] + 0.5) * self.cell_size_m,
        )

    @staticmethod
    def _components(unseen: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        remaining = set(unseen)
        result = []
        while remaining:
            first = min(remaining)
            remaining.remove(first)
            queue = deque([first])
            component = [first]
            while queue:
                ix, iy = queue.popleft()
                for neighbor in ((ix - 1, iy), (ix + 1, iy), (ix, iy - 1), (ix, iy + 1)):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        queue.append(neighbor)
                        component.append(neighbor)
            result.append(component)
        return result

    def audit(self) -> dict:
        return {
            "enabled": self.enabled,
            "scope": "per-unit evidence, current-component union only",
            "cell_size_m": self.cell_size_m,
            "trigger_step": self.trigger_step,
            "trigger_progress": self.trigger_progress,
            "evaluation_interval_steps": self.evaluation_interval_steps,
            "assignment_timeout_steps": self.assignment_timeout_steps,
            "max_assignments": self.max_assignments,
            "assignments_per_component": self.assignments_per_component,
            "reserved_keys": sorted(self.reserved_keys),
            "conservative_coverage": self.conservative_coverage,
            "repeat_components": self.repeat_components,
            "repeat_cooldown_steps": self.repeat_cooldown_steps,
            "split_oversized_holes": self.split_oversized_holes,
            "powered_deadline_step": self.powered_deadline_step,
            "extraction_corridor_priority": self.extraction_corridor_priority,
            "extraction_priority_steps": self.extraction_priority_steps,
            "uses_hidden_target_truth": False,
            "representative_policy": "feasible eastbound short scan segment",
            "completed_unit_keys": sorted(self.completed),
            "timed_out_unit_keys": sorted(self.timed_out),
            "assignments": [
                {
                    "unit_key": row.unit_key,
                    "component_size": row.component_size,
                    "hole_cells": row.hole_cells,
                    "entry_cell": list(row.entry_cell),
                    "exit_cell": list(row.exit_cell),
                    "old_waypoints": [list(point) for point in row.old_waypoints],
                    "assigned_step": row.assigned_step,
                    "deadline_step": row.deadline_step,
                    "route_distance_m": row.route_distance_m,
                }
                for row in self.assignment_history
            ],
            "extraction_corridors": [
                {
                    "step": int(row["step"]),
                    "unit_key": row["unit_key"],
                    "cell_count": len(row["cells"]),
                }
                for row in self.extraction_corridors
            ],
            "metrics": dict(self.metrics),
        }
