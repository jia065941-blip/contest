"""First L-skill slice: route extraction and evidence-based map coverage.

This module implements the search-only subset of section 7 in
``FINAL20_RED_BLUE_CAPABILITY_AND_L_SEARCH_SKILL_ZH.md``.  It is intentionally
side-effect free with respect to the frozen CZ policy: callers explicitly
instantiate it, feed legal per-unit reports, and receive search waypoints.

Coordinates use the final environment's local Cartesian convention (metres,
``x`` east, ``y`` north, ``z`` up).  Search geometry is generated from the
public convex map polygon.  Coverage is credited only from observed L
positions; planned waypoints never count as searched area.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot, isfinite, sqrt
from typing import Hashable, Iterable, Sequence

from user_agents.example.common.contracts import Position
from user_agents.example.coordination.coverage import (
    CoveragePlan,
    SearchPlatformStart,
    plan_static_coverage,
)


_EPSILON = 1e-9


@dataclass(frozen=True)
class LUnitStart:
    """Stable L identifier and its legal opening position."""

    unit_id: int
    position: Position


@dataclass(frozen=True)
class LUnitReport:
    """One legal runtime report from an L in the current communication step."""

    unit_id: int
    position: Position
    component_key: Hashable
    active: bool = True


@dataclass(frozen=True)
class SearchCommand:
    """Search-only task update; it is not a native action or attack command."""

    unit_id: int
    kind: str
    waypoint: Position
    route_id: str
    segment_index: int


@dataclass(frozen=True)
class CoverageSnapshot:
    """Immutable coverage evidence visible to one communication component."""

    component_key: Hashable | None
    member_ids: tuple[int, ...]
    covered_cells: frozenset[tuple[int, int]]
    eligible_cell_count: int

    @property
    def coverage_fraction(self) -> float:
        """Fraction of in-polygon grid cells supported by actual observations."""

        if self.eligible_cell_count == 0:
            return 0.0
        return len(self.covered_cells) / self.eligible_cell_count


@dataclass
class _RouteState:
    route_id: str
    waypoints: tuple[Position, ...]
    segment_index: int = 0


class _CoverageGrid:
    """Grid mask for a convex polygon, with actual-track circle rasterization."""

    def __init__(self, polygon: Sequence[Position], cell_size_m: float) -> None:
        if not isfinite(cell_size_m) or cell_size_m <= 0:
            raise ValueError("coverage cell size must be positive and finite")
        self.polygon = _normalize_polygon(polygon)
        self.cell_size_m = float(cell_size_m)
        self.min_x = min(point.x for point in self.polygon)
        self.max_x = max(point.x for point in self.polygon)
        self.min_y = min(point.y for point in self.polygon)
        self.max_y = max(point.y for point in self.polygon)
        self.columns = max(1, ceil((self.max_x - self.min_x) / self.cell_size_m))
        self.rows = max(1, ceil((self.max_y - self.min_y) / self.cell_size_m))
        self.eligible_cells = frozenset(
            (column, row)
            for column in range(self.columns)
            for row in range(self.rows)
            if _point_in_convex_polygon(self._cell_center(column, row), self.polygon)
        )

    def _cell_center(self, column: int, row: int) -> Position:
        return Position(
            min(self.max_x, self.min_x + (column + 0.5) * self.cell_size_m),
            min(self.max_y, self.min_y + (row + 0.5) * self.cell_size_m),
            0.0,
        )

    def mark_position(self, position: Position, sensor_radius_m: float) -> set[tuple[int, int]]:
        """Return cells whose centres fall inside the current 3-D sensor sphere."""

        ground_radius = effective_ground_radius_m(sensor_radius_m, position.z)
        if ground_radius <= _EPSILON:
            return set()
        min_column = max(0, int((position.x - ground_radius - self.min_x) // self.cell_size_m))
        max_column = min(
            self.columns - 1,
            int((position.x + ground_radius - self.min_x) // self.cell_size_m),
        )
        min_row = max(0, int((position.y - ground_radius - self.min_y) // self.cell_size_m))
        max_row = min(
            self.rows - 1,
            int((position.y + ground_radius - self.min_y) // self.cell_size_m),
        )
        radius_squared = ground_radius * ground_radius
        result: set[tuple[int, int]] = set()
        for column in range(min_column, max_column + 1):
            for row in range(min_row, max_row + 1):
                cell = (column, row)
                if cell not in self.eligible_cells:
                    continue
                centre = self._cell_center(column, row)
                if (centre.x - position.x) ** 2 + (centre.y - position.y) ** 2 <= radius_squared:
                    result.add(cell)
        return result

    def mark_segment(
        self,
        start: Position,
        end: Position,
        sensor_radius_m: float,
    ) -> set[tuple[int, int]]:
        """Rasterize a consecutively observed actual segment without plan credit."""

        distance = hypot(end.x - start.x, end.y - start.y)
        sample_spacing = max(1.0, self.cell_size_m / 2.0)
        pieces = max(1, ceil(distance / sample_spacing))
        covered: set[tuple[int, int]] = set()
        for index in range(pieces + 1):
            fraction = index / pieces
            point = Position(
                start.x + (end.x - start.x) * fraction,
                start.y + (end.y - start.y) * fraction,
                start.z + (end.z - start.z) * fraction,
            )
            covered.update(self.mark_position(point, sensor_radius_m))
        return covered


class LSearchCoverageSkill:
    """Deterministic route and coverage state for L-only map search.

    Version 1 has no target registry and no attack transition.  It supports the
    first two implementation phases that can be isolated safely: route
    generation, actual coverage, communication-component isolation, route
    progress, and recovery after a report gap.
    """

    def __init__(
        self,
        polygon: Sequence[Position],
        roster: Sequence[LUnitStart],
        *,
        sensor_radius_m: float = 3000.0,
        nominal_search_altitude_m: float = 2000.0,
        target_lane_spacing_m: float = 3600.0,
        coverage_cell_size_m: float = 750.0,
        waypoint_acceptance_m: float = 800.0,
    ) -> None:
        self._polygon = _normalize_polygon(polygon)
        self._roster = tuple(sorted(roster, key=lambda item: item.unit_id))
        _validate_roster(self._roster)
        for value, label in (
            (sensor_radius_m, "sensor radius"),
            (target_lane_spacing_m, "target lane spacing"),
            (waypoint_acceptance_m, "waypoint acceptance"),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be positive and finite")
        if not 3200.0 <= target_lane_spacing_m <= 3800.0:
            raise ValueError("version-1 target lane spacing must be within 3.2--3.8 km")

        nominal_ground_radius = effective_ground_radius_m(
            sensor_radius_m, nominal_search_altitude_m
        )
        if nominal_ground_radius <= 0:
            raise ValueError("nominal altitude leaves no horizontal search radius")
        # plan_static_coverage uses at most twice its radius as lane spacing.
        planning_radius_m = min(nominal_ground_radius, target_lane_spacing_m / 2.0)
        starts = tuple(
            SearchPlatformStart(item.unit_id, item.position) for item in self._roster
        )
        self.plan: CoveragePlan = plan_static_coverage(
            self._polygon,
            planning_radius_m / 1000.0,
            starts,
        )
        altitude_by_id = {item.unit_id: item.position.z for item in self._roster}
        self._routes = {
            route.platform_id: _RouteState(
                route_id=f"coverage-{route.platform_id:04d}",
                waypoints=tuple(
                    Position(point.x, point.y, altitude_by_id[route.platform_id])
                    for point in route.waypoints
                ),
            )
            for route in self.plan.routes
        }
        self._grid = _CoverageGrid(self._polygon, coverage_cell_size_m)
        self._sensor_radius_m = float(sensor_radius_m)
        self._waypoint_acceptance_m = float(waypoint_acceptance_m)
        self._unit_cells = {item.unit_id: set() for item in self._roster}
        self._last_observation: dict[int, tuple[int, Position]] = {}
        self._last_step = -1
        self._current_components: dict[Hashable, tuple[int, ...]] = {}

    @property
    def route_unit_ids(self) -> tuple[int, ...]:
        """Stable identifiers that received a non-empty coverage route."""

        return tuple(sorted(self._routes))

    def step(
        self,
        step_id: int,
        reports: Iterable[LUnitReport],
    ) -> tuple[SearchCommand, ...]:
        """Update evidence and return current search waypoint per active report.

        A gap in reports does not fabricate a connecting trajectory.  Route
        progress is retained, so a unit resumes its unfinished segment when it
        reappears.
        """

        if step_id <= self._last_step:
            raise ValueError("search skill steps must be strictly increasing")
        report_list = tuple(reports)
        identifiers = [report.unit_id for report in report_list]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("a unit may report at most once per search step")
        known_ids = set(self._unit_cells)
        unknown = sorted(set(identifiers) - known_ids)
        if unknown:
            raise ValueError(f"reports contain unknown L identifiers: {unknown}")

        components: dict[Hashable, list[int]] = {}
        commands: list[SearchCommand] = []
        for report in sorted(report_list, key=lambda item: item.unit_id):
            if not report.active:
                continue
            _validate_position(report.position)
            components.setdefault(report.component_key, []).append(report.unit_id)
            previous = self._last_observation.get(report.unit_id)
            if previous is not None and previous[0] == step_id - 1:
                cells = self._grid.mark_segment(
                    previous[1], report.position, self._sensor_radius_m
                )
            else:
                cells = self._grid.mark_position(report.position, self._sensor_radius_m)
            self._unit_cells[report.unit_id].update(cells)
            self._last_observation[report.unit_id] = (step_id, report.position)

            route = self._routes.get(report.unit_id)
            if route is None or not route.waypoints:
                continue
            while route.segment_index + 1 < len(route.waypoints) and _horizontal_distance(
                report.position, route.waypoints[route.segment_index]
            ) <= self._waypoint_acceptance_m:
                route.segment_index += 1
            commands.append(
                SearchCommand(
                    unit_id=report.unit_id,
                    kind="SEARCH_WAYPOINT",
                    waypoint=route.waypoints[route.segment_index],
                    route_id=route.route_id,
                    segment_index=route.segment_index,
                )
            )

        self._current_components = {
            key: tuple(sorted(members)) for key, members in components.items()
        }
        self._last_step = step_id
        return tuple(commands)

    def component_snapshot(self, component_key: Hashable) -> CoverageSnapshot:
        """Return only evidence contributed by current members of one component."""

        members = self._current_components.get(component_key, ())
        return self._snapshot(component_key, members)

    def global_audit_snapshot(self) -> CoverageSnapshot:
        """Offline audit union; this must not be fed to a separated component."""

        return self._snapshot(None, tuple(sorted(self._unit_cells)))

    def route_progress(self, unit_id: int) -> tuple[str, int, int]:
        """Return ``(route_id, segment_index, waypoint_count)`` for diagnostics."""

        route = self._routes[unit_id]
        return route.route_id, route.segment_index, len(route.waypoints)

    def route_waypoints(self, unit_id: int) -> tuple[Position, ...]:
        """Expose the immutable planned route for a public action adapter."""

        return self._routes[unit_id].waypoints

    def _snapshot(
        self,
        component_key: Hashable | None,
        members: Sequence[int],
    ) -> CoverageSnapshot:
        cells: set[tuple[int, int]] = set()
        for unit_id in sorted(members):
            cells.update(self._unit_cells[unit_id])
        return CoverageSnapshot(
            component_key=component_key,
            member_ids=tuple(sorted(members)),
            covered_cells=frozenset(cells),
            eligible_cell_count=len(self._grid.eligible_cells),
        )


def effective_ground_radius_m(sensor_radius_m: float, altitude_m: float) -> float:
    """Horizontal footprint of a spherical sensor at the reported altitude."""

    if not isfinite(sensor_radius_m) or sensor_radius_m <= 0:
        raise ValueError("sensor radius must be positive and finite")
    if not isfinite(altitude_m):
        raise ValueError("altitude must be finite")
    return sqrt(max(0.0, sensor_radius_m * sensor_radius_m - altitude_m * altitude_m))


def _normalize_polygon(polygon: Sequence[Position]) -> tuple[Position, ...]:
    vertices = tuple(polygon)
    if len(vertices) >= 2 and vertices[0] == vertices[-1]:
        vertices = vertices[:-1]
    if len(vertices) < 3:
        raise ValueError("search polygon requires at least three vertices")
    for point in vertices:
        _validate_position(point)
    signs: set[int] = set()
    for start, end in zip(vertices, vertices[1:] + vertices[:1]):
        for point in vertices:
            cross = (end.x - start.x) * (point.y - start.y) - (
                end.y - start.y
            ) * (point.x - start.x)
            if abs(cross) > _EPSILON:
                signs.add(1 if cross > 0 else -1)
        if len(signs) > 1:
            raise ValueError("search polygon must be convex and boundary ordered")
        signs.clear()
    return vertices


def _validate_roster(roster: Sequence[LUnitStart]) -> None:
    if not roster:
        raise ValueError("L search roster may not be empty")
    identifiers = [item.unit_id for item in roster]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("L search roster identifiers must be unique")
    for item in roster:
        _validate_position(item.position)


def _validate_position(position: Position) -> None:
    if not all(isfinite(value) for value in (position.x, position.y, position.z)):
        raise ValueError("position coordinates must be finite")


def _point_in_convex_polygon(point: Position, polygon: Sequence[Position]) -> bool:
    signs: set[int] = set()
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (end.x - start.x) * (point.y - start.y) - (
            end.y - start.y
        ) * (point.x - start.x)
        if abs(cross) > _EPSILON:
            signs.add(1 if cross > 0 else -1)
    return len(signs) <= 1


def _horizontal_distance(first: Position, second: Position) -> float:
    return hypot(first.x - second.x, first.y - second.y)
