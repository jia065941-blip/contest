"""Opt-in adapter from L Search Skill V1 routes to the frozen CZ task ABI."""

from __future__ import annotations

from user_agents.example.common.contracts import Position

from .coverage_skill import LSearchCoverageSkill, LUnitStart


def simplify_route_waypoints(points: tuple[Position, ...]) -> tuple[Position, ...]:
    """Drop interior collinear samples while preserving every route turn."""

    if len(points) <= 2:
        return points
    simplified = [points[0]]
    for current, following in zip(points[1:-1], points[2:]):
        previous = simplified[-1]
        first_x, first_y = current.x - previous.x, current.y - previous.y
        second_x, second_y = following.x - current.x, following.y - current.y
        cross = first_x * second_y - first_y * second_x
        scale = max(1.0, abs(first_x) + abs(first_y) + abs(second_x) + abs(second_y))
        same_direction = first_x * second_x + first_y * second_y >= 0.0
        if abs(cross) <= 1e-8 * scale * scale and same_direction:
            continue
        simplified.append(current)
    simplified.append(points[-1])
    return tuple(simplified)


def install_search_route_override(plan: dict, unit_ids: dict, adapter) -> dict:
    """Replace only L search waypoints and return an auditable summary.

    Deployments, H/M tasks, satellite timing, target knowledge and motion-policy
    inputs remain unchanged.  Existing L task metadata is preserved so the
    frozen legal-track handoff remains the runtime authority.
    """

    l_units = sorted(
        (unit for unit in plan["units"] if unit["role"] == "L"),
        key=lambda item: item["unit_key"],
    )
    if not l_units:
        raise ValueError("route override requires at least one L unit")
    roster = []
    for unit in l_units:
        if unit["task"].get("kind") != "search":
            raise ValueError("route override refuses a pre-committed L task")
        x, y = adapter.to_new_point(unit["deployment"][:2])
        roster.append(
            LUnitStart(int(unit_ids[unit["unit_key"]]), Position(x, y, 2000.0))
        )
    polygon = (
        Position(adapter.x_min, adapter.y_min),
        Position(adapter.x_max, adapter.y_min),
        Position(adapter.x_max, adapter.y_max),
        Position(adapter.x_min, adapter.y_max),
    )
    skill = LSearchCoverageSkill(polygon, roster)
    key_by_id = {int(entity_id): key for key, entity_id in unit_ids.items()}
    route_lengths = []
    unit_by_key = {unit["unit_key"]: unit for unit in l_units}
    for entity_id in skill.route_unit_ids:
        key = key_by_id[entity_id]
        unit = unit_by_key[key]
        route = simplify_route_waypoints(skill.route_waypoints(entity_id))
        old_waypoints = [
            adapter.to_old_point([point.x, point.y, point.z])[:2]
            for point in route
        ]
        if not old_waypoints:
            raise RuntimeError(f"empty search route for {key}")
        task = unit["task"]
        task["waypoints"] = old_waypoints
        task["waypoint_index"] = 0
        task["l_search_v1_route_id"] = f"coverage-{entity_id:04d}"
        route_lengths.append(len(old_waypoints))
    return {
        "active": True,
        "scope": "L initial search waypoints only",
        "l_units": len(l_units),
        "route_units": len(skill.route_unit_ids),
        "lane_count": skill.plan.lane_count,
        "lane_spacing_m": skill.plan.lane_spacing_km * 1000.0,
        "sweep_bearing_degrees": skill.plan.sweep_bearing_degrees,
        "waypoints_min": min(route_lengths),
        "waypoints_max": max(route_lengths),
    }
