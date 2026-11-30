"""E/M-only L deployment-depth compression using public opening geometry.

This overlay changes only the initial x coordinate of L units whose frozen
deployment is more than ``maximum_depth_m`` behind the public deployment
front. It preserves y coordinates, search routes, lane metadata, H/M
deployment, target assignments, satellite timing, and every runtime policy.
"""

from __future__ import annotations

import copy

from user_agents.cz_ppo.frontier_plan import _project


def apply_l_frontier_compression(
    plan: dict,
    observation: dict,
    adapter,
    *,
    enabled: bool = False,
    maximum_depth_m: float = 10_000.0,
) -> tuple[dict, dict]:
    tier = str(adapter.map_name)[0]
    audit = {
        "enabled": bool(enabled and tier in ("E", "M")),
        "scope": "E/M L initial deployment x coordinate only",
        "uses_hidden_target_truth": False,
        "maximum_depth_m": float(maximum_depth_m),
        "preserves": [
            "L deployment y",
            "L search routes and lane metadata",
            "H/M deployment and assignments",
            "satellite timing",
            "runtime search, strike, and motion policies",
        ],
        "assignments": [],
    }
    if not audit["enabled"]:
        audit["reason"] = (
            "disabled" if not enabled else "V2E is intentionally scoped to E/M"
        )
        return plan, audit
    if maximum_depth_m <= 0:
        raise ValueError("maximum_depth_m must be positive")

    result = copy.deepcopy(plan)
    polygon = [[float(x), float(y)] for x, y in observation["coordinates"]]
    front_x = max(point[0] for point in polygon)
    moved = 0
    for unit in result["units"]:
        if unit["role"] != "L":
            continue
        original = adapter.to_new_point(unit["deployment"][:2])
        original_depth = max(0.0, front_x - float(original[0]))
        requested = [
            front_x - min(original_depth, float(maximum_depth_m)),
            float(original[1]),
        ]
        deployment = _project(requested, polygon)
        new_depth = max(0.0, front_x - float(deployment[0]))
        changed = abs(float(deployment[0]) - float(original[0])) > 1e-6
        moved += int(changed)
        converted = adapter.to_old_point([*deployment, 0.0])
        # The official deployment API consumes x/y and preserves engine-owned
        # altitude. Keep any legacy planner metadata after the first two fields
        # byte-for-byte instead of presenting this overlay as an altitude edit.
        unit["deployment"] = [
            float(converted[0]),
            float(converted[1]),
            *unit["deployment"][2:],
        ]
        audit["assignments"].append({
            "unit_key": unit["unit_key"],
            "lane": int(unit["task"].get("lane", -1)),
            "original_deployment_m": [float(original[0]), float(original[1])],
            "deployment_m": [float(deployment[0]), float(deployment[1])],
            "original_depth_m": original_depth,
            "depth_m": new_depth,
            "moved": changed,
        })
    audit.update(
        tier=tier,
        public_front_x_m=front_x,
        l_units=len(audit["assignments"]),
        moved_l_units=moved,
        original_maximum_depth_m=max(
            (row["original_depth_m"] for row in audit["assignments"]), default=0.0
        ),
        resulting_maximum_depth_m=max(
            (row["depth_m"] for row in audit["assignments"]), default=0.0
        ),
    )
    return result, audit
