"""Public-opening frontier deployment and calibrated reachability overlay.

The overlay consumes only the official deployment observation and the already
compiled public Astra plan.  It never reads scenario files, hidden targets or
evaluation output.  Coordinates are public Cartesian metres at the boundary
and are converted back to the frozen planner ABI only once.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path


CALIBRATION_PATH = Path(__file__).with_name("frontier_calibration.json")


def load_calibration():
    return json.loads(CALIBRATION_PATH.read_text())


def _inside(point, polygon):
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x-a[0])*(b[1]-a[1]) - (y-a[1])*(b[0]-a[0])
        if (abs(cross) <= 1e-7 and min(a[0], b[0])-1e-7 <= x <= max(a[0], b[0])+1e-7
                and min(a[1], b[1])-1e-7 <= y <= max(a[1], b[1])+1e-7):
            return True
        if (a[1] > y) != (b[1] > y):
            intersection = (b[0]-a[0])*(y-a[1])/(b[1]-a[1]) + a[0]
            if x < intersection:
                inside = not inside
    return inside


def _project(point, polygon):
    if _inside(point, polygon):
        return [float(point[0]), float(point[1])]
    best = None
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = max(0.0, min(1.0, ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/(dx*dx+dy*dy or 1.0)))
        candidate = [a[0]+t*dx, a[1]+t*dy]
        row = (math.dist(point, candidate), candidate)
        if best is None or row[0] < best[0]:
            best = row
    return best[1]


def _spread(anchor, target, polygon, rank, used):
    centroid = [sum(p[0] for p in polygon)/len(polygon), sum(p[1] for p in polygon)/len(polygon)]
    inward = [centroid[0]-anchor[0], centroid[1]-anchor[1]]
    norm = math.hypot(*inward) or 1.0
    inward = [inward[0]/norm, inward[1]/norm]
    direction = [target[0]-anchor[0], target[1]-anchor[1]]
    norm = math.hypot(*direction) or 1.0
    lateral = [-direction[1]/norm, direction[0]/norm]
    side_rank = 0 if rank == 0 else ((rank+1)//2) * (1 if rank % 2 else -1)
    for extra in range(12):
        # Boundary placement is legal in ultra.  Keep only a small inward
        # margin; lateral spacing supplies the initial separation without
        # spending scarce forward range.
        depth = 20.0 + 300.0*(rank//5 + extra)
        point = [anchor[0]+inward[0]*depth+lateral[0]*side_rank*350.0,
                 anchor[1]+inward[1]*depth+lateral[1]*side_rank*350.0]
        point = _project(point, polygon)
        if all(math.dist(point, old) >= 180.0 for old in used):
            used.append(point)
            return point
    used.append(point)
    return point


def _select_satellite_window(plan):
    arrivals = []
    targets = {target["ref"]: target for target in plan["public_targets"]}
    for unit in plan["units"]:
        if unit["role"] != "H" or unit["task"].get("kind") != "attack":
            continue
        ref = unit["task"]["target_ref"]
        weight = 5 if targets[ref]["type"] == 9400 else 2
        arrivals.append((float(unit["target_eta_s"]), weight, ref))
    if not arrivals:
        return
    candidates = range(0, max(1, int(max(row[0] for row in arrivals)))+1, 5)
    start = max(candidates, key=lambda value: (
        sum(weight for eta, weight, _ in arrivals if value+8 <= eta < value+172),
        -value,
    ))
    plan["satellite"]["planned_trigger_s"] = start
    plan["satellite"]["latest_trigger_s"] = min(1150, start+45)
    for target in plan["public_targets"]:
        target_arrivals = [eta for eta, _, ref in arrivals if ref == target["ref"]]
        if target_arrivals:
            target["scheduled_h_eta_s"] = sum(target_arrivals)/len(target_arrivals)
            target["window_feasible"] = any(start+8 <= eta < start+172 for eta in target_arrivals)


def apply_frontier_plan(plan, observation, adapter, calibration=None):
    """Return a copied plan and a complete public-input audit record."""
    calibration = copy.deepcopy(calibration or load_calibration())
    result = copy.deepcopy(plan)
    polygon = [[float(x), float(y)] for x, y in observation["coordinates"]]
    tier = adapter.map_name[0]
    limits = calibration["straight_verified_m"][tier]
    target_positions = {
        target["ref"]: adapter.to_new_point(target["position"][:2])
        for target in result["public_targets"]
    }
    used = []
    assignments = []
    reassignments = []
    target_rows = {target["ref"]: target for target in result["public_targets"]}
    role_counts = {}
    for unit in result["units"]:
        reference = unit["task"].get("target_ref")
        if unit["role"] in ("H", "M") and reference:
            role_counts.setdefault(reference, {"H": 0, "M": 0})[unit["role"]] += 1
    # M is the range-limited public striker in ultra.  Keep unreachable M from
    # chasing a far mother and move it to the weakest reachable public package;
    # the original H base package remains on the far target.
    for unit in sorted(result["units"], key=lambda row: row["unit_key"]):
        if unit["role"] != "M" or unit["task"].get("kind") != "attack":
            continue
        original = unit["task"]["target_ref"]
        original_distance = math.dist(_project(target_positions[original], polygon),
                                      target_positions[original])
        if original_distance <= limits["M"]-1000.0:
            continue
        candidates = []
        role_counts[original]["M"] -= 1
        for reference, target in target_rows.items():
            distance = math.dist(_project(target_positions[reference], polygon),
                                 target_positions[reference])
            if distance > limits["M"]-3000.0:
                continue
            counts = role_counts[reference]
            mother = int(target["type"]) == 9400
            damage = counts["H"]*(9.6 if mother else 12.0) + counts["M"]*(2.4 if mother else 3.0)
            health = float(target["initial_health"])
            weight = 5 if mother else 2
            candidates.append((damage/max(health, 1.0), -weight, distance, reference))
        if not candidates:
            role_counts[original]["M"] += 1
            continue
        replacement = min(candidates)[-1]
        role_counts[replacement]["M"] += 1
        unit["task"]["target_ref"] = replacement
        reassignments.append({
            "unit_key": unit["unit_key"], "role": "M", "from": original,
            "to": replacement, "reason": "original target exceeds calibrated M range",
            "original_distance_m": original_distance,
        })
    by_target = {}
    for unit in result["units"]:
        if unit["role"] in ("H", "M") and unit["task"].get("kind") == "attack":
            by_target.setdefault((unit["role"], unit["task"]["target_ref"]), []).append(unit)
    for (role, reference), units in sorted(by_target.items()):
        target = target_positions[reference]
        anchor = _project(target, polygon)
        for rank, unit in enumerate(sorted(units, key=lambda row: row["unit_key"])):
            deployment = _spread(anchor, target, polygon, rank, used)
            distance = math.dist(deployment, target)
            eta = distance/{"H": 200.0, "M": 120.0}[role] + 12.0
            unit["deployment"] = adapter.to_old_point([*deployment, 3000.0])
            unit["target_eta_s"] = eta
            unit["task"]["planned_eta_s"] = eta
            assignments.append({
                "unit_key": unit["unit_key"], "role": role,
                "target_ref": reference, "deployment_m": deployment,
                "target_m": target, "straight_distance_m": distance,
                "verified_limit_m": limits[role],
                "verified_reachable": distance <= limits[role],
            })

    l_units = sorted((unit for unit in result["units"] if unit["role"] == "L"),
                     key=lambda row: row["unit_key"])
    ymin, ymax = min(p[1] for p in polygon), max(p[1] for p in polygon)
    xfront = max(p[0] for p in polygon)
    lane_count = max(1, min(len(l_units), math.ceil((ymax-ymin)/3000.0)))
    goal_x = adapter.x_max - 400.0
    for index, unit in enumerate(l_units):
        lane, wave = index % lane_count, index // lane_count
        y = ymin + (lane+0.5)*(ymax-ymin)/lane_count
        deployment = _project([xfront-250.0-wave*700.0, y], polygon)
        goal = [goal_x, y]
        distance = math.dist(deployment, goal)
        unit["deployment"] = adapter.to_old_point([*deployment, 2000.0])
        unit["task"].update(
            kind="search", waypoints=[adapter.to_old_point([*goal, 0.0])[:2]],
            waypoint_index=0, binding="search", lane=lane,
            search_keeper=(wave == 0), role="L",
        )
        unit["binding"] = "search"
        unit["target_eta_s"] = distance/100.0 + 12.0
        assignments.append({
            "unit_key": unit["unit_key"], "role": "L", "lane": lane,
            "wave": wave, "deployment_m": deployment, "search_goal_m": goal,
            "route_distance_m": distance, "verified_limit_m": limits["L"],
            "verified_route_prefix_m": min(distance, limits["L"]),
            "unverified_route_tail_m": max(0.0, distance-limits["L"]),
        })
    result["search"].update(
        lane_count=lane_count,
        spacing_m=(ymax-ymin)/lane_count,
        frontier_verified_prefix_m=limits["L"],
        route_tail_is_exploratory=True,
    )
    _select_satellite_window(result)
    audit = {
        "enabled": True,
        "version": calibration["version"],
        "calibration_summary_sha256": calibration["summary_sha256"],
        "input_scope": "official deployment observation: inventory, public targets and legal polygon",
        "uses_hidden_target_truth": False,
        "tier": tier,
        "verified_limits_m": limits,
        "public_polygon_m": polygon,
        "lane_count": lane_count,
        "satellite_trigger_s": result["satellite"]["planned_trigger_s"],
        "all_hm_reachable": all(row.get("verified_reachable", True) for row in assignments),
        "reachability_checked_for_all_hm": all(
            "verified_reachable" in row for row in assignments if row["role"] in ("H", "M")
        ),
        "public_reassignments": reassignments,
        "assignments": assignments,
    }
    return result, audit


def l_frontier_budget(age_s, public_position_m, deployment_m, tier, calibration=None):
    calibration = calibration or load_calibration()
    limit = float(calibration["straight_verified_m"][tier]["L"])
    travelled = math.dist(public_position_m[:2], deployment_m[:2])
    remaining = max(0.0, limit-travelled)
    if age_s >= 950:
        remaining = min(remaining, 5000.0)
    elif age_s >= 750:
        remaining = min(remaining, 10000.0)
    scheduling = max(0, int(remaining/100.0)-20)
    return {
        "calibrated_frontier": True,
        "physical_lifetime_s": max(0, 1800-int(age_s)),
        "scheduling_budget_s": scheduling,
        "remaining_range_m": remaining,
        "reverse_reachable": False,
        "strike_ready": remaining <= 12000.0,
    }
