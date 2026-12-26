from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from statistics import median
from random import Random

from ..common.targets import initial_targets_from_observation


_KINDS = {21000: "H", 21001: "M", 21002: "L"}
_SPEED_MPS = {"H": 200.0, "M": 120.0, "L": 100.0}


@dataclass(frozen=True)
class SpatialWaveDeployment:
    actions: list[list[float]]
    assignments: dict[int, dict]
    report: dict


@dataclass(frozen=True)
class _Route:
    entity_id: int
    target_id: int | None
    kind: str
    destination: tuple[float, float]
    direction: tuple[float, float]
    earliest: float
    latest: float
    lane: int
    role: str
    package_id: int | None


def _finite(value, name):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _rectangle(coordinates):
    if not isinstance(coordinates, list) or len(coordinates) != 4:
        raise ValueError("Spatial waves require one shared rectangular deployment area")
    points = [tuple(_finite(value, "deployment coordinate") for value in point) for point in coordinates]
    if any(len(point) != 2 for point in points):
        raise ValueError("部署顶点必须是二维米制坐标")
    west, east = min(p[0] for p in points), max(p[0] for p in points)
    south, north = min(p[1] for p in points), max(p[1] for p in points)
    if west >= east or south >= north or set(points) != {(west, south), (west, north), (east, south), (east, north)}:
        raise ValueError("Deployment area must be a non-degenerate axis-aligned rectangle")
    return west, east, south, north


def _public_lanes(targets, xy):
    ordered = sorted(targets, key=lambda target: (xy(target.position.x, target.position.y)[1], target.entity_id))
    gaps = [xy(b.position.x, b.position.y)[1] - xy(a.position.x, a.position.y)[1] for a, b in zip(ordered, ordered[1:])]
    positive = [gap for gap in gaps if gap > 0.1]
    threshold = max(3.0, 1.5 * median(positive)) if positive else 3.0
    lanes = [[]]
    for index, target in enumerate(ordered):
        if index and gaps[index - 1] > threshold:
            lanes.append([])
        lanes[-1].append(target)
    return lanes


def _ray_interval(destination, seed, rectangle):
    """Intersect the destination-to-seed ray with the inset deployment box."""
    dx, dy = destination[0] - seed[0], destination[1] - seed[1]
    length = hypot(dx, dy)
    if length < 1e-9:
        raise ValueError("A public destination coincides with its deployment ray origin")
    direction = dx / length, dy / length
    minimum, maximum = 0.0, float("inf")
    for value, component, lower, upper in zip(destination, direction, rectangle[::2], rectangle[1::2]):
        if abs(component) < 1e-12:
            if not lower <= value <= upper:
                raise ValueError("Deployment ray does not intersect the deployment area")
            continue
        first, second = (value - lower) / component, (value - upper) / component
        minimum, maximum = max(minimum, min(first, second)), min(maximum, max(first, second))
    if minimum >= maximum:
        raise ValueError("Deployment ray has no positive-length usable segment")
    return direction, minimum, maximum


def build_spatial_wave_deployment(entities, public_targets, coordinates, map_bounds, step_duration_ms, *, allocation_target_ids=None, allocation_policy='balanced', seed=0, arrival_policy='waves', search_platform_ids=None):
    """Return legal Nx4 positions, per-platform destinations and auditable ETAs.

    Every ETA is measured from the common launch instant at nominal constant
    speed. No launch wait, hold, or hidden-site coordinate is used. When H/M
    time intervals do not overlap, the report explicitly identifies that
    physical limitation and schedules their reachable arrivals separately.
    """
    west, east, south, north = _rectangle(coordinates)
    if not entities or any(type(key) is not int or item.get("type") not in _KINDS for key, item in entities.items()):
        raise ValueError("Own-platform input must contain integer IDs and only red platform types")
    if not public_targets:
        raise ValueError("Spatial waves require at least one public 9400/9600 target")
    for key, item in public_targets.items():
        if type(key) is not int or item.get("type") not in (9400, 9600):
            raise ValueError("Only public 9400/9600 targets may enter spatial deployment")
        _finite(item["pos"]["x"], "公开目标x坐标")
        _finite(item["pos"]["y"], "公开目标y坐标")
    bounds = {key: _finite(map_bounds[key], key) for key in ("xMin", "xMax", "yMin", "yMax")}
    if not bounds["xMin"] <= west < east <= bounds["xMax"] or not bounds["yMin"] <= south < north <= bounds["yMax"]:
        raise ValueError("Deployment area must lie within the public map bounds")
    if any(not bounds["xMin"] <= item["pos"]["x"] <= bounds["xMax"] or not bounds["yMin"] <= item["pos"]["y"] <= bounds["yMax"] for item in public_targets.values()):
        raise ValueError("Public targets must lie within the public map bounds")

    if type(step_duration_ms) is not int or step_duration_ms <= 0:
        raise ValueError("公开地图步长必须是正整数毫秒")
    speeds = {kind: value * step_duration_ms / 1_000_000 for kind, value in _SPEED_MPS.items()}
    x0, y0 = (west + east) / 2, (south + north) / 2
    def xy(x, y):
        return (x - x0) / 1000, (y - y0) / 1000
    def position(point):
        return {"x": x0 + point[0] * 1000, "y": y0 + point[1] * 1000}

    left, bottom = xy(west, south)
    right, top = xy(east, north)
    # A proportional inset leaves a real margin at all four legal boundaries.
    margin_x, margin_y = (right - left) * 0.02, (top - bottom) * 0.02
    rectangle = (left + margin_x, right - margin_x, bottom + margin_y, top - margin_y)
    targets = initial_targets_from_observation({"entities": public_targets})
    if allocation_target_ids is not None and (not allocation_target_ids or not allocation_target_ids <= public_targets.keys()):
        raise ValueError('主攻目标必须是非空的公开目标子集')
    allocation_targets = targets if allocation_target_ids is None else [
        target for target in targets if target.entity_id in allocation_target_ids]
    lanes = _public_lanes(targets, xy)
    lane_by_target = {target.entity_id: index for index, lane in enumerate(lanes) for target in lane}
    lane_centers = [sum(xy(t.position.x, t.position.y)[1] * t.value for t in lane) / sum(t.value for t in lane) for lane in lanes]
    kinds = {kind: sorted(key for key, item in entities.items() if _KINDS[item["type"]] == kind) for kind in speeds}
    counts = {}
    target_for = {}
    if allocation_policy not in ('balanced', 'random', 'priority', 'nearest', 'robust') or arrival_policy not in ('waves', 'earliest', 'front', 'local'):
        raise ValueError('未知目标分配或到达计划')
    rng = Random(seed)
    pairs = list(zip(kinds["H"], kinds["M"]))
    paired_ids = {key for pair in pairs for key in pair}
    packages = [list(pair) for pair in pairs] + [[key] for kind in ("H", "M") for key in kinds[kind] if key not in paired_ids]
    # Allocate actual nominal damage, not an interchangeable unit count.
    committed = {t.entity_id: 0.0 for t in targets}
    durability = {t.entity_id: _finite(public_targets[t.entity_id].get("health", {9400: 24.0, 9600: 12.0}[t.entity_type]), "public target health") for t in targets}
    if any(value <= 0 for value in durability.values()):
        raise ValueError("Public target health must be positive")
    def damage(package, target):
        return sum(15.0 if _KINDS[entities[key]["type"]] == "H" else 5.0 for key in package)
    required = dict(durability)
    if allocation_policy == 'robust':
        # 公开目标八千米邻域内存在其他虫巢时，为该目标预留一个主攻编队的名义损失余量。
        for target in allocation_targets:
            crowded = any(other.entity_id != target.entity_id and hypot(
                other.position.x-target.position.x, other.position.y-target.position.y) <= 8000
                for other in targets)
            required[target.entity_id] += 20.0 if crowded else 0.0
    for package_index, package in enumerate(packages):
        deficient = [t for t in allocation_targets if committed[t.entity_id] + 1e-9 < required[t.entity_id]]
        if allocation_policy == 'nearest':
            # 编队按编号均匀占据前沿，再选择最近公开目标，不加入火力预算优化。
            front_y = bottom + (package_index + 0.5) / len(packages) * (top-bottom)
            target = min(allocation_targets, key=lambda t: (
                hypot(xy(t.position.x, t.position.y)[0]-right,
                      xy(t.position.x, t.position.y)[1]-front_y), t.entity_id))
        elif allocation_policy == 'random':
            # 随机选择仍缺少火力的目标；覆盖完成后随机分配冗余，保留真实随机差异。
            target = rng.choice(sorted(deficient or allocation_targets, key=lambda t: t.entity_id))
        elif allocation_policy in ('priority', 'robust') and deficient:
            # 优先完成高价值目标的预算，再开始下一目标。
            target = max(deficient, key=lambda t: (
                t.value, committed[t.entity_id] > 0,
                -hypot(*xy(t.position.x, t.position.y)), -t.entity_id))
        elif deficient:
            target = max(deficient, key=lambda t: (
                t.value * min(damage(package, t), durability[t.entity_id] - committed[t.entity_id]) / durability[t.entity_id],
                -hypot(*xy(t.position.x, t.position.y)), -t.entity_id))
        else:
            # Remaining capacity protects the least-covered target first.
            target = min(allocation_targets, key=lambda t: (committed[t.entity_id] / required[t.entity_id], -t.value, t.entity_id))
        for key in package:
            target_for[key] = target
        committed[target.entity_id] += damage(package, target)

    nearest = [min(hypot(*[a - b for a, b in zip(xy(t.position.x, t.position.y), xy(other.position.x, other.position.y))]) for other in targets if other.entity_id != t.entity_id) for t in targets] if len(targets) > 1 else [6.0]
    separation = max(30.0, min(120.0, median(nearest) / speeds["M"] / 2))
    routes = {}
    all_ids = sorted(entities)
    lane_weights = [sum(t.value for t in lane) for lane in lanes]
    total_weight = sum(lane_weights)
    # Most L escort the actual strike packages. Only a minority searches.
    if search_platform_ids is None:
        search_count = min(len(kinds["L"]), max(2, len(kinds["L"]) // 4)) if packages else len(kinds["L"])
        search_ids = kinds["L"][:search_count]
    else:
        search_ids = sorted(search_platform_ids)
        if len(set(search_ids)) != len(search_ids) or not set(search_ids) <= set(kinds["L"]):
            raise ValueError('搜索名单必须由不重复的清道夫编号组成')
    cover_ids = [key for key in kinds["L"] if key not in set(search_ids)]
    package_for = {key: index for index, package in enumerate(packages) for key in package}
    for index, key in enumerate(cover_ids):
        package_for[key] = min(len(packages) - 1, index * len(packages) // len(cover_ids))
    search_group_count = (len(search_ids) + 2) // 3
    # Greedily cover distinct legal horizontal corridors. Public nests add
    # weight, but unseen dark-nest positions never enter this selection.
    lower, upper = rectangle[2] + margin_y, rectangle[3] - margin_y
    cells = [lower + (upper-lower)*i/100 for i in range(101)]
    weights = [1.0 + sum(t.value for t in targets if abs(xy(t.position.x, t.position.y)[1]-y) <= 2.0) for y in cells]
    candidates = sorted(set(cells + [max(lower, min(upper, y)) for y in lane_centers]))
    covered = set()
    search_centers = []
    for _ in range(search_group_count):
        center = max(candidates, key=lambda y: (
            sum(w for i, (c, w) in enumerate(zip(cells, weights)) if i not in covered and abs(c-y) <= 2.0),
            min((abs(y-other) for other in search_centers), default=0), -abs(y), -y))
        search_centers.append(center)
        covered.update(i for i, c in enumerate(cells) if abs(c-center) <= 2.0)
        candidates.remove(center)
    # 三机搜索组两侧各预留100米，避免逐机裁剪后部署位置重合。
    search_centers = [max(lower + 0.1, min(upper - 0.1, center)) for center in search_centers]
    search_lanes = [min(range(len(lanes)), key=lambda i: abs(lane_centers[i]-y)) for y in search_centers]
    search_ordinals = {key: index for index, key in enumerate(search_ids)}
    public_x = [xy(target.position.x, target.position.y)[0] for target in targets]
    map_left, map_bottom = xy(bounds["xMin"], bounds["yMin"])
    map_right, map_top = xy(bounds["xMax"], bounds["yMax"])
    forward = 1 if sum(public_x) >= 0 else -1
    search_x = map_right - margin_x if forward == 1 else map_left + margin_x
    entry_x = min(public_x) if forward == 1 else max(public_x)
    for ordinal, key in enumerate(all_ids):
        kind = _KINDS[entities[key]["type"]]
        package_id = package_for.get(key)
        if key in search_ordinals:
            search_index = search_ordinals[key]
            group = search_index // 3
            lane_id = search_lanes[group]
            search_y = search_centers[group]
            search_y += (search_index % 3 - 1) * 0.1
            search_y = max(rectangle[2] + margin_y, min(rectangle[3] - margin_y, search_y))
            destination, target_id = (search_x, search_y), None
            role, seed_y = "search", search_y
        else:
            target = target_for[packages[package_id][0]] if kind == "L" else target_for[key]
            destination = xy(target.position.x, target.position.y)
            target_id, lane_id = (None if kind == "L" else target.entity_id), lane_by_target[target.entity_id]
            role = "cover" if kind == "L" else "strike"
            # Cover and the package use the same approach, rather than fanning
            # L across unrelated map edges.
            fan = min(2.0, (rectangle[3] - rectangle[2]) / max(1, len(lanes)) * 0.08)
            offset = ((ordinal + 0.5) / len(all_ids) - 0.5) * fan
            seed_y = max(rectangle[2] + margin_y, min(rectangle[3] - margin_y, lane_centers[lane_id])) + offset
            seed_y = max(rectangle[2] + margin_y * 0.1, min(rectangle[3] - margin_y * 0.1, seed_y))
            if allocation_policy == 'nearest':
                seed_y = rectangle[2] + (package_id + 0.5) / len(packages) * (rectangle[3]-rectangle[2])
                seed_y += (ordinal+1) / len(all_ids) * 0.01
        direction, minimum, maximum = _ray_interval(destination, (0.0, seed_y), rectangle)
        routes[key] = _Route(key, target_id, kind, destination, direction, minimum / speeds[kind], maximum / speeds[kind], lane_id, role, package_id)

    def remaining_after_entry(route):
        return max(0.0, (route.destination[0] - entry_x) / route.direction[0]) / speeds[route.kind]

    scheduled = []
    cover_entries = {}
    low_sequence = {key: index for index, key in enumerate(kinds["L"])}
    for key in kinds["L"]:
        route = routes[key]
        # All L start toward the front of the legal rectangle. Small depth
        # offsets keep positions distinct without introducing launch holds.
        offset = min((low_sequence[key] % 3) * 2.0, (route.latest - route.earliest) * 0.25)
        eta = route.earliest + offset
        scheduled.append((eta, [key]))
        if route.role == "cover":
            entry = eta - remaining_after_entry(route)
            cover_entries.setdefault(route.package_id, []).append(entry)

    strike_windows = []
    unaligned_pairs = []
    support_limits = []
    for package_id, package in enumerate(packages):
        selected = [routes[key] for key in package]
        earliest, latest = max(r.earliest for r in selected), min(r.latest for r in selected)
        units = [(package, earliest, latest)]
        if earliest > latest:
            if len(package) > 1:
                unaligned_pairs.append({"platform_ids": package, "target_id": selected[0].target_id, "minimum_nominal_skew_steps": earliest - latest})
            units = [([r.entity_id], r.earliest, r.latest) for r in selected]
        if arrival_policy == 'front':
            units = [([r.entity_id], r.earliest, r.latest) for r in selected]
        escort_entry = max(cover_entries.get(package_id, [0.0]))
        for ids, first, last in units:
            wanted = max(escort_entry + 30.0 + remaining_after_entry(routes[key]) for key in ids)
            eta = min(last, max(first, wanted))
            if arrival_policy == 'front':
                eta = first
            strike_windows.append((eta, last, ids))
            if wanted > last:
                support_limits.append({"platform_ids": ids, "package_id": package_id, "shortfall_steps": wanted - last})
    # Interval grouping: choose the earliest deadline, then assemble every
    # compatible package into one arrival wave. Bounds already include the
    # escort lead where physically feasible. No unit waits to launch.
    strike_batches = []
    pending_windows = sorted(strike_windows, key=lambda item: (item[1], item[2][0]))
    if arrival_policy in ('earliest', 'front'):
        # 各编队采用满足掩护约束的最早可达时间，不为其他编队延后部署。
        for arrival, _, ids in pending_windows:
            scheduled.append((arrival, ids))
            strike_batches.append({'arrival_step': arrival, 'platform_ids': ids})
        pending_windows = []
    while pending_windows:
        deadline = pending_windows[0][1]
        target_id = routes[pending_windows[0][2][0]].target_id
        group = [item for item in pending_windows if item[0] <= deadline <= item[1]
                 and (arrival_policy != 'local' or routes[item[2][0]].target_id == target_id)]
        arrival = max(item[0] for item in group) if arrival_policy == 'local' else deadline
        pending_windows = [item for item in pending_windows if item not in group]
        batch_ids = [key for _, _, ids in group for key in ids]
        scheduled.extend((arrival, ids) for _, _, ids in group)
        strike_batches.append({"arrival_step": arrival, "platform_ids": batch_ids})
    # Split escort support across the actual H/M arrival times, including
    # physically unalignable pairs. Repositioning replaces launch waiting.
    strike_eta = {key: eta for eta, ids in scheduled for key in ids if routes[key].role == "strike"}
    scheduled = [(eta, ids) for eta, ids in scheduled if routes[ids[0]].role != "cover"]
    escort_partners = {}
    escort_alignment = []
    ordinal_by_package = {}
    for key in cover_ids:
        route = routes[key]
        members = packages[route.package_id]
        ordinal = ordinal_by_package.get(route.package_id, 0)
        ordinal_by_package[route.package_id] = ordinal + 1
        partner = members[ordinal % len(members)]
        escort_partners[key] = partner
        entry = strike_eta[partner] - remaining_after_entry(routes[partner])
        desired = entry - 30.0 + remaining_after_entry(route)
        eta = min(route.latest, max(route.earliest, desired))
        if arrival_policy == 'front':
            eta = route.earliest
        scheduled.append((eta, [key]))
        escort_alignment.append({"cover_id": key, "strike_id": partner,
            "actual_lead_steps": entry - (eta-remaining_after_entry(route)),
            "position_limit_error_steps": eta-desired})
    # Search survives behind its nearest public-lane escort screen, instead
    # of becoming the first interceptor target. All still launch together.
    cover_entry_by_lane = {}
    for eta, ids in scheduled:
        for key in ids:
            route = routes[key]
            if route.role == "cover":
                cover_entry_by_lane.setdefault(route.lane, []).append(eta-remaining_after_entry(route))
    scheduled = [(eta, ids) for eta, ids in scheduled if routes[ids[0]].role != "search"]
    search_alignment = []
    for key in search_ids:
        route = routes[key]
        entries = cover_entry_by_lane.get(route.lane)
        if not entries:
            entries = [entry for lane in cover_entry_by_lane.values() for entry in lane]
        desired = median(entries)+30.0+remaining_after_entry(route) if entries else route.earliest
        eta = min(route.latest, max(route.earliest, desired))
        scheduled.append((eta, [key]))
        search_alignment.append({"platform_id": key, "position_limit_error_steps": eta-desired})
    scheduled.sort(key=lambda item: (item[0], item[1][0]))

    actions, assignments, waves = [], {}, []
    occupied = set()
    for eta, ids in scheduled:
        if not waves or eta - waves[-1]["first_arrival_step"] > separation * 0.25:
            waves.append({"wave_id": len(waves) + 1, "first_arrival_step": eta, "last_arrival_step": eta, "platform_ids": [], "kind_counts": {kind: 0 for kind in speeds}})
        wave = waves[-1]
        wave["last_arrival_step"] = eta
        for key in ids:
            route = routes[key]
            distance = eta * speeds[route.kind]
            point = position(tuple(value - distance * component for value, component in zip(route.destination, route.direction)))
            pair = (point["x"], point["y"])
            if pair in occupied:
                raise ValueError("Geometry produced overlapping deployment points")
            occupied.add(pair)
            actions.append([0, key, point["x"], point["y"]])
            assignments[key] = {"target_id": route.target_id, "destination": position(route.destination), "role": route.role, "package_id": route.package_id, "escort_partner_id": escort_partners.get(key), "nominal_entry_step": eta - remaining_after_entry(route), "wave_id": wave["wave_id"], "arrival_step": eta, "kind": route.kind, "lane_id": route.lane + 1}
            wave["platform_ids"].append(key)
            wave["kind_counts"][route.kind] += 1
    report = {
        "strategy": "r7_spatial_packages", "variant": "r7plus_coordinated_v2", "all_launch_together": True,
        "allocation_policy": allocation_policy, "arrival_policy": arrival_policy,
        "role_counts": {"cover": len(cover_ids), "search": len(search_ids), "strike": len(kinds["H"]) + len(kinds["M"])},
        "search_stripe_spacing_km": 4.0, "search_coverage_note": "Limited public-route search; 3 km slant range with observed ~2 km cruise altitude; not full-map coverage.",
        "escort_lead_steps": 30.0, "entry_reference_x": x0 + entry_x * 1000,
        "escort_timing_shortfalls": support_limits,
        "escort_alignment": escort_alignment,
        "search_after_cover_steps": 30.0, "search_alignment": search_alignment,
        "search_stripe_centers_y": [y0 + y * 1000 for y in search_centers],
        "escort_note": "Position-derived arrival at public frontline is a planning proxy, not proof of clearance or that blue will target escorts.",
        "eta_basis": "steps after common launch; nominal straight path; maneuvers and interception change actual arrivals",
        "nominal_speed_m_s": dict(_SPEED_MPS), "step_duration_ms": step_duration_ms,
        "speed_km_step": speeds,
        "strike_arrival_batches": strike_batches,
        "damage_budget": [{"target_id": t.entity_id, "health": durability[t.entity_id], "nominal_committed_damage": committed[t.entity_id]} for t in targets],
        "allocation_required_damage": required,
        "public_target_ids": sorted(public_targets), "lane_count": len(lanes),
        "lanes": [{"lane_id": index + 1, "target_ids": [t.entity_id for t in lane], "center_y": y0 + lane_centers[index] * 1000} for index, lane in enumerate(lanes)],
        "derived_wave_spacing_steps": separation, "wave_count": len(waves), "waves": waves,
        "hm_package_count": len(pairs), "hm_common_arrival_packages": len(pairs) - len(unaligned_pairs),
        "hm_packages_without_common_arrival": unaligned_pairs,
    }
    if allocation_target_ids is not None:
        report.update(candidate='r7_focused', focused_target_ids=sorted(allocation_target_ids))
    return SpatialWaveDeployment(sorted(actions, key=lambda action: action[1]), assignments, report)
