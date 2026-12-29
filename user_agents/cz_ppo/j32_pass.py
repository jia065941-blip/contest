"""The two J32 search formations. All bindings use the current public plan."""
from collections import defaultdict
from math import dist, hypot
from .frontier_plan import _project, _spread


def deploy(compiled, adapter, observation, deployment):
    if compiled.get('j23_near') and compiled.get('j27_relay'):
        gate, mode, reserve, width = 'near', 'stay', 'cross', -.24
    elif (compiled.get('j31_horizon') or {}).get('gate') == 'depth':
        gate, mode, reserve, width = 'depth', 'none', 'offset', .24
    else:
        return

    plan = compiled['plan']
    units = {u['unit_key']: u for u in plan['units']}
    start = {k: adapter.to_new_point(u['deployment'])[:2] for k, u in units.items()}
    sat = plan['satellite']
    callers = {sat['requester_unit_key'], *sat['backup_unit_keys'][:4]}
    pool = [k for k, u in units.items() if u['role'] == 'L']
    lanes = defaultdict(list)
    for k in pool:
        task = units[k]['task']
        if k not in callers and not task.get('search_keeper'):
            lanes[task['lane']].append(k)

    n = plan['search']['lane_count']
    pitch = (adapter.y_max - adapter.y_min) / n
    polygon = [list(v[:2]) for v in observation['coordinates']]
    front = max(x for x, y in polygon)
    selected = {}
    for keys in lanes.values():
        if len(keys) < 2:
            continue
        for j, k in enumerate(sorted(keys, key=lambda key: -start[key][0])[:2]):
            x, y = start[k]
            if gate == 'near':
                x = front - 250 - 800 * j
            selected[k] = (x, y + (1 if j else -1) * pitch * width)

    used = [q for k, q in start.items() if k not in selected]
    moves, points = {}, {}
    for k, point in selected.items():
        u = units[k]
        old = adapter.to_new_point(u['task']['waypoints'][0])
        goal = adapter.bound_new_point([old[0], point[1]])
        loc = _spread(_project(point, polygon), goal, polygon, 0, used)
        xy = [round(q, 6) for q in loc]
        moves[k], points[k] = xy, list(goal)
        u['task']['waypoints'][0] = adapter.to_old_point(goal)[:2]
        u['deployment'] = adapter.to_old_point([*xy, 3000.])
        u['target_eta_s'] = 1.06 * hypot(dist(xy, goal), 3000.) / 100. + 12.
        deployment[compiled['unit_ids'][k]] = tuple(xy)

    # Keep the public binding record used by deployment verification.
    sentries = {t['ref'] for t in plan['public_targets'] if t['type'] == 9600}
    watch = {k: u['task']['target_ref'] for k, u in units.items()
             if u['role'] == 'H' and u['task'].get('target_ref') in sentries}
    cfg = dict(gate=gate, mode=mode, reserve=reserve, roles=[], helpers=[],
               bindings={}, watch=watch, lanes=n, starts=[], requests=[],
               moves=moves, points=points, l_pool=pool)
    if gate == 'near':
        cfg.update(hm={}, times={})
    compiled['j32_pass'] = cfg
