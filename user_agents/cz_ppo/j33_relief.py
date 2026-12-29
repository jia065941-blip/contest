"""在守道前移和前排错列同时生效时调整后排搜索。在各航带内，排除卫星主备和守道员，保留前两名清道夫。第三名及后续清道夫保留原纵深，交替向两侧横移 0.47 个航带宽并同步首航点。"""
from collections import defaultdict
from math import dist, hypot
from .frontier_plan import _project, _spread


def deploy(compiled, adapter, observation, deployment):
    if (compiled.get('j32_pass') or {}).get('gate') != 'depth':
        return
    plan = compiled['plan']
    poly = [list(q[:2]) for q in observation['coordinates']]
    units = {u['unit_key']: u for u in plan['units']}
    loc = {k: adapter.to_new_point(u['deployment'])[:2] for k, u in units.items()}
    sat = plan['satellite']
    callers = {sat['requester_unit_key'], *sat['backup_unit_keys'][:4]}
    n = plan['search']['lane_count']
    pitch = (adapter.y_max - adapter.y_min) / n
    lanes = defaultdict(list)
    for k, u in units.items():
        if u['role'] == 'L' and k not in callers and not u['task'].get('search_keeper'):
            lanes[u['task']['lane']].append(k)
    chosen = {}
    for lane, keys in lanes.items():
        tail = sorted(keys, key=lambda k: -loc[k][0])[2:]
        for i, k in enumerate(tail):
            sign = -1 if (lane+i)%2 else 1
            chosen[k] = [loc[k][0], loc[k][1] + sign * 0.47 * pitch]
    used = [xy for k, xy in loc.items() if k not in chosen]
    moves, points = {}, {}
    for k, xy in chosen.items():
        unit = units[k]
        old = adapter.to_new_point(unit['task']['waypoints'][0])
        goal = adapter.bound_new_point([old[0], xy[1]])
        pos = _spread(_project(xy, poly), goal, poly, 0, used)
        new = [round(q, 6) for q in pos]
        moves[k], points[k] = new, list(goal)
        unit['task']['waypoints'][0] = adapter.to_old_point(goal)[:2]
        unit['deployment'] = adapter.to_old_point([*new, 3000.])
        unit['target_eta_s'] = 1.06 * hypot(dist(new, goal), 3000.) / 100 + 12
        deployment[compiled['unit_ids'][k]] = tuple(new)
    compiled['j33_relief'] = dict(
        gate='depth', mode='none', reserve='late', lanes=n,
        watch=compiled['j32_pass']['watch'], roles=[], helpers=[], bindings={},
        moves=moves, points=points, starts=[], requests=[], l_pool=list(chosen),
    )
