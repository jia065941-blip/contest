"""按原任务编队选择三人搜索、宽间隔双人搜索或侧翼双人前移，复见时补派，稀疏航带在中段增加首波人数。"""
from collections import defaultdict
from math import dist, hypot
from types import SimpleNamespace
from . import j35_wind
from .frontier_plan import _project, _spread


def domain(compiled):
    if (compiled.get('j31_horizon') or {}).get('gate') == 'thin':
        return 'thin'
    if (compiled.get('j34_range') or {}).get('gate') == 'long':
        return 'long'
    if compiled.get('j24_transfer') and not any(compiled.get(k) for k in ('j26_edge','j28_scout','j31_horizon')):
        return 'busy'


def deploy(compiled, adapter, observation, deployment):
    gate = domain(compiled)
    if not gate:
        return
    plan = compiled['plan']
    by = {u['unit_key']: u for u in plan['units']}
    loc = {k: adapter.to_new_point(u['deployment'])[:2] for k, u in by.items()}
    sat = plan['satellite']
    callers = {sat['requester_unit_key'], *sat['backup_unit_keys'][:4]}
    poly = [list(q[:2]) for q in observation['coordinates']]
    front = max(p[0] for p in poly)
    n = plan['search']['lane_count']
    pitch = (adapter.y_max - adapter.y_min) / n
    lanes = defaultdict(list)
    pool = []
    for k, u in by.items():
        if u['role'] == 'L' and k not in callers:
            pool.append(k)
            if not u['task'].get('search_keeper'):
                lanes[u['task']['lane']].append(k)
    thin = gate == 'thin'
    if thin:
        mid = (adapter.y_max + adapter.y_min) / 2
        ends = sorted([adapter.to_new_point(t['position'])[:2] for t in plan['public_targets']
                       if t['type'] == 9600], reverse=True)[:3]
        sign = 1 if sum(q[1] > mid for q in ends) >= 2 else -1
    sites = {}
    for i, keys in lanes.items():
        if len(keys) < (4 if thin else 3):
            continue
        team = sorted(keys, key=lambda k: -loc[k][0])
        y = adapter.y_min + (i + .5) * pitch
        if thin:
            if (y - mid) * sign < 3 * pitch:
                continue
            group = team[1:3]
            start, spacing, width = 45, 90, .055
        else:
            group = [team[0], team[-1]]
            if gate == 'busy':
                group.append(team[1])
            start, spacing, width = 100, 150, .28 if gate == 'long' else .09
        for j, k in enumerate(group):
            sites[k] = [front - start - spacing*j, y + (-1,1,0)[j]*width*pitch]
    if not sites:
        return
    used = [p for k, p in loc.items() if k not in sites]
    moves, points = {}, {}
    for k, xy in sites.items():
        u = by[k]
        end = adapter.to_new_point(u['task']['waypoints'][0])[0]
        goal = adapter.bound_new_point([front + 91000 if thin else min(front + 93500, end), xy[1]])
        pos = [round(q, 6) for q in _spread(_project(xy, poly), goal, poly, 0, used)]
        moves[k], points[k] = pos, list(goal)
        u['task']['waypoints'][0] = adapter.to_old_point(goal)[:2]
        u['target_eta_s'] = 1.06 * hypot(dist(pos, goal), 3000.) / 100 + 12
        u['deployment'] = adapter.to_old_point([*pos, 3000.])
        deployment[compiled['unit_ids'][k]] = tuple(pos)
    watch = {k:u['task']['target_ref'] for k,u in by.items() if u['role']=='H'}
    compiled['j36_span'] = dict(gate=gate, mode={'thin':'near','busy':'triple','long':'wide'}[gate],
        reserve='four' if thin else 'relay', lanes=n, watch=watch, roles=[], helpers=[], retask={},
        bindings={}, moves=moves, points=points, starts=[], requests=[], l_pool=pool, swap=True)


def response(group, state):
    cfg = state.compiled['j36_span']
    j35_wind.response(group, SimpleNamespace(compiled={'j35_wind': cfg}))
    if cfg['reserve'] != 'four':
        return
    skill = group.l_strike_conversion
    request = skill._wave_need

    def need(step, target, reports):
        wave, n = request(step, target, reports)
        if wave == 'primary' and 250 <= step < 700 and not target.assigned_keys:
            return wave, max(4, n)
        return wave, n
    skill._wave_need = need
