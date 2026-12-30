"""将同侧密集编队中预计最晚抵达的突击者移至母巢另一侧进场，保留原目标与搜索任务。"""
from collections import defaultdict
from math import dist, hypot, sqrt
from .frontier_plan import _project, _spread


def domain(compiled):
    if (compiled.get('j36_span') or {}).get('gate') == 'long':
        return 'long'


def deploy(compiled, adapter, observation, deployment):
    if not domain(compiled):
        return
    plan = compiled['plan']
    units = {u['unit_key']: u for u in plan['units']}
    starts = {k: adapter.to_new_point(u['deployment'])[:2] for k, u in units.items()}
    teams = defaultdict(list)
    for k, u in units.items():
        if u['role'] in ('H', 'M'):
            teams[u['task']['target_ref']].append(k)

    def spread(t):
        ys = [starts[k][1] for k in teams[t['ref']]]
        return max(ys) - min(ys)

    eligible = [t for t in plan['public_targets'] if t['type'] == 9400
                and all(sum(k.startswith(role) for k in teams[t['ref']]) >= 3 for role in ('H', 'M'))]
    if not eligible:
        return
    target = min(eligible, key=spread)
    ref = target['ref']
    helpers = [k for k in teams[ref] if k.startswith('M')]
    key = sorted(helpers, key=lambda k: units[k]['target_eta_s'])[-1]
    goal = adapter.to_new_point(target['position'])[:2]
    radius = dist(starts[key], goal)
    dy = (-.48 if starts[key][1] > goal[1] else .48) * radius
    anchor = [goal[0] - sqrt(max(0., radius*radius - dy*dy)), goal[1] + dy]
    poly = [list(q[:2]) for q in observation['coordinates']]
    used = [p for k, p in starts.items() if k != key]
    xy = [round(v, 6) for v in _spread(_project(anchor, poly), goal, poly, 0, used)]
    u = units[key]
    u['target_eta_s'] = u['task']['planned_eta_s'] = 1.06 * hypot(dist(xy, goal), 3000.) / 120 + 12
    u['deployment'] = adapter.to_old_point([*xy, 3000.])
    deployment[compiled['unit_ids'][key]] = tuple(xy)
    compiled['j37_wave0'] = dict(
        gate='long', mode='support', reserve='keep', lanes=plan['search']['lane_count'],
        watch={k: v['task']['target_ref'] for k, v in units.items() if v['role'] == 'H'},
        roles=[], helpers=[key], retask={}, bindings={key: ref}, moves={key: xy},
        points={}, starts=[], requests=[], l_pool=[], swap=False)
