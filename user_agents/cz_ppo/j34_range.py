"""根据既有搜索分工补齐前沿空带、分流同带第三名清道夫，或派两名突击者交叉支援无援哨位。"""
from collections import defaultdict
from itertools import combinations
from math import dist, hypot, sqrt

from .frontier_plan import _project, _spread
from .j17_backed import eligible


def domain(compiled):
    if compiled.get('j33_relief'):
        return 'depth'
    if compiled.get('j28_scout') and compiled.get('j24_transfer'):
        return 'long'
    targets = compiled['plan']['public_targets']
    if sum(t['type'] == 9400 for t in targets) == 6 and eligible(compiled):
        return 'compact'


def _search_sites(gate, units, loc, callers, front, low, pitch):
    lanes, keepers = defaultdict(list), {}
    for k, u in units.items():
        if u['role'] != 'L':
            continue
        task = u['task']
        lane = task['lane']
        if task.get('search_keeper'):
            keepers[lane] = k
        elif k not in callers:
            lanes[lane].append(k)

    sites = {}
    if gate == 'depth':
        for i, keeper in keepers.items():
            if keeper not in callers or loc[keeper][0] > front - 25000 or len(lanes[i]) < 3:
                continue
            lead = max(lanes[i], key=lambda k: loc[k][0])
            sites[lead] = (front - 600, low + (i + .5) * pitch)
    else:
        for i, team in lanes.items():
            if len(team) >= 3:
                third = sorted(team, key=lambda k: -loc[k][0])[2]
                sites[third] = (front - 1800, low + (i + .5 + (.27 if i % 2 else -.27)) * pitch)
    return sites


def _support(units, loc, goals, sentries, callers, first, poly):
    teams = defaultdict(lambda: {'H': [], 'M': []})
    for k, u in units.items():
        if u['role'] in ('H', 'M'):
            teams[u['task']['target_ref']][u['role']].append(k)

    def travel(t):
        return dist(goals[t], _project(goals[t], poly))

    def eta(k):
        return units[k]['target_eta_s']

    available = [t for t in sorted(sentries) if len(teams[t]['H']) == 1 and not teams[t]['M']
                 and travel(t) / 120 * 1.06 + 12 < first + 65]
    pairs = []
    for a, b in combinations(available, 2):
        ha, hb = teams[a]['H'][0], teams[b]['H'][0]
        if abs(eta(ha) - eta(hb)) <= 10 and dist(loc[ha], loc[hb]) <= 2000 and dist(goals[a], goals[b]) <= 8000:
            pairs.append(sorted((a, b), key=travel))
    donors = [t for t in goals if t not in sentries and len(teams[t]['H']) == 2 and len(teams[t]['M']) >= 7]
    if len(pairs) != 1 or not donors:
        return {}, {}
    donor = max(donors, key=lambda t: len(teams[t]['M']))
    spares = sorted((k for k in teams[donor]['M'] if k not in callers
                     and units[k]['task'].get('binding') == 'reinforcement'
                     and not units[k]['task'].get('sensor_escort')), key=eta, reverse=True)[:3]
    if len(spares) < 3:
        return {}, {}
    target = pairs[0][1]
    tx, ty = goals[target]
    # Keep the same fixed slots as the single- and multi-unit deployment trials.
    used = [p for k, p in loc.items() if k not in spares]
    moves = {}
    for i, k in enumerate(spares[:2]):
        radius = sqrt(max(0., ((first + 45 + 7*i - 12) * 120 / 1.06)**2 - 3000**2))
        dy = (1 if i == 0 else -1) * radius * .32
        anchor = _project([tx - sqrt(radius**2 - dy**2), ty + dy], poly)
        moves[k] = [round(v, 6) for v in _spread(anchor, goals[target], poly, 0, used)]
    return moves, {k: target for k in moves}


def deploy(compiled, adapter, observation, deployment):
    gate = domain(compiled)
    if gate is None:
        return
    plan = compiled['plan']
    units = {u['unit_key']: u for u in plan['units']}
    loc = {k: adapter.to_new_point(u['deployment'])[:2] for k, u in units.items()}
    goals = {t['ref']: adapter.to_new_point(t['position'])[:2] for t in plan['public_targets']}
    sentries = {t['ref'] for t in plan['public_targets'] if t['type'] == 9600}
    watch = {k: u['task']['target_ref'] for k, u in units.items()
             if u['role'] == 'H' and u['task'].get('target_ref') in sentries}
    poly = [list(q[:2]) for q in observation['coordinates']]
    n = plan['search']['lane_count']
    sat = plan['satellite']
    first = round(sat['planned_trigger_s'])
    callers = [sat['requester_unit_key'], *sat['backup_unit_keys'][:4]]
    moves, points, retask = {}, {}, {}
    if gate == 'compact':
        moves, retask = _support(units, loc, goals, sentries, callers, first, poly)
    else:
        sites = _search_sites(gate, units, loc, callers, max(p[0] for p in poly),
                              adapter.y_min, (adapter.y_max - adapter.y_min) / n)
        used = [p for k, p in loc.items() if k not in sites]
        for k, site in sites.items():
            x = adapter.to_new_point(units[k]['task']['waypoints'][0])[0]
            goal = adapter.bound_new_point([x, site[1]])
            moves[k] = [round(v, 6) for v in _spread(_project(list(site), poly), goal, poly, 0, used)]
            points[k] = list(goal)
    if not moves:
        return

    mode, reserve = {'depth': ('none', 'front'), 'long': ('none', 'slot'), 'compact': ('far', 'cross')}[gate]
    config = dict(gate=gate, mode=mode, reserve=reserve, lanes=n, watch=watch,
                  roles=[], helpers=list(retask), bindings={k: units[k]['task']['target_ref'] for k in retask},
                  moves=moves, points=points, starts=[], requests=[], l_pool=list(points))
    if gate == 'depth':
        config['window'] = first
    else:
        config.update(retask=retask, swap=False)
    compiled['j34_range'] = config

    for k, xy in moves.items():
        u = units[k]
        if k in retask:
            u['task']['target_ref'] = retask[k]
            u['target_eta_s'] = 1.06 * hypot(dist(xy, goals[retask[k]]), 3000.) / 120 + 12
            u['task']['planned_eta_s'] = u['target_eta_s']
        else:
            u['task']['waypoints'][0] = adapter.to_old_point(points[k])[:2]
            u['target_eta_s'] = 1.06 * hypot(dist(xy, points[k]), 3000.) / 100 + 12
        u['deployment'] = adapter.to_old_point([*xy, 3000.])
        deployment[compiled['unit_ids'][k]] = tuple(xy)
