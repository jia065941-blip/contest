"""按孤哨编队选择远翼双人搜索，或中央双人搜索、复见补派与远端母巢增援。"""
from collections import Counter, defaultdict
from math import ceil, dist, hypot

from .frontier_plan import _project, _spread


def _wing(plan):
    # Plan positions here are still in the planner's coordinate system.
    goals = {t['ref']: t['position'][:2] for t in plan['public_targets'] if t['type'] == 9600}
    watch = {u['unit_key']: u['task']['target_ref'] for u in plan['units']
             if u['role'] == 'H' and u['task']['target_ref'] in goals}
    counts = Counter(u['task'].get('target_ref') for u in plan['units'] if u['role'] in ('H', 'M'))
    single = {k: t for k, t in watch.items() if counts[t] == 1}
    backed = [t for t in goals if counts[t] > 1]
    if not single or not backed:
        return watch, 0, 1
    _, nearest = min((dist(goals[t], goals[q]), k) for k, t in single.items() for q in backed)
    y = {u['unit_key']: u['deployment'][1] for u in plan['units']}
    sign = 1 if y[nearest] > (min(y.values()) + max(y.values())) / 2 else -1
    edge = max(sign * pos for pos in y.values())
    return watch, sum(edge - sign * y[k] < .01 for k in single), sign


def domain(compiled):
    if (compiled.get('j34_range') or {}).get('gate') != 'depth':
        return
    _, n, _ = _wing(compiled['plan'])
    if n >= 2:
        return 'crowded' if n >= 4 else 'open'


def deploy(compiled, adapter, observation, deployment):
    gate = domain(compiled)
    if not gate:
        return
    plan = compiled['plan']
    watch, _, sign = _wing(plan)
    units = {u['unit_key']: u for u in plan['units']}
    pos = {k: adapter.to_new_point(u['deployment'])[:2] for k, u in units.items()}
    goals = {t['ref']: adapter.to_new_point(t['position'])[:2] for t in plan['public_targets']}
    deep = sorted((goals[t] for t in set(watch.values())), key=lambda q: -q[0])[:3]
    sat = plan['satellite']
    callers = {sat['requester_unit_key'], *sat['backup_unit_keys'][:4]}
    polygon = [list(q[:2]) for q in observation['coordinates']]
    front = max(p[0] for p in polygon)
    n = plan['search']['lane_count']
    pitch = (adapter.y_max - adapter.y_min) / n
    crowded = gate == 'crowded'
    lanes = defaultdict(list)
    pool = []
    for k, u in units.items():
        if u['role'] == 'L' and k not in callers:
            pool.append(k)
            if not u['task'].get('search_keeper'):
                lanes[u['task']['lane']].append(k)

    sites = {}
    for i, members in lanes.items():
        if len(members) < 3:
            continue
        y = adapter.y_min + (i + .5) * pitch
        if crowded:
            if abs(y - (adapter.y_min + adapter.y_max) / 2) > 6 * pitch:
                continue
        elif min(abs(y - q[1]) for q in deep) > 14000:
            continue
        team = sorted(members, key=lambda k: -pos[k][0])
        for j, k in enumerate((team[0], team[-1])):
            if crowded:
                sites[k] = [front - 90 - 55 * j, y + (-.08, .08)[j] * pitch]
            else:
                sites[k] = [front - 100 - 220 * j, y + (-.10, .10)[j] * pitch]
    if not sites:
        return
    used = [p for k, p in pos.items() if k not in sites]
    moves, points, retask = {}, {}, {}

    def place(k, site, goal):
        start = _spread(_project(site, polygon), goal, polygon, 0, used)
        moves[k] = [round(v, 6) for v in start]

    reach = 93000 if crowded else 94000
    for k, site in sites.items():
        end = adapter.to_new_point(units[k]['task']['waypoints'][0])[0]
        goal = adapter.bound_new_point([min(front + reach, end), site[1]])
        place(k, site, goal)
        points[k] = list(goal)

    if crowded:
        hives = {t['ref'] for t in plan['public_targets'] if t['type'] == 9400}
        teams = defaultdict(list)
        for k, u in units.items():
            if u['role'] == 'H' and u['task']['target_ref'] in hives:
                teams[u['task']['target_ref']].append(k)
        watch.update({k: t for t, team in teams.items() for k in team})
        pairs = [t for t in teams if len(teams[t]) == 2]
        donors = [t for t in teams if len(teams[t]) >= 3 and goals[t][0] < front + 85000]
        if not pairs or not donors:
            return
        target = max(pairs, key=lambda t: goals[t][0])
        source = min(donors, key=lambda t: dist(goals[t], goals[target]))
        helper = max(teams[source], key=lambda k: units[k]['target_eta_s'])
        retask[helper] = target
        place(helper, [front, goals[target][1] - 10000 * sign], goals[target])

    mode, reserve = ('core', 'third') if crowded else ('wing', 'drop')
    compiled['j35_wind'] = dict(
        gate=gate, mode=mode, reserve=reserve, lanes=n, watch=watch,
        roles=list(retask), helpers=[], retask=retask,
        bindings={k: units[k]['task']['target_ref'] for k in retask},
        moves=moves, points=points, starts=[], requests=[],
        l_pool=pool if crowded else list(sites), swap=crowded,
    )
    for k, xy in moves.items():
        u = units[k]
        if k in retask:
            u['task']['target_ref'] = retask[k]
            u['target_eta_s'] = 1.06 * hypot(dist(xy, goals[retask[k]]), 3000.) / 200 + 12
            u['task']['planned_eta_s'] = u['target_eta_s']
        else:
            u['task']['waypoints'][0] = adapter.to_old_point(points[k])[:2]
            u['target_eta_s'] = 1.06 * hypot(dist(xy, points[k]), 3000.) / 100 + 12
        u['deployment'] = adapter.to_old_point([*xy, 3000.])
        deployment[compiled['unit_ids'][k]] = tuple(xy)


def response(group, state):
    cfg = state.compiled['j35_wind']
    if not cfg['swap']:
        return
    skill = group.l_strike_conversion
    native, request, dispatch = skill._candidates, skill._wave_need, skill.assign
    pool = frozenset(cfg['l_pool'])
    urgent = set()

    def assign(*args, **kwargs):
        urgent.clear()
        return dispatch(*args, **kwargs)

    def local(step, target, reports, used):
        nearby, committed = [], 0
        for k, r in reports.items():
            if k not in pool:
                continue
            task = r.get('task') or {}
            d = skill._distance(r['position'], target.position)
            if d > 4400:
                continue
            if task.get('target_id') == target.target_id and d < 3000:
                committed += 1
                continue
            if (k in used or k in target.assigned_keys or task.get('kind') != 'search'
                    or task.get('target_id') is not None):
                continue
            c = skill._local_heading_cosine(r, target.position)
            if c is None or c < .12:
                continue
            eta = ceil(d / 22 + 80 * (1 - c))
            slack = 1800 - step - eta
            if slack >= 20:
                nearby.append((False, d, k, eta, slack, c, 0.))
        nearby.sort(key=lambda r: (r[3], r[1], r[2]))
        return nearby, committed

    def need(step, target, reports):
        wave, n = request(step, target, reports)
        if (wave or target.first_seen_step < 900 or not target.dispatches
                or not 0 <= step - target.last_seen_step <= 1 or step <= target.first_seen_step):
            return wave, n
        remaining = 2 - skill._followup_count(target)
        if remaining <= 0:
            return wave, n
        nearby, committed = local(step, target, reports, set())
        if committed >= 2 or not nearby:
            return wave, n
        urgent.add(target.target_id)
        return 'topup', min(len(nearby), remaining, 2 - committed)

    def choose(step, target, reports, protected_keys, borrowable_keys, used, wave=None):
        rows = native(step, target, reports, protected_keys, borrowable_keys, used, wave)
        if target.target_id in urgent and step >= 900 and 0 <= step - target.last_seen_step <= 3:
            nearby, _ = local(step, target, reports, used)
            return nearby[:2]
        return rows

    skill.assign = assign
    skill._wave_need = need
    skill._candidates = choose
