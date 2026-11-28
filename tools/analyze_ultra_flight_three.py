"""Read-only outcome audit; no simulation, training, or policy changes."""
import ast
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'results/j431_ultra_flight_v1_e5m3h7_seed2_20261127'
BASELINE = ROOT/'results/j431_all20_seed2_20261126'


def read(path):
    return json.loads(path.read_text())


def main():
    status = read(RUN/'status.json')
    assert status['status'] == 'complete' and status['completed'] == 3
    spec = importlib.util.spec_from_file_location('frozen_flight', RUN/'frozen_workspace/user_agents/cz_ppo/ultra_flight.py')
    flight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flight)
    source = ast.parse((RUN/'frozen_workspace/user_agents/cz_ppo/compat.py').read_text())
    bounds = {n.targets[0].id: ast.literal_eval(n.value) for n in source.body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id in ('OLD_BOUNDS', 'NEW_BOUNDS')}

    def public_goal(name, point):
        a, b, c, d = bounds['OLD_BOUNDS'][name]
        e, f, g, h = bounds['NEW_BOUNDS'][name]
        return [min(f, max(e, e+(point[0]-a)/(b-a)*(f-e))),
                min(h, max(g, g+(point[1]-c)/(d-c)*(h-g))), 0]

    results = []
    for name in ('E05', 'M03', 'H07'):
        a, b = read(RUN/name/'attribution.json'), read(BASELINE/name/'attribution.json')
        assert read(RUN/name/'runtime_status.json')['full_game']
        units = {r['id']: r for r in a['units']}
        old = {r['id']: r for r in b['objectives']}
        missed = [r for r in a['objectives'] if not r['destroyed']]
        dark = {r['id']: r for r in missed if r['kind'] == 'dark'}
        hids = {uid for o in missed if o['kind'] != 'dark'
                for uid in o['assigned_unit_ids'] if units[uid]['role'] == 'H'}
        hrows = defaultdict(list)
        with gzip.open(RUN/name/'ultra_flight.jsonl.gz', 'rt') as stream:
            for line in stream:
                r = json.loads(line)
                if r['role'] == 'H' and r['entity_id'] in hids:
                    hrows[r['entity_id']].append(r)
        closest = {tid: None for tid in dark}
        free_at_discovery = defaultdict(list)
        previous = {}
        with gzip.open(RUN/name/'l_search_shadow.jsonl.gz', 'rt') as stream:
            for line in stream:
                r = json.loads(line)
                if 'unit_id' not in r or not r['active']:
                    continue
                uid, step, pos = r['unit_id'], r['step'], r['position']
                if units[uid]['terminal_step'] is not None and step >= units[uid]['terminal_step']:
                    continue
                prev = previous.get(uid)
                speed = math.dist(pos, prev[1])/(step-prev[0]) if prev and step > prev[0] else 100.0
                previous[uid] = (step, pos)
                for tid, target in dark.items():
                    distance = math.dist(pos, target['position'])
                    if closest[tid] is None or distance < closest[tid]['spatial_m']:
                        closest[tid] = dict(unit_id=uid, step=step, spatial_m=distance,
                            position_m=pos, task_kind=r['task_kind'], target_id=r['target_id'])
                    if step != target['discovered_step'] or r['task_kind'] != 'search' or r['target_id'] is not None:
                        continue
                    budget = flight.l_budget(step, speed)
                    dx, dy = target['position'][0]-pos[0], target['position'][1]-pos[1]
                    dxy = math.hypot(dx, dy)
                    cosine = None
                    if prev:
                        vx, vy = pos[0]-prev[1][0], pos[1]-prev[1][1]
                        norm = math.hypot(vx, vy)*dxy
                        if norm > 0:
                            cosine = max(-1.0, min(1.0, (vx*dx+vy*dy)/norm))
                    eta = math.ceil(dxy/100)+ (math.ceil(60*math.acos(cosine)/math.pi) if cosine is not None else 0)
                    free_at_discovery[tid].append(dict(unit_id=uid, horizontal_m=dxy,
                        estimated_speed_mps=speed, scheduling_budget_s=budget['scheduling_budget_s'],
                        eta_with_turn_s=eta, grace_s=35,
                        passes_estimated_budget=eta+35 < budget['scheduling_budget_s'] and budget['scheduling_budget_s'] >= 60,
                        legal_track_present=any(t['target_id']==tid for t in r['legal_dark_tracks'])))
        detail = []
        for target in missed:
            row = {k: target[k] for k in ('id', 'kind', 'position', 'discovered_step',
                'final_health', 'missing_score_weight', 'primary_cause', 'assigned_roles', 'assigned_unit_ids')}
            row['old_destroyed'] = old[target['id']]['destroyed']
            row['units'] = []
            for uid in target['assigned_unit_ids']:
                unit = units[uid]
                entry = {k: unit.get(k) for k in ('id', 'role', 'terminal_step', 'terminal_reason',
                    'terminal_target_id', 'terminal_distance_to_target_m', 'native_terminal_evidence')}
                entries = [r for r in unit['assignments'] if r['target_id'] == target['id']]
                entry['first_assigned_step'] = entries[0]['step']
                entry['last_coordinate_record_step'] = entries[-1]['step']
                point = entries[-1].get('last_point')
                if point:
                    entry['terminal_to_task_coordinate_m'] = math.dist(unit['final_position'], public_goal(name, point))
                if uid in hrows:
                    rows = hrows[uid]
                    gate = next((r for r in rows if r['motion']['terminal']), None)
                    nearest = min(rows, key=lambda r: r['motion']['distance_to_goal_m'])
                    entry['flight'] = dict(first_terminal_gate_step=gate['step'] if gate else None,
                        emitted_nonzero_steps=sum(r['motion']['emitted'] != 0 for r in rows),
                        override_steps=sum(r['motion']['requested'] != r['motion']['emitted'] for r in rows),
                        last_nonzero_step=max((r['step'] for r in rows if r['motion']['emitted'] != 0), default=None),
                        nearest_submitted_goal_sample=nearest,
                        last_sample=rows[-1])
                row['units'].append(entry)
            if target['id'] in dark:
                row['closest_live_L_sample'] = closest[target['id']]
                row['free_L_at_discovery_estimate'] = sorted(free_at_discovery[target['id']], key=lambda r:r['horizontal_m'])
            detail.append(row)
        total_weight = sum(o['weight'] for o in a['objectives'])
        summary = dict(map=name,
            old_score=read(BASELINE/name/'evaluation.json')['score']['score'],
            score=read(RUN/name/'evaluation.json')['score']['score'],
            lost_points={kind: 100*sum(o['missing_score_weight'] for o in missed if o['kind']==kind)/total_weight
                         for kind in ('mother', 'sentinel', 'dark')},
            objective_counts={kind: dict(total=sum(o['kind']==kind for o in a['objectives']),
                old_found=sum(o['kind']==kind and o['discovered_step'] is not None for o in b['objectives']),
                found=sum(o['kind']==kind and o['discovered_step'] is not None for o in a['objectives']),
                old_destroyed=sum(o['kind']==kind and o['destroyed'] for o in b['objectives']),
                destroyed=sum(o['kind']==kind and o['destroyed'] for o in a['objectives']))
                for kind in ('mother','sentinel','dark')},
            units={role: dict(total=sum(u['role']==role for u in a['units']),
                hit_any_objective=sum(u['role']==role and bool(u['objective_hits']) for u in a['units']),
                reasons=dict(Counter(u['terminal_reason'] for u in a['units'] if u['role']==role)))
                for role in ('H','M','L')},
            invalid_post_terminal_minima=[dict(unit_id=u['id'], target_id=tid, terminal_step=u['terminal_step'],
                recorded_minimum_step=r['step']) for u in a['units'] for tid,r in u['minimum_distance_by_target'].items()
                if u['terminal_step'] is not None and r['step'] > u['terminal_step']],
            attribution_sha256=hashlib.sha256((RUN/name/'attribution.json').read_bytes()).hexdigest(),
            baseline_attribution_sha256=hashlib.sha256((BASELINE/name/'attribution.json').read_bytes()).hexdigest(),
            missed_objectives=detail)
        results.append(summary)
    data = dict(scope='read-only three full games; no causal ablation or deterministic-seed claim',
        candidate_estimate='public metre positions, one-step speed and heading estimate, frozen budget; global free L pool, not exact per-component candidate replay',
        minimum_distance_warning='Legacy attribution includes dead-unit positions; use terminal distances and live-only trace samples here',
        maps=results)
    (RUN/'LOSS_DIAGNOSIS.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps([{k:r[k] for k in ('map','old_score','score','lost_points')} for r in results],ensure_ascii=False))


if __name__ == '__main__':
    main()
