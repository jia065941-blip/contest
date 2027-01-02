"""保留原搜索队形，按预计到达时间安排暗巢首波。"""
from math import ceil, hypot

ANGLE = .26


def domain(compiled):
    if (compiled.get('j37_wave0') or {}).get('gate') == 'long':
        return 'long'


def deploy(compiled, adapter, observation, deployment):
    if not domain(compiled):
        return
    plan = compiled['plan']
    sat = plan['satellite']
    callers = {sat['requester_unit_key'], *sat['backup_unit_keys'][:4]}
    units = {u['unit_key']: u for u in plan['units']}
    pool = [k for k, u in units.items() if u['role'] == 'L' and k not in callers]
    watch = {k: u['task']['target_ref'] for k, u in units.items() if u['role'] == 'H'}
    compiled['j41_wave0'] = dict(
        gate='long', mode='stay', reserve='fast', lanes=plan['search']['lane_count'],
        watch=watch, roles=[], helpers=[], retask={}, bindings={}, moves={}, points={},
        starts=[], requests=[], l_pool=pool, begin=760, limit=3,
    )


def response(group,state):
    cfg=state.compiled['j41_wave0']
    skill=group.l_strike_conversion
    native=skill._candidates
    pool=frozenset(cfg['l_pool'])
    def choose(step,target,reports,protected_keys,borrowable_keys,used,wave=None):
        rows=native(step,target,reports,protected_keys,borrowable_keys,used,wave)
        if step<cfg['begin'] or wave!='primary' or not 0<=step-target.last_seen_step<=3:return rows
        near=[]
        for k,r in reports.items():
            if k not in pool or k in used or k in target.assigned_keys:continue
            t=r.get('task') or {}
            if t.get('kind')!='search' or t.get('target_id') is not None or t.get('search_keeper'):continue
            d=skill._distance(r['position'],target.position)
            c=skill._local_heading_cosine(r,target.position)
            if d>7200 or c is None or c<ANGLE:continue
            eta=ceil(d/max(15,min(100,hypot(*(r.get('velocity') or [20]))))+55*(1-c))
            slack=1800-step-eta
            if slack>=20:near.append((False,d,k,eta,slack,c,0.))
        near.sort(key=lambda r:(r[3],r[1],r[2]))
        lead=near[:cfg['limit']]
        keys={r[2] for r in lead}
        return lead+[r for r in rows if r[2] not in keys]
    skill._candidates=choose
