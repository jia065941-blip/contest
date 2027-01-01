"""稀疏航带前沿搜索编队，增加卫星联络窗口，按距离与航向安排暗巢首波。"""
from collections import defaultdict
from math import dist,hypot,ceil
DEPTH = 102000

def domain(compiled):
    if (compiled.get('j36_span') or {}).get('gate')=='thin':return 'thin'

def bind(compiled,adapter,observation,mode,reserve,zone,slots,width,sky,begin,limit):
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    plan=compiled['plan']
    units={u['unit_key']:u for u in plan['units']}
    loc={k:adapter.to_new_point(u['deployment'])[:2] for k,u in units.items()}
    sat=plan['satellite']
    callers=[sat['requester_unit_key'],*sat['backup_unit_keys'][:4]]
    poly=[list(q[:2]) for q in observation['coordinates']]
    front=max(p[0] for p in poly)
    n=plan['search']['lane_count']
    pitch=(adapter.y_max-adapter.y_min)/n
    mid=(adapter.y_max+adapter.y_min)/2
    ends=sorted([adapter.to_new_point(t['position'])[:2] for t in plan['public_targets'] if t['type']==9600],reverse=True)[:3]
    sign=1 if sum(q[1]>mid for q in ends)>=2 else -1
    lanes=defaultdict(list)
    pool=[]
    for k,u in units.items():
        if u['role']=='L' and k not in callers:
            pool.append(k)
            if not u['task'].get('search_keeper'):lanes[u['task']['lane']].append(k)
    sites={}
    for i,ks in lanes.items():
        if len(ks)<max(4,len(slots)) or not slots:continue
        y=adapter.y_min+(i+.5)*pitch
        offset=(y-mid)*sign/pitch
        if not zone[0]<=offset<=zone[1]:continue
        if zone[2] and min(abs(y-q[1]) for q in ends)>zone[2]:continue
        team=sorted(ks,key=lambda k:-loc[k][0])
        spacing,delay=width
        for j,index in enumerate(slots):
            sites[team[index]]=[front-55-delay*j,y+(-1,1,0,-.5,.5)[j]*spacing*pitch]
    used=[p for k,p in loc.items() if k not in sites]
    moves,points={},{}
    for k,xy in sites.items():
        goal=adapter.bound_new_point([front+DEPTH,xy[1]])
        moves[k]=[round(q,6) for q in _spread(_project(xy,poly),goal,poly,0,used)]
        points[k]=list(goal)
    watch={k:u['task']['target_ref'] for k,u in units.items() if u['role']=='H'}
    return dict(gate='thin',mode=mode,reserve=reserve,lanes=n,watch=watch,roles=[],helpers=[],retask={},bindings={},moves=moves,points=points,starts=[round(sat['planned_trigger_s'])+165] if sky else [],requests=callers if sky else [],l_pool=pool if limit else list(sites),begin=begin,limit=limit)

def apply(compiled,cfg,adapter,deployment):
    compiled['j38_wave0']=cfg
    units={u['unit_key']:u for u in compiled['plan']['units']}
    for k,xy in cfg['moves'].items():
        u=units[k]
        goal=cfg['points'][k]
        u['task']['waypoints'][0]=adapter.to_old_point(goal)[:2]
        u['target_eta_s']=1.06*hypot(dist(xy,goal),3000.)/100+12
        u['deployment']=adapter.to_old_point([*xy,3000.])
        deployment[compiled['unit_ids'][k]]=tuple(xy)

def response(group,state):
    cfg=state.compiled['j38_wave0']
    if cfg['starts']:
        prepare=group.prepare
        def extend(step):
            value=prepare(step)
            j=step-cfg['starts'][0]
            if 0<=j<len(cfg['requests']):
                uid=state.id_by_key[cfg['requests'][j]]
                r=group.reports.get(uid)
                if r and r[0]['step']==step and not r[0].get('is_using_satellite',False):
                    group.satellite_requests.add(uid)
            return value
        group.prepare=extend
    if not cfg['limit']:return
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
            if d>5000 or c is None or c<.20:continue
            eta=ceil(d/max(15,min(100,hypot(*(r.get('velocity') or [20]))))+55*(1-c))
            slack=1800-step-eta
            if slack>=20:near.append((False,d,k,eta,slack,c,0.))
        near.sort(key=lambda r:(r[3],r[1],r[2]))
        lead=near[:cfg['limit']]
        keys={r[2] for r in lead}
        return lead+[r for r in rows if r[2] not in keys]
    skill._candidates=choose


def deploy(compiled,adapter,observation,deployment):
    if domain(compiled):
        cfg=bind(compiled,adapter,observation,*('trio', 'joint', (-99, 99, 0), (0, 1, -1), (0.18, 160), True, 510, 2))
        apply(compiled,cfg,adapter,deployment)
