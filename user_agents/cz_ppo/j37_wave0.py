"""调整末名突击者进场，保留原搜索。"""
from collections import defaultdict, Counter
from math import dist, hypot, sqrt

def domain(compiled):
    if (compiled.get('j36_span') or {}).get('gate')=='long':return 'long'

def bind(compiled,adapter,observation,mode,reserve,depth=94000,shift=1.0):
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    plan=compiled['plan']
    by={u['unit_key']:u for u in plan['units']}
    loc={k:adapter.to_new_point(u['deployment'])[:2] for k,u in by.items()}
    goals={t['ref']:adapter.to_new_point(t['position'])[:2] for t in plan['public_targets']}
    hives=[t['ref'] for t in plan['public_targets'] if t['type']==9400]
    sat=plan['satellite']
    callers={sat['requester_unit_key'],*sat['backup_unit_keys'][:4]}
    poly=[list(q[:2]) for q in observation['coordinates']]
    front=max(p[0] for p in poly)
    n=plan['search']['lane_count']
    pitch=(adapter.y_max-adapter.y_min)/n
    lanes=defaultdict(list)
    teams=defaultdict(list)
    for k,u in by.items():
        t=u['task']
        if u['role']=='L':
            if k not in callers and not t.get('search_keeper'):lanes[t['lane']].append(k)
        else:teams[t['target_ref']].append(k)
    watch={k:u['task']['target_ref'] for k,u in by.items() if u['role']=='H'}
    def spread(t):
        y=[loc[k][1] for k in teams[t]]
        return max(y)-min(y)
    eligible=[t for t in hives if sum(k.startswith('H') for k in teams[t])>=3 and sum(k.startswith('M') for k in teams[t])>=3]
    if not eligible:return {}
    target=min(eligible,key=spread)
    tx,ty=goals[target]
    group=sorted(teams[target],key=lambda k:by[k]['target_eta_s'])
    hs=[k for k in group if k.startswith('H')]
    ms=[k for k in group if k.startswith('M')]
    roles=[]
    helpers=ms[-1:]
    sites={}
    for k in roles+helpers:
        x,y=loc[k]
        r=dist(loc[k],goals[target])
        sign=1 if y>ty else -1
        lateral=-.28
        if k in helpers:lateral=-.48
        if mode=='early':r-=2400*shift
        dy=sign*min(.85,max(-.85,lateral*shift))*r
        sites[k]=[tx-sqrt(max(0.,r*r-dy*dy)),ty+dy]
    points={}
    used=[p for k,p in loc.items() if k not in sites]
    moves={}
    for k,xy in sites.items():
        goal=points[k] if k in points else goals[target]
        moves[k]=[round(q,6) for q in _spread(_project(xy,poly),goal,poly,0,used)]
    return dict(gate='long',mode=mode,reserve=reserve,lanes=n,watch=watch,roles=roles,helpers=helpers,retask={},bindings={k:target for k in roles+helpers},moves=moves,points=points,starts=[],requests=[],l_pool=list(points),swap=False)

def apply(compiled,cfg,adapter,deployment):
    if not cfg:return
    compiled['j37_wave0']=cfg
    units={u['unit_key']:u for u in compiled['plan']['units']}
    goals={t['ref']:adapter.to_new_point(t['position'])[:2] for t in compiled['plan']['public_targets']}
    for k,xy in cfg['moves'].items():
        u=units[k]
        if k in cfg['points']:
            goal=cfg['points'][k]
            u['task']['waypoints'][0]=adapter.to_old_point(goal)[:2]
            u['target_eta_s']=1.06*hypot(dist(xy,goal),3000.)/100+12
        else:
            goal=goals[cfg['bindings'][k]]
            u['target_eta_s']=u['task']['planned_eta_s']=1.06*hypot(dist(xy,goal),3000.)/(200 if k.startswith('H') else 120)+12
        u['deployment']=adapter.to_old_point([*xy,3000.])
        deployment[compiled['unit_ids'][k]]=tuple(xy)


def deploy(compiled,adapter,observation,deployment):
    if domain(compiled):
        apply(compiled,bind(compiled,adapter,observation,'support','keep'),adapter,deployment)
