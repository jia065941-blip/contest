"""哨位交叉进场，近区交叉编队前沿搜索编队。"""
from collections import defaultdict
from math import dist,hypot,ceil,sqrt
ANGLE = 0.312432
DEPTH = 93826.24

def domain(compiled):
    if (compiled.get('j32_pass') or {}).get('gate')=='near':return 'near'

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
        if len(ks)<4 or not slots:continue
        y=adapter.y_min+(i+.5)*pitch
        offset=(y-mid)*sign/pitch
        if not zone[0]<=offset<=zone[1]:continue
        if zone[2] and min(abs(y-q[1]) for q in ends)>zone[2]:continue
        team=sorted(ks,key=lambda k:-loc[k][0])
        for j,index in enumerate(slots):
            sites[team[index]]=[front-55-135*j,y+(-1,1,0)[j]*width*pitch]
    goals={t['ref']:adapter.to_new_point(t['position'])[:2] for t in plan['public_targets'] if t['type']==9600}
    watch={k:u['task']['target_ref'] for k,u in units.items() if u['role']=='H'}
    bindings={}
    if reserve in ('cross','early','fan'):
        for ref,(tx,ty) in goals.items():
            team=[k for k,u in units.items() if u['task'].get('target_ref')==ref and u['role'] in ('H','M')]
            if not team:continue
            k=max(team,key=lambda k:units[k]['target_eta_s'])
            if reserve!='fan' and len(team)>2:continue
            x,y=loc[k]
            r=dist(loc[k],(tx,ty))
            if reserve=='early':
                sites[k]=[x+2600,y]
            else:
                dy=(1 if y<ty else -1)*r*ANGLE
                sites[k]=[tx-sqrt(max(0,r*r-dy*dy)),ty+dy]
            bindings[k]=ref
    used=[p for k,p in loc.items() if k not in sites]
    moves,points={},{}
    for k,xy in sites.items():
        if k in bindings:goal=goals[bindings[k]]
        else:
            goal=adapter.bound_new_point([front+DEPTH,xy[1]])
            points[k]=list(goal)
        moves[k]=[round(q,6) for q in _spread(_project(xy,poly),goal,poly,0,used)]
    roles=[k for k in bindings if k.startswith('H')]
    helpers=[k for k in bindings if k.startswith('M')]
    return dict(gate='near',mode=mode,reserve=reserve,lanes=n,watch=watch,roles=roles,helpers=helpers,retask={},bindings=bindings,moves=moves,points=points,starts=[round(sat['planned_trigger_s'])+246] if sky else [],requests=callers if sky else [],l_pool=pool if limit else list(points),begin=begin,limit=limit)

def apply(compiled,cfg,adapter,deployment):
    if not cfg:return
    compiled['j39_wave0']=cfg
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
        cfg=bind(compiled,adapter,observation,*('trio', 'fan', (-99, 99, 0), (0, 1, -1), 0.284561, False, 497, 0))
        apply(compiled,cfg,adapter,deployment)
