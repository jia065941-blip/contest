"""Independent public task staggering and forward L search using current group reports."""
from collections import defaultdict, Counter
from math import dist, hypot

PUBLIC=("keep","first","last","ends","fan","mcover","bridge","burst")
SEARCH=("keep","guard","ahead","peer","team","parallel","depth")
RULES=tuple(a+"_"+b for a in PUBLIC for b in SEARCH if (a,b)!=("keep","keep"))+(
    "one_keep","two_keep","three_keep","onetwo_keep","onethree_keep","twothree_keep")

def propose(compiled,rules,adapter):
    empty={k:{} for k in rules}
    if not (compiled.get("j25_roles") or compiled.get("j23_near")):return empty
    plan=compiled['plan']
    groups=defaultdict(lambda:{"H":[],"M":[]})
    lanes=defaultdict(list)
    for u in plan['units']:
        if u['role']=="L":lanes[u['task']['lane']].append(u)
        else:groups[u["task"]["target_ref"]][u["role"]].append(u)
    moms=[t for t in plan['public_targets'] if t['type']==9400 and len(groups[t['ref']]['H'])==3 and groups[t['ref']]['M']]
    if not moms:return empty
    ref=min(moms,key=lambda t:adapter.to_new_point(t['position'])[0])['ref']
    hs=[u['unit_key'] for u in sorted(groups[ref]['H'],key=lambda u:u['target_eta_s'])]
    ms=[u['unit_key'] for u in groups[ref]['M']]
    slices=dict(keep=[],mcover=[],first=hs[:1],last=hs[-1:],ends=hs[::2],bridge=hs[-1:],
        one=hs[:1],two=hs[1:2],three=hs[-1:],onetwo=hs[:2],onethree=hs[::2],twothree=hs[1:])
    pool=[u['unit_key'] for batch in lanes.values() for u in batch if not u['task'].get('search_keeper')]
    result={}
    for rule in rules:
        h,l=rule.split('_')
        result[rule]=dict(mode=h,reserve=l,target=ref,roles=slices.get(h,hs),
            helpers=ms if h in ('mcover','bridge') else [],lanes=len(lanes),l_pool=pool if l!='keep' else [])
    return result

def apply(compiled,cfg,adapter,case,deployment):
    if not cfg:return
    compiled["j27_relay"]=cfg
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    p=compiled['plan']
    by={u['unit_key']:u for u in p['units']}
    used=[adapter.to_new_point(u['deployment']) for u in p['units']]
    def move(k,x,y,goal):
        u=by[k]
        r=u["role"]
        poly=[adapter.to_new_point(q[:2]) for q in case["deployment"]["coordinates" if r=="L" else "coordinatesHM"][0]]
        loc=_spread(_project([x,y],poly),goal,poly,0,used)
        u["deployment"]=adapter.to_old_point([*loc,3000.])
        eta=1.06*hypot(dist(loc,goal),3000.)/dict(H=200,M=120,L=100)[r]+12
        u["target_eta_s"]=eta
        if r!="L":u["task"]["planned_eta_s"]=eta
        deployment[compiled["unit_ids"][k]]=tuple(round(v,6) for v in loc)
    h,l=cfg["mode"],cfg["reserve"]
    t=next(adapter.to_new_point(a['position']) for a in p['public_targets'] if a['ref']==cfg['target'])
    sign=1 if t[1]<(adapter.y_min+adapter.y_max)/2 else -1
    if h in ("first","last","ends","fan","bridge"):
        for j,k in enumerate(cfg["roles"]):
            # Use a detached early wave. Keep assigned target and support pool unchanged.
            offset={"ends":(0,12000),"fan":(0,8500,17000)}.get(h,(0,))[j]
            move(k,t[0],t[1]+sign*offset,t)
    for j,k in enumerate(cfg["helpers"]):move(k,t[0],t[1]+sign*(j+1)*700,t)
    if l not in ("parallel","depth"):return
    lanes=defaultdict(list)
    for k in cfg['l_pool']:lanes[by[k]['task']['lane']].append(k)
    spacing=(adapter.y_max-adapter.y_min)/cfg['lanes']
    for i,keys in lanes.items():
        if len(keys)<3:continue
        ordered=sorted(keys,key=lambda k:adapter.to_new_point(by[k]['deployment'])[0],reverse=True)
        for j,k in enumerate(ordered[:2]):
            u=by[k]
            x,y=adapter.to_new_point(u['deployment'])
            y+=(1 if j else -1)*spacing*.24
            goal=adapter.to_new_point(u['task']['waypoints'][0])
            goal=adapter.bound_new_point([goal[0],y])
            u['task']['waypoints'][0]=adapter.to_old_point(goal)[:2]
            if l=="depth":x=max(adapter.to_new_point(q)[0] for q in case['deployment']['coordinates'][0])-250-800*j
            move(k,x,y,goal)

def configure(state):
    cfg=state.compiled.get("j27_relay")
    if not cfg:return
    count=state.j27_counts=Counter()
    h,l=cfg['mode'],cfg['reserve']
    if h in ('burst','one','two','three','onetwo','onethree','twothree'):
        from user_agents.cz_ppo.ultra_flight import vector
        ids={state.id_by_key[k] for k in cfg["roles"]}
        flight=state.ultra_flight
        original=flight.h_motion
        chain=Counter()
        def regulate(obs,goal,requested):
            x,info=original(obs,goal,requested)
            uid=int(obs["entity_id"])
            if uid not in ids:return x,info
            own=obs["self"]
            loc=vector(own['pos'])
            d=dist(loc[:2],goal[:2])
            if not x or not 12000<d<60000 or hypot(*vector(own.get("vel")))>=170:
                chain[uid]=0
                return x,info
            for tr in (own.get('detectInfo') or {}).values():
                if tr.get('entity_type')==24000 and 'pos' in tr and int(obs['step'])-int(tr.get('detected_step',0))<=5 and dist(loc,vector(tr['pos']))<5000:
                    chain[uid]=0
                    return x,info
            chain[uid]+=1
            if chain[uid]<=2:return x,info
            chain[uid]=0
            count['recovery']+=1
            return 0.,dict(reason="j27_midcourse")
        flight.h_motion=regulate
    if l not in ('guard','ahead','peer','team'):return
    repair=state.l_search_gap_repair
    pool=frozenset(cfg['l_pool'])
    assign=repair.assign
    def choose(step,current,protected_keys,repair_budget=None):
        if step<repair.trigger_step or (step-repair.trigger_step)%25:
            return assign(step,current,protected_keys,repair_budget)
        projected={}
        lanes=defaultdict(list)
        for k,r in current.items():
            task=r.get('task') or {}
            if not k.startswith('L') or task.get('kind')!='search' or task.get('target_id') is not None:continue
            sample=repair.latest_sample.get(k)
            prev=repair.previous_sample.get(k)
            if not sample or not prev or sample[0]!=step or sample[0]<=prev[0]:continue
            _,x,y=sample
            dt=step-prev[0]
            vx,vy=(x-prev[1])/dt,(y-prev[2])/dt
            if vx<35:continue
            projected[k]=(x,y,vx,vy)
            lanes[task.get('lane')].append((x,k))
        if not projected:return assign(step,current,protected_keys,repair_budget)
        if l=='guard':
            leaders={max(v)[1] for v in lanes.values() if len(v)>=2}
            count['guard']+=len(leaders.intersection(pool))
            return assign(step,current,protected_keys|frozenset(leaders.intersection(pool)),repair_budget)
        original=repair._route_for
        def route(t,k,cells,report):
            option=original(t,k,cells,report)
            if option is None or k not in pool or k not in projected:return option
            a,b,_=option
            x,y=repair._center(a)
            x2,y2=repair._center(b)
            x,y=(x+x2)/2,(y+y2)/2
            u,v,vx,vy=projected[k]
            eta=min(110.,hypot(x-u,y-v)/hypot(vx,vy))
            duplicate=False
            support=False
            for other,(ox,oy,sx,sy) in projected.items():
                if other==k:continue
                need=(x-ox)/sx
                if 0<=need<=eta+15 and abs(y-oy-sy*need)<=1800:duplicate=True
                if 0<=need<=eta+60 and abs(y-oy-sy*need)<=6000:support=True
                if support and duplicate:break
            if (duplicate and l in ('ahead','team')) or (not support and l in ('peer','team')):
                count['veto']+=1
                return None
            return option
        repair._route_for=route
        try:return assign(step,current,protected_keys,repair_budget)
        finally:repair._route_for=original
    repair.assign=choose
