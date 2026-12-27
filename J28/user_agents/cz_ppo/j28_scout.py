"""J28. Public-route depth, staggered search and component-local dark target handoff."""
from collections import defaultdict,Counter
from math import dist,hypot

SCREEN=("keep","lead","trail","pair","stagger","wide","inner","outer")
FOLLOW=("keep","close","arc","join","defer","course","rescue")
RULES=tuple(a+"_"+b for a in SCREEN for b in FOLLOW if (a,b)!=("keep","keep"))+(
    "keep_first","keep_second","keep_left","keep_right","keep_front","keep_reverse")

def domain(compiled):
    if compiled.get("j25_roles"):return "long"
    if (compiled.get("j24_transfer") or {}).get("gate")=="late" and not compiled.get("j26_edge"):return "late"

def propose(compiled,rules,adapter,case):
    empty={r:{} for r in rules}
    if not domain(compiled):return empty
    from user_agents.cz_ppo.frontier_plan import _project
    p=compiled['plan']
    h=defaultdict(list)
    lanes=defaultdict(list)
    sat=p['satellite']
    keepers=set([sat['requester_unit_key'],*sat['backup_unit_keys'][:4]])
    pool=[]
    for u in p['units']:
        k=u['unit_key']
        if u['role']=='H':h[u['task']['target_ref']].append((u['target_eta_s'],k))
        if u['role']=='L':
            pool.append(k)
            if u['task'].get('search_keeper') or k in keepers:continue
            lanes[u['task']['lane']].append((adapter.to_new_point(u['deployment'])[0],k))
    poly=[adapter.to_new_point(q[:2]) for q in case['deployment']['coordinatesHM'][0]]
    distant=[]
    for t in p['public_targets']:
        if t['type']!=9400 or len(h[t['ref']])!=2:continue
        pos=adapter.to_new_point(t['position'])
        d=dist(pos,_project(pos,poly))
        if d>=104500:distant.append((d,t['ref']))
    if len(distant)<2:return empty
    ref=max(distant)[1]
    hs=[k for _,k in sorted(h[ref])]
    roles={'close':hs,'first':hs[:1],'second':hs[1:],'arc':hs,'join':hs,
           'left':hs[:1],'right':hs[1:],'front':hs,'reverse':hs}
    n=int(p["search"]["lane_count"])
    spacing=(adapter.y_max-adapter.y_min)/n
    # Distinct actors on opposite sides of each inter-lane strip.
    strips=[]
    for i in range(n-1):
        lo,hi=sorted(lanes[i],reverse=True),sorted(lanes[i+1],reverse=True)
        if len(lo)<2 or len(hi)<2:continue
        strips.append((i,lo[0][1],hi[1][1],adapter.y_min+(i+1)*spacing))
    out={}
    for r in rules:
        a,b=r.split("_")
        screen=[]
        for i,k,q,y in strips:
            if a=="keep" or (a=="inner" and i%2) or (a=="outer" and not i%2):continue
            if a!="trail":screen.append([k,y,300])
            if a!="lead":screen.append([q,y,{"wide":5700,"stagger":3500}.get(a,2200)])
        out[r]=dict(mode=a,reserve=b,target=ref,pair=hs,roles=roles.get(b,[]),helpers=[],lanes=n,
                    screen=screen,l_pool=pool if b in ("defer","course","rescue") else [s[0] for s in screen])
    return out

def apply(compiled,cfg,adapter,case,deployment):
    if not cfg:return
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    compiled["j28_scout"]=cfg
    p=compiled['plan']
    by={u['unit_key']:u for u in p['units']}
    m=cfg['reserve']
    move=set(k for k,y,d in cfg['screen'])
    if m in ("arc","left","right","join","front","reverse"):move.update(cfg['roles'])
    used=[adapter.to_new_point(u['deployment']) for k,u in by.items() if k not in move]
    def place(k,poly,anchor,goal):
        u=by[k]
        loc=_spread(_project(anchor,poly),goal,poly,0,used)
        u["deployment"]=adapter.to_old_point([*loc,3000.])
        eta=1.06*hypot(dist(loc,goal),3000.)/(200 if k.startswith("H") else 100)+12
        u["target_eta_s"]=eta
        if k.startswith("H"):u["task"]["planned_eta_s"]=eta
        deployment[compiled["unit_ids"][k]]=tuple(round(v,6) for v in loc)
    if m in ("arc","left","right","join","front","reverse"):
        poly=[adapter.to_new_point(q[:2]) for q in case['deployment']['coordinatesHM'][0]]
        pos=next(adapter.to_new_point(t['position']) for t in p['public_targets'] if t['ref']==cfg['target'])
        a=_project(pos,poly)
        d=dist(a,pos)
        normal=[(a[1]-pos[1])/d,(pos[0]-a[0])/d]
        center,width={"front":(0,350),"join":(800,200),"reverse":(-1800,350)}.get(m,(1800,350))
        for j,k in enumerate(cfg['pair']):
            if k not in move:continue
            offset=center+(2*j-1)*width
            place(k,poly,[a[i]+normal[i]*offset for i in (0,1)],pos)
    if not cfg['screen']:return
    poly=[adapter.to_new_point(q[:2]) for q in case['deployment']['coordinates'][0]]
    front=max(q[0] for q in poly)
    for k,y,behind in cfg['screen']:
        task=by[k]['task']
        goal=adapter.bound_new_point([adapter.to_new_point(task['waypoints'][0])[0],y])
        task['waypoints'][0]=adapter.to_old_point(goal)[:2]
        place(k,poly,[front-behind,y],goal)

def configure(state):
    cfg=state.compiled.get("j28_scout")
    if not cfg:return
    count=state.j28_counts=Counter()
    if cfg['reserve'] in ('first','second','close'):
        from user_agents.cz_ppo.ultra_flight import vector
        ids={state.id_by_key[k] for k in cfg['roles']}
        tid=state.compiled['target_ids'][cfg['target']]
        flight=state.ultra_flight
        base=flight.predict_goal
        def correct(obs,target_id,goal,bound):
            point,info=base(obs,target_id,goal,bound)
            if int(obs['entity_id']) not in ids or target_id!=tid or info['prediction'] not in ('j25_arrival','j24_recent','public_velocity_lead'):return point,info
            loc=vector(obs['self']['pos'])
            v=vector(obs['self']['vel'])
            d=dist(loc[:2],point[:2])
            if 300<d<1200 and hypot(*v)<100:
                count['close']+=1
                return bound([point[i]+(point[i]-loc[i])*125/d for i in (0,1)]),dict(prediction="j28_close")
            return point,info
        flight.predict_goal=correct
    if cfg['mode']!="stagger":return
    repair=state.l_search_gap_repair
    original=repair.assign
    leaders=frozenset(k for k,y,d in cfg['screen'] if d==300)
    def keep(step,current,protected_keys,repair_budget=None):
        if step<700:protected_keys=protected_keys|leaders
        return original(step,current,protected_keys,repair_budget)
    repair.assign=keep

def response(group,state):
    mode=state.compiled['j28_scout']['reserve']
    if mode not in ("course","defer","rescue"):return
    skill=group.l_strike_conversion
    count=state.j28_counts
    if mode in ("course","defer"):
        prior=group._dispatch_prior
        def dispatch(step,current,proposals,lane_guard):
            if step>=550 and proposals:
                count["deferred"]+=len(proposals)
                proposals={}
            return prior(step,current,proposals,lane_guard)
        group._dispatch_prior=dispatch
    if mode=="defer":
        skill.effective_commitment_classifier=True
        skill.post_thrust_soft_classifier=True
        return
    if mode=="rescue":
        need=skill._wave_need
        def wave(step,target,reports):
            w,n=need(step,target,reports)
            if n or target.recovery_sent or target.target_id not in group.targets or step-target.last_seen_step>3:return w,n
            if not target.dispatches or skill._followup_count(target)<skill.debt_followup_budget:return w,n
            if max(row['step']+row['eta_steps'] for row in target.dispatches)+35>step:return w,n
            if any((r.get('task') or {}).get('target_id')==target.target_id for r in reports.values()):return w,n
            count["fresh_recheck"]+=1
            return "recovery",1
        skill._wave_need=wave
    orig=skill._candidates
    def choose(step,target,reports,protected_keys,borrowable_keys,used,wave=None):
        rows=orig(step,target,reports,protected_keys,borrowable_keys,used,wave)
        def cosine(row):
            v=row[5]
            if v is None:v=skill._local_heading_cosine(reports[row[2]],target.position)
            return v if v is not None else -1.
        if mode=="course" and step>=550:
            ranked=sorted(rows,key=lambda r:(r[0],r[3]+75*(1-cosine(r)),r[1]))
            if ranked!=rows:count["reranked"]+=1
            return ranked
        if mode=="rescue" and wave=="recovery":
            return [r for r in rows if not r[0] and r[1]<=10000 and r[4]>=35 and cosine(r)>=.5 and
                    not reports[r[2]]['task'].get("l_search_gap_repair")]
        return rows
    skill._candidates=choose
