"""J29. Manage arrival depth and late approach reserves on supported long routes."""
from collections import Counter,defaultdict
from math import hypot,dist
H=("keep","pull","early","extend","lead","wing")
L=("keep","course","glide","hold","front")
RULES=tuple(h+'_'+l for h in H for l in L if (h,l)!=('keep','keep'))

def domain(compiled):
    if compiled.get('j28_scout') and compiled.get('j24_transfer'):return "long"

def propose(compiled,rules,adapter):
    if not domain(compiled):return {k:{} for k in rules}
    plan=compiled['plan']
    ref=compiled['j28_scout']['target']
    pair=compiled['j28_scout']['pair']
    pool=[u['unit_key'] for u in plan['units'] if u['role']=='L']
    out={}
    for k in rules:
        a,b=k.split('_')
        out[k]=dict(mode=a,reserve=b,target=ref,pair=pair,roles={'keep':[],'lead':pair[:1],'wing':pair[1:]}.get(a,pair),
                    helpers=[],gate="long",lanes=plan['search']['lane_count'],l_pool=pool if b!='keep' else [])
    return out

def configure(state,cfg):
    if not cfg:return
    from user_agents.cz_ppo.ultra_flight import vector
    state.compiled['j29_coast']=cfg
    counter=state.j29_counts=Counter()
    ids={state.id_by_key[k] for k in cfg['roles']}
    flight=state.ultra_flight
    target=int(state.compiled['target_ids'][cfg['target']])
    a,b=cfg['mode'],cfg['reserve']
    if ids:
        original=flight.predict_goal
        def guide(obs,tid,goal,bound):
            point,detail=original(obs,tid,goal,bound)
            if tid!=target or int(obs['entity_id']) not in ids or detail.get('prediction')!='j24_recent':return point,detail
            x=vector(obs['self']['pos'])
            dx,dy=point[0]-x[0],point[1]-x[1]
            d=max(1.,hypot(dx,dy))
            start,stop,shift={'early':(7200,1300,-820),'extend':(4200,650,400)}.get(a,(4500,800,-500))
            change=shift*max(0.,min(1.,(d-stop)/(start-stop)))
            if not change:return point,detail
            counter['arrival']+=1
            return bound([point[0]+change*dx/d,point[1]+change*dy/d]),dict(prediction="j29_coast")
        flight.predict_goal=guide
    if b not in ('hold','front'):return
    repair=state.l_search_gap_repair
    native=repair.assign
    def reserve(step,current,protected_keys,repair_budget=None):
        if 300<=step<850:
            lanes=defaultdict(list)
            for k,r in current.items():
                if not k.startswith('L'):continue
                t=r.get('task') or {}
                if t.get('kind')!='search' or t.get('target_id') is not None or t.get('l_search_gap_repair'):continue
                sample=repair.latest_sample.get(k)
                if sample and sample[0]==step:lanes[t.get('lane')].append((sample[1],k))
            hold=set()
            for team in lanes.values():
                if len(team)<2:continue
                ordered=sorted(team,reverse=True)
                if b=='front':hold.add(ordered[0][1])
                else:hold.update(k for x,k in ordered[:2] if x>=ordered[0][0]-9000)
            counter['reserved']+=len(hold)
            protected_keys=protected_keys|frozenset(hold)
        return native(step,current,protected_keys,repair_budget)
    repair.assign=reserve

def response(group,state):
    b=state.compiled['j29_coast']['reserve']
    if b not in ('course','glide','front'):return
    counter=state.j29_counts
    prior=group._dispatch_prior
    def dispatch(step,current,proposals,lane_guard):
        if step>=700 and proposals:
            counter['deferred']+=len(proposals)
            proposals={}
        return prior(step,current,proposals,lane_guard)
    group._dispatch_prior=dispatch
    skill=group.l_strike_conversion
    native=skill._candidates
    def rank(step,target,reports,protected_keys,borrowable_keys,used,wave=None):
        rows=native(step,target,reports,protected_keys,borrowable_keys,used,wave)
        if step<700:return rows
        def key(row):
            borrowed,distance,k,eta,slack,cosine,_=row
            c=cosine if cosine is not None else -1
            # Time to travel at the current velocity plus a bounded turning penalty.
            vel=reports[k].get("velocity")
            speed=min(100.,max(25.,hypot(*vel))) if vel is not None else 60.
            duration=distance/speed
            cost=duration+(1-c)*40.
            if b=='glide':
                coast=max(0.,speed*speed-35**2)/.44
                cost+=max(0.,distance-coast)/25.+max(0.,.4-c)*130.
            return (borrowed,cost,k)
        changed=sorted(rows,key=key)
        if changed!=rows:counter['reordered']+=1
        return changed
    skill._candidates=rank
