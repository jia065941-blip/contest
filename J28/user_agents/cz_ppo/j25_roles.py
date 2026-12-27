"""Align two long journeys with fixed anonymous roles and unchanged task coverage."""
from collections import defaultdict
from math import dist,hypot
FORM=("keep","join","opposite","line","side","wide","early","screen")
GUIDE=("hold","low","ease","short","taper","reset","predict")
RULES=tuple(m+"_"+f for f in FORM for m in GUIDE if (m,f)!=("hold","keep"))+(
    "lead_keep","wing_keep","lead_line","wing_line","lead_side","wing_side")
def propose(compiled,rules,adapter):
    if not compiled.get("j23_sky"):return {k:{} for k in rules}
    plan=compiled['plan']
    groups=defaultdict(lambda:{"H":[],"M":[]})
    points={t['ref']:adapter.to_new_point(t['position']) for t in plan['public_targets']}
    for u in plan["units"]:
        if u["role"] in ("H","M"):groups[u["task"]["target_ref"]][u["role"]].append(u)
    pairs=[t["ref"] for t in plan["public_targets"] if t["type"]==9400 and len(groups[t["ref"]]["H"])==2 and not groups[t["ref"]]["M"]]
    if not pairs:return {k:{} for k in rules}
    def travel(t):return max(dist(adapter.to_new_point(u["deployment"]),points[t]) for u in groups[t]["H"])
    dest=max(pairs,key=travel)
    if travel(dest)<110000:return {k:{} for k in rules}
    pair=[u["unit_key"] for u in sorted(groups[dest]["H"],key=lambda u:u["target_eta_s"])]
    out={}
    for k in rules:
        m,f=k.split('_')
        actors={"lead":pair[:1],"wing":pair[1:]}.get(m,pair)
        if m=="hold" and f in ("join","opposite"):actors=pair[1:]
        out[k]=dict(mode=m,reserve=f,target=dest,roles=actors,pair=pair,helpers=[],l_pool=[],lanes=plan['search']['lane_count'])
    return out

def apply(compiled,cfg,adapter,case,deployment):
    if not cfg:return
    compiled["j25_roles"]=cfg
    f=cfg["reserve"]
    if f=="keep":return
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    poly=[adapter.to_new_point(p[:2]) for p in case["deployment"]["coordinatesHM"][0]]
    entries={u["unit_key"]:u for u in compiled["plan"]["units"]}
    target=next(t for t in compiled["plan"]["public_targets"] if t["ref"]==cfg["target"])
    p=adapter.to_new_point(target["position"])
    a=_project(p,poly)
    norm=dist(a,p) or 1
    n=[(a[1]-p[1])/norm,(p[0]-a[0])/norm]
    first=adapter.to_new_point(entries[cfg["pair"][0]]['deployment'])
    moving=set(cfg["roles"]) if f not in ("join","opposite") else {cfg["pair"][1]}
    used=[adapter.to_new_point(u["deployment"]) for k,u in entries.items() if k not in moving]
    for j,k in enumerate(cfg["pair"]):
        if k not in moving:continue
        if f in ("join","opposite"):
            base=first
            dy=400 if f=="join" else -400
        else:
            base=a
            offset,half={"line":(0,200),"side":(1600,200),"wide":(1600,750),
                         "early":(3000,250),"screen":(-1600,250)}[f]
            dy=offset+half*(2*j-1)
        anchor=_project([base[i]+n[i]*dy for i in (0,1)],poly)
        loc=_spread(anchor,p,poly,0,used)
        u=entries[k]
        u["deployment"]=adapter.to_old_point([*loc,3000.])
        u["target_eta_s"]=u["task"]["planned_eta_s"]=1.06*hypot(dist(loc,p),3000.)/200.+12
        deployment[compiled['unit_ids'][k]]=tuple(round(v,6) for v in loc)

def configure(state):
    cfg=state.compiled.get("j25_roles")
    if not cfg or cfg["mode"]=="hold":return
    from user_agents.cz_ppo.ultra_flight import vector
    ids=[state.id_by_key[k] for k in cfg["roles"]]
    tid=int(state.compiled['target_ids'][cfg['target']])
    flight=state.ultra_flight
    orig=flight.predict_goal
    def aim(obs,target_id,goal,bound):
        point,info=orig(obs,target_id,goal,bound)
        uid=int(obs["entity_id"])
        if uid not in ids or target_id!=tid or info.get("prediction")!="public_velocity_lead":return point,info
        loc=vector(obs["self"]["pos"])
        dx,dy=point[0]-loc[0],point[1]-loc[1]
        d=max(1.,hypot(dx,dy))
        mode=cfg['mode']
        if mode in ("lead","wing"):mode="low"
        early,stop,amount={"low":(4500,800,500),"ease":(6000,1000,800),
            "short":(3500,550,400),"taper":(5200,900,620),
            "reset":(4500,800,500),"predict":(4500,800,500)}[mode]
        scale=min(1.,max(0.,(d-stop)/(early-stop)))
        delta=max(-.55*d,-amount*scale)
        if mode=="reset" and 300<d<800:delta=100.
        if mode=="predict" and d<2000:
            rel=info['track_velocity_mps']
            vel=vector(obs['self']['vel'])
            closing=((vel[0]-rel[0])*dx+(vel[1]-rel[1])*dy)/d
            if closing>50:
                t=info['track_age_s']+d/closing
                point=[info['track_position_m'][i]+rel[i]*t for i in (0,1)]
        elif delta==0.:return point,info
        return bound([point[0]+delta*dx/d,point[1]+delta*dy/d]),dict(prediction="j25_arrival")
    flight.predict_goal=aim
