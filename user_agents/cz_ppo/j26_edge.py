"""Public edge sentry, nearby long-flight mother and independent L reserve options."""
from math import dist,hypot
from collections import defaultdict

MOTHER=("keep","low","short","ease","light","late","closing","line")
SENTRY=("keep","fast","swarm","all","inside","track","rush")
RULES=tuple(a+"_"+b for a in MOTHER for b in SENTRY if (a,b)!=("keep","keep"))+(
    "lead_keep","wing_keep","keep_scout","low_scout","keep_relay","low_relay")

def binding(plan,adapter):
    groups=defaultdict(lambda:{"H":[],"M":[]})
    points={t['ref']:adapter.to_new_point(t['position']) for t in plan['public_targets']}
    for u in plan["units"]:
        if u["role"] in ("H","M"):groups[u["task"]["target_ref"]][u["role"]].append(u)
    def gap(t):
        y=points[t][1]
        return min(y-adapter.y_min,adapter.y_max-y)
    # 250 s of motion at the public sentry's 12 m/s.
    edge=[t["ref"] for t in plan["public_targets"] if t["type"]==9600 and len(groups[t["ref"]]["H"])==1 and len(groups[t["ref"]]["M"])>=5 and gap(t["ref"])<=3000]
    pairs=[t["ref"] for t in plan["public_targets"] if t["type"]==9400 and len(groups[t["ref"]]["H"])==2 and len(groups[t["ref"]]["M"])<=3]
    if not pairs or not edge:return
    sentry=min(edge,key=gap)
    target=min(pairs,key=lambda t:dist(points[sentry],points[t]))
    return target,sentry,groups

def propose(compiled,rules,adapter):
    empty={r:{} for r in rules}
    if compiled.get("j24_transfer",{}).get("gate")!="late":return empty
    p=compiled["plan"]
    pick=binding(p,adapter)
    if not pick:return empty
    t,s,g=pick
    pair=[u["unit_key"] for u in sorted(g[t]["H"],key=lambda u:u["target_eta_s"])]
    h=[u["unit_key"] for u in g[s]["H"]]
    ms=[u["unit_key"] for u in g[s]["M"]]
    lanes=defaultdict(list)
    for u in p["units"]:
        if u["role"]=="L" and not u["task"]["search_keeper"]:lanes[u["task"]["lane"]].append(u["unit_key"])
    out={}
    for k in rules:
        a,b=k.split("_")
        roles={"keep":[],"lead":pair[:1],"wing":pair[1:]}.get(a,pair)
        sp={"keep":[],"swarm":ms,"all":h+ms,"rush":h+ms,"scout":[],"relay":[]}.get(b,h)
        pool=[v[0 if b=="scout" else -1] for v in lanes.values()] if b in ("scout","relay") else []
        out[k]=dict(mode=a,reserve=b,target=t,sentry=s,roles=roles,sentry_pool=sp,helpers=[],l_pool=pool,lanes=p["search"]["lane_count"])
    return out

def apply(compiled,cfg,adapter,case,deployment):
    if not cfg:return
    compiled["j26_edge"]=cfg
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    p=compiled["plan"]
    by={u["unit_key"]:u for u in p["units"]}
    points={t["ref"]:adapter.to_new_point(t["position"]) for t in p["public_targets"]}
    poly=[adapter.to_new_point(q[:2]) for q in case["deployment"]["coordinatesHM"][0]]
    used=[adapter.to_new_point(u["deployment"]) for u in p["units"]]
    b=cfg["reserve"]
    def move(k,xy,goal):
        u=by[k]
        loc=_spread(_project(xy,poly),goal,poly,0,used)
        u["deployment"]=adapter.to_old_point([*loc,3000.])
        eta=1.06*hypot(dist(loc,goal),3000.)/dict(H=200,M=120,L=100)[u["role"]]+12
        u["target_eta_s"]=eta
        if u["role"]!="L":u["task"]["planned_eta_s"]=eta
        deployment[compiled["unit_ids"][k]]=tuple(round(v,6) for v in loc)
    if cfg["mode"]=="line":
        t=points[cfg["target"]]
        for i,k in enumerate(cfg["roles"]):move(k,[t[0],t[1]+(2*i-1)*250],t)
    if b not in ("keep","track"):
        t=points[cfg["sentry"]]
        inward=1 if t[1]<(adapter.y_min+adapter.y_max)*.5 else -1
        for i,k in enumerate(cfg["sentry_pool"]):
            shift=15000 if b=="inside" else 350*i
            move(k,[t[0],t[1]+inward*shift],t)
    for k in cfg["l_pool"]:
        u=by[k]
        goal=adapter.to_new_point(u['task']['waypoints'][0])
        y=adapter.to_new_point(u["deployment"])[1]
        front=max(q[0] for q in poly)
        depth=250 if b=="scout" else (front-min(q[0] for q in poly))*.4
        move(k,[front-depth,y],goal)

def configure(state):
    cfg=state.compiled.get("j26_edge")
    if not cfg:return
    from user_agents.cz_ppo.ultra_flight import vector
    ids={state.id_by_key[k] for k in cfg["roles"]}
    sid={state.id_by_key[k] for k in cfg["sentry_pool"] if k.startswith("H")} if cfg["reserve"] in ("track","rush") else set()
    st=int(state.compiled["target_ids"][cfg["sentry"]])
    mt=int(state.compiled["target_ids"][cfg["target"]])
    f=state.ultra_flight
    orig=f.predict_goal
    motion=f.h_motion
    if sid:
        state.j12_selected=state.j12_selected|sid
        def preserve(obs,goal,requested):
            if int(obs["entity_id"]) in sid:return requested,dict(reason="j26_original_motion")
            return motion(obs,goal,requested)
        f.h_motion=preserve
    def aim(obs,tid,goal,bound):
        point,info=orig(obs,tid,goal,bound)
        uid=int(obs["entity_id"])
        if uid in sid and tid==st and info.get("prediction")=="public_velocity_lead":
            p,v=info["track_position_m"],info["track_velocity_mps"]
            speed=max(50.,hypot(*vector(obs["self"]["vel"])))
            dt=info["track_age_s"]+min(40,dist(vector(obs["self"]["pos"]),p)/speed)
            return bound([p[i]+v[i]*dt for i in (0,1)]),dict(prediction="j26_sentry")
        if uid not in ids or tid!=mt or info.get("prediction")!="j24_recent":return point,info
        loc=vector(obs["self"]["pos"])
        dx,dy=point[0]-loc[0],point[1]-loc[1]
        d=max(1.,hypot(dx,dy))
        a=cfg["mode"]
        if a=="closing":
            tracks=obs['self']['detectInfo']
            tr=tracks.get(tid,tracks.get(str(tid)))
            pos=vector(tr["pos"])
            v=vector(tr["vel"])
            vel=vector(obs["self"]["vel"])
            c=sum((vel[i]-v[i])*(pos[i]-loc[i]) for i in range(3))/max(1.,dist(loc,pos))
            if c<=50:return point,info
            dt=int(obs["step"])-int(tr["detected_step"])+min(80.,dist(loc,pos)/c)
            return bound([pos[i]+dt*v[i] for i in (0,1)]),dict(prediction="j26_closing")
        start,stop,amount={"short":(3500,550,400),"ease":(6000,1000,800),
            "light":(4200,750,260),"late":(2500,400,220)}.get(a,(4500,800,500))
        offset=amount*min(1.,max(0.,(d-stop)/(start-stop)))
        if not offset:return point,info
        return bound([point[0]-offset*dx/d,point[1]-offset*dy/d]),dict(prediction="j26_return")
    f.predict_goal=aim
