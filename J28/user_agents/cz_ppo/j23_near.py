"""Stagger public satellite requests and select which game groups use track updates."""
from collections import defaultdict
from math import dist

SLOTS={"old":(), "next":(0,82), "bridge":(-82,0,82),
       "follow":(0,82,164), "early":(-164,-82,0,82),
       "wide":(-82,0,82,164), "tail":(0,82,164,246),
       "sweep":(-246,-164,-82,0), "late":(-40,42,124,206),
       "spread":(-120,0,120,240), "last":(-180,0,90,180)}
RULES=tuple(f"{s}_{m}_{l}" for l in ("keep","four","live")
            for m in ("hold","pair","trio","hives")
            for s in ("old","bridge","follow","wide","spread")
            if (s,m,l)!=("old","hold","keep"))
def propose(compiled,rules):
    if not compiled.get("j17_config"):return {r:{} for r in rules}
    p=compiled["plan"]
    sat=p["satellite"]
    first=sat["planned_trigger_s"]
    order=[sat["requester_unit_key"],*sat["backup_unit_keys"]][:5]
    groups=defaultdict(list)
    for u in p["units"]:
        if u["role"]=="H":groups[u["task"]["target_ref"]].append(u["unit_key"])
    mothers={t["ref"] for t in p["public_targets"] if t["type"]==9400}
    triple=[k for t,g in groups.items() if t in mothers and len(g)==3 for k in g]
    lone=[k for t,g in groups.items() if t not in mothers for k in g]
    pair=[k for t,g in groups.items() if t in mothers and len(g)==2 for k in g]
    pool=dict(hold=[],trio=triple,sentry=lone,hives=triple+pair,pair=pair)
    out={}
    for r in rules:
        s,m,l=r.split("_")
        starts=[first+x for x in SLOTS[s] if 0<=first+x<=1150]
        out[r]=dict(roles=pool[m],mode=m,reserve=l,requests=order if starts else [],starts=starts)
    return out

def apply(compiled,config):
    if config:compiled["j23_near"]=config

def request(group,step):
    cfg=group.state.compiled.get("j23_near")
    if not cfg or not cfg["starts"]:return
    group.satellite_requests=set()
    for start in cfg["starts"]:
        rank=step-start
        if 0<=rank<len(cfg["requests"]):
            uid=group.state.id_by_key[cfg["requests"][rank]]
            item=group.reports.get(uid)
            if item and item[0]["step"]==step and not item[0].get("is_using_satellite",False):
                group.satellite_requests.add(uid)
            break

def configure(state):
    from user_agents.cz_ppo.ultra_flight import vector
    cfg=state.compiled.get("j23_near")
    if not cfg or not cfg["roles"]:return
    ids={state.id_by_key[k] for k in cfg["roles"]}
    flight=state.ultra_flight
    base=flight.predict_goal
    motion=flight.h_motion
    extra=ids-state.j12_selected
    state.j12_selected=state.j12_selected|ids
    def preserve(obs,goal,requested):
        if int(obs["entity_id"]) in extra:return requested,dict(reason="j23_original_motion")
        return motion(obs,goal,requested)
    def estimate(obs,target_id,goal,bound):
        point,detail=base(obs,target_id,goal,bound)
        if int(obs["entity_id"]) not in ids:return point,detail
        tracks=obs['self'].get('detectInfo') or {}
        tr=tracks.get(target_id,tracks.get(str(target_id)))
        if not tr or "vel" not in tr or "pos" not in tr:return point,detail
        age=int(obs["step"])-int(tr.get("detected_step",-10000))
        if not 0<=age<=2:return point,detail
        pos=vector(tr["pos"])
        v=vector(tr["vel"])
        d=dist(pos,vector(obs["self"]["pos"]))
        if d> (28000 if cfg["mode"]=="far" else 12000):return point,detail
        speed=max(50,dist(vector(obs["self"].get("vel")),(0,0,0)))
        horizon=age+min(65 if cfg["mode"]=="far" else 40,d/speed)
        return bound([pos[i]+v[i]*horizon for i in (0,1)]),dict(prediction="j23_recent",horizon_s=horizon)
    flight.predict_goal=estimate
    flight.h_motion=preserve


def response(group,state):
    config=state.compiled.get("j23_near")
    if not config:return
    skill=group.l_strike_conversion
    if config["reserve"]=="four":
        skill.primary_size=min(4,skill.maximum_total)
    if config["reserve"]=="live":
        skill.reported_active_for_recovery=True
