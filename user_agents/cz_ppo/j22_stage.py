"""Condition the two-unit controller on public game stage and local reports."""
from collections import defaultdict
from math import dist
RULES=tuple(f"{group}_{mode}" for group in ("pair","long","short","lead","wing") for mode in ("quiet","early","mid","near","coast","brief","full","exact","late","both","focus"))
def propose(compiled,rules):
    if not compiled.get("j21_window"):return {r:{} for r in rules}
    p=compiled["plan"]
    teams=defaultdict(list)
    for u in p["units"]:
        if u["role"]=="H":teams[u["task"]["target_ref"]].append(u)
    pairs=[teams[t["ref"]] for t in p["public_targets"] if t["type"]==9400 and len(teams[t["ref"]])==2]
    pairs.sort(key=lambda g:max(u["target_eta_s"] for u in g))
    n=len(pairs)//2
    groups=dict(pair=sum(pairs,[]),long=sum(pairs[n:],[]),short=sum(pairs[:n],[]),lead=[g[0] for g in pairs],wing=[g[1] for g in pairs])
    return {r:dict(roles=[u["unit_key"] for u in groups[r.split("_")[0]]],mode=r.split("_")[1]) for r in rules}

def apply(compiled,config):
    if config:compiled["j22_stage"]=config

def configure(state):
    from user_agents.cz_ppo.ultra_flight import vector
    cfg=state.compiled.get("j22_stage")
    if not cfg:return
    ids={state.id_by_key[k] for k in cfg["roles"]}
    mode=cfg["mode"]
    flight=state.ultra_flight
    original=flight.h_motion
    predict=flight.predict_goal
    def motion(obs,goal,requested):
        actual,detail=original(obs,goal,requested)
        if not actual or int(obs["entity_id"]) not in ids:return actual,detail
        d=detail["distance_to_goal_m"]
        clear=not detail["imminent_threat"]
        quiet=clear and (detail["nearest_threat_m"] or 1e9)>10000
        stop=((mode=="quiet" and quiet) or (mode=="early" and quiet and d>60000)
            or (mode=="mid" and clear and 12000<d<=60000)
            or (mode=="near" and clear and d<30000)
            or (mode=="coast" and clear) or (mode=="brief" and detail["terminal"] and detail["nonzero_burst_steps"]>2)
            or (mode=="late" and d<4500) or (mode=="both" and clear)
            or (mode=="focus" and detail["terminal"]))
        return (0.,dict(detail,emitted=0.,reason="j22_stage")) if stop else (actual,detail)
    def prediction(obs,target_id,goal,bound):
        point,detail=predict(obs,target_id,goal,bound)
        if int(obs["entity_id"]) not in ids or mode not in ("full","exact","both") or detail["prediction"]!="public_velocity_lead":
            return point,detail
        p=detail["track_position_m"]
        v=detail["track_velocity_mps"]
        speed=max(50.,dist(vector(obs["self"].get("vel")),(0,0,0)))
        horizon=detail["track_age_s"]+(0 if mode=="exact" else min(40,dist(vector(obs["self"]["pos"]),p)/speed))
        return bound([p[i]+horizon*v[i] for i in (0,1)]),dict(detail,horizon_s=horizon)
    flight.h_motion=motion
    flight.predict_goal=prediction
