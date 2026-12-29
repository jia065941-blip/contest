"""J24. Keep all initial tasks. Compare ETA, visibility windows and L availability."""
from collections import defaultdict
from math import dist

# A role subset always refers to the original public assignments, before the fork.
WINDOWS = {"old": (), "follow": (0,82,164), "bridge": (-82,0,82),
           "wide": (-82,0,82,164), "after": (0,82,164,246)}
L_OPTIONS=("swift","near","scan","glide","reserve")
LATE = (["old_pair_keep","old_lead_keep","old_wing_keep","old_spare_keep",
         "old_long_keep","old_rate_keep","old_hives_keep","old_shift_keep"] +
        [s+"_"+m+"_keep" for s in ("follow","bridge","wide","after") for m in ("hold","pair")] +
        ["follow_"+m+"_keep" for m in ("rate","long","spare")] +
        [p+l for p in ("old_hold_","follow_pair_") for l in L_OPTIONS])
SKY = (["old_"+m+"_keep" for m in ("rate","long","shift","short","early","lead","wing","apart")] +
       [s+"_"+m+"_keep" for s in ("wide","follow","after") for m in ("hold","rate","long")] +
       ["wide_shift_keep","after_shift_keep"] +
       [p+l for p in ("old_hold_","wide_rate_") for l in L_OPTIONS])
RULES={"late":LATE, "sky":SKY}

def scope(compiled):
    if compiled.get("j23_sky"):
        return "sky"
    if compiled.get("j15_late") and not compiled.get("j17_config"):
        return "late"
    return None

def propose(compiled,rules):
    gate=scope(compiled)
    if not gate:return {r:{} for r in rules}
    plan=compiled["plan"]
    sat=plan["satellite"]
    first=sat["planned_trigger_s"]
    order=[sat["requester_unit_key"], *sat["backup_unit_keys"]][:5]
    h=defaultdict(list)
    m=defaultdict(list)
    for u in plan["units"]:
        if u["role"] in ("H","M"):
            (h if u["role"]=="H" else m)[u["task"]["target_ref"]].append(u["unit_key"])
    refs=[t["ref"] for t in plan["public_targets"] if t["type"]==9400]
    pairs=[h[t] for t in refs if len(h[t])==2]
    both=sum(pairs,[])
    pool=dict(hold=[],pair=both,spare=sum([h[t] for t in refs if len(h[t])==2 and len(m[t])<4],[]),
              hives=sum([h[t] for t in refs],[]),lead=[k[0] for k in pairs],wing=[k[1] for k in pairs])
    out={}
    for r in rules:
        slot,mode,l=r.split("_")
        starts=[first+i for i in WINDOWS[slot] if 0<=first+i<=1150]
        out[r]=dict(gate=gate,roles=pool.get(mode,both),mode=mode,starts=starts,
                    requests=order if starts else [],reserve=l,
                    l_pool=[u["unit_key"] for u in plan["units"] if u["role"]=="L"] if l!="keep" else [])
    return out

def apply(compiled,config):
    if config:compiled["j24_transfer"]=config

def request(group,step):
    cfg=group.state.compiled.get("j24_transfer")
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

def response(group,state):
    cfg=state.compiled.get("j24_transfer")
    if not cfg:return
    skill=group.l_strike_conversion
    mode=cfg["reserve"]
    if mode not in ("swift","near","reserve"):return
    original=skill._candidates
    def candidates(*args,**kwargs):
        rows=original(*args,**kwargs)
        if mode=="reserve":
            return sorted(rows,key=lambda row:(row[0],row[2] in skill.deferred_primary_keys,row[3]))
        # Keep feasibility tests and protected roles. Rank by time or distance within each pool.
        return sorted(rows,key=lambda row:(row[2] in skill.deferred_primary_keys,row[0],
                                            row[3] if mode=="swift" else row[1],row[6]))
    skill._candidates=candidates

def configure(state):
    from user_agents.cz_ppo.ultra_flight import vector
    cfg=state.compiled.get("j24_transfer")
    if not cfg:return
    if cfg["reserve"]=="scan":state.l_search_gap_repair.j24_scan=True
    if cfg["reserve"]=="glide":state.l_strike_v4_precision_distance_m=9000.
    if not cfg["roles"]:return
    ids={state.id_by_key[k] for k in cfg["roles"]}
    lead={state.id_by_key[k] for k in cfg["roles"][::2]}
    flight=state.ultra_flight
    base=flight.predict_goal
    motion=flight.h_motion
    extra=ids-state.j12_selected
    state.j12_selected=state.j12_selected|ids
    def preserve(obs,goal,requested):
        if int(obs["entity_id"]) in extra:return requested,dict(reason="j24_original_motion")
        return motion(obs,goal,requested)
    def estimate(obs,target_id,goal,bound):
        point,detail=base(obs,target_id,goal,bound)
        uid=int(obs["entity_id"])
        if uid not in ids:return point,detail
        tracks=obs["self"].get("detectInfo") or {}
        tr=tracks.get(target_id,tracks.get(str(target_id)))
        if not tr or tr.get("entity_type")!=9400 or "vel" not in tr or "pos" not in tr:return point,detail
        age=int(obs["step"])-int(tr.get("detected_step",-10000))
        if not 0<=age<=2:return point,detail
        pos=vector(tr["pos"])
        v=vector(tr["vel"])
        loc=vector(obs["self"]["pos"])
        vel=vector(obs["self"].get("vel"))
        d=dist(pos,loc)
        mode=cfg["mode"]
        if d>(22000 if mode=="early" else 12000):return point,detail
        speed=max(50.,dist(vel,(0,0,0)))
        if mode=="rate":
            speed=max(50.,sum((pos[i]-loc[i])*(vel[i]-v[i]) for i in range(3))/max(1.,d))
        if mode=="apart":mode="shift" if uid in lead else "short"
        cap=80 if mode in ("long","early","rate") else 40
        dt=min(cap,d/speed)
        if mode=="short":dt*=.75
        if mode=="shift" or (cfg["gate"]=="sky" and mode in ("lead","wing")):dt*=1.25
        horizon=age+dt
        return bound([pos[i]+v[i]*horizon for i in (0,1)]),dict(prediction="j24_recent",horizon_s=horizon)
    flight.predict_goal=estimate
    flight.h_motion=preserve
