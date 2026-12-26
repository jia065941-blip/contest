"""Shorten public deployment paths for supported hive tasks."""
from collections import defaultdict,Counter
from copy import deepcopy
from math import dist
RULES=tuple(f"{g}_{role}_{s}" for g in ("far","near","all","large") for role in ("H","M","HM") for s in ("hold","cross","inner"))+("none_L_cross","none_L_inner","none_L_outer")
def eligible(compiled):
    p=compiled["plan"]
    ms=Counter(u["task"]["target_ref"] for u in p["units"] if u["role"]=="M")
    mothers=[t["ref"] for t in p["public_targets"] if t["type"]==9400]
    return ("native_opening_plan" not in compiled and 4<len(mothers)<8 and
            all(ms[k] for k in mothers) and max(ms.values())<=5)
def propose(compiled,original,case,adapter,rules):
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    out={r:{} for r in rules}
    if not eligible(compiled):return out
    p=compiled["plan"]
    teams=defaultdict(list)
    lanes=defaultdict(list)
    for u in p["units"]:
        if u["role"]=="L":lanes[u["task"]["lane"]].append(u)
        else:teams[u["task"]["target_ref"]].append(u)
    polygon=[list(adapter.to_new_point(q[:2])[:2]) for q in case["deployment"]["coordinatesHM"][0]]
    targets={t["ref"]:adapter.to_new_point(t["position"][:2])[:2] for t in p["public_targets"] if t["type"]==9400}
    ordered=sorted(targets,key=lambda k:dist(targets[k],_project(targets[k],polygon)))
    choices=dict(far=ordered[-1:],near=ordered[:1],all=ordered,large=[k for k in ordered if sum(u["role"]=="M" for u in teams[k])>=4],none=[])
    keys=sorted(lanes)
    for r,changes in out.items():
        group,roles,s=r.split("_")
        used=[]
        for k in choices[group]:
            t=targets[k]
            anchor=_project(t,polygon)
            for j,u in enumerate(v for v in teams[k] if v["role"] in roles):
                pos=_spread(anchor,t,polygon,j,used)
                v=deepcopy(u)
                v["deployment"]=adapter.to_old_point([*pos,3000.])
                v["target_eta_s"]=v["task"]["planned_eta_s"]=dist(pos,t)/{"H":200,"M":120}[u["role"]]+12
                if v!=u:changes[u["unit_key"]]=v
        if s=="hold":continue
        for i,k in enumerate(keys):
            extra=[u for u in lanes[k] if not u["task"]["search_keeper"]]
            if len(extra)<2:continue
            step=1 if i<len(keys)/2 else -1
            if s=="outer":step=-step
            if s=="half":step=1 if i%2==0 else -1
            for j,u in enumerate(extra[-2:] if s=="cross" else extra[-1:]):
                adj=i+(-1 if j else 1)*step
                if not 0<=adj<len(keys):continue
                v=deepcopy(u)
                for a,b in zip(v["task"]["waypoints"],lanes[keys[adj]][0]["task"]["waypoints"]):
                    a[1]=(a[1]+b[1])/2
                if v!=u:changes[u["unit_key"]]=v
    return out
def apply(compiled,deployment,adapter,replacements):
    for u in compiled["plan"]["units"]:
        key=u["unit_key"]
        if key in replacements:
            u.update(deepcopy(replacements[key]))
            deployment[compiled["unit_ids"][key]]=tuple(round(v,6) for v in adapter.to_new_point(u["deployment"][:2]))
