"""Stagger secondary search paths and separate paired H starting points."""
from collections import defaultdict
from copy import deepcopy
from math import dist
RULES=tuple(f"spread{w}_{s}" for w in (0,350,2500,7500,15000) for s in ("hold","half","inner","outer","cross") if w or s!="hold")
def propose(compiled,original,case,adapter,rules):
    from user_agents.cz_ppo.j18_selector import eligible
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    out={r:{} for r in rules}
    if not eligible(compiled):return out
    p=compiled["plan"]
    teams=defaultdict(list)
    lanes=defaultdict(list)
    support=set()
    for u in p["units"]:
        if u["role"]=="M":support.add(u["task"]["target_ref"])
        elif u["role"]=="H":teams[u["task"]["target_ref"]].append(u)
        else:lanes[u["task"]["lane"]].append(u)
    polygon=[list(adapter.to_new_point(q[:2])[:2]) for q in case["deployment"]["coordinatesHM"][0]]
    bare={t["ref"]:adapter.to_new_point(t["position"][:2])[:2] for t in p["public_targets"]
          if t["type"]==9400 and t["ref"] not in support and len(teams[t["ref"]])==2}
    if not bare:return out
    keys=sorted(lanes)
    for r,changes in out.items():
        mode,s=r.split("_")
        width=int(mode[6:])
        if width:
            used=[adapter.to_new_point(u["deployment"][:2])[:2] for u in p["units"] if u["role"]=="H" and u["task"]["target_ref"] not in bare]
            for k,t in bare.items():
                a=_project(t,polygon)
                norm=dist(a,t) or 1
                normal=[(a[1]-t[1])/norm,(t[0]-a[0])/norm]
                for j,u in enumerate(teams[k]):
                    q=_project([x+width*(2*j-1)*y for x,y in zip(a,normal)],polygon)
                    pos=_spread(q,t,polygon,0,used)
                    v=deepcopy(u)
                    v["deployment"]=adapter.to_old_point([*pos,3000.])
                    v["target_eta_s"]=v["task"]["planned_eta_s"]=dist(pos,t)/200+12
                    if v!=u:changes[u["unit_key"]]=v
        if s=="hold":continue
        for i,k in enumerate(keys):
            extra=[u for u in lanes[k] if not u["task"]["search_keeper"]]
            if len(extra)<3:continue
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
