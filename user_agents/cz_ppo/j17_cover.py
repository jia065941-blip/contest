"""Public task handover using existing assignments."""
from copy import deepcopy
from types import FunctionType
from collections import defaultdict
def eligible(compiled):
    p=compiled["plan"]
    return ("native_opening_plan" not in compiled and not compiled.get("j15_late")
            and not compiled.get("l_frontier_compression",{}).get("enabled")
            and sum(u["role"]=="L" for u in p["units"])>=6*p["search"]["lane_count"])

SOURCES=("unsupported","alternative","committed","both")
BUDGETS=("each","balance","pairs","trio","full","hold")
RULES=tuple(f"{s}_{b}_{r}" for s in SOURCES for b in BUDGETS for r in ("keep","restore") if (b!="hold" or r!="keep") and (s,b,r)!=("both","balance","keep"))
def propose(compiled,original,case,adapter,rules):
    from design import planner_v2 as pv
    from user_agents.cz_ppo.frontier_plan import apply_frontier_plan
    from types import SimpleNamespace
    if not eligible(compiled):return {r:{} for r in rules}
    plan=compiled["plan"]
    current={u["unit_key"]:u for u in plan["units"]}
    coords=[adapter.to_new_point(p[:2])[:2] for p in case["deployment"]["coordinates"][0]]
    adapter0=SimpleNamespace(map_name="H",to_new_point=adapter.to_new_point,to_old_point=adapter.to_old_point,x_max=adapter.x_max)
    alt,audit=apply_frontier_plan(plan,{"coordinates":coords},adapter0)
    old={u["unit_key"]:u for u in original}
    role=defaultdict(lambda:{"H":[],"M":[]})
    for k,u in current.items():
        if u["role"] in "HM":role[u["task"]["target_ref"]][u["role"]].append(k)
    failed={a["target_ref"] for a in audit["assignments"] if a["role"]=="H" and not a["verified_reachable"]}
    moved={a["unit_key"] for a in audit["public_reassignments"]}
    primary={t["ref"] for t in plan["public_targets"] if t["type"]==9400 and len(role[t["ref"]]["H"])==2}
    options={k for k in primary if all(i in moved for i in role[k]["M"])}
    groups=dict(unsupported=options&failed,alternative=options-failed,committed=options&{k for k in primary if any(i in old and old[i]!=current[i] for i in role[k]["H"])},both=options)
    free=[t["ref"] for t in plan["public_targets"] if t["type"]==9600 and not role[t["ref"]]["M"]]
    reserves={u["unit_key"]:u for u in alt["units"]}
    native=pv.compile_plan
    out={}
    for r in rules:
        source,pattern,mode=r.split("_")
        refs=groups[source]
        pool=[k for k,u in current.items() if u["role"]=="M" and u["task"]["target_ref"] in refs and k in moved]
        changes={}
        if mode=="restore":
            for x in refs:
                for k in role[x]["H"]:
                    if k in old and old[k]!=current[k]:changes[k]=old[k]
        if pattern!="hold" and free and pool:
            n={"each":1,"balance":1,"pairs":2,"trio":3,"full":4}[pattern]
            if pattern=="balance":
                for k in pool:changes[k]=reserves[k]
            else:
                dest={k:free[(i//n)%len(free)] for i,k in enumerate(pool)}
                budget={k:{t:len(v[t]) for t in "HM"} for k,v in role.items()}
                for k,x in dest.items():
                    budget[current[k]["task"]["target_ref"]]["M"]-=1
                    budget[x]["M"]+=1
                local=FunctionType(native.__code__,dict(native.__globals__,_allocate=lambda *args:budget))
                byref=defaultdict(list)
                for u in local(case,plan["id"])["units"]:
                    if u["role"]=="M":byref[u["task"]["target_ref"]].append(u)
                for k,x in dest.items():changes[k]=dict(byref[x].pop(0),unit_key=k)
        out[r]=changes
    return out
def apply(compiled,deployment,adapter,replacements):
    lanes=[u["task"]["lane"] for u in replacements.values() if u["role"]=="L"]
    if lanes:
        s=compiled["plan"]["search"]
        s["spacing_m"]*=s["lane_count"]/(max(lanes)+1)
        s["lane_count"]=max(lanes)+1
    for u in compiled["plan"]["units"]:
        key=u["unit_key"]
        if key in replacements:
            u.update(deepcopy(replacements[key]))
            deployment[compiled["unit_ids"][key]]=tuple(round(v,6) for v in adapter.to_new_point(u["deployment"][:2]))
