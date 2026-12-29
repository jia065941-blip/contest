"""Recompile the search roster by group budget with the published planner."""
from copy import deepcopy
from types import FunctionType

RULES=("two","twoFour","twoFive","lateFour","lateFive","four")
def eligible(compiled, original):
    from user_agents.cz_ppo.j12_selector import selected_keys
    plan=compiled["plan"]
    units={u["unit_key"]:u for u in plan["units"]}
    changed={u["unit_key"] for u in original if u["role"]=="H" and u!=units[u["unit_key"]]}
    selected=selected_keys(plan)
    count=sum(u["role"]=="L" for u in plan["units"])
    return (not compiled.get("l_frontier_compression",{}).get("enabled") and count>=3*plan["search"]["lane_count"]
            and bool(selected) and selected.issubset(changed))

def quota(native,skill,step,state,reports,rule,end):
    if rule is None:return native(skill,step,state,reports)
    late=state.first_seen_step>=end
    n=(4 if rule=="four" else 2 if rule.startswith("two") else 3)
    if late and rule.endswith("Four"):n=4
    if late and rule.endswith("Five"):n=5
    before=skill.primary_size
    try:
        skill.primary_size=min(n,skill.maximum_total)
        return native(skill,step,state,reports)
    finally:
        skill.primary_size=before

def propose(compiled,original,case,adapter,rules):
    from user_agents.cz_ppo.j12_selector import selected_keys
    plan=compiled["plan"]
    units={u["unit_key"]:u for u in plan["units"]}
    restore={u["unit_key"]:u for u in original if u["role"] in ("H","M") and u!=units[u["unit_key"]]}
    selected=selected_keys(plan)
    count=sum(u["role"]=="L" for u in plan["units"])
    if (compiled.get("l_frontier_compression",{}).get("enabled") or count<3*plan["search"]["lane_count"]
        or not selected or not selected.issubset(restore)):
        frozen=group_plan(compiled,original,case,adapter,["mixed_7"])["mixed_7"]
        return {r:frozen for r in rules}
    return {r:restore for r in rules}

def group_plan(compiled,original,case,adapter,rules):
    from design import planner_v2
    from user_agents.cz_ppo.j12_selector import selected_keys
    plan=compiled["plan"]
    units={u["unit_key"]:u for u in plan["units"]}
    restore={u["unit_key"]:u for u in original if u["role"] in ("H","M") and u!=units[u["unit_key"]]}
    selected=selected_keys(plan)
    mixed=bool(selected-restore.keys()) and bool(selected&restore.keys())
    search=plan["search"]
    height=search["lane_count"]*search["spacing_m"]
    count=sum(u["role"]=="L" for u in plan["units"])
    if compiled.get("l_frontier_compression",{}).get("enabled") or count<3*search["lane_count"]:
        return {r:restore for r in rules}
    rosters={}
    for n in sorted({int(r.split("_")[1]) for r in rules}):
        teams=max(1,count//n)
        profile=planner_v2.profile(plan["id"])
        profile["search_spacing"]=height/(teams-0.25)
        native=planner_v2.compile_plan
        local=FunctionType(native.__code__,dict(native.__globals__,profile=lambda cid:profile))
        new=local(case,plan["id"])
        assert new["search"]["lane_count"]==teams
        rosters[n]={u["unit_key"]:u for u in new["units"] if u["role"]=="L"}
    out={}
    for r in rules:
        mode,n=r.split("_")
        roles={"mixed":"","base":"HM","restoreM":"M"}[mode] if mixed else "HM"
        out[r]={k:u for k,u in restore.items() if u["role"] in roles}
        out[r].update(rosters[int(n)])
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
