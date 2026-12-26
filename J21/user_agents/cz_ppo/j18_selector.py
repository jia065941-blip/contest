"""Compose public game templates by team responsibilities without changing targets."""
from collections import Counter
from copy import deepcopy
RULES=tuple(f"A{i:02d}_{role}" for i in (0,1,3,4,5,6,7,8,9,10,11) for role in ("bare","sentry","solo","lead"))+tuple(f"reserve_{k}" for k in ("front","back","double","edge","bridge","paired","adjacent","exchange"))

def eligible(compiled):
    from user_agents.cz_ppo.j17_cover import eligible as regrouped
    if not regrouped(compiled):return False
    p=compiled["plan"]
    ms=Counter(u["task"].get("target_ref") for u in p["units"] if u["role"]=="M")
    return any(t["type"]==9400 and not ms[t["ref"]] for t in p["public_targets"])

def propose(compiled,original,case,adapter,rules):
    from design import planner_v2 as pv
    from user_agents.cz_ppo import j15_reserve
    if not eligible(compiled):return {r:{} for r in rules}
    plan=compiled["plan"]
    units={u["unit_key"]:u for u in plan["units"]}
    hives={t["ref"] for t in plan["public_targets"] if t["type"]==9400}
    ms=Counter(u["task"].get("target_ref") for u in units.values() if u["role"]=="M")
    presets={cid:pv.compile_plan(case,cid) for cid in sorted({r.split("_")[0] for r in rules if r.startswith("A")})}
    out={}
    for rule in rules:
        cid,part=rule.split("_")
        if cid=="reserve":
            out[rule]=j15_reserve.propose(plan,[part])[part]
            continue
        group={}
        for u in presets[cid]["units"]:
            if u["role"]!="H":continue
            k=u["unit_key"]
            ref=u["task"]["target_ref"]
            if u==units[k] or units[k]["task"]["target_ref"]!=ref:continue
            if ((part=="bare" and ref in hives and not ms[ref]) or
                (part=="lead" and ref in hives and ms[ref]) or
                (part=="sentry" and ref not in hives) or
                (part=="solo" and ref not in hives and not ms[ref])):
                group[k]=u
        out[rule]=group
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
