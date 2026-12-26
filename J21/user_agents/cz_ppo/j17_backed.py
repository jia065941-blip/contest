"""Permit public-role substitution only with a common supporting roster."""
from collections import Counter
from copy import deepcopy
RULES=("backed","mother","sentry")
def eligible(compiled):
    if "native_opening_plan" in compiled or not compiled.get("l_frontier_compression",{}).get("enabled"):
        return False
    p=compiled["plan"]
    count=Counter((u["task"].get("target_ref"),u["role"]) for u in p["units"])
    hives=[t["ref"] for t in p["public_targets"] if t["type"]==9400]
    return bool(hives) and all(count[k,"H"]==2 and count[k,"M"]>=4 for k in hives)

def propose(compiled,original,case,adapter,rules):
    from design import planner_v2
    if not eligible(compiled):return {r:{} for r in rules}
    plan=compiled["plan"]
    current={u["unit_key"]:u for u in plan["units"]}
    hives={t["ref"] for t in plan["public_targets"] if t["type"]==9400}
    other={u["unit_key"]:u for u in planner_v2.compile_plan(case,"A02")["units"] if u["role"]=="H"}
    if any(current[k]["task"]["target_ref"]!=v["task"]["target_ref"] for k,v in other.items()):return {r:{} for r in rules}
    return {r:{k:v for k,v in other.items() if current[k]!=v and
        (r=="backed" or ((v["task"]["target_ref"] in hives)==(r=="mother")))} for r in rules}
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
