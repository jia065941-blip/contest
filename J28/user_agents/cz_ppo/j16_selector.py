def eligible(compiled):
    p=compiled["plan"]
    return ("native_opening_plan" not in compiled and not compiled.get("j15_late")
            and not compiled.get("l_frontier_compression",{}).get("enabled")
            and sum(u["role"]=="L" for u in p["units"])>=6*p["search"]["lane_count"])


from copy import deepcopy
RULES=tuple(f"A{i:02d}_{mode}" for i in range(12) for mode in ("HM","H","M"))
def propose(compiled,original,case,adapter,rules):
    from design import planner_v2
    if not eligible(compiled):
        return {r:{} for r in rules}
    current={u["unit_key"]:u for u in compiled["plan"]["units"]}
    presets={cid:planner_v2.compile_plan(case,cid)["units"] for cid in sorted({r.split("_")[0] for r in rules})}
    out={}
    for r in rules:
        cid,roles=r.split("_")
        out[r]={u["unit_key"]:u for u in presets[cid] if u["role"] in roles and u!=current[u["unit_key"]]}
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
