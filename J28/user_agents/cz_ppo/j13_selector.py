"""J13 game-level composition of two published assignment templates."""
from copy import deepcopy
from itertools import combinations
from types import SimpleNamespace

PARTS = ("acceptedH", "uncertainH", "acceptedM", "uncertainM")
RULES = tuple("+".join(c) for n in range(1,5) for c in combinations(PARTS,n))

DIAGNOSTICS = ("original_no_j12", "combined_no_j12")

def propose(plan, observation, adapter):
    from user_agents.cz_ppo.frontier_plan import apply_frontier_plan
    from user_agents.cz_ppo.j12_selector import selected_keys
    # Use a single published preset for every request, independent of scenario.
    public_adapter = SimpleNamespace(map_name="H", to_new_point=adapter.to_new_point,
        to_old_point=adapter.to_old_point, x_max=adapter.x_max)
    alt, audit = apply_frontier_plan(plan, {"coordinates":observation["coordinates"]}, public_adapter)
    bykey = {u["unit_key"]:u for u in alt["units"]}
    selected = selected_keys(plan)
    tags = {a["unit_key"]:a["verified_reachable"] for a in audit["assignments"] if a["role"]=="H"}
    refs = {u["task"]["target_ref"] for u in plan["units"] if u["unit_key"] in selected}
    uncertain = {u["task"]["target_ref"] for u in plan["units"]
                 if u["unit_key"] in selected and not tags[u["unit_key"]]}
    groups = {r:{} for r in RULES}
    for unit in plan["units"]:
        key,role,ref = unit["unit_key"],unit["role"],unit["task"].get("target_ref")
        if role not in ("H","M") or ref not in refs:
            continue
        other=bykey[key]
        if unit["deployment"]==other["deployment"] and other["task"].get("target_ref")==ref:
            continue
        cohort=("uncertain" if ref in uncertain else "accepted")+role
        for rule in RULES:
            if cohort in rule.split("+"):
                groups[rule][key]=other
    groups["original_no_j12"] = {}
    groups["combined_no_j12"] = groups[RULES[-1]]
    return groups, audit


def apply(compiled, deployment, adapter, replacements):
    for unit in compiled['plan']['units']:
        key=unit['unit_key']
        if key in replacements:
            unit.update(deepcopy(replacements[key]))
            deployment[compiled['unit_ids'][key]]=tuple(round(v,6) for v in adapter.to_new_point(unit['deployment'][:2]))

SELECTED = "acceptedH+acceptedM"
