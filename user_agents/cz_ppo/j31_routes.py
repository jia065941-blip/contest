"""Guard the selected J31 deployment before binding any roles."""
from collections import defaultdict
from statistics import median

def route(compiled, policy, choices):
    leaf = policy.domain(compiled)
    rule = choices.get(leaf)
    if not rule:
        return None
    plan = compiled["plan"]
    if leaf == "depth":
        if policy.first_window_load(compiled) >= 3:
            return None
        return rule
    teams = defaultdict(lambda: {"H": [], "M": []})
    for u in plan["units"]:
        if u["role"] in ("H", "M"):
            teams[u["task"]["target_ref"]][u["role"]].append(u["target_eta_s"])
    def groups(kind):
        for t in plan["public_targets"]:
            if t["type"] == kind:
                team = teams[t["ref"]]
                yield team["H"], team["M"]
    if leaf == "short":
        arrivals = [median(h) for h,m in groups(9400) if len(h) == 2 and len(m) >= 3]
        if not arrivals:
            return None
        # All selected extra requests must fit before the original schedule.
        if plan["satellite"]["planned_trigger_s"] < 82 or not any(
                round(median(m)) >= 40 for h,m in groups(9400)
                if len(h) == 2 and len(m) >= 3 and round(median(h)) == round(min(arrivals))):
            return None
    elif leaf == "thin":
        if not any(len(h) == 3 and m and max(h)-min(h) <= 20 for h,m in groups(9400)):
            return None
        if not any(len(h) == 1 and m for h,m in groups(9600)):
            return None
        if not rule.endswith("_keep"):
            starts = compiled.get("j23_sky", {}).get("starts") or []
            if len(starts) != 3 or min(starts) < 82:
                return None
    return rule
