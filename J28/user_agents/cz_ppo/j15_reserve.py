"""Distribute secondary search duties over existing lanes. Keep all deployments."""
from collections import defaultdict
from copy import deepcopy

RULES=("back","front","double","backLate","frontLate","doubleLate","equal","paired","edge","adjacent","exchange","bridge")
def propose(plan,rules):
    lanes=defaultdict(list)
    for u in plan["units"]:
        if u["role"]=="L" and u["task"]["kind"]=="search":
            lanes[u["task"]["lane"]].append(u)
    result={r:{} for r in rules}
    keys=sorted(lanes)
    if len(keys)<2 or min(map(len,lanes.values()))<3:return result
    for i,lane in enumerate(keys):
        members=lanes[lane]
        for j,u in enumerate(members):
            if j<3 or u["task"].get("search_keeper"):continue
            for rule in rules:
                if rule.startswith("front"):dest=i+1
                elif rule.startswith("back"):dest=i-1
                elif rule.startswith("double"):dest=i+2
                elif rule=="paired":dest=i+1 if i%2==0 else i-1
                elif rule=="edge":dest=len(keys)-i-1
                elif rule=="exchange":dest=i-1 if i%2==0 else i+1
                elif rule=="bridge":dest=i+len(keys)//2
                elif rule=="adjacent":dest=i-2
                else:
                    gaps=[k for k in keys if len(lanes[k])==3]
                    if not gaps:continue
                    dest=keys.index(gaps[i%len(gaps)])
                dest=keys[dest%len(keys)]
                if dest==lane:continue
                new=deepcopy(u)
                new["task"]["waypoints"]=deepcopy(lanes[dest][0]["task"]["waypoints"])
                new["task"]["lane"]=dest
                result[rule][u["unit_key"]]=new
    return result

def apply(compiled,replacements):
    for u in compiled["plan"]["units"]:
        if u["unit_key"] in replacements:
            u["task"].update(deepcopy(replacements[u["unit_key"]]["task"]))
