"""Task-based execution selection on uniform three-M teams in small rosters."""
def eligible(compiled):
    p=compiled['plan']
    ms=Counter(u['task'].get('target_ref') for u in p['units'] if u['role']=='M')
    return 'native_opening_plan' in compiled and sum(t['type']==9400 for t in p['public_targets'])<=4 and set(ms.values())=={3}

from copy import deepcopy
from collections import Counter,defaultdict
RULES=tuple(f"{section}_{index}_{step}" for section in ("odd","even","middle","edge") for index in ("last","second") for step in (-1,1,-2))+tuple(f"excess_last_{s}" for s in (1,-1,-2,2))
def propose(plan,rules):
    lanes=defaultdict(list)
    for u in plan["units"]:
        if u["role"]=="L":lanes[u["task"]["lane"]].append(u)
    keys=sorted(lanes)
    result={r:{} for r in rules}
    for i,k in enumerate(keys):
        team=sorted(lanes[k],key=lambda u:not u["task"]["search_keeper"])
        if len(team)<2:continue
        for rule in rules:
            section,index,step=rule.split("_")
            enabled=dict(odd=i%2==1,even=i%2==0,middle=abs(i+.5-len(keys)/2)<len(keys)/4,edge=abs(i+.5-len(keys)/2)>=len(keys)/4,excess=len(team)>min(map(len,lanes.values())))
            if not enabled[section]:continue
            u=team[-1] if index=="last" else team[1]
            if u["task"]["search_keeper"]:continue
            destination=i+int(step)
            if not 0<=destination<len(keys):continue
            dest=keys[destination]
            new=deepcopy(u)
            new["task"].update(lane=dest,waypoints=deepcopy(lanes[dest][0]["task"]["waypoints"]))
            result[rule][u["unit_key"]]=new
    return result
def apply(compiled,replacements):
    for u in compiled["plan"]["units"]:
        if u["unit_key"] in replacements:
            u["task"].update(deepcopy(replacements[u["unit_key"]]["task"]))
