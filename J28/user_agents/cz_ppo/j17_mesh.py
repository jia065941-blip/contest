"""Use remaining members to distribute discovery tasks between covered lanes."""
def eligible(compiled):
    p=compiled['plan']
    ms=Counter(u['task'].get('target_ref') for u in p['units'] if u['role']=='M')
    return 'native_opening_plan' in compiled and sum(t['type']==9400 for t in p['public_targets'])<=4 and max(ms.values())>3

from copy import deepcopy
from collections import Counter,defaultdict
RULES=tuple(f"{who}_{side}_{part}" for who in ("second","last","all","third") for side in ("left","right","spread") for part in ("half","one"))+tuple("all_"+s+"_two" for s in ("left","right","spread"))
def propose(plan,rules):
    lanes=defaultdict(list)
    for u in plan["units"]:
        if u["role"]=="L":lanes[u["task"]["lane"]].append(u)
    keys=sorted(lanes)
    result={r:{} for r in rules}
    for i,k in enumerate(keys):
        group=sorted(lanes[k],key=lambda u:not u['task']['search_keeper'])
        for j,u in enumerate(group):
            if j==0 or u["task"]["search_keeper"]:continue
            for r in rules:
                who,side,part=r.split("_")
                if who=="second" and j!=1 or who=="last" and j!=len(group)-1 or who=="third" and j!=2:continue
                d=-1 if side=="left" or (side=="spread" and (i+j)%2) else 1
                offset=2 if part=="two" else 1
                ix=i+d*offset
                if ix<0 or ix>=len(keys):ix=i-d*offset
                dest=keys[ix]
                new=deepcopy(u)
                other=lanes[dest][0]["task"]["waypoints"]
                if part=="half":
                    new["task"]["waypoints"]=[[float(a+b)/2 for a,b in zip(p,q)] for p,q in zip(u["task"]["waypoints"],other)]
                else:
                    new["task"]["waypoints"]=deepcopy(other)
                    new["task"]["lane"]=dest
                if new!=u:result[r][u["unit_key"]]=new
    return result
def apply(compiled,replacements):
    for u in compiled["plan"]["units"]:
        if u["unit_key"] in replacements:
            u["task"].update(deepcopy(replacements[u["unit_key"]]["task"]))
