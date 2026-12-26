"""Transfer reserve duties between existing public game tasks."""
from collections import Counter
from copy import deepcopy
from types import FunctionType
RULES=tuple(f"{group}_{source}_{cap}_{preset}" for group in ("nearfull","team","solo") for source in ("spare","rotate","shared") for cap in (1,2,3) for preset in ("base","alt"))
def propose(compiled,original,case,adapter,rules):
    from user_agents.cz_ppo.j18_selector import eligible
    from design import planner_v2 as pv
    if not eligible(compiled):return {r:{} for r in rules}
    plan=compiled['plan']
    roster={t['ref']:{'H':[],'M':[]} for t in plan['public_targets']}
    for u in plan['units']:
        if u['role']!='L':roster[u['task']['target_ref']][u['role']].append(u)
    sentries=[t['ref'] for t in plan['public_targets'] if t['type']==9600]
    def count(k):return len(roster[k]['M'])
    def priority(k):return max(u['target_eta_s'] for u in roster[k]['H'])
    out={}
    cache={}
    native=pv.compile_plan
    for r in rules:
        group,source,cap,preset=r.split('_')
        dest=[k for k in sentries if (count(k)==5 if group=="nearfull" else count(k)==3 if group=="team" else count(k)==0)]
        dest.sort(key=priority,reverse=True)
        donors=[k for k in sentries if k not in dest and count(k)>=(6 if source=="spare" else 3)]
        donors.sort(key=lambda k:(-count(k),priority(k)))
        pool=[]
        for depth in range(1,4):
            for k in donors:
                n=count(k)
                if n-depth<{"spare":5,"rotate":2,"shared":3}[source]:continue
                pool.append(roster[k]['M'][-depth])
        pairs=list(zip(pool,dest*int(cap)))
        if not pairs:
            out[r]={}
            continue
        budget={k:{role:len(us) for role,us in g.items()} for k,g in roster.items()}
        for u,d in pairs:
            budget[u['task']['target_ref']]['M']-=1
            budget[d]['M']+=1
        key=(tuple(v['M'] for v in budget.values()),preset)
        if key not in cache:
            local=FunctionType(native.__code__,dict(native.__globals__,_allocate=lambda *args:budget))
            sheet=local(case,plan['id'] if preset=="base" else "A11")
            cache[key]={d:[u for u in sheet["units"] if u["role"]=="M" and u["task"]["target_ref"]==d] for d in dest}
        idx=Counter()
        changes={}
        for u,d in pairs:
            slot=cache[key][d][count(d)+idx[d]]
            idx[d]+=1
            changes[u["unit_key"]]=dict(slot,unit_key=u["unit_key"])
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
