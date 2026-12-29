"""Mutually exclusive public game team selectors on J16."""
from statistics import median
from math import dist
RULES=("joint",)
def feature(observation):
    def points(t):
        return [(float(u['pos']['x']),float(u['pos']['y'])) for u in observation['public_targets'].values() if int(u['type'])==t]
    m,s=points(9400),points(9600)
    return median(min(dist(p,q) for q in s)/1000 for p in m) if m and s else None

def propose(compiled,case,observation,rules,adapter):
    if __package__:
        from . import j17_cover as cover
    else:
        import cover
    result=({},None)
    if cover.eligible(compiled):
        result=(cover.propose(compiled,[],case,adapter,["both_trio_keep"])["both_trio_keep"],None)
    elif compiled.get('j15_late'):
        value=feature(observation)
        if value is not None and value<=10:
            plan=compiled["plan"]
            refs={t["ref"] for t in plan["public_targets"] if t["type"]==9400}
            roles=sorted(u["unit_key"] for u in plan["units"] if u["role"]=="H" and u["task"]["target_ref"] in refs)
            if roles:result=({},dict(roles=roles,late=False))
    return {"joint":result}

def configure(state):
    config=state.compiled.get("j17_config")
    if config:state.j12_selected={state.id_by_key[k] for k in config["roles"]}

def apply(compiled,deployment,adapter,proposal):
    replacements,config=proposal
    if config:
        compiled["j17_config"]=config
        compiled["j15_late"]=config["late"]
    if replacements:
        if __package__:
            from . import j17_cover as cover
        else:
            import cover
        cover.apply(compiled,deployment,adapter,replacements)
