"""Satellite request timing and response to legally reported hidden objectives."""
from types import MethodType
RULES=tuple(f"{s}_{mode}" for s in (0,-90,-45,-20,20,45,90) for mode in ("keep","two","four","five","lateFour","twoFive","live","relay") if (s,mode)!=(0,"keep"))

def propose(compiled,rules):
    sat=compiled["plan"]["satellite"]
    out={}
    for rule in rules:
        delta,mode=rule.split("_")
        start=max(0,min(1105,sat["planned_trigger_s"]+int(delta)))
        out[rule]=dict(start=start,mode=mode) if mode!="keep" or start!=sat["planned_trigger_s"] else {}
    return out

def apply(compiled,config):
    if not config:return
    sat=compiled["plan"]["satellite"]
    if config["start"]!=sat["planned_trigger_s"]:
        sat.update(planned_trigger_s=config["start"],latest_trigger_s=config["start"]+45)
    compiled["j21_window"]=config

def configure(group,state):
    cfg=state.compiled.get("j21_window")
    if not cfg or cfg["mode"]=="keep":return
    skill=group.l_strike_conversion
    end=cfg["start"]+state.plan["satellite"]["duration_s"]
    mode=cfg["mode"]
    if mode in ("live","relay"):
        skill.reported_active_for_recovery=True
        if mode=="relay":
            skill.two_hit_debt_enabled=True
            skill.debt_commitment_replacement=True
        return
    def need(self,step,target,reports):
        from user_agents.cz_ppo.j15_quota import quota
        if mode=="five":
            previous=self.primary_size
            try:
                self.primary_size=min(5,self.maximum_total)
                return self._j15_native_need(step,target,reports)
            finally:
                self.primary_size=previous
        return quota(type(self)._j15_native_need,self,step,target,reports,mode,end)
    skill._wave_need=MethodType(need,skill)
