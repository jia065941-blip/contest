"""Observe native H termination in an unchanged CZ/official simulation.

Only read-only wrappers and diagnostics are added. No native guard is disabled.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from simulator import Simulator
from diagnose_ultra_native import snapshot,xyz
from run_ultra_matrix import FLAGS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--map',required=True)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--steps',type=int,default=750)
    args=p.parse_args()
    output=args.out.resolve();output.mkdir(parents=True,exist_ok=False)
    os.environ.update(FLAGS)
    os.environ.update(CZ_MAP=args.map,CZ_OUTPUT_DIR=str(output),CZ_L_SEARCH_SHADOW='0')
    config=dict(agent=ROOT/'user_agents/cz_ppo/__init__.py',scenario=ROOT/'scenarios'/f'{args.map}.json',
        blue_mode=ROOT/'blue_defense/policies/b0_fixed_ratio_random.py',seed=2,render_mode='none',
        output_dir=output,logging=dict(enabled=False,state_interval_steps=20,events=False,actions=False,evaluation=True))
    sim=Simulator(config);writer=None;events=[];commands=[];terminals=[];started=time.monotonic()
    state=dict(status='running',map=args.map,step=0,native_exits=0)
    def save():
        state['elapsed_seconds']=time.monotonic()-started
        temporary=output/'status.json.tmp';temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(output/'status.json')
        temporary=output/'native_exits.json.tmp';temporary.write_text(json.dumps(events,indent=2)+'\n');temporary.replace(output/'native_exits.json')
        for name, rows in [('native_commands',commands),('terminal_events',terminals)]:
            temporary=output/(name+'.json.tmp');temporary.write_text(json.dumps(rows,indent=2)+'\n');temporary.replace(output/(name+'.json'))
    try:
        sim._logger=sim._create_logger();writer=sim._create_writer();sim._initialize()
        agents=dict(sim._env.agent_manager.get_registered_agents())
        watched=[]
        class ObservedModel:
            def __init__(self,inner,entity_sim):
                self.inner=inner;self.owner=entity_sim;self.goal=None;self.acc=None;self.logged=False;self.last_goal_time=None
            def __getattr__(self,key):return getattr(self.inner,key)
            def SetTargetEcf(self,point,velocity):
                self.goal=xyz(point);self.last_goal_time=self.owner.sim_time
                commands.append(dict(unit_id=self.owner.entity_ext.entity.id,step=sim._env.current_step,
                    method='SetTargetEcf',goal=self.goal,velocity=xyz(velocity)))
                return self.inner.SetTargetEcf(point,velocity)
            def SetDesiredAccZ(self,value):
                commands.append(dict(unit_id=self.owner.entity_ext.entity.id,step=sim._env.current_step,method='SetDesiredAccZ',value=value))
                self.acc=value;return self.inner.SetDesiredAccZ(value)
            def ClearDesiredAccZ(self):
                commands.append(dict(unit_id=self.owner.entity_ext.entity.id,step=sim._env.current_step,method='ClearDesiredAccZ'))
                self.acc=None;return self.inner.ClearDesiredAccZ()
            def Update(self):
                previous=self.inner.getState()
                ret=self.inner.Update()
                if not(ret<0) and not self.logged:
                    self.logged=True;uid=self.owner.entity_ext.entity.id
                    task=getattr(agents.get(uid),'task',{})
                    target_id=task.get('target_id')
                    goal=self.goal or xyz(self.inner.getState().posEcf())
                    targets={}
                    for obj in sim._env.engine.simulator_factory.get_all_lived_simulators():
                        e=obj.entity_ext.entity
                        if e.entityType in(9400,9600):targets[e.id]=dict(position=[e.posEcf.x,e.posEcf.y,e.posEcf.z],health=e.survivePoints)
                    events.append(dict(unit_id=uid,step=sim._env.current_step+1,time_ms=self.owner.sim_time,
                        ret=ret,target_id=target_id,task=task,last_goal_time_ms=self.last_goal_time,
                        native_goal=goal,acc_z=self.acc,before=snapshot(self.inner,goal,previous),
                        after=snapshot(self.inner,goal),targets=targets))
                    state['native_exits']=len(events)
                return ret
        for uid,agent in agents.items():
            obj=sim._env.get_simulator(uid)
            if obj.entity_ext.entity.entityType==21000:
                obj.model=ObservedModel(obj.model,obj);watched.append(obj)
        initial={s.entity_ext.entity.id:dict(position=[s.entity_ext.entity.posEcf.x,s.entity_ext.entity.posEcf.y,s.entity_ext.entity.posEcf.z])for s in watched}
        (output/'initial_positions.json').write_text(json.dumps(initial,indent=2)+'\n')
        seen_dead=set()
        for _ in range(args.steps):
            obs,rewards,done,info=sim._step();state['step']=info['step']
            for s in watched:
                e=s.entity_ext.entity
                if not e.isVisible and e.id not in seen_dead:
                    seen_dead.add(e.id)
                    terminals.append(dict(unit_id=e.id,step=state['step'],native_ret=s.ret,
                        ret_is_finite=math.isfinite(s.ret),health=e.survivePoints,
                        position=[e.posEcf.x,e.posEcf.y,e.posEcf.z],
                        damage_sources=[dict(source_id=r['id'],source_type=r['entity_type'],step=r['sim_step'])
                            for r in sim._env.engine.simulator_factory.target_hit_relation.get(e.id,[])]))
            if state['step']%10==0:save();print(json.dumps(state),flush=True)
            if done or all(not s.entity_ext.entity.isVisible for s in watched):break
        state.update(status='complete',stop_reason='all_H_terminated'if all(not s.entity_ext.entity.isVisible for s in watched)else'diagnostic_limit')
    except BaseException as error:
        state.update(status='failed',error=repr(error));raise
    finally:
        try:sim._close(writer)
        finally:save()


if __name__=='__main__':main()
