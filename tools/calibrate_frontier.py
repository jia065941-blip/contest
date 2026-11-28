"""Synthetic reachability probes through official red initialization/commands.

No blue interaction or scoring. Hidden scene entities are never calibration
targets. Physics and native parameters are not modified.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def probe(case):
    from envengine.sdk.base_struct.Entity import Entity, EntityExt
    from envengine.common.BaseStruct import Vector3d
    from envengine.sdk.base_struct.Message import Command
    from envengine.common import SimmerCommandType
    from envengine.simulator.simlulator_impl.DestroyerSimulator import DestroyerSimulator
    from envengine.simulator.simlulator_impl.AssaultSimulator import AssaultSimulator
    from envengine.simulator.simlulator_impl.ScavengerSimulator import ScavengerSimulator
    classes = {'H': (DestroyerSimulator, 21000), 'M': (AssaultSimulator, 21001),
               'L': (ScavengerSimulator, 21002)}
    folder = Path(case['folder'])
    folder.mkdir()
    os.chdir(folder)
    cls, entity_type = classes[case['role']]
    mother = NS(entity_ext=NS(entity=NS(posEcf=Vector3d(*case['launch_anchor']))))
    factory = NS(profile=NS(imagineProfile=NS(simTime=1)),
                 get_simulators_by_type=lambda t: [mother] if t == 9400 else [])
    own = Entity(id=case['index']+100000, entityType=entity_type,
                 posEcf=Vector3d(*case['start'], 2000 if case['role']=='L' else 3000))
    obj = cls(EntityExt(entity=own), lambda _: None, lambda _: None, factory)
    obj.init_model()
    obj.start_mission()
    samples, events = [], []
    goal = list(case['goal'])
    def set_goal(t):
        obj.command_received(Command(commandTypeId=SimmerCommandType.CHANGE_MISSILE_TARGET,
            commandAttributes={'target':dict(x=goal[0], y=goal[1], z=0.0)}))
        events.append(dict(time_s=t, goal_m=list(goal)))
    def state(t):
        e = obj.entity_ext.entity
        return dict(time_s=t, position_m=[e.posEcf.x,e.posEcf.y,e.posEcf.z],
                    velocity_mps=[e.velEcf.x,e.velEcf.y,e.velEcf.z], stage=e.stage)
    set_goal(0)
    initial = state(0)
    minimum = math.inf
    switch = case.get('switch_step')
    ret = -1.0
    for tick in range(1, (1800 if case['role']=='L' else 2200)*20+1):
        t = (tick-1)*.05
        if switch is not None and tick == switch*20+1:
            p = state(t)['position_m']
            e,f,g,h = case['bounds']
            goal = [min(f, max(e, p[0]+case['offset'][0])),
                    min(h, max(g, p[1]+case['offset'][1]))]
            set_goal(t)
            minimum = math.inf
        ret = obj.model.Update()
        obj._update_state(obj.model.getState())
        now = state(t+.05)
        distance = math.dist(now['position_m'], [*goal, 0.0])
        minimum = min(minimum, distance)
        if tick % 100 == 0:
            samples.append(now)
        if not (ret < 0):
            break
    result = dict(case=case, initial=initial, final=now, goal_events=events,
                  native_ret=ret if math.isfinite(ret) else None,
                  native_return_finite=math.isfinite(ret),
                  ended=not(ret<0), terminal_distance_m=distance,
                  minimum_distance_m=minimum,
                  arrival=not(ret<0) and distance<=100,
                  samples=samples,
                  scope='single official red model, synthetic static goal, zero PPO, no blue')
    save(folder/'result.json', result)
    return {k:v for k,v in result.items() if k!='samples'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    output=args.out.resolve(); output.mkdir(parents=True, exist_ok=False)
    cases=[]
    for name in ('E01','M01','H01'):
        profile=json.loads((ROOT/'scenarios'/f'{name}.json').read_text())['imagineProfile']
        polygon=profile['redArea']['coordinates'][0]
        xfront=max(p[0] for p in polygon)-200
        ymin,ymax=min(p[1] for p in polygon),max(p[1] for p in polygon)
        a=profile['mapArea']; bounds=[a[k] for k in ('xMin','xMax','yMin','yMax')]
        # The official start_mission uses the first public mother as launch anchor.
        mother=next(r['entity']['pos'] for r in profile['entityList'] if r['entity']['entityType']==9400)
        anchor=[mother[k] for k in 'xyz']
        for role in ('H','M','L'):
            for fraction in (.1,.5,.9):
                y=ymin+(ymax-ymin)*fraction
                for distance in (30000,50000,70000,85000,95000,105000,115000):
                    goal=[xfront+distance,y]
                    if goal[0]>bounds[1]:continue
                    cases.append(dict(map=name, role=role, mode='straight',
                        start=[xfront,y], goal=goal, planned_distance_m=distance,
                        launch_anchor=anchor,bounds=bounds))
        if name=='H01':
            for age in (600,750,850,950):
                for offset in ((2000,0),(5000,0),(10000,0),(3000,3000),(-2000,2000)):
                    cases.append(dict(map=name,role='L',mode='turn',start=[xfront,0],
                        goal=[bounds[1]-200,0],switch_step=age,offset=offset,
                        launch_anchor=anchor,bounds=bounds))
    for i,c in enumerate(cases):
        c.update(index=i,folder=str(output/f'case_{i:03d}'))
    save(output/'protocol.json',dict(scope='offline calibration, not game evaluation',
        hidden_targets_used=False,engine_modified=False,cases=cases,
        native_sha256=hashlib.sha256((ROOT/'envengine/simulator/models/ACMModel/_ACMModelPy.so').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[]
    save(output/'status.json',dict(status='running',total=len(cases),completed=0))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(probe,c) for c in cases]
        for f in as_completed(futures):
            rows.append(f.result())
            save(output/'status.json',dict(status='running',total=len(cases),completed=len(rows)))
    rows.sort(key=lambda r:r['case']['index'])
    save(output/'summary.json',dict(status='complete',total=len(rows),rows=rows))
    save(output/'status.json',dict(status='complete',total=len(rows),completed=len(rows)))
    for name in ('E01','M01','H01'):
        for role in ('H','M','L'):
            subset=[r for r in rows if r['case']['map']==name and r['case']['role']==role and r['case']['mode']=='straight']
            print(name,role,[(d,sum(r['arrival'] for r in subset if r['case']['planned_distance_m']==d)) for d in sorted({r['case']['planned_distance_m'] for r in subset})],flush=True)


if __name__=='__main__':
    main()
