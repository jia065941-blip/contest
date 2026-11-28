"""Offline native replay; never changes official simulator or competition runs.

Replays recorded waypoint changes without PPO manoeuvres or blue intervention.
This is a diagnostic counterfactual unless trajectory agreement is demonstrated.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envengine.sdk.Util import UtilsPy
from envengine.common.BaseStruct import Vector3d
from envengine.simulator.util.scaled_coordinates import xyz_to_lla_position, xyz_to_ecf_position, ecf_to_xyz_position
from envengine.simulator.models.ACMModel import Missile

spec = importlib.util.spec_from_file_location('coordinate_only', ROOT/'user_agents/cz_ppo/compat.py')
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)


def xyz(vector):
    return [getattr(vector, k)() for k in 'xyz']


def snapshot(model, goal, state=None):
    state = model.getState() if state is None else state
    pos, vel = state.posEcf(), state.velEcf()
    lla = UtilsPy.CoordinateHelper.ecefToLla_py(pos)
    nue = UtilsPy.CoordinateHelper.ecefToNueVelocity_py(vel, lla.x(), lla.y())
    body = UtilsPy.CoordinateHelper.nueToBodyVelocity_py(nue, state.qbn())
    vx, vy, vz = xyz(body)
    local = ecf_to_xyz_position(Vector3d(*xyz(pos))) / 10
    return dict(height_m=lla.z(), speed_mps=math.sqrt(vx*vx+vy*vy+vz*vz),
        alpha_deg=math.atan2(vy,vx)*57.3,
        beta_deg=math.atan2(vz, math.hypot(vx,vy))*57.3,
        stage=state.stage(), native_distance_m=math.dist(xyz(pos), goal),
        public_position=[local.x,local.y,local.z])


def replay(map_name, unit, target, output, thrust=None, limit=1801, quiet=False, native_final=False, estimate_velocity=False, motions_from=None):
    role = unit['role']
    desired_height, speed, load, default_thrust = {'L':(20000,1000,5,700),'H':(30000,2000,20,400),'M':(30000,1200,10,600)}[role]
    adapter = compat.CoordinateAdapter(map_name)
    initial = xyz_to_lla_position(Vector3d(*unit['initial_position'])*10)
    if native_final:
        old_path=ROOT.parent/'competition-final/envengine/simulator/models/ACMMissileModel'
        sys.path.insert(0,str(old_path))
        from ACMMissilePy import Missile as OldMissile
        model=OldMissile()
        model.Init(.05,UtilsPy.Vector3D(initial.x,initial.y,initial.z),load)
        library=old_path/'_ACMMissilePy.so'
    else:
        model = Missile()
        model.Init(.05,UtilsPy.Vector3D(initial.x,initial.y,initial.z),load,
                   default_thrust if thrust is None else thrust)
        library=ROOT/'envengine/simulator/models/ACMModel/_ACMModelPy.so'
    model.SetDesiredHeight(desired_height)
    model.SetDesiredSpeed(speed)
    model.Save(False, unit['id'])
    launch_target = xyz_to_lla_position(Vector3d(*target)*10)
    model.Launch(UtilsPy.Vector3D(launch_target.x,launch_target.y,launch_target.z))
    ecf = xyz_to_ecf_position(Vector3d(*target)*10)
    goal = [ecf.x,ecf.y,ecf.z]
    events = {r['step']:r for r in unit['assignments'] if r.get('last_point')}
    motions={}
    if motions_from:
        for command in json.loads(Path(motions_from).read_text()):
            if command['unit_id']==unit['id'] and command['method']!='SetTargetEcf':
                motions.setdefault(command['step']+1,[]).append(command)
    samples, tail = [], deque(maxlen=4)
    ret = -1
    before = snapshot(model,goal)
    last_event=None
    for i in range(1, limit*20+1):
        if i%20==1:
            step = (i-1)//20+1
            if step in events:
                xy = adapter.bound_new_point(adapter.to_new_point(events[step]['last_point']))
                point = xyz_to_ecf_position(Vector3d(xy[0],xy[1],0)*10)
                goal = [point.x,point.y,point.z]
                velocity=[0,0,0]
                if estimate_velocity and last_event and last_event[2]==events[step].get('target_id'):
                    velocity=[(goal[k]-last_event[1][k])/(step-last_event[0])for k in range(3)]
                model.SetTargetEcf(UtilsPy.Vector3D(*goal),UtilsPy.Vector3D(*velocity))
                last_event=(step,goal,events[step].get('target_id'))
            for command in motions.get(step,[]):
                if command['method']=='ClearDesiredAccZ':model.ClearDesiredAccZ()
                else:model.SetDesiredAccZ(command['value'])
        previous_state = model.getState()
        ret = model.Update()
        if i%2000==0:
            samples.append(dict(time_s=i*.05,ret=ret,**snapshot(model,goal)))
        # The official wrapper continues only while ret < 0; NaN stops it too.
        if not(ret<0):
            break
    before = snapshot(model,goal,previous_state)
    after = snapshot(model,goal)
    tail.append(dict(time_s=i*.05, ret=ret, before=before, after=after))
    result = dict(map=map_name, unit_id=unit['id'],role=role,
        native_version='final'if native_final else'ultra',
        native_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        thrust=None if native_final else(default_thrust if thrust is None else thrust),
        estimate_target_velocity=estimate_velocity,
        motions_from=str(motions_from)if motions_from else None,
        initial_native_lla=[initial.x,initial.y,initial.z],
        end_seconds=i*.05,ret=ret,original_terminal_step=unit['terminal_step'],
        ret_is_finite=math.isfinite(ret),
        original_final_position=unit['final_position'],
        replay_position_error_m=math.dist(after['public_position'],unit['final_position']),
        final=after,last_updates=list(tail),samples=samples,
        scope=('recorded waypoints with specified motion trace' if motions_from else
               'recorded waypoints, no PPO manoeuvres')+', no blue intervention')
    output.write_text(json.dumps(result,indent=2)+'\n')
    if not quiet:
        print(json.dumps({k:v for k,v in result.items()if k not in ['last_updates','samples']}),flush=True)
    return result


def batch_case(case):
    return replay(*case, quiet=True)


def batch(output, mode='l1164'):
    cases=[]
    for source in sorted((ROOT/'results/j431_all20_seed2_20261126').glob('*/attribution.json')):
        data=json.loads(source.read_text())
        name=source.parent.name
        scene=json.loads((ROOT/'scenarios'/f'{name}.json').read_text())
        mother=next(r['entity']for r in scene['imagineProfile']['entityList'] if r['entity']['entityType']==9400)
        target=[mother['pos'][k]for k in 'xyz']
        missed_ids={o['id']for o in data['objectives']if not o['destroyed']}
        for u in data['units']:
            eligible=(u['role']=='L'and u['terminal_step']==1164) if mode=='l1164' else (
                u['role']=='H'and u['terminal_reason']=='terminated_without_objective_hit'
                and u.get('terminal_target_id')in missed_ids)
            if eligible:
                cases.append((name,u,target,output/f'{name}_{u["id"]}.json'))
    rows=[]
    with ProcessPoolExecutor(max_workers=4)as pool:
        tasks=[pool.submit(batch_case,case)for case in cases]
        for future in as_completed(tasks):
            d=future.result()
            rows.append({k:d[k]for k in ['map','unit_id','end_seconds','ret','original_terminal_step','replay_position_error_m','final']})
            temp=output/'batch_status.json.tmp'
            temp.write_text(json.dumps(dict(status='running',completed=len(rows),total=len(cases)))+'\n')
            temp.replace(output/'batch_status.json')
    summary=dict(status='complete',completed=len(rows),total=len(cases),rows=rows,
        exact_matches=sum(r['replay_position_error_m']<.001 and r['original_terminal_step']-1<=r['end_seconds']<r['original_terminal_step'] for r in rows),
        angle_exits=sum(abs(r['final']['alpha_deg'])>80 or abs(r['final']['beta_deg'])>80 for r in rows))
    (output/'batch_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'batch_status.json').write_text(json.dumps({k:v for k,v in summary.items()if k!='rows'},indent=2)+'\n')
    print({k:v for k,v in summary.items()if k!='rows'},flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--map',default='H07')
    p.add_argument('--ids',nargs='+',type=int)
    p.add_argument('--batch-l1164',action='store_true')
    p.add_argument('--batch-h-misses',action='store_true')
    p.add_argument('--thrust',type=float)
    p.add_argument('--native-final',action='store_true')
    p.add_argument('--estimate-target-velocity',action='store_true')
    p.add_argument('--motions-from',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.batch_l1164:
        return batch(args.out)
    if args.batch_h_misses:
        return batch(args.out,'h_misses')
    if not args.ids:
        p.error('--ids or --batch-l1164 is required')
    source=ROOT/'results/j431_all20_seed2_20261126'/args.map/'attribution.json'
    data=json.loads(source.read_text())
    scene=json.loads((ROOT/'scenarios'/f'{args.map}.json').read_text())
    # Official start_mission selects the first registered mother.
    mother=next(r['entity']for r in scene['imagineProfile']['entityList'] if r['entity']['entityType']==9400)
    target=[mother['pos'][k] for k in 'xyz']
    for unit_id in args.ids:
        unit=next(r for r in data['units']if r['id']==unit_id)
        replay(args.map,unit,target,args.out/f'{args.map}_{unit_id}_thrust{args.thrust}.json',args.thrust,native_final=args.native_final,estimate_velocity=args.estimate_target_velocity,motions_from=args.motions_from)


if __name__=='__main__':
    main()
