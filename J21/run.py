"""Offline J21 replay. Use a new process for each simulator root."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
MAPS = [f'{tier}{i:02}' for tier, n in [('E',6),('M',6),('H',8)] for i in range(1,n+1)]


def environment():
    env = {k:v for k,v in os.environ.items() if not k.startswith(('CZ_', 'LOCAL_AVOID_', 'DEEPSEEK_'))}
    env.update(json.loads((ROOT/'flags.json').read_text()))
    env.update(PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT),
               LD_LIBRARY_PATH=f'{sys.base_prefix}/lib:{ROOT}', CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='262144')
    return env


def verify():
    from envengine.agent_manager import AgentManager
    from envengine.sdk.base_struct.scenarios import load_scenario
    from envengine.environment.training_env import TrainingEnv
    from user_agents.red_checker import check_deployment,check_red_agent
    from blue_defense.blue_checker import check_blue_policy
    import agent
    from user_agents.cz_ppo.policy import Motion,StrategicOverlay
    check_blue_policy(ROOT/'blue_defense/policies/b0_fixed_ratio_random.py')
    check_deployment(ROOT/'agent.py')
    check_red_agent(ROOT/'agent.py')
    Motion(3000)
    StrategicOverlay()
    expected=json.loads((ROOT/'reference/openings.json').read_text())
    for name in MAPS:
        scene=load_scenario(ROOT/'scenarios'/f'{name}.json')
        entities=tuple(SimpleNamespace(entity_ext=e) for e in scene.profile.imagineProfile.entityList)
        engine=SimpleNamespace(current_step=0,simulator_factory=SimpleNamespace(get_all_simulators=lambda:entities))
        manager=AgentManager(engine,scene)
        manager._episode_started=True
        for seed in range(1,6):
            client=agent.ReplayClient()
            ans=agent.selector.choose(manager.get_deployment_observation(seed=seed),client=client)
            if dict(choice=ans['choice'],request_sha256=client.request_sha256)!=expected[f'seed{seed}_{name}']:
                raise ValueError(f'Opening mismatch {name} {seed}')
    with (ROOT/'reference/scores.csv').open(encoding='utf-8-sig') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=100 or len({(r["map"],r["seed"]) for r in rows})!=100:
        raise ValueError('Incomplete reference table')
    print('J21 SDK, PPO and 100 frozen selections OK. Historical mean %.6f' % mean(float(r['J21']) for r in rows))


def play(name,seed,out):
    import random
    import numpy as np
    import torch
    from simulator import Simulator
    from user_agents.cz_ppo.policy import UltraFlight
    UltraFlight.record=lambda *a,**kw:None
    os.environ.update(CZ_MAP=name,CZ_OUTPUT_DIR=str(out),CZ_RSI_CASE=str(out))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sim=Simulator(dict(agent=ROOT/'agent.py',scenario=ROOT/'scenarios'/f'{name}.json',
        seed=seed,blue_mode=ROOT/'blue_defense/policies/b0_fixed_ratio_random.py',
        render_mode='none',output_dir=out,logging=dict(enabled=False,state_interval_steps=100,
        events=False,actions=False,evaluation=True)))
    result=sim.run()
    score=float(result['score']['score'])
    (out/'score.json').write_text(json.dumps(dict(map=name,seed=seed,score=score)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--map',choices=MAPS,default='H07')
    parser.add_argument('--seed',type=int,choices=range(1,6),default=2)
    parser.add_argument('--out',type=Path,default=ROOT/'runs')
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--check',action='store_true')
    action.add_argument('--all',action='store_true')
    action.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    out=args.out.resolve()
    if args.worker:
        play(args.map,args.seed,out)
    elif args.check:
        if os.environ.get('J21_CHECK_CHILD')=='1':
            verify()
        else:
            subprocess.run([sys.executable,'-B',__file__,'--check'],cwd=ROOT,
                           env=dict(environment(),J21_CHECK_CHILD='1'),check=True)
    else:
        jobs=[(m,s) for s in range(1,6) for m in MAPS] if args.all else [(args.map,args.seed)]
        scores=[]
        for m,s in jobs:
            folder=out/f'seed{s}_{m}'
            folder.mkdir(parents=True,exist_ok=False)
            subprocess.run([sys.executable,'-B',str(ROOT/'run.py'),'--worker','--map',m,'--seed',str(s),
                            '--out',str(folder)],env=environment(),cwd=folder,check=True)
            scores.append(json.loads((folder/'score.json').read_text())['score'])
            print(m,s,scores[-1],flush=True)
        print('Mean %.6f'%mean(scores))
