"""CZ execution and read-only audit over the unmodified official Simulator.

--steps limits diagnostic execution only; scenario time limits stay untouched.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import load_config
from simulator import Simulator
from evaluation.attribution import AttributionTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)
    parser.add_argument('--map', default='E01')
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/smoke_e01_seed2')
    args = parser.parse_args()
    if args.steps < 0:
        parser.error('--steps must be nonnegative')
    if args.config:
        config = load_config(args.config)
    else:
        config = dict(agent=ROOT/'user_agents/cz_ppo/__init__.py',
                      scenario=ROOT/'scenarios'/f'{args.map}.json',
                      blue_mode=ROOT/'blue_defense/policies/b0_fixed_ratio_random.py',
                      seed=args.seed, render_mode='none', output_dir=args.out.resolve(),
                      logging=dict(enabled=False, state_interval_steps=20,
                                   events=False, actions=False, evaluation=True))
    output = config['output_dir']
    if (output/'runtime_status.json').exists():
        raise FileExistsError(f'Existing run: {output}; use a fresh --out')
    output.mkdir(parents=True, exist_ok=True)
    os.environ['CZ_MAP'] = config['scenario'].stem
    os.environ['CZ_OUTPUT_DIR'] = str(output)
    defaults = {'CZ_L_SEARCH_SHADOW':'1', 'CZ_L_SEARCH_V1_GAP_REPAIR':'1',
                'CZ_L_STRIKE_V3':'1', 'CZ_L_SEARCH_V5':'1',
                'CZ_L_SEARCH_V5_JOINT_V431':'1'}
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    (output/'run_config.json').write_text(json.dumps({
        'config': config, 'environment': {
            k: v for k, v in os.environ.items()
            if k.startswith(('CZ_', 'LOCAL_AVOID_', 'PYTHON', 'OMP_', 'MKL_', 'OPENBLAS_'))
        }, 'argv': sys.argv,
    }, default=str, indent=2)+'\n')
    sim = Simulator(config)
    writer = audit = None
    started = time.monotonic()
    status = dict(status='running', map=config['scenario'].stem, seed=config['seed'],
                  step=0, smoke_limit=args.steps, official_max_steps=None)
    def save_status():
        temporary = output/'runtime_status.json.tmp'
        temporary.write_text(json.dumps(status, indent=2)+'\n')
        temporary.replace(output/'runtime_status.json')
    save_status()
    try:
        sim._logger = sim._create_logger()
        writer = sim._create_writer()
        scenario = sim._initialize()
        status['official_max_steps'] = sim._env.max_steps
        channel = sim._create_evaluation(scenario)
        audit = AttributionTracker(env=sim._env, scenario=scenario, output_dir=output, seed=config['seed'])
        audit.start()
        done = False
        while not done:
            obs, rewards, done, info = sim._step()
            status['step'] = info['step']
            audit.update(info['step'])
            if channel:
                channel.update(info['step'], obs)
            if info['step'] % 25 == 0:
                status['elapsed_seconds'] = time.monotonic()-started
                save_status()
                print(json.dumps(status), flush=True)
            if args.steps and info['step'] >= args.steps:
                break
        reason = info.get('termination_reason', 'environment_done') if done else 'smoke_limit'
        if channel:
            result = channel.build(obs, termination_reason=reason, red_launched=None)
            channel.write(output, result, filename='evaluation.json')
        audit.finish(reason)
        writer.flush()
        status.update(status='complete', termination_reason=reason, full_game=done)
    except BaseException as error:
        status.update(status='failed', error=repr(error))
        if audit:
            audit.abort(error)
        traceback.print_exc()
        raise
    finally:
        try:
            sim._close(writer)
        except BaseException as error:
            status.update(status='failed', error=repr(error))
            raise
        finally:
            status['elapsed_seconds'] = time.monotonic()-started
            save_status()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
