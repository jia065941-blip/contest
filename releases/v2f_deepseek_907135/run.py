"""Verify or run the packaged V2F policy with its active DeepSeek experience."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RUNTIME_NAME = 'contest-final-v2f-20261130'
RUNTIME = HERE / 'vendor' / RUNTIME_NAME
FLAGS = {
    'CZ_L_SEARCH_V1_GAP_REPAIR': '1', 'CZ_L_STRIKE_V3': '1',
    'CZ_L_SEARCH_V5': '1', 'CZ_L_SEARCH_V5_JOINT_V431': '1',
    'CZ_L_POST_THRUST_CLASSIFIER_V2': '1', 'CZ_L_SEARCH_COVERAGE_V2B': '1',
    'CZ_L_STRIKE_EFFECTIVE_COMMITMENT_V2C': '1',
    'CZ_L_STRIKE_EFFECTIVE_COMMITMENT_V2D': '1',
    'CZ_L_PHASE_V2E': '1', 'CZ_L_RECYCLE_INEFFECTIVE_V2F': '1',
    'CZ_COMPACT_EVALUATION': '1', 'CZ_FAST_OBSERVATIONS': '1',
    'CZ_SKIP_FORCED_INFERENCE': '1', 'CZ_FAST_TRACK_OBSERVATIONS': '1',
    'CZ_ACTOR_ONLY_INFERENCE': '1',
}


def verify_digest(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Checksum mismatch: {path}')


def prepare():
    manifest = json.loads((HERE / 'manifest.json').read_text())
    archive = HERE / 'runtime.tar.gz'
    verify_digest(archive, manifest['runtime_tar_sha256'])
    if not RUNTIME.exists():
        RUNTIME.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=RUNTIME.parent) as stage:
            with tarfile.open(archive, 'r:gz') as bundle:
                bundle.extractall(stage, filter='data')
            (Path(stage) / RUNTIME_NAME).rename(RUNTIME)
    verify_digest(RUNTIME / 'vendor/cz_release/app/r3/model.pt', manifest['model_pt_sha256'])
    for file, expected in manifest['runtime_optimized_sources'].items():
        verify_digest(RUNTIME / file, expected)
    entry = HERE / manifest['sdk_entry']
    verify_digest(entry.with_name('experience.md'), manifest['experience_md_sha256'])
    verify_digest(HERE / 'reference/matrix_summary.json', manifest['matched_matrix_summary_sha256'])
    return entry


def environment():
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('CZ_', 'LOCAL_AVOID_')) and key != 'DEEPSEEK_MODEL'}
    env.update(FLAGS)
    libraries = [str(RUNTIME), sysconfig.get_config_var('LIBDIR'), env.get('LD_LIBRARY_PATH')]
    env.update(
        PYTHONPATH=os.pathsep.join([str(RUNTIME), str(RUNTIME / '.runtime-deps')]),
        LD_LIBRARY_PATH=os.pathsep.join(path for path in libraries if path),
        CZ_RELEASE=str(RUNTIME / 'vendor/cz_release'), PYTHONHASHSEED='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
    )
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true', help='Check hashes and SDK entry without an API request')
    parser.add_argument('--map', choices=[f'{level}{i:02d}' for level, n in [('E', 6), ('M', 6), ('H', 8)]
                                          for i in range(1, n + 1)])
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.verify and (not args.map or args.output is None):
        parser.error('supply --map and --output for an episode')
    if not args.verify and not os.environ.get('DEEPSEEK_API_KEY', '').strip():
        parser.error('set DEEPSEEK_API_KEY in the environment')
    entry = prepare()
    env = environment()
    if args.verify:
        check = ('import sys; from user_agents.red_checker import check_deployment, check_red_agent; '
                 'check_deployment(sys.argv[1]); check_red_agent(sys.argv[1]); print("V2F SDK entry verified")')
        subprocess.run([sys.executable, '-B', '-c', check, str(entry)], env=env, cwd=RUNTIME, check=True)
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # JSON is accepted by the official YAML loader.
    config = output / 'run.json'
    config.write_text(json.dumps(dict(
        agent=str(entry), scenario=str(RUNTIME / 'scenarios' / f'{args.map}.json'), seed=args.seed,
        blue_mode=str(RUNTIME / 'blue_defense/policies/b0_fixed_ratio_random.py'), render_mode='none',
        output_dir=str(output), logging=dict(enabled=False, state_interval_steps=100,
                                             events=False, actions=False, evaluation=True),
    ), indent=2) + '\n')
    env.update(CZ_MAP=args.map, CZ_OUTPUT_DIR=str(output))
    with TemporaryDirectory(prefix='cz-v2f-native-') as scratch:
        subprocess.run([sys.executable, '-B', str(RUNTIME / 'main.py'), '--config', str(config)],
                       env=env, cwd=scratch, check=True)


if __name__ == '__main__':
    main()
