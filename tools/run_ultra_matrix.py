"""Frozen J4.3.1 full games with isolated native working dirs and audit outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from l_interception_audit import build_l_interception_audit

ROOT = Path(__file__).resolve().parents[1]
MAPS = [f'{p}{i:02}' for p, n in [('E', 6), ('M', 6), ('H', 8)] for i in range(1, n+1)]
FLAGS = {name: '0' for name in (
    'CZ_L_SEARCH_V1_ACTIVE', 'CZ_L_SEARCH_V1_LANE_GUARD',
    'CZ_L_STRIKE_V4_PRECISION', 'CZ_L_STRIKE_V4B_RECOVERY',
    'CZ_L_SEARCH_V5_JOINT', 'CZ_L_SEARCH_V5_TOPUP_RETRY',
    'CZ_L_SEARCH_V5_JOINT_V2', 'CZ_L_SEARCH_V5_JOINT_V3',
    'CZ_L_SEARCH_V5_JOINT_V4', 'CZ_L_SEARCH_V5_JOINT_V41',
    'CZ_L_SEARCH_V5_JOINT_V42', 'CZ_L_SEARCH_V5_JOINT_V43',
    'CZ_L_PHASE_V2E', 'CZ_L_RECYCLE_INEFFECTIVE_V2F')}
FLAGS.update({name: '1' for name in (
    'CZ_L_SEARCH_SHADOW', 'CZ_L_SEARCH_V1_GAP_REPAIR', 'CZ_L_STRIKE_V3',
    'CZ_L_SEARCH_V5', 'CZ_L_SEARCH_V5_JOINT_V431')})


def save(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text())


def summarize(folder):
    runtime = load(folder/'runtime_status.json')
    assert runtime['status'] == 'complete' and runtime['full_game'], runtime
    for name in ('cz_adapter_audit.json', 'l_search_shadow.jsonl.gz'):
        assert (folder/name).stat().st_size > 0, name
    attribution = load(folder/'attribution.json')
    assert attribution['status'] == 'complete'
    save(folder/'l_interception_audit.json', build_l_interception_audit(attribution))
    by_kind = {}
    for kind in ('mother', 'sentinel', 'dark'):
        rows = [r for r in attribution['objectives'] if r['kind'] == kind]
        by_kind[kind] = dict(total=len(rows),
            discovered=sum(r['discovered_step'] is not None for r in rows),
            destroyed=sum(r['destroyed'] for r in rows),
            missing_weight=sum(r['missing_score_weight'] for r in rows))
    by_role = {}
    for role, type_id in [('H', 21000), ('M', 21001), ('L', 21002)]:
        units = [u for u in attribution['units'] if u['type'] == type_id]
        by_role[role] = dict(total=len(units),
            terminal_reasons=dict(Counter(u['terminal_reason'] for u in units)))
    return dict(score=load(folder/'evaluation.json')['score']['score'],
                steps=runtime['step'], elapsed_seconds=runtime['elapsed_seconds'],
                objectives=by_kind, units=by_role, attribution_summary=attribution['summary'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--maps', nargs='+', choices=MAPS, default=MAPS)
    parser.add_argument('--ultra-flight', action='store_true', help='Enable public-metre L/H flight adaptation')
    parser.add_argument('--frontier', action='store_true',
                        help='Enable calibrated public-opening frontier deployment')
    parser.add_argument('--l-phase-v1', action='store_true',
                        help='Keep J4.3.1 routes and classify L dispatch around step 700')
    parser.add_argument('--l-phase-v2', action='store_true',
                        help='Keep J4.3.1 prior dispatch and softly rank L candidates around step 700')
    parser.add_argument('--l-phase-v2b', action='store_true',
                        help='V2 soft dispatch plus legal 3D swept-coverage gap closure')
    parser.add_argument('--l-phase-v2c', action='store_true',
                        help='V2B coverage plus effective-commitment L strike dispatch')
    parser.add_argument('--l-phase-v2d', action='store_true',
                        help='V2C plus 20-step approach confirmation and corridor debt repair')
    parser.add_argument('--l-phase-v2e', action='store_true',
                        help='V2D plus E/M L deployment-depth compression and component reserve')
    parser.add_argument('--l-phase-v2f', action='store_true',
                        help='V2E plus release of 20-step ineffective L commitments')
    parser.add_argument('--smoke-steps', type=int, default=0,
                        help='Run and audit a capped game before starting full games')
    args = parser.parse_args()
    if sum((args.frontier, args.ultra_flight, args.l_phase_v1, args.l_phase_v2,
            args.l_phase_v2b, args.l_phase_v2c, args.l_phase_v2d,
            args.l_phase_v2e, args.l_phase_v2f)) > 1:
        parser.error('--frontier, --ultra-flight and L-phase variants are mutually exclusive')
    variant = ('j431_l_phase_v2f' if args.l_phase_v2f else
               'j431_l_phase_v2e' if args.l_phase_v2e else
               'j431_l_phase_v2d' if args.l_phase_v2d else
               'j431_l_phase_v2c' if args.l_phase_v2c else
               'j431_l_phase_v2b' if args.l_phase_v2b else
               'j431_l_phase_v2' if args.l_phase_v2 else
               'j431_l_phase_v1' if args.l_phase_v1 else
               'j431_frontier_v1' if args.frontier else
               'j431_ultra_flight_v1' if args.ultra_flight else 'j431')
    FLAGS['CZ_ULTRA_FLIGHT_V1'] = '1' if args.ultra_flight else '0'
    FLAGS['CZ_ULTRA_FRONTIER_V1'] = '1' if args.frontier else '0'
    FLAGS['CZ_L_POST_THRUST_CLASSIFIER_V1'] = '1' if args.l_phase_v1 else '0'
    FLAGS['CZ_L_POST_THRUST_CLASSIFIER_V2'] = '1' if (args.l_phase_v2 or args.l_phase_v2b or args.l_phase_v2c or args.l_phase_v2d or args.l_phase_v2e or args.l_phase_v2f) else '0'
    FLAGS['CZ_L_SEARCH_COVERAGE_V2B'] = '1' if (args.l_phase_v2b or args.l_phase_v2c or args.l_phase_v2d or args.l_phase_v2e or args.l_phase_v2f) else '0'
    FLAGS['CZ_L_STRIKE_EFFECTIVE_COMMITMENT_V2C'] = '1' if (args.l_phase_v2c or args.l_phase_v2d or args.l_phase_v2e or args.l_phase_v2f) else '0'
    FLAGS['CZ_L_STRIKE_EFFECTIVE_COMMITMENT_V2D'] = '1' if (args.l_phase_v2d or args.l_phase_v2e or args.l_phase_v2f) else '0'
    FLAGS['CZ_L_PHASE_V2E'] = '1' if (args.l_phase_v2e or args.l_phase_v2f) else '0'
    FLAGS['CZ_L_RECYCLE_INEFFECTIVE_V2F'] = '1' if args.l_phase_v2f else '0'
    if args.workers < 1 or len(set(args.maps)) != len(args.maps) or args.smoke_steps < 0:
        parser.error('workers must be positive and maps unique')
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    status = dict(status='freezing', seed=args.seed, variant=variant, total=len(args.maps),
                  completed=0, failed=0, started_at_epoch=started, rows=[], active={})
    save(output/'status.json', status)
    frozen = output/'frozen_workspace'
    frozen.mkdir()
    for name in ('envengine', 'scenarios', 'blue_defense', 'user_agents', 'evaluation',
                 'vendor', 'tools', 'tests', '.runtime-deps'):
        shutil.copytree(ROOT/name, frozen/name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'final_legacy'))
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in ('.py', '.so', '.yaml'):
            shutil.copy2(path, frozen/path.name)
    hashes = {str(p.relative_to(frozen)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(frozen.rglob('*')) if p.is_file()}
    contract = load(ROOT/'results/migration/official_contract.json')
    for name, digest in contract['official_hashes'].items():
        assert hashes[name] == digest, name
    save(output/'protocol.json', dict(variant=variant, seed=args.seed, maps=args.maps,
         workers=args.workers, blue_policy='b0_fixed_ratio_random', full_game=True,
         flags=FLAGS, source_root=str(ROOT), execution_root=str(frozen),
         official_archive_sha256=contract['archive_sha256'], frozen_sha256=hashes,
         interpreter=sys.executable, python=sys.version, command=sys.argv,
         engine_address_ordering='official unchanged; same seed need not be deterministic',
         truth_audit_fed_to_policy=False))
    shutil.copy2(ROOT/'results/migration/official_contract.json', output/'official_contract.json')
    if args.frontier:
        shutil.copy2(ROOT/'results/frontier_opening_audit_20261128.json',
                     output/'frontier_opening_audit.json')
        shutil.copy2(ROOT/'results/frontier_calibration_20261128/summary.json',
                     output/'frontier_calibration_summary.json')
    environment = os.environ.copy()
    for key in list(environment):
        if key.startswith(('CZ_', 'LOCAL_AVOID_')):
            del environment[key]
    environment.update(FLAGS)
    environment.update(PYTHONHASHSEED='0', CZ_RELEASE=str(frozen/'vendor/cz_release'),
                       PYTHONPATH=f'{frozen}:{frozen}/.runtime-deps',
                       LD_LIBRARY_PATH=f'{frozen}:'+environment.get('LD_LIBRARY_PATH', ''))

    if args.smoke_steps:
        smoke = output/'smoke'
        smoke.mkdir()
        status['status'] = 'smoke_running'
        save(output/'status.json', status)
        command = [sys.executable, '-B', str(frozen/'tools/run_cz_ultra.py'),
                   '--map', args.maps[0], '--seed', str(args.seed),
                   '--steps', str(args.smoke_steps), '--out', str(smoke)]
        with (smoke/'console.log').open('w') as log:
            process = subprocess.Popen(command, cwd=smoke, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                path = smoke/'runtime_status.json'
                if path.exists():
                    status['smoke'] = load(path)
                status['elapsed_seconds'] = time.time()-started
                save(output/'status.json', status)
                time.sleep(10)
        try:
            assert process.returncode == 0, f'smoke exited {process.returncode}'
            runtime = load(smoke/'runtime_status.json')
            assert runtime['status'] == 'complete' and runtime['step'] >= args.smoke_steps, runtime
            adapter = load(smoke/'cz_adapter_audit.json')
            assert adapter['counts']['translated_rows'] > 0
            if args.ultra_flight:
                assert adapter['ultra_flight']['enabled']
                assert adapter['ultra_flight']['metrics'].get('h_motion_overrides', 0) > 0
                assert (smoke/'ultra_flight.jsonl.gz').stat().st_size > 0
            if args.frontier:
                assert adapter['frontier_plan']['enabled']
                assert adapter['frontier_plan']['reachability_checked_for_all_hm']
                assert not adapter['frontier_plan']['uses_hidden_target_truth']
            if args.l_phase_v1:
                assert adapter['l_post_thrust_classifier']['enabled']
                assert not adapter['frontier_plan']['enabled']
                assert not adapter['ultra_flight']['enabled']
            if args.l_phase_v2:
                assert adapter['l_post_thrust_soft_classifier']['enabled']
                assert adapter['l_post_thrust_soft_classifier']['prior_dispatch_preserved']
                assert not adapter['l_post_thrust_classifier']['enabled']
                assert not adapter['frontier_plan']['enabled']
                assert not adapter['ultra_flight']['enabled']
            if args.l_phase_v2b:
                assert adapter['l_post_thrust_soft_classifier']['enabled']
                assert adapter['l_search_coverage_v2b']['enabled']
                assert adapter['l_search_v1_gap_repair']['conservative_coverage']
                assert adapter['l_search_v1_gap_repair']['powered_deadline_step'] == 700
                assert not adapter['l_post_thrust_classifier']['enabled']
                assert not adapter['frontier_plan']['enabled']
                assert not adapter['ultra_flight']['enabled']
            if args.l_phase_v2c:
                assert adapter['l_post_thrust_soft_classifier']['enabled']
                assert adapter['l_search_coverage_v2b']['enabled']
                assert adapter['l_strike_effective_commitment_v2c']['enabled']
                assert adapter['l_strike_effective_commitment_v2c']['legal_target_track_preserved']
                assert not adapter['l_strike_effective_commitment_v2c']['prior_unit_proposal_used_for_binding']
                assert not adapter['l_strike_effective_commitment_v2c']['prior_unit_binding_preserved']
                assert adapter['l_search_v1_gap_repair']['conservative_coverage']
                assert adapter['l_search_v1_gap_repair']['powered_deadline_step'] == 700
                assert not adapter['l_post_thrust_classifier']['enabled']
                assert not adapter['frontier_plan']['enabled']
                assert not adapter['ultra_flight']['enabled']
            if args.l_phase_v2d:
                assert adapter['l_post_thrust_soft_classifier']['enabled']
                assert adapter['l_search_coverage_v2b']['enabled']
                assert adapter['l_strike_effective_commitment_v2c']['enabled']
                assert adapter['l_strike_effective_commitment_v2d']['enabled']
                assert adapter['l_search_v1_gap_repair']['extraction_corridor_priority']
                groups = adapter['l_strike_v3']['groups']
                assert groups
                assert all(row['approach_confirmation']['enabled'] for row in groups.values())
                assert all(row['post_thrust_followup_gate']['enabled'] for row in groups.values())
                assert not adapter['l_post_thrust_classifier']['enabled']
                assert not adapter['frontier_plan']['enabled']
                assert not adapter['ultra_flight']['enabled']
            if args.l_phase_v2e:
                assert adapter['l_post_thrust_soft_classifier']['enabled']
                assert adapter['l_search_coverage_v2b']['enabled']
                assert adapter['l_strike_effective_commitment_v2c']['enabled']
                assert adapter['l_strike_effective_commitment_v2d']['enabled']
                assert adapter['l_phase_v2e']['enabled']
                assert adapter['l_phase_v2e']['deployment']['enabled']
                assert adapter['l_phase_v2e']['deployment']['resulting_maximum_depth_m'] <= 10000.001
                assert adapter['l_phase_v2e']['component_free_search_reserve'] == 3
                assert adapter['l_phase_v2e']['discovery_capacity_audited']
                assert not adapter['frontier_plan']['enabled']
                assert not adapter['ultra_flight']['enabled']
            if args.l_phase_v2f:
                assert adapter['l_post_thrust_soft_classifier']['enabled']
                assert adapter['l_search_coverage_v2b']['enabled']
                assert adapter['l_strike_effective_commitment_v2c']['enabled']
                assert adapter['l_strike_effective_commitment_v2d']['enabled']
                assert adapter['l_phase_v2e']['enabled']
                assert adapter['l_phase_v2e']['deployment']['enabled']
                assert adapter['l_phase_v2f']['enabled']
                assert adapter['l_phase_v2f']['preserves_dispatch_ledger']
                assert adapter['l_phase_v2f']['preserves_two_hit_debt']
                assert not adapter['frontier_plan']['enabled']
                assert not adapter['ultra_flight']['enabled']
            assert load(smoke/'attribution.json')['status'] == 'complete'
            status['smoke'] = dict(status='passed', runtime=runtime)
        except Exception as error:
            status.update(status='smoke_failed', error=repr(error))
            save(output/'status.json', status)
            return 1

    def run_map(name):
        folder = output/name
        folder.mkdir()
        command = [sys.executable, '-B', str(frozen/'tools/run_cz_ultra.py'),
                   '--map', name, '--seed', str(args.seed), '--out', str(folder)]
        row = dict(map=name, artifact=str(folder), command=command)
        try:
            with (folder/'console.log').open('w') as log:
                result = subprocess.run(command, cwd=folder, env=environment,
                                        stdout=log, stderr=subprocess.STDOUT)
            row['exit_code'] = result.returncode
            if result.returncode:
                raise RuntimeError(f'simulator exited {result.returncode}; see console.log')
            row.update(summarize(folder))
            row['status'] = 'complete'
        except Exception as error:
            row.update(status='failed', error=repr(error))
        save(folder/'result.json', row)
        return row

    status['status'] = 'running'
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_map, name): name for name in args.maps}
        while pending:
            done, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                name = pending.pop(future)
                try:
                    row = future.result()
                except Exception as error:
                    row = dict(map=name, status='failed', error=repr(error))
                status['rows'].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            status['completed'] = sum(r['status']=='complete' for r in status['rows'])
            status['failed'] = sum(r['status']=='failed' for r in status['rows'])
            status['active'] = {}
            for name in pending.values():
                path = output/name/'runtime_status.json'
                if path.exists():
                    status['active'][name] = load(path)
            status['elapsed_seconds'] = time.time()-started
            save(output/'status.json', status)
    status['status'] = 'complete' if status['failed']==0 else 'failed'
    scores = [r['score'] for r in status['rows'] if r['status']=='complete']
    status['mean_score_completed'] = sum(scores)/len(scores) if scores else None
    save(output/'status.json', status)
    save(output/'summary.json', status)
    baseline_path = ROOT/'results/j431_all20_seed2_20261126/summary.json'
    comparisons = []
    if baseline_path.exists():
        baseline = {row['map']: row for row in load(baseline_path)['rows']}
        for row in status['rows']:
            before = baseline.get(row['map'])
            if row['status'] == 'complete' and before:
                comparisons.append(dict(map=row['map'], before=before, after=row,
                    score_change=row['score']-before['score']))
        save(output/'comparison_j431.json', dict(baseline=str(baseline_path),
             baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(), rows=comparisons))
    lines = [f'# Ultra {variant} {len(args.maps)}图评估', '',
             f"seed={args.seed}，完成 {status['completed']}/{status['total']}，失败 {status['failed']}。",
             f"已完成局均分：{status['mean_score_completed']}。", '',
             '| 地图 | 状态 | 得分 | 暗巢发现/总数 | 暗巢摧毁/总数 |',
             '|---|---|---:|---:|---:|']
    for row in sorted(status['rows'], key=lambda r: MAPS.index(r['map'])):
        dark = row.get('objectives', {}).get('dark', {})
        lines.append(f"| {row['map']} | {row['status']} | {row.get('score', '')} | "
                     f"{dark.get('discovered', '')}/{dark.get('total', '')} | "
                     f"{dark.get('destroyed', '')}/{dark.get('total', '')} |")
    lines.extend(['', '逐图 attribution.json 保存发现、派发、毁伤、拦截与终止证据；',
                  'l_search_shadow.jsonl.gz 保存 L 三维轨迹与高度，cz_adapter_audit.json 保存策略执行审计。',
                  '原版对象地址排序保留，同 seed 不保证完全一致；单 seed 不用于证明稳定提升。'])
    if comparisons:
        lines.extend(['', '## 与原 J4.3.1 ultra seed2 比较', '',
                      '| 地图 | 原分数 | 本次分数 | 差值 |', '|---|---:|---:|---:|'])
        for row in sorted(comparisons, key=lambda r: r['map']):
            lines.append(f"| {row['map']} | {row['before']['score']:.4f} | "
                         f"{row['after']['score']:.4f} | {row['score_change']:+.4f} |")
    (output/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    return int(status['status']!='complete')


if __name__ == '__main__':
    raise SystemExit(main())
