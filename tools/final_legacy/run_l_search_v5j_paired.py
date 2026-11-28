#!/usr/bin/env python3
"""Fresh V5-S/V5-J paired gate on the eight discovery-failure maps."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from run_l_strike_v3_all20 import merge_target_audit

ROOT = Path(__file__).resolve().parents[1]
MAPS = ('E05', 'M02', 'M03', 'H02', 'H03', 'H05', 'H07', 'H08')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def run(root, map_name, variant):
    folder = root / variant / map_name
    command = [sys.executable, '-B', str(ROOT / 'tools/run_l_search_v1_gate.py'),
        '--map', map_name, '--out', str(folder), '--gap-repair',
        '--strike-conversion', '--attribution', '--search-v5']
    if variant == 'v5j':
        command.append('--search-v5-joint')
    subprocess.run(command, cwd=ROOT, check=True)
    status = load(folder / 'status.json')
    expected_joint = variant == 'v5j'
    if (not status.get('search_v5_active')
        or status.get('search_v5_joint_active') != expected_joint
        or status.get('strike_v4_precision_active')
        or status.get('strike_v4b_recovery_active')):
        raise RuntimeError(f'{map_name}/{variant}: unexpected policy flags')
    target_audit = merge_target_audit(folder, map_name)
    targets = target_audit['dark_targets']
    adapter = load(folder / 'cz_adapter_audit.json')
    score = load(folder / 'example_evaluation.json')['score']
    discovered = [target for target in targets if target['legal_l_discovered']]
    destroyed = [target for target in targets if target['destroyed']]
    strike = adapter['l_strike_v3']
    keeper_borrows = sum(
        event.get('borrowed_search_keeper', False)
        for event in strike.get('events', [])
    )
    row = {
        'map': map_name,
        'variant': variant,
        'dark_total': len(targets),
        'dark_discovered': len(discovered),
        'dark_destroyed': len(destroyed),
        'conversion': len(destroyed) / len(discovered) if discovered else 0.0,
        'dark_score': 100.0 * len(destroyed) / score['total_objective_weight'],
        'total_score': score['score'],
        'undiscovered': [target['target_id'] for target in targets if not target['legal_l_discovered']],
        'not_dispatched': [
            target['target_id'] for target in targets
            if target['primary_cause'] == 'discovered_but_not_dispatched'
        ],
        'missed_causes': dict(Counter(
            target['primary_cause'] for target in targets if not target['destroyed']
        )),
        'keeper_borrows': keeper_borrows,
        'primary_assignments': adapter['counts'].get('l_strike_v3_primary_assignments', 0),
        'topup_assignments': adapter['counts'].get('l_strike_v3_topup_assignments', 0),
        'search_metrics': adapter['l_search_v1_gap_repair']['metrics'],
        'lane_metrics': adapter['l_search_v1_lane_guard']['metrics'],
        'artifact': str(folder),
    }
    save(folder / 'result.json', row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    files = [
        'user_agents/cz_ppo/policy.py',
        'user_agents/cz_ppo/l_search/rolling_coverage.py',
        'user_agents/cz_ppo/l_search/gap_repair.py',
        'user_agents/cz_ppo/l_search/lane_guard.py',
        'user_agents/cz_ppo/l_search/strike_conversion.py',
        'tools/run_l_search_v1_gate.py',
        'tools/run_l_search_v5j_paired.py',
        'tools/run_l_strike_v3_all20.py',
        'tools/audit_l_search_shadow.py',
        'evaluation/attribution.py',
        'scenarios/cases/reward.py',
    ] + [f'scenarios/{name}.json' for name in MAPS]
    hashes = {}
    for name in files:
        content = (ROOT / name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        snapshot = root / 'source_snapshot' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(content)
    save(root / 'protocol.json', {
        'maps': list(MAPS),
        'seed': 2,
        'variants': ['v5s', 'v5j'],
        'fresh_runs': 16,
        'workers': args.workers,
        'v5j_changes': [
            'active rolling-coverage leases remain hard protected',
            'lane keeper may be borrowed only with an immediate same-lane replacement',
            'at most three keeper borrows per component decision',
            'an empty topup attempt does not consume the one topup opportunity',
        ],
        'frozen': ['V5 search tiles and routes', 'V3 primary/topup sizes',
            'initial plans', 'satellite', 'H/M', 'PPO', 'native address ordering'],
        'promotion_gates': {
            'discovered': 'V5-J >= fresh V5-S',
            'destroyed': 'V5-J > fresh V5-S',
            'not_dispatched': 'V5-J < fresh V5-S',
        },
        'limitations': [
            'one run per variant and map',
            'same seed is not bitwise deterministic with native address ordering',
            'same-lane replacement preserves a search role, not guaranteed identical trajectory',
        ],
        'source_sha256': hashes,
    })
    jobs = [(name, variant) for name in sorted(MAPS, key=lambda x: (not x.startswith('H'), x))
            for variant in ('v5s', 'v5j')]
    pending = [f'{variant}/{name}' for name, variant in jobs]
    rows, failures = [], {}
    started = time.monotonic()

    def publish():
        save(root / 'status.json', {
            'status': 'running' if pending else 'failed' if failures else 'complete',
            'completed': len(rows), 'total': len(jobs), 'pending': pending,
            'failures': failures, 'elapsed_seconds': time.monotonic() - started,
            'updated_at_epoch': time.time(),
        })
        save(root / 'partial_results.json', rows)

    publish()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, root, name, variant): f'{variant}/{name}'
                   for name, variant in jobs}
        for future in as_completed(futures):
            key = futures[future]
            pending.remove(key)
            try:
                rows.append(future.result())
            except Exception as error:
                failures[key] = repr(error)
            publish()
    changed = [name for name, expected in hashes.items()
               if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected]
    if changed:
        failures['source_changed'] = changed
    pairs = []
    for name in MAPS:
        by_variant = {row['variant']: row for row in rows if row['map'] == name}
        if len(by_variant) == 2:
            pairs.append({'map': name, **by_variant})
    aggregates = {
        variant: {
            'dark_total': sum(pair[variant]['dark_total'] for pair in pairs),
            'discovered': sum(pair[variant]['dark_discovered'] for pair in pairs),
            'destroyed': sum(pair[variant]['dark_destroyed'] for pair in pairs),
            'not_dispatched': sum(len(pair[variant]['not_dispatched']) for pair in pairs),
            'keeper_borrows': sum(pair[variant]['keeper_borrows'] for pair in pairs),
            'mean_dark_score': (
                sum(pair[variant]['dark_score'] for pair in pairs) / len(pairs)
                if pairs else None
            ),
        }
        for variant in ('v5s', 'v5j')
    }
    summary = {'status': 'failed' if failures else 'complete', 'failures': failures,
        'completed_pairs': len(pairs), 'aggregates': aggregates, 'pairs': pairs}
    save(root / 'summary.json', summary)
    lines = ['# V5-J 搜索与打击交接配对评估', '', f'完成配对 {len(pairs)}/8。', '',
        '|图|发现 V5-S→V5-J|摧毁 V5-S→V5-J|未派发 V5-S→V5-J|借用守卫|',
        '|---|---:|---:|---:|---:|']
    for pair in pairs:
        old, new = pair['v5s'], pair['v5j']
        lines.append(f"|{pair['map']}|{old['dark_discovered']}→{new['dark_discovered']}|"
            f"{old['dark_destroyed']}→{new['dark_destroyed']}|"
            f"{len(old['not_dispatched'])}→{len(new['not_dispatched'])}|{new['keeper_borrows']}|")
    lines += ['', f'汇总：{aggregates}', f'失败记录：{failures}',
        '所有对照均为新鲜运行；原生地址排序仍保留。']
    (root / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    publish()
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
