#!/usr/bin/env python3
"""Fresh V4-A/V4-B paired evaluation, judged on dark objectives only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MAPS = ('E03', 'E05', 'M05', 'H01', 'H05', 'H08')


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def run(root, name, version):
    out = root / version / name
    cmd = [sys.executable, '-B', str(ROOT / 'tools/run_l_search_v1_gate.py'),
           '--map', name, '--out', str(out), '--gap-repair', '--strike-conversion',
           '--strike-v4-precision', '--attribution']
    if version == 'v4b':
        cmd.append('--strike-v4b-recovery')
    subprocess.run(cmd, cwd=ROOT, check=True)
    data = json.loads((out / 'attribution.json').read_text())
    score = json.loads((out / 'example_evaluation.json').read_text())['score']
    audit = json.loads((out / 'cz_adapter_audit.json').read_text())
    search = json.loads((out / 'l_search_audit/audit.json').read_text())
    dark = [x for x in data['objectives'] if x['type'] == 9500]
    killed = sum(x['destroyed'] for x in dark)
    discovered = search['legal_dark_tracks']['unique_targets']
    weighted = sum(score['objective_weights'][str(x['id'])] for x in dark if x['destroyed'])
    row = dict(map=name, version=version, dark_destroyed=killed, dark_total=len(dark),
               dark_discovered=discovered, conversion=killed/discovered if discovered else 0,
               dark_score=100*weighted/score['total_objective_weight'],
               total_score=score['score'],
               recovery_assignments=audit['counts'].get('l_strike_v3_recovery_assignments', 0),
               missed=[{k:x.get(k) for k in ('id','final_health','primary_cause','assigned_unit_ids')}
                       for x in dark if not x['destroyed']], artifact=str(out))
    save(out / 'dark_result.json', row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    files = ['user_agents/cz_ppo/policy.py', 'user_agents/cz_ppo/l_search/strike_conversion.py',
             'tools/run_l_search_v1_gate.py', 'tools/run_l_strike_v4b_paired.py']
    hashes = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
    save(root/'protocol.json', dict(maps=MAPS, versions=['v4a','v4b'], seed=2,
        primary_metric='mean dark-only contribution to official score',
        secondary_metrics=['dark destruction','legal discovery','conversion','L dispatch cost'],
        total_score='diagnostic only; public-objective variation does not veto L candidate',
        changes=['retry empty topup', 'fresh post-deadline legal track permits two-L recovery',
                 'no active same-target attacker in component; maximum nine known assignments'],
        limitations=['one fresh run per version and map; native address ordering retained',
                     'component-local caps cannot enforce global caps while disconnected'],
        source_sha256=hashes))
    jobs = [(m,v) for m in MAPS for v in ('v4a','v4b')]
    rows, failures = [], {}
    pending = [f'{v}/{m}' for m,v in jobs]
    def status():
        save(root/'status.json', dict(status='running' if pending else 'failed' if failures else 'complete',
             completed=len(rows),total=len(jobs),pending=pending,failures=failures,
             elapsed_seconds=time.monotonic()-started,updated_at_epoch=time.time()))
        save(root/'partial_results.json', rows)
    status()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run,root,m,v):f'{v}/{m}' for m,v in jobs}
        for future in as_completed(futures):
            key = futures[future]
            pending.remove(key)
            try:
                rows.append(future.result())
            except Exception as exc:
                failures[key] = repr(exc)
            status()
    changed = [p for p,h in hashes.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed:
        failures['source_changed'] = changed
    pairs = []
    for m in MAPS:
        by = {r['version']:r for r in rows if r['map']==m}
        if len(by)==2:
            a,b=by['v4a'],by['v4b']
            pairs.append(dict(map=m,v4a=a,v4b=b,dark_score_delta=b['dark_score']-a['dark_score'],
                              dark_destroy_delta=b['dark_destroyed']-a['dark_destroyed']))
    save(root/'summary.json',dict(status='failed' if failures else 'complete',failures=failures,
         completed_pairs=len(pairs),pairs=pairs,
         mean_dark_score_delta=sum(p['dark_score_delta'] for p in pairs)/len(pairs) if pairs else None))
    lines=['# V4-B 暗巢补派闭环配对评估','',
           '主指标为暗巢对正式得分的贡献；公共目标分数仅留作诊断。', '',
           '|图|暗巢摧毁 A→B|暗巢分数 A→B|B 恢复派发数|','|---|---:|---:|---:|']
    for p in pairs:
        a,b=p['v4a'],p['v4b']
        lines.append(f"|{p['map']}|{a['dark_destroyed']}→{b['dark_destroyed']}|{a['dark_score']:.4f}→{b['dark_score']:.4f}|{b['recovery_assignments']}|")
    lines += ['', '每图每版本新跑一次；原生地址排序仍保留，单次差异需结合机制日志和复验判断。',
              f'失败记录：{failures}']
    (root/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    status()
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
