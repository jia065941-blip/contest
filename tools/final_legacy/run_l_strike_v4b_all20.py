#!/usr/bin/env python3
"""Fresh seed2 V4-B all20 evaluation with target audit and V3 comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import statistics
import time

from run_l_strike_v4b_paired import ROOT, run, save
from run_l_strike_v3_all20 import MAPS, merge_target_audit


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 20:
        parser.error('workers must be 1..20')
    paired = ROOT/'results/l_strike_v4b_dark_paired_seed2_20261121'
    frozen = load(paired/'protocol.json')['source_sha256']
    for name, expected in frozen.items():
        if digest(ROOT/name) != expected:
            raise RuntimeError(f'V4-B source changed since paired evaluation: {name}')
    baseline_path = ROOT/'results/l_strike_v3_all20_seed2_20261120/summary.json'
    baseline = load(baseline_path)
    assert baseline['status'] == 'complete' and len(baseline['rows']) == 20
    references = {}
    for row in baseline['rows']:
        evaluation = load(Path(row['artifact'])/'example_evaluation.json')['score']
        references[row['map']] = dict(score=row['score'],dark_destroyed=row['dark_destroyed'],
            dark_discovered=row['dark_discovered'],
            dark_score=100*row['dark_destroyed']/evaluation['total_objective_weight'])
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    files = list(frozen) + ['tools/run_l_strike_v4b_all20.py','tools/run_l_strike_v3_all20.py',
        'tools/audit_l_search_shadow.py','evaluation/attribution.py','scenarios/cases/reward.py']
    files += [f'scenarios/{m}.json' for m in MAPS]
    hashes = {name:digest(ROOT/name) for name in files}
    snapshot = root/'source_snapshot'
    for name in files:
        dst = snapshot/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT/name).read_bytes())
    save(root/'v3_baseline_summary.json',baseline)
    save(root/'previous_six_map_pairs.json',load(paired/'summary.json'))
    save(root/'protocol.json',dict(version='V4-B',seed=2,maps=list(MAPS),workers=args.workers,
        fresh_runs=20,reused_runs=0,blue='b0_fixed_ratio_random',
        baseline=str(baseline_path),baseline_sha256=digest(baseline_path),source_sha256=hashes,
        metrics=['total score','dark-only score contribution','dark discovered/destroyed',
                 'conversion','recovery assignments','per-target loss cause'],
        limitations=['official object address ordering retained; same seed is not bitwise deterministic',
                     'V3 comparison is historical; V4-A has six-map evidence only']))
    started=time.monotonic()
    rows,failures=[],{}
    pending=list(MAPS)
    def publish():
        save(root/'status.json',dict(status='running' if pending else 'failed' if failures else 'complete',
            completed=len(rows),total=20,pending=pending,failures=failures,
            elapsed_seconds=time.monotonic()-started,updated_at_epoch=time.time()))
        save(root/'partial_results.json',sorted(rows,key=lambda r:MAPS.index(r['map'])))
    def worker(name):
        row=run(root,name,'v4b')
        folder=Path(row['artifact'])
        status=load(folder/'status.json')
        if not status.get('strike_v4b_recovery_active'):
            raise RuntimeError(f'{name}: recovery flag inactive')
        merge_target_audit(folder,name)
        ref=references[name]
        row.update(score=row['total_score'],baseline=ref,
            score_delta=row['total_score']-ref['score'],
            dark_score_delta=row['dark_score']-ref['dark_score'],
            dark_destroy_delta=row['dark_destroyed']-ref['dark_destroyed'])
        save(folder/'result.json',row)
        return row
    publish()
    # Schedule long H maps first to reduce the tail, without changing map protocol.
    order=sorted(MAPS,key=lambda m:(0 if m.startswith('H') else 1,m))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(worker,m):m for m in order}
        for future in as_completed(futures):
            name=futures[future]
            pending.remove(name)
            try:
                rows.append(future.result())
            except Exception as exc:
                failures[name]=repr(exc)
            publish()
    changed=[name for name,h in hashes.items() if digest(ROOT/name)!=h]
    if changed:
        failures['source_changed']=changed
    rows.sort(key=lambda r:MAPS.index(r['map']))
    total=sum(r['dark_total'] for r in rows)
    killed=sum(r['dark_destroyed'] for r in rows)
    found=sum(r['dark_discovered'] for r in rows)
    summary=dict(status='failed' if failures else 'complete',completed_maps=len(rows),
        failures=failures,rows=rows,dark_total=total,dark_destroyed=killed,dark_discovered=found,
        dark_destroy_rate=killed/total if total else None,
        destroyed_per_discovered=killed/found if found else None,
        mean_score=statistics.fmean(r['score'] for r in rows) if rows else None,
        baseline_mean_score=baseline['mean_score'],
        mean_score_delta=statistics.fmean(r['score_delta'] for r in rows) if rows else None,
        mean_dark_score_delta=statistics.fmean(r['dark_score_delta'] for r in rows) if rows else None,
        elapsed_seconds=time.monotonic()-started)
    save(root/'summary.json',summary)
    lines=['# V4-B 全20图评估','',f"完成 {len(rows)}/20；状态：{summary['status']}。",
        f"暗巢摧毁 {killed}/{total}，合法发现 {found}/{total}。",
        f"本次均分 {summary['mean_score']}；V3完整20图均分 {baseline['mean_score']:.4f}。",
        f"已完成配对地图的总均分差 {summary['mean_score_delta']}，暗巢贡献均分差 {summary['mean_dark_score_delta']}。",'',
        '|图|总分 V3→V4-B|暗巢摧毁 V3→V4-B|暗巢贡献分差|恢复派发|',
        '|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['map']}|{r['baseline']['score']:.4f}→{r['score']:.4f}|{r['baseline']['dark_destroyed']}→{r['dark_destroyed']}|{r['dark_score_delta']:+.4f}|{r['recovery_assignments']}|")
    lines += ['', '所有20图均重新运行。V3为历史对照，原生对象地址排序保留；单次分差不等于稳定提升。',
        '每图保留 attribution.json、dark_strike_audit.json、cz_adapter_audit.json 及合法观测轨迹，便于审计。',
        f'失败记录：{failures}']
    (root/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    publish()
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
