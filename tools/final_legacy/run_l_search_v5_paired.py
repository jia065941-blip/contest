#!/usr/bin/env python3
"""Fresh V3/V5-S paired evaluation on the eight V3 discovery-failure maps."""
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

ROOT=Path(__file__).resolve().parents[1]
MAPS=('E05','M02','M03','H02','H03','H05','H07','H08')


def load(path):
    return json.loads(path.read_text())


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def run(root,m,variant):
    folder=root/variant/m
    command=[sys.executable,'-B',str(ROOT/'tools/run_l_search_v1_gate.py'),
        '--map',m,'--out',str(folder),'--gap-repair','--strike-conversion','--attribution']
    if variant=='v5s':
        command.append('--search-v5')
    subprocess.run(command,cwd=ROOT,check=True)
    status=load(folder/'status.json')
    if status.get('search_v5_active') != (variant=='v5s') or status.get('strike_v4_precision_active') or status.get('strike_v4b_recovery_active'):
        raise RuntimeError('Unexpected policy flags')
    audit=merge_target_audit(folder,m)
    targets=audit['dark_targets']
    adapter=load(folder/'cz_adapter_audit.json')
    score=load(folder/'example_evaluation.json')['score']
    killed=sum(t['destroyed'] for t in targets)
    discovered=[t for t in targets if t['legal_l_discovered']]
    row=dict(map=m,variant=variant,score=score['score'],dark_total=len(targets),
        dark_destroyed=killed,dark_discovered=len(discovered),
        dark_score=100*killed/score['total_objective_weight'],
        conversion=killed/len(discovered) if discovered else 0,
        latest_discovery=max((t['legal_l_first_seen_step'] for t in discovered),default=None),
        discoveries_after_1500=sum(t['legal_l_first_seen_step']>1500 for t in discovered),
        undiscovered=[t['target_id'] for t in targets if not t['legal_l_discovered']],
        missed_causes=dict(Counter(t['primary_cause'] for t in targets if not t['destroyed'])),
        search_metrics=adapter['l_search_v1_gap_repair']['metrics'],
        first_component_capacity=adapter.get('l_search_v5',{}).get('discovery_capacity',[]),
        artifact=str(folder))
    save(folder/'result.json',row)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    root=args.out.resolve(); root.mkdir(parents=True,exist_ok=False)
    files=['user_agents/cz_ppo/policy.py','user_agents/cz_ppo/l_search/gap_repair.py',
        'user_agents/cz_ppo/l_search/lane_guard.py','user_agents/cz_ppo/l_search/rolling_coverage.py',
        'user_agents/cz_ppo/l_search/strike_conversion.py','tools/run_l_search_v1_gate.py',
        'tools/run_l_search_v5_paired.py','tools/run_l_strike_v3_all20.py','tools/audit_l_search_shadow.py',
        'evaluation/attribution.py','scenarios/cases/reward.py']+[f'scenarios/{m}.json' for m in MAPS]
    hashes={}
    for name in files:
        data=(ROOT/name).read_bytes(); hashes[name]=hashlib.sha256(data).hexdigest()
        dst=root/'source_snapshot'/name; dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes(data)
    save(root/'protocol.json',dict(maps=MAPS,seed=2,variants=['v3','v5s'],fresh_runs=16,
        workers=args.workers,source_sha256=hashes,
        changes=['conservative full-cell coverage including partial boundary cells',
                 'rolling short scan leases; component-local coverage and reservations',
                 'protect a searching L per unfinished route lane; release near final waypoint',
                 'record nominal reachable attack capacity on first component receipt'],
        frozen=['initial plans','satellite','H/M','PPO actions','V3 strike','native address ordering'],
        limitations=['route completion is not a proof of whole-lane coverage',
                     'one run per variant/map; no 100% discovery claim before evaluation',
                     'discovery capacity uses straight-line ETA and is not a turn-feasibility guarantee']))
    jobs=[(m,v) for m in sorted(MAPS,key=lambda m:(not m.startswith('H'),m)) for v in ('v3','v5s')]
    pending=[f'{v}/{m}' for m,v in jobs]; rows=[]; errors={}; start=time.monotonic()
    def publish():
        save(root/'status.json',dict(status='running' if pending else 'failed' if errors else 'complete',
            completed=len(rows),total=len(jobs),pending=pending,failures=errors,
            elapsed_seconds=time.monotonic()-start,updated_at_epoch=time.time()))
        save(root/'partial_results.json',rows)
    publish()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run,root,m,v):f'{v}/{m}' for m,v in jobs}
        for future in as_completed(futures):
            key=futures[future]; pending.remove(key)
            try: rows.append(future.result())
            except Exception as exc: errors[key]=repr(exc)
            publish()
    changed=[n for n,h in hashes.items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    if changed: errors['source_changed']=changed
    pairs=[]
    for m in MAPS:
        by={r['variant']:r for r in rows if r['map']==m}
        if len(by)==2: pairs.append(dict(map=m,**by))
    aggregates={v:dict(dark_total=sum(p[v]['dark_total'] for p in pairs),
        discovered=sum(p[v]['dark_discovered'] for p in pairs),
        destroyed=sum(p[v]['dark_destroyed'] for p in pairs),
        mean_dark_score=sum(p[v]['dark_score'] for p in pairs)/len(pairs) if pairs else None)
        for v in ('v3','v5s')}
    save(root/'summary.json',dict(status='failed' if errors else 'complete',failures=errors,
         completed_pairs=len(pairs),aggregates=aggregates,pairs=pairs))
    lines=['# V5-S 搜索覆盖配对评估','',f'完成配对 {len(pairs)}/8。',
        '|图|发现 V3→V5-S|摧毁 V3→V5-S|暗巢贡献分 V3→V5-S|', '|---|---:|---:|---:|']
    for p in pairs:
        a,b=p['v3'],p['v5s']
        lines.append(f"|{p['map']}|{a['dark_discovered']}→{b['dark_discovered']}|{a['dark_destroyed']}→{b['dark_destroyed']}|{a['dark_score']:.4f}→{b['dark_score']:.4f}|")
    lines+=['',f'汇总：{aggregates}',f'失败记录：{errors}',
        '本轮仅验证搜索改进；攻击进度超时补派尚未加入。8图单次配对不证明全20图或跨运行的100%发现。']
    (root/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    publish()
    return int(bool(errors))


if __name__=='__main__':
    raise SystemExit(main())
