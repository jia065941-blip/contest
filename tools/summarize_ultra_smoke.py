"""Check native smoke completion and emit a compact migration evidence report."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = []
for folder, expected, counts in [('smoke_e01_seed2',600,{'H':15,'M':24,'L':65}),
                                 ('smoke_m01_seed2',5,{'H':24,'M':37,'L':98}),
                                 ('smoke_h01_seed2_r2',5,{'H':40,'M':66,'L':164})]:
    path = ROOT/'results'/folder
    status = json.loads((path/'runtime_status.json').read_text())
    assert status['status']=='complete' and status['step']==expected, status
    assert status['official_max_steps']==3000 and status['termination_reason']=='smoke_limit'
    audit = json.loads((path/'cz_adapter_audit.json').read_text())
    assert all(audit['motion_calls'].get(k,0)>0 for k in counts)
    if expected==5:
        assert audit['motion_calls']=={k:v*5 for k,v in counts.items()}
    assert audit['model_sha256']=='2338b69fd5bb39c617d5a3fbee7c6c68e96cfe7c75faaf4dac70ade1f6358140'
    assert (path/'attribution.json').is_file() and (path/'l_search_shadow.jsonl.gz').is_file()
    evaluation = json.loads((path/'evaluation.json').read_text())
    rows.append(dict(map=status['map'], steps=expected, inventory=counts,
                     elapsed_seconds=status['elapsed_seconds'], motion_calls=audit['motion_calls'],
                     motion_nonzero=audit['motion_nonzero'], motion_audit=audit['motion_audit'],
                     action_rows=audit['counts']['translated_rows'],
                     partial_score=evaluation['score']['score'], full_game=False,
                     artifact=str(path.relative_to(ROOT))))
report = dict(status='passed', smoke_only=True, rows=rows,
              tests=json.loads((ROOT/'results/migration/adapter_tests.json').read_text()))
(ROOT/'results/migration/smoke_summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
