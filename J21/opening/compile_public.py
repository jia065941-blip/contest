"""New public opening -> frozen old task ABI; no changes to later skill logic."""
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
NEW=HERE
spec=importlib.util.spec_from_file_location('new_opening_compiler',NEW/'planner.py')
planner=importlib.util.module_from_spec(spec);spec.loader.exec_module(planner)
KIND={21000:'H',21001:'M',21002:'L'}


def convert(plan,adapter):
    out=copy.deepcopy(plan)
    refs={t['ref']:f'T{i:03d}' for i,t in enumerate(out['public_targets'],1)}
    for t in out['public_targets']:
        t['ref']=refs[t['ref']];t['position']=adapter.to_old_point(t['position'])
    for u in out['units']:
        u['deployment']=adapter.to_old_point(u['deployment'])
        task=u['task']
        if 'target_ref' in task:task['target_ref']=refs[task['target_ref']]
        if 'waypoints' in task:task['waypoints']=[adapter.to_old_point([*p,0])[:2] for p in task['waypoints']]
    return out,refs


def _compile_from_deployment(observation,adapter):
    client=FrozenActualClient()
    result=choose(observation,client=client,audit_dir=HERE/'unused_cache_only')
    choice=result['choice']
    native=planner.compile_plan({'deployment_observation':observation},choice)
    plan,refs=convert(native,adapter)
    unit_ids={}
    for typ,role in KIND.items():
        ids=sorted(int(k) for k,v in observation['entities'].items() if int(v['type'])==typ)
        keys=sorted(u['unit_key'] for u in plan['units'] if u['role']==role)
        assert len(ids)==len(keys)
        unit_ids.update(zip(keys,ids))
    target_ids={new:int(old) for old,new in refs.items()}
    entities={target_ids[t['ref']]:dict(position=dict(zip(('lon','lat','alt'),t['position'])),
        type=t['type'],health=t['initial_health']) for t in plan['public_targets']}
    compiled=dict(plan=plan,unit_ids=unit_ids,target_ids=target_ids,candidate_id=choice,
        native_opening_plan=native,selector_evidence=client.evidence,
        legacy_initial_observation={'entities':entities})
    deployment={unit_ids[u['unit_key']]:tuple(round(v,6) for v in u['deployment'][:2]) for u in native['units']}
    polygon=[adapter.to_old_point([*p,3000])[:2] for p in observation['coordinates']]
    return compiled,deployment,polygon


def finalize(compiled,map_area,adapter):
    out=copy.deepcopy(compiled)
    native=planner.finalize_plan(compiled['native_opening_plan'],map_area)
    assert [u['deployment'] for u in native['units']]==[u['deployment'] for u in compiled['native_opening_plan']['units']]
    out['native_opening_plan']=native
    out['plan'],refs=convert(native,adapter)
    assert out['target_ids']=={new:int(old) for old,new in refs.items()}
    return out
