"""Build anonymous development evidence without running simulators or models."""
import csv
import hashlib
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from features import FEATURES, PAIR_FEATURES, VERSION, project, PLAN_IDS, static_summary

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICY = ROOT/'transfers/pku_initial_legacyframe_astra_20261122_sdkreset_r1'
S1 = ROOT/'results/launch20/pku_initial_legacyframe_eval240_seed1_20261122/native_r1'
S5 = ROOT/'results/launch20/pku_initial_legacyframe_eval960_seed2to5_20261122/native_v1'
OUT = HERE/'prepared'
PLANS = [f'A{i:02}' for i in range(12)]

def read(path): return json.loads(Path(path).read_text())
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')

def verify_policy():
    manifest = read(POLICY/'frozen_policy_manifest.json')
    for name, sha in manifest['policy_sha256'].items():
        if digest(POLICY/name) != sha: raise ValueError(f'Frozen policy changed: {name}')
    if digest(ROOT/manifest['checkpoint']['path']) != manifest['checkpoint']['sha256']:
        raise ValueError('Frozen V13 checkpoint changed')
    return manifest

def signature(targets, counts):
    return (tuple(sorted((int(t['type']), float(t['health']),
                         round(float(t['pos']['x']), 5), round(float(t['pos']['y']), 5))
                        for t in targets)), tuple(sorted(counts.items())))

def load_scores():
    rows = list(csv.DictReader((S5/'all_seed_scores.csv').open()))
    scores = {(int(r['seed']),r['map'],r['candidate']):float(r['score']) for r in rows}
    maps = sorted({r['map'] for r in rows})
    expected = {(s,m,c) for s in range(1,6) for m in maps for c in PLANS}
    if len(maps)!=20 or len(rows)!=1200 or set(scores)!=expected:
        raise ValueError('Incomplete/duplicate five-seed evidence')
    raw = read(S1/'results.json')+read(S5/'results.json')
    if len(raw)!=1200: raise ValueError('Unexpected raw result count')
    for r in raw:
        k=(int(r['seed']),r['map'],r['candidate'])
        if r['status']!='complete' or abs(scores[k]-r['evaluation']['score']['score'])>1e-9:
            raise ValueError(f'Raw score mismatch: {k}')
    if len({(r['seed'],r['map'],r['candidate']) for r in raw})!=1200:
        raise ValueError('Duplicate raw result')
    return scores,maps

def prepare():
    manifest=verify_policy(); scores,maps=load_scores()
    cases=read(POLICY/'generation_input/context_public.json')['cases']
    lookup={}
    for case in cases:
        obs=case['deployment_observation']
        sig=signature(obs['public_targets'].values(),Counter(int(e['type']) for e in obs['entities'].values()))
        if sig in lookup: raise ValueError('Ambiguous evaluator join')
        lookup[sig]=obs
    observations={}; features={}
    for m in maps:
        plan=read(S1/f'seed1_A00_{m}/public_plan.json')
        ts=[{'type':t['type'],'health':t['initial_health'],
             'pos':dict(zip(('x','y'),t['position'][:2]))} for t in plan['public_targets']]
        types={'H':21000,'M':21001,'L':21002}
        sig=signature(ts,Counter(types[u['role']] for u in plan['units']))
        observations[m]=lookup[sig]
    from concurrent.futures import ProcessPoolExecutor
    jobs=[(m,c) for m in maps for c in PLAN_IDS]
    static={m:{} for m in maps}
    # Include the coordinating parent in the host's 64-process allowance.
    with ProcessPoolExecutor(max_workers=min(63,len(jobs))) as pool:
        values=pool.map(static_summary,[(observations[m],c) for m,c in jobs])
        for (m,c),value in zip(jobs,values):static[m][c]=value
    features={m:project(observations[m],static[m]) for m in maps}
    save(OUT/'static_estimates_evaluator_only.json',static)
    means={(m,c):st.mean(scores[s,m,c] for s in range(1,6)) for m in maps for c in PLANS}
    best_fixed=max(PLANS,key=lambda c:st.mean(means[m,c] for m in maps))
    def stats(members):
        result={}
        for c in PLANS:
            vals=[means[m,c] for m in members]
            deltas=[means[m,c]-means[m,best_fixed] for m in members]
            result[c]={'mean':round(st.mean(vals),6),
                'between_map_sd':round(st.stdev(vals),6) if len(vals)>1 else None,
                'mean_within_map_seed_sd':round(st.mean(st.stdev(scores[s,m,c] for s in range(1,6)) for m in members),6),
                'delta_vs_fixed':round(st.mean(deltas),6),
                'better_tie_worse_vs_fixed':[sum(d>1e-8 for d in deltas),sum(abs(d)<=1e-8 for d in deltas),sum(d< -1e-8 for d in deltas)],
                'worst_delta_vs_fixed':round(min(deltas),6)}
        return result
    groups=[]
    for keys in [(k,) for k in FEATURES]+PAIR_FEATURES:
        partitions=defaultdict(list)
        for m in maps: partitions[tuple(features[m][k] for k in keys)].append(m)
        for values,members in sorted(partitions.items()):
            if len(members)<3: continue
            groups.append({'group':f'G{len(groups)+1:03}', 'when':dict(zip(keys,values)),
                           'independent_maps':len(members),'games_per_candidate':len(members)*5,
                           'plans':stats(members)})
    candidates=read(POLICY/'candidates.json')['candidates']
    catalog=[{k:c[k] for k in ('id','name','score_mechanism','parameters','arrival_coordination',
                              'satellite_policy','search_and_hidden_targets')} for c in candidates]
    rules={
      'score':'100 * destroyed objective weight / total objective weight; partial damage scores zero; mother/sentry/dark weights 5/2/1; hidden total unavailable online',
      'damage':'H=15 and M=5 against public mother/sentry; L=1 against dark; dark initial HP=2; read public initial HP from observation',
      'satellite':'80 steps, damage x1.2; inventory/active state unavailable at deployment; satellite and H cannot detect dark targets',
      'pincer':'current H/M hit x1.2 if prior same-target hit <=20 steps and velocity angle >30deg; first hit unboosted; no old 120s decay rule; geometry does not guarantee actual bonus',
      'deployment':'common legal XY polygon; all launch together; no speed/altitude/ground-wait command; full map_area unavailable before deployment',
      'detection':'H 10km public targets, L 3km dark targets; M has no active detection; moving public targets require legal position updates',
      'retained_execution':'frozen V13 + mission_v12 + prior_t03_make and existing task executor; choose one A00-A11 only',
      'uncertainty':'five seeds share each map; twenty independent map tasks, not 1200 independent tasks; scheduler address order can differ across runs; no causal attribution'}
    evidence={'scope':'all 20 maps are development; 1200 completed independent games; no heldout estimate',
      'feature_version':VERSION,'feature_bins':FEATURES,'units':'geometry metres converted to km; delays seconds',
      'rules':rules,'candidates':catalog,'reference_fixed_plan':best_fixed,
      'overall':stats(maps),'groups':groups,
      'limitations':['Overlapping groups are not independent evidence; never add their gains.',
        'Every group has at least three maps. Do not invent unsupported intersections or exact-map rules.',
        'Static design parameters and nominal ETA are assumptions, not measured hit probabilities.',
        'Outcomes are feedback only; current selection receives no map/seed/ID/score or hidden state.']}
    support={g['group']:{m for m in maps if all(features[m][k]==v for k,v in g['when'].items())} for g in groups}
    relations=[]
    for i,g in enumerate(groups):
        for h in groups[i+1:]:
            a,b=support[g['group']],support[h['group']]
            if a==b:relations.append({'groups':[g['group'],h['group']],'relation':'identical_historical_support'})
            elif a<b:relations.append({'specific':g['group'],'broader':h['group'],'relation':'historical_subset'})
            elif b<a:relations.append({'specific':h['group'],'broader':g['group'],'relation':'historical_subset'})
    evidence['support_structure']={'relations':relations,'caution':'Historical memberships only, not logical equivalence or independent votes.'}
    evidence['static_feature_semantics']='Canonical static compilation of six unchanged plans using public deployment information only; no simulation or future results. Target/unit IDs removed and XY translated to polygon center before dry planning. Plan features are budget/nominal ETA hypotheses, not observed damage or hidden search outcomes. 80s is satellite duration; 20/50km are communication/geometry scales; fraction bins fixed before score grouping.'
    evidence['group_reference_warning']='All group IDs have been rebuilt for the new feature schema. Do not reuse an old G-number meaning.'
    save(OUT/'author_evidence.json',evidence)
    # This join is evaluator-only and must never enter model messages.
    save(OUT/'evaluator_only.json',{'features_by_map':features,
        'mean_scores':{m:{c:means[m,c] for c in PLANS} for m in maps},
        'seed_scores':{m:{c:[scores[s,m,c] for s in range(1,6)] for c in PLANS} for m in maps}})
    save(OUT/'protocol.json',{'status':'prepared_awaiting_actual_DeepSeek_calls','native_games_launched':0,
       'policy':str(POLICY),'policy_manifest':manifest,'feature_version':VERSION,
       'source_sha256':{str(p):digest(p) for p in [S1/'results.json',S5/'results.json',S5/'all_seed_scores.csv',
                                                POLICY/'generation_input/context_public.json',HERE/'features.py']},
       'evidence_sha256':digest(OUT/'author_evidence.json'),
       'maximum_initial_calls':21,'author_calls':1,'selection_calls':20,
       'evaluation':'development historical-matrix replay, not new native games',
       'best_fixed':{'candidate':best_fixed,'mean':st.mean(means[m,best_fixed] for m in maps)},
       'per_map_hindsight_best_mean':st.mean(max(means[m,c] for c in PLANS) for m in maps)})
    print(json.dumps({'maps':len(maps),'games':len(scores),'groups':len(groups),'best_fixed':best_fixed,
                      'status':'prepared; no DeepSeek call made'},ensure_ascii=False))

if __name__=='__main__': prepare()
