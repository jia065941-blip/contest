"""Legal functional geometry and canonical static opening-plan estimates."""
import importlib.util
import math
import statistics as st
from functools import lru_cache
from pathlib import Path
from base_features import FEATURES as OLD_FEATURES, project as old_project, bucket, point

VERSION='deployment_plan_functional_bins_v2'
Q=([.25,.5,.75],['up_to_25pct','25_to_50pct','50_to_75pct','over_75pct'])
D=([-.05,.05,.25],['negative','near_zero','positive_up_to_25pct','positive_over_25pct'])
FEATURES={**OLD_FEATURES,
 'mother_nearest_sentry_median_km':([10,20,30],['up_to_10','10_to_20','20_to_30','over_30']),
 'mother_sentry_neighbors_20km_median':([1,2,4],['up_to_1','1_to_2','2_to_4','over_4']),
 'mother_nearest_neighbor_median_km':([20,40,50],['up_to_20','20_to_40','40_to_50','over_50']),
 'mother_pairwise_distance_median_km':([20,40,60],['up_to_20','20_to_40','40_to_60','over_60']),
 'public_mother_weight_fraction':([.4,.5,.6],['up_to_40pct','40_to_50pct','50_to_60pct','over_60pct']),
 'L_per_10km_deployment_span':([6,8,10],['up_to_6','6_to_8','8_to_10','over_10']),
 'sentries_without_mother_within_50km':Q,
 'A00_mother_one_H_loss_covered':Q,
 'A00_sentry_one_H_loss_covered':Q,
 'A00_mother_M_lag_over_80s':Q,
 'A00_public_H_arriving_in_nominal_window':Q,
 'A01_mother_loss_coverage_gain_vs_A00':D,
 'A02_sentry_loss_coverage_gain_vs_A00':D,
 'A06_mother_lag80_reduction_vs_A00':D,
 'A09_pincer_geometry_candidate_fraction':Q,
 'A11_min_public_ordinary_damage_ratio':([1,1.5,2],['up_to_1','1_to_1.5','1.5_to_2','over_2']),
 'A11_mother_loss_coverage_gain_vs_A00':D,
}
# Predeclared functional interactions, not a threshold search over labels.
PAIR_FEATURES=[('H_resources','A00_mother_one_H_loss_covered'),
 ('mother_sentry_neighbors_20km_median','A00_sentry_one_H_loss_covered'),
 ('A00_mother_M_lag_over_80s','A06_mother_lag80_reduction_vs_A00'),
 ('mother_pairwise_distance_median_km','mother_nearest_sentry_median_km'),
 ('HM_damage_over_public_HP','A11_min_public_ordinary_damage_ratio')]
PLAN_IDS=('A00','A01','A02','A06','A09','A11')

def canonical_observation(obs):
    poly=[tuple(map(float,p)) for p in obs['coordinates']]
    cx=st.mean(p[0] for p in poly);cy=st.mean(p[1] for p in poly)
    targets=sorted(obs['public_targets'].values(),key=lambda t:(int(t['type']),float(t['pos']['x'])-cx,float(t['pos']['y'])-cy,float(t['health'])))
    return {'step':0,'coordinates':[[x-cx,y-cy] for x,y in poly],
      'entities':{str(i):{'id':i,'type':t} for i,t in enumerate(sorted(int(e['type']) for e in obs['entities'].values()))},
      'public_targets':{str(i):{'type':int(t['type']),'health':float(t['health']),
        'pos':{'x':float(t['pos']['x'])-cx,'y':float(t['pos']['y'])-cy,'z':float(t['pos'].get('z',0))}}
        for i,t in enumerate(targets)}}

@lru_cache(maxsize=1)
def compiler():
    path=Path(__file__).resolve().parents[1]/'pku_initial_legacyframe_astra_20261122_sdkreset_r1/planner.py'
    spec=importlib.util.spec_from_file_location('_canonical_public_feature_planner',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.compile_plan

def static_summary(job):
    obs,cid=job
    plan=compiler()({'deployment_observation':canonical_observation(obs)},cid)
    targets=plan['public_targets'];mother=[t for t in targets if t['type']==9400];sentry=[t for t in targets if t['type']==9600]
    covered=lambda ts:st.mean(float(t['estimated']['one_H_lost_ordinary_damage']>=t['initial_health']) for t in ts)
    return {'candidate':cid,'mother_loss_covered':covered(mother),'sentry_loss_covered':covered(sentry),
      'mother_lag80':st.mean(float(t['estimated']['m_last_h_gap_s']>80) for t in mother),
      'H_window':sum(t['estimated']['h_in_window'] for t in targets)/max(1,sum(t['allocation']['H'] for t in targets)),
      'pincer_fraction':st.mean(float(t['estimated']['geometry_candidate_pincer_pairs']>0) for t in targets),
      'min_damage_ratio':min(t['estimated']['ordinary_nominal_damage']/t['initial_health'] for t in targets)}

def project(obs,static=None):
    out=old_project(obs)
    targets=list(obs['public_targets'].values())
    mother=[point(t['pos']) for t in targets if int(t['type'])==9400]
    sentry=[point(t['pos']) for t in targets if int(t['type'])==9600]
    span=max(float(p[1]) for p in obs['coordinates'])-min(float(p[1]) for p in obs['coordinates'])
    raw={
      'mother_nearest_sentry_median_km':st.median(min(math.dist(p,q) for q in sentry)/1000 for p in mother),
      'mother_sentry_neighbors_20km_median':st.median(sum(math.dist(p,q)<=20000 for q in sentry) for p in mother),
      'mother_nearest_neighbor_median_km':st.median(min(math.dist(p,q) for j,q in enumerate(mother) if i!=j)/1000 for i,p in enumerate(mother)) if len(mother)>1 else 0,
      'mother_pairwise_distance_median_km':st.median(math.dist(p,q)/1000 for i,p in enumerate(mother) for q in mother[i+1:]) if len(mother)>1 else 0,
      'public_mother_weight_fraction':5*len(mother)/(5*len(mother)+2*len(sentry)),
      'L_per_10km_deployment_span':sum(int(e['type'])==21002 for e in obs['entities'].values())/max(1,span/10000),
      'sentries_without_mother_within_50km':st.mean(float(not any(math.dist(p,q)<=50000 for q in mother)) for p in sentry)}
    if static is None:static={c:static_summary((obs,c)) for c in PLAN_IDS}
    a=static['A00']
    raw.update(A00_mother_one_H_loss_covered=a['mother_loss_covered'],A00_sentry_one_H_loss_covered=a['sentry_loss_covered'],
      A00_mother_M_lag_over_80s=a['mother_lag80'],A00_public_H_arriving_in_nominal_window=a['H_window'],
      A01_mother_loss_coverage_gain_vs_A00=static['A01']['mother_loss_covered']-a['mother_loss_covered'],
      A02_sentry_loss_coverage_gain_vs_A00=static['A02']['sentry_loss_covered']-a['sentry_loss_covered'],
      A06_mother_lag80_reduction_vs_A00=a['mother_lag80']-static['A06']['mother_lag80'],
      A09_pincer_geometry_candidate_fraction=static['A09']['pincer_fraction'],
      A11_min_public_ordinary_damage_ratio=static['A11']['min_damage_ratio'],
      A11_mother_loss_coverage_gain_vs_A00=static['A11']['mother_loss_covered']-a['mother_loss_covered'])
    out.update({k:bucket(v,*FEATURES[k]) for k,v in raw.items()})
    return out
