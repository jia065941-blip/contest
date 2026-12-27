"""Deployment-time anonymous functional features; no identity or outcome input."""
import math
import statistics

VERSION='deployment_functional_bins_v1'
FEATURES={
 'H_resources':([20,32],['up_to_20','21_to_32','over_32']),
 'L_per_public_target':([5,6,7],['up_to_5','5_to_6','6_to_7','over_7']),
 'HM_damage_over_public_HP':([1.5,1.75,2,2.25],['up_to_1.5','1.5_to_1.75','1.75_to_2','2_to_2.25','over_2.25']),
 'deployment_depth_km':([30,45,60],['up_to_30','30_to_45','45_to_60','over_60']),
 'deployment_span_km':([85,100,115],['up_to_85','85_to_100','100_to_115','over_115']),
 'mother_nearest_median_km':([35,45,55,65],['up_to_35','35_to_45','45_to_55','55_to_65','over_65']),
 'mother_nearest_range_km':([15,30,45],['up_to_15','15_to_30','30_to_45','over_45']),
 'sentry_nearest_median_km':([30,45,60],['up_to_30','30_to_45','45_to_60','over_60']),
 'mother_sensor_to_M_delay_s':([125,175,225],['up_to_125','125_to_175','175_to_225','over_225']),
 'mother_sentry_overlap_20km':([.25,.5,.75],['up_to_25pct','25_to_50pct','50_to_75pct','over_75pct']),
 'sentry_neighbor_median_km':([10,15,20],['up_to_10','10_to_15','15_to_20','over_20']),
 'public_frontage_over_deployment_span':([.5,.75,1],['up_to_0.5','0.5_to_0.75','0.75_to_1','over_1']),
}
PAIR_FEATURES=[('H_resources','mother_nearest_median_km'),
 ('mother_nearest_median_km','mother_sentry_overlap_20km'),
 ('HM_damage_over_public_HP','mother_nearest_range_km')]

def bucket(x,cuts,labels):
    if not math.isfinite(x):raise ValueError('Nonfinite public feature')
    for cut,label in zip(cuts,labels):
        if x<=cut:return label
    return labels[-1]

def point(v):
    p=(float(v['x']),float(v['y']))
    if not all(math.isfinite(x) for x in p):raise ValueError('Nonfinite public position')
    return p

def segment_distance(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    t=max(0,min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy or 1)))
    return math.dist(p,(a[0]+t*dx,a[1]+t*dy))

def inside(p,poly):
    result=False
    for a,b in zip(poly,poly[1:]+poly[:1]):
        if segment_distance(p,a,b)<1e-9:return True
        if (a[1]>p[1])!=(b[1]>p[1]) and p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0]:result=not result
    return result

def project(observation):
    # Explicit whitelist: ignore seed/name/map_area/run_id and all other fields.
    entities=observation['entities'];targets=observation['public_targets']
    counts={t:0 for t in (21000,21001,21002)}
    for e in entities.values():counts[int(e['type'])]+=1
    poly=[tuple(map(float,p)) for p in observation['coordinates']]
    if len(poly)<3 or not all(len(p)==2 and all(math.isfinite(v) for v in p) for p in poly):raise ValueError('Invalid polygon')
    public=[]
    for t in targets.values():
        kind=int(t['type']);hp=float(t['health'])
        if kind not in (9400,9600) or not math.isfinite(hp) or hp<=0:raise ValueError('Nonpublic/invalid initial target')
        public.append((kind,point(t['pos']),hp))
    mother=[p for t,p,h in public if t==9400];sentry=[p for t,p,h in public if t==9600]
    if not mother or not sentry:raise ValueError('This experience requires public mother and sentry targets')
    nearest=lambda p:0. if inside(p,poly) else min(segment_distance(p,a,b) for a,b in zip(poly,poly[1:]+poly[:1]))
    md=[nearest(p)/1000 for p in mother];sd=[nearest(p)/1000 for p in sentry]
    neighbors=[min(math.dist(p,q) for j,q in enumerate(sentry) if i!=j)/1000 for i,p in enumerate(sentry)] if len(sentry)>1 else [0.]
    span=max(p[1] for p in poly)-min(p[1] for p in poly)
    raw=dict(H_resources=counts[21000],L_per_public_target=counts[21002]/len(public),
        HM_damage_over_public_HP=(15*counts[21000]+5*counts[21001])/sum(h for t,p,h in public),
        deployment_depth_km=(max(p[0] for p in poly)-min(p[0] for p in poly))/1000,
        deployment_span_km=span/1000,mother_nearest_median_km=statistics.median(md),
        mother_nearest_range_km=max(md)-min(md),sentry_nearest_median_km=statistics.median(sd),
        mother_sensor_to_M_delay_s=statistics.median(md)*1000*(1/120-1/200),
        mother_sentry_overlap_20km=sum(any(math.dist(p,q)<=20000 for q in sentry) for p in mother)/len(mother),
        sentry_neighbor_median_km=statistics.median(neighbors),
        public_frontage_over_deployment_span=(max(p[1] for t,p,h in public)-min(p[1] for t,p,h in public))/max(1,span))
    return {k:bucket(raw[k],*spec) for k,spec in FEATURES.items()}

def plan_features(plan):
    targets=plan['public_targets'];n=len(targets)
    def fraction(v):return bucket(v,[.25,.5,.75],['up_to_25pct','25_to_50pct','50_to_75pct','over_75pct'])
    mothers=[t for t in targets if t['type']==9400]
    return dict(
        ordinary_complete_fraction=fraction(sum(t['estimated']['ordinary_nominal_damage']>=t['initial_health'] for t in targets)/n),
        one_H_loss_complete_fraction=fraction(sum(t['allocation']['H']>0 and t['estimated']['ordinary_nominal_damage']-15>=t['initial_health'] for t in targets)/n),
        mother_M_after_last_H_delay=bucket(statistics.median(max(0,t['estimated']['m_last_h_gap_s']) for t in mothers),[80,160,240],['up_to_80s','80_to_160s','160_to_240s','over_240s']),
        conditional_pincer_targets=fraction(sum(t['estimated'].get('geometry_candidate_pincer_pairs',0)>0 for t in targets)/n),
        hidden_first_wave=plan['runtime']['hidden_batch'],
        search_preservation=plan['runtime']['search_keep_fraction'],
        satellite_trigger=bucket(plan['satellite']['planned_trigger_s'],[250,350,450],['up_to_250s','250_to_350s','350_to_450s','over_450s']),
        all_values_are_public_plan_estimates=True)
