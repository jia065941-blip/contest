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
