# DeepSeek · V2F A00～A23 开局选择经验

适用范围为 V2F 已知二十张开发图。标签为每张地图五个种子的均分，同内存配对，保留并列第一。
A00～A11 沿用旧方案编号，A12～A23 对应新方案原 A00～A11。

分箱规则由程序拟合，推荐和文字说明由 DeepSeek 生成。

按 V2F 冻结粗分箱，对 13 个叶子分别从 tied_best 中给出候选编号；推荐仅表示该分箱组合下的并列/最优候选，不作机制或成绩保证。

## 匹配规则

每条规则的条件必须同时满足。只采用唯一匹配规则。

### L01 → A13

- `mother_nearest_median_km` ∈ {up_to_35, 35_to_45, 45_to_55, 55_to_65}
- `sentry_neighbor_median_km` ∈ {up_to_10, 10_to_15, 15_to_20}
- `mother_sentry_neighbors_20km_median` ∈ {up_to_1, 1_to_2}
- `mother_sentry_neighbors_20km_median` ∈ {up_to_1}

开发支持 2 张图，叶内候选最高均分 99.0909，并列选项 A13。

母舰最近中位距离处于非最远档、哨兵邻近中位距离较近，且 20km 内母舰哨兵邻居中位数不超过 1；在该低邻接密度组合下从并列最优中选 A13。

适用边界：适用于该粗分箱组合；支撑图数 2，样本少且候选间差距有限，不外推到其他邻接或距离档。

### L02 → A12

- `mother_nearest_median_km` ∈ {up_to_35, 35_to_45, 45_to_55, 55_to_65}
- `sentry_neighbor_median_km` ∈ {up_to_10, 10_to_15, 15_to_20}
- `mother_sentry_neighbors_20km_median` ∈ {up_to_1, 1_to_2}
- `mother_sentry_neighbors_20km_median` ∈ {1_to_2, 2_to_4, over_4}

开发支持 1 张图，叶内候选最高均分 97.2727，并列选项 A12。

母舰最近中位距离非最远、哨兵邻近中位距离较近，但 20km 内母舰哨兵邻居中位数超过 1；在该稍高邻接密度组合下选 A12。

适用边界：适用于该组合；支撑图数 1，且与 runner-up 接近，留一地图统计下稳定性有限。

### L03 → A01

- `mother_nearest_median_km` ∈ {up_to_35, 35_to_45, 45_to_55, 55_to_65}
- `sentry_neighbor_median_km` ∈ {up_to_10, 10_to_15, 15_to_20}
- `mother_sentry_neighbors_20km_median` ∈ {2_to_4, over_4}
- `H_resources` ∈ {up_to_20}

开发支持 1 张图，叶内候选最高均分 99.5455，并列选项 A01。

哨兵邻近中位距离较近、20km 内母舰哨兵邻居中位数为 2 以上，同时资源上限不超过 20；在该低资源与较高邻接密度组合下选 A01。

适用边界：适用于该组合；支撑图数 1，低资源档与邻接档不可外推为普遍规律。

### L04 → A16

- `mother_nearest_median_km` ∈ {up_to_35, 35_to_45, 45_to_55, 55_to_65}
- `sentry_neighbor_median_km` ∈ {up_to_10, 10_to_15, 15_to_20}
- `mother_sentry_neighbors_20km_median` ∈ {2_to_4, over_4}
- `H_resources` ∈ {21_to_32, over_32}

开发支持 1 张图，叶内候选最高均分 96.2319，并列选项 A16。

哨兵邻近中位距离较近、20km 内母舰哨兵邻居中位数为 2 以上，同时资源上限超过 20；在该中高资源与较高邻接密度组合下选 A16。

适用边界：适用于该组合；支撑图数 1，且候选失分和并列信息有限，不宜跨资源档套用。

### L05 → A06

- `mother_nearest_median_km` ∈ {up_to_35, 35_to_45, 45_to_55, 55_to_65}
- `sentry_neighbor_median_km` ∈ {over_20}
- `mother_nearest_range_km` ∈ {up_to_15, 15_to_30}

开发支持 1 张图，叶内候选最高均分 99.0909，并列选项 A06, A17, A21。

母舰最近中位距离非最远，但哨兵邻近中位距离超过 20，母舰最近距离范围不超过 30；在该远邻接加短范围组合下，从并列最优 A06、A17、A21 中选 A06。

适用边界：适用于该组合；支撑图数 1，且为并列候选，选择受并列影响，不能视为唯一优于同列候选。

### L06 → A16

- `mother_nearest_median_km` ∈ {up_to_35, 35_to_45, 45_to_55, 55_to_65}
- `sentry_neighbor_median_km` ∈ {over_20}
- `mother_nearest_range_km` ∈ {30_to_45, over_45}

开发支持 1 张图，叶内候选最高均分 98.6364，并列选项 A16, A20。

母舰最近中位距离非最远、哨兵邻近中位距离超过 20，母舰最近距离范围为 30 以上；在该远邻接加较长范围组合下，从并列最优 A16、A20 中选 A16。

适用边界：适用于该组合；支撑图数 1，并列候选与样本限制使选择边界较窄。

### L07 → A20

- `mother_nearest_median_km` ∈ {over_65}
- `H_resources` ∈ {up_to_20, 21_to_32}
- `mother_pairwise_distance_median_km` ∈ {up_to_20, 20_to_40}
- `mother_nearest_range_km` ∈ {up_to_15, 15_to_30}

开发支持 1 张图，叶内候选最高均分 98.8406，并列选项 A20。

母舰最近中位距离超过 65、资源上限不超过 32、母舰两两距离中位数不超过 40，且最近距离范围不超过 30；在该远母舰加较近两两距离组合下选 A20。

适用边界：适用于该组合；支撑图数 1，远距离档与两两距离档仅为粗分箱，不外推到精确距离。

### L08 → A11

- `mother_nearest_median_km` ∈ {over_65}
- `H_resources` ∈ {up_to_20, 21_to_32}
- `mother_pairwise_distance_median_km` ∈ {up_to_20, 20_to_40}
- `mother_nearest_range_km` ∈ {30_to_45, over_45}

开发支持 1 张图，叶内候选最高均分 98.2609，并列选项 A11。

母舰最近中位距离超过 65、资源上限不超过 32、母舰两两距离中位数不超过 40，但最近距离范围为 30 以上；在该远母舰加较长范围组合下选 A11。

适用边界：适用于该组合；支撑图数 1，候选差距和样本量都限制稳定性。

### L09 → A00

- `mother_nearest_median_km` ∈ {over_65}
- `H_resources` ∈ {up_to_20, 21_to_32}
- `mother_pairwise_distance_median_km` ∈ {40_to_60, over_60}
- `mother_sensor_to_M_delay_s` ∈ {up_to_125, 125_to_175, 175_to_225}

开发支持 1 张图，叶内候选最高均分 87.5362，并列选项 A00。

母舰最近中位距离超过 65、资源上限不超过 32、母舰两两距离中位数在 40 以上，且传感器到 M 延迟不超过 225；在该较低延迟组合下选 A00。

适用边界：适用于该组合；支撑图数 1，叶子均值相对不高，且延迟分箱不代表实际伤害或精确时序。

### L10 → A12

- `mother_nearest_median_km` ∈ {over_65}
- `H_resources` ∈ {up_to_20, 21_to_32}
- `mother_pairwise_distance_median_km` ∈ {40_to_60, over_60}
- `mother_sensor_to_M_delay_s` ∈ {over_225}

开发支持 2 张图，叶内候选最高均分 97.5362，并列选项 A12。

母舰最近中位距离超过 65、资源上限不超过 32、母舰两两距离中位数在 40 以上，且传感器到 M 延迟超过 225；在该较高延迟组合下选 A12。

适用边界：适用于该组合；支撑图数 2，但延迟为粗分箱，不能据此推断实体级时序或因果。

### L11 → A04

- `mother_nearest_median_km` ∈ {over_65}
- `H_resources` ∈ {over_32}
- `mother_sentry_overlap_20km` ∈ {up_to_25pct, 25_to_50pct, 50_to_75pct}
- `mother_pairwise_distance_median_km` ∈ {up_to_20, 20_to_40, 40_to_60}

开发支持 4 张图，叶内候选最高均分 82.9000，并列选项 A04。

母舰最近中位距离超过 65、资源上限超过 32、母舰与哨兵 20km 重叠比例不超过 75%，且母舰两两距离中位数不超过 60；在该高资源与中等两两距离组合下选 A04。

适用边界：适用于该组合；支撑图数 4，是相对多支撑叶子，但仍受重叠与距离粗分箱限制。

### L12 → A02

- `mother_nearest_median_km` ∈ {over_65}
- `H_resources` ∈ {over_32}
- `mother_sentry_overlap_20km` ∈ {up_to_25pct, 25_to_50pct, 50_to_75pct}
- `mother_pairwise_distance_median_km` ∈ {over_60}

开发支持 1 张图，叶内候选最高均分 69.2000，并列选项 A02。

母舰最近中位距离超过 65、资源上限超过 32、母舰与哨兵 20km 重叠比例不超过 75%，且母舰两两距离中位数超过 60；在该高资源与较远两两距离组合下选 A02。

适用边界：适用于该组合；支撑图数 1，叶子均值较低，候选选择不宜外推到其他两两距离档。

### L13 → A04

- `mother_nearest_median_km` ∈ {over_65}
- `H_resources` ∈ {over_32}
- `mother_sentry_overlap_20km` ∈ {over_75pct}

开发支持 3 张图，叶内候选最高均分 81.6000，并列选项 A04。

母舰最近中位距离超过 65、资源上限超过 32，且母舰与哨兵 20km 重叠比例超过 75%；在该最高重叠粗分箱下选 A04。

适用边界：适用于该组合；支撑图数 3，重叠比例是粗粒度功能分箱，不代表实际交战伤害。

## 局限

- 叶子支撑图数多为 1，少数为 2 至 4；singleton_leaves=9/13，推荐稳定性有限。
- 多个叶子存在并列最优或 runner-up 差距很小，候选选择可能受并列与候选失分影响。
- 开发集均值约 90.71、top1=20，但留一地图均值约 88.77、top1=7，地图外推明显弱于开发内统计。
- 资源、距离、延迟和重叠均为粗粒度功能分箱，不能当作实际伤害、精确坐标或实体级信息。
- 仅给出该分箱组合下的候选推荐，不构成未来确定成绩、因果机制或完整地图特征指纹判断。
- 留一地图重训回放均分 88.7734，命中 7/20。规则有 9 个单图叶，需谨慎外推。
- 五种子均分只用于离线训练和复核。当前局只输入匿名合法功能分箱。
