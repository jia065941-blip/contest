from collections import Counter
from math import ceil, hypot

from ..spatial.runtime import SpatialAttack, SpatialDeployment
from ..spatial.spatial_waves import SpatialWaveDeployment, build_spatial_wave_deployment
from ..common.targets import objective_value


POLICIES = {
    'N': ('nearest', 'front'),
    'V': ('priority', 'front'),
    'E': ('priority', 'earliest'),
    'C': ('priority', 'local'),
    'Q': ('robust', 'local'),
}


def information_start(observation, step_duration_ms):
    coordinates = observation['coordinates']
    center_x = sum(p[0] for p in coordinates) / len(coordinates)
    center_y = sum(p[1] for p in coordinates) / len(coordinates)
    speed_per_step = 200.0 * step_duration_ms / 1000
    arrivals = [(hypot(t['pos']['x']-center_x, t['pos']['y']-center_y) / speed_per_step,
                 objective_value(t['type'])) for t in observation['public_targets'].values()]
    starts = sorted({max(1, ceil(time-20)) for time, _ in arrivals})
    return max(starts, key=lambda start: (sum(weight for time, weight in arrivals
                                             if start <= time < start+80), -start))


def plan_search(observation, map_area, step_duration_ms):
    low_ids = sorted(key for key, value in observation['entities'].items() if value['type'] == 21002)
    search_ids = low_ids[:ceil(len(low_ids)/2)]
    if len(search_ids) < 2:
        raise ValueError('搜索分带方案至少需要两名搜索清道夫')
    polygon = observation['coordinates']
    south, north = min(p[1] for p in polygon), max(p[1] for p in polygon)
    front = max(p[0] for p in polygon)
    pairs = len(search_ids) // 2
    speed = 100.0 * step_duration_ms / 1000
    positions, assignments = {}, {}
    for index, key in enumerate(search_ids):
        lane = index//2 if index < pairs*2 else pairs//2
        y = south + (lane+0.5)/pairs*(north-south)
        x = front-111-(index % 2)*333 if index < pairs*2 else front-777
        destination = {'x': map_area['xMax']-111, 'y': y}
        positions[key] = [0, key, x, y]
        assignments[key] = {'target_id': None, 'destination': destination, 'role': 'search',
            'package_id': None, 'escort_partner_id': None, 'nominal_entry_step': None,
            'wave_id': 0, 'arrival_step': (destination['x']-x)/speed, 'kind': 'L', 'lane_id': lane+1}
    return positions, assignments


class LevelDeployment(SpatialDeployment):
    variant = 'recovery'
    level = 'R7U'

    def build_deployment(self, observation, map_area, step_duration_ms):
        if self.level == 'R7U':
            deployment = super().build_deployment(observation, map_area, step_duration_ms)
        else:
            # 搜索名单、航线与位置在作战编队分配前确定，后续只传入剩余兵力。
            search_actions, search_assignments = plan_search(observation, map_area, step_duration_ms)
            combat = {key: item for key, item in observation['entities'].items() if key not in search_actions}
            allocation, arrival = POLICIES[self.level]
            battle = build_spatial_wave_deployment(combat, observation['public_targets'],
                observation['coordinates'], map_area, step_duration_ms,
                allocation_policy=allocation, arrival_policy=arrival,
                seed=observation['seed'], search_platform_ids=())
            assignments = dict(battle.assignments)
            assignments.update(search_assignments)
            report = dict(battle.report)
            report.update(variant='recovery', role_counts=dict(Counter(v['role'] for v in assignments.values())),
                search_ids=sorted(search_actions), search_stripe_spacing_km=(max(p[1] for p in observation['coordinates'])
                    - min(p[1] for p in observation['coordinates'])) / 1000 / (len(search_actions)//2),
                search_fixed_before_combat=True, wave_scope='仅剩余作战单位；搜索任务单列',
                search_after_cover_steps=None, search_alignment=[])
            deployment = SpatialWaveDeployment(sorted(battle.actions+list(search_actions.values()), key=lambda a:a[1]),
                                                assignments, report)
        deployment.report.update(level=self.level,
            information_window_start=information_start(observation, step_duration_ms),
            information_policy='公开几何固定起始时刻；结束后按相同规则续用天眼')
        return deployment


class LevelAttack(SpatialAttack):
    variant = 'recovery'
    renew_satellite = True

    def satellite_planned_start(self):
        return self.deployment.report['information_window_start']
