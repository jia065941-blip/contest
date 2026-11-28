from user_agents.example.levels.common import LevelAttack, information_start
from user_agents.example.spatial.runtime import SpatialDeployment
from user_agents.example.spatial.spatial_waves import build_spatial_wave_deployment


class Deployment(SpatialDeployment):
    variant = 'recovery'

    def build_deployment(self, observation, map_area, step_duration_ms):
        deployment = build_spatial_wave_deployment(
            observation['entities'], observation['public_targets'], observation['coordinates'],
            map_area, step_duration_ms, allocation_policy='priority', arrival_policy='front',
            seed=observation['seed'], search_platform_ids=())
        if any(task['role'] == 'search' for task in deployment.assignments.values()):
            raise AssertionError('无搜索变体产生了搜索任务')
        low_ids = {key for key, item in observation['entities'].items() if item['type'] == 21002}
        cover_ids = {key for key, task in deployment.assignments.items() if task['role'] == 'cover'}
        if low_ids != cover_ids:
            raise AssertionError('清道夫未全部分配为掩护')
        deployment.report.update(variant='recovery', level='V_no_search', search_ids=[],
            search_after_cover_steps=None, search_alignment=[],
            information_window_start=information_start(observation, step_duration_ms),
            information_policy='公开几何固定起始时刻；观察到首次天眼开启后不再申请')
        return deployment


class RedAttack(LevelAttack):
    def get_action(self):
        if self.latest_observation['is_using_satellite']:
            self.sat_used = True
        actions = super().get_action()
        if self.sat_used:
            actions = actions[actions[:, 0] != 2]
        return actions
