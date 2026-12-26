import math

from user_agents.example.coordination.r7_v4_0_search_recovery import RedAttack
from user_agents.example.spatial.runtime import SpatialDeployment


class Deployment(SpatialDeployment):
    variant = 'recovery'

    def allocation_target_ids(self, observation):
        polygon = observation['coordinates']
        x = sum(p[0] for p in polygon) / len(polygon)
        y = sum(p[1] for p in polygon) / len(polygon)
        targets = observation['public_targets']

        def priority(key):
            target = targets[key]
            value = {9400: 5, 9600: 2}[target['type']]
            distance = math.hypot(target['pos']['x'] - x, target['pos']['y'] - y)
            health = target['health']
            return (-value / (health * (1 + distance / 100000)), key)

        # 优先把主攻力量集中到价值、血量和航程综合排序前60%的公开虫巢。
        count = max(1, math.ceil(len(targets) * .6))
        return frozenset(sorted(targets, key=priority)[:count])
