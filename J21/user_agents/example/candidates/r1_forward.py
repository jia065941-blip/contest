from user_agents.example.assignment.r1_priority import RedAttack
from user_agents.deployment import Deployment as RandomDeployment


class Deployment(RandomDeployment):
    def deploy(self, observation):
        positions = super().deploy(observation)
        polygon = observation['coordinates']
        west, east = min(p[0] for p in polygon), max(p[0] for p in polygon)
        south, north = min(p[1] for p in polygon), max(p[1] for p in polygon)
        if set(map(tuple, polygon)) != {(west, south), (west, north), (east, south), (east, north)}:
            raise ValueError('前沿部署要求矩形部署区域')
        targets = observation['public_targets'].values()
        center = sum(t['pos']['x'] for t in targets) / len(observation['public_targets'])
        forward = east - .02 * (east - west) if center >= (west + east) / 2 else west + .02 * (east - west)
        # 保留同种子纵向分布，将横向部署深度压缩到原来的四成。
        return {key: (x + .6 * (forward - x), y) for key, (x, y) in positions.items()}
