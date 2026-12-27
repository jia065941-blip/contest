"""R0 随机目标分配的单机入口。

在适配的已知目标中按种子、步数和实体编号生成可复现随机选择。
此文件将基础接口接到示例执行与资源组件；算法位于 common.baselines，
规划时机位于 common.commander，动作生成位于 common.execution。
"""

from math import isfinite
import random

from user_agents.base import BaseAgent, BaseDeployment
from user_agents.example.common.execution import AttackExecution
# 同文件的 Deployment 导出供检查器取得，部署阶段使用独立对象。
from user_agents.deployment import _point_in_polygon
from user_agents.example.common.runtime import _acquire_resources, _release_resources

__all__ = ["Deployment", "RedAttack"]


class Deployment(BaseDeployment):
    """无参构造，在给定多边形内按种子生成初始位置。

    环境在部署结束后调用 close()。自定义实现可覆写它以释放资源。
    """

    def deploy(self, observation: dict) -> dict[int, tuple[float, float]]:
        """为所有受控实体返回 {实体 ID: (x, y)}，坐标单位为米。

        entities 的格式为 {实体 ID: {"type": 实体类型}}，coordinates 提供单个部署区域的
        [[x, y], ...] 顶点列表。seed 为随机种子，缺省时使用 0；step 和
        public_targets 分别提供当前步数和公开目标初态，可供自定义部署使用。
        环境检查实体覆盖和区域范围，并沿用每个实体的原始高度。
        """
        entities = observation["entities"]
        if not isinstance(entities, dict):
            raise ValueError("部署实体必须是以实体 ID 为键的字典")
        try:
            polygon = [(float(x), float(y)) for x, y in observation["coordinates"]]
        except (TypeError, ValueError) as error:
            raise ValueError("部署区域必须是一个二维多边形的顶点列表") from error
        if len(polygon) < 3 or not all(isfinite(value) for point in polygon for value in point):
            raise ValueError("部署区域至少需要三个有限坐标的顶点")
        area = sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1])
        )
        if area == 0:
            raise ValueError("部署区域面积必须大于零")

        xs, ys = zip(*polygon)
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        seed = observation.get("seed")
        rng = random.Random(0 if seed is None else seed)
        positions = {}
        for entity_id in entities:
            for _ in range(10_000):
                x, y = rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)
                if _point_in_polygon(x, y, polygon):
                    positions[entity_id] = (x, y)
                    break
            else:
                raise ValueError("无法在部署区域内采样，请检查区域是否过窄或无效")
        return positions


class RedAttack(BaseAgent):
    """R0 随机目标分配，每个实例处理本机观测、动作和反馈。"""

    policy_name = "r0_random"
    motion_policy = "reactive_evasion"

    def __init__(self, entity_id, init_observation):
        """创建本机的示例执行组件和资源。"""
        super().__init__(entity_id, init_observation)
        self._episode = 0
        self._closed = False
        self._resource = _acquire_resources(type(self), entity_id, self.init_observation)
        try:
            self._execution = AttackExecution(self, self._resource)
        except BaseException:
            _release_resources(type(self), self._resource, entity_id, self.init_observation["run_id"])
            raise

    def get_obs(self, observation):
        """保存本机观测，并交给执行组件更新已知目标。"""
        super().get_obs(observation)
        self._execution.on_observation(observation)

    def get_action(self):
        """返回本机目标引导动作，动作数组形状为 N×4。"""
        return self._execution.decide_action()

    def on_feedback(self, observation, action, reward, info=None):
        """将环境推进后的本机反馈交给执行组件。"""
        self._execution.on_feedback(observation, action, reward, info)

    def on_reset(self):
        """在基类清理公共历史后重置本机回合和执行状态。"""
        self._episode += 1
        self._resource._reset_for_episode(self._episode)
        self._execution.on_reset()

    def close(self):
        """释放本机资源，支持重复调用。"""
        if self._closed:
            return
        self._closed = True
        _release_resources(type(self), self._resource, self.entity_id, self.init_observation["run_id"])
