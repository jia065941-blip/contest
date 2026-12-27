# -*-coding:utf-8 -*-
import heapq
import logging
import time
from copy import deepcopy
from typing import Callable, Optional, Any, Dict

import fastdisjointset
import numpy as np

from envengine.common.BaseStruct import Vector3d

from envengine.sdk.base_struct.Basic import DetectInfo
from envengine.sdk.base_struct.Message import Command
from envengine.sdk.base_struct.profile.profile import Profile
from envengine.simulator.simulator_factory import SimulatorFactory
from envengine.simulator.interfaces import ISimulator

logger = logging.getLogger(__name__)


HUMAN_COMMUNICATION_RANGE_M = {
    21000: 50_000.0,
    21001: 20_000.0,
    21002: 10_000.0,
}


class Engine:
    """
    Env引擎 - 驱动仿真的核心引擎

    Attributes:
        profile: 想定
        simulator_factory: 仿真器工厂
        current_step: 当前步数
        speed_multiplier: 仿真速度倍率
        sim_step: 每一步对应的时长（毫秒）
        sim_end_time: 仿真总时长（毫秒）
        sim_time: 当前仿真时间（毫秒）
        total_steps: 总步数
        step_duration: 每步需要的真实时间（秒）
    """

    def __init__(self, profile: Profile, speed_multiplier: float = 1):
        """
        初始化Env引擎
        :param profile: 想定配置
        """
        self.profile = profile
        self.simulator_factory = SimulatorFactory(profile)
        self.current_step: int = 0
        self.speed_multiplier = speed_multiplier
        self.sim_step = profile.imagineProfile.simStep
        self.sim_end_time = profile.imagineProfile.simEndLogicTime
        self.sim_time = profile.imagineProfile.simTime
        # 计算总步数
        self.total_steps = int(self.sim_end_time // self.sim_step) if self.sim_step > 0 else 0
        # 计算每步需要的真实时间（秒）
        self.step_duration = (self.sim_step / 1000.0) / speed_multiplier if speed_multiplier > 0 else 0

    def step(self, ai_commands: list[Command] = None) -> None:
        """
        仿真推进一步
        :param ai_commands: AI输入的指令 {entity_id: command}
        :return: 当前态势
        """
        if ai_commands is None:
            ai_commands = []

        # 处理AI输入的指令
        self.simulator_factory.update_sim_time(self.sim_time, self.current_step)
        self.simulator_factory.process_ai_commands(ai_commands)

        start_time = time.time()  # 当前步开始时间

        # ===== 基于事件驱动的交替更新 =====
        event_heap = []  # 空队列
        for simulator in self.simulator_factory.get_all_lived_simulators():
            # 获取步长
            internal_step = simulator.simulator_sim_step or self.sim_step

            # 把每个仿真器的第一次更新事件放入队列
            # (时间, 唯一ID, 仿真器对象, 步长)
            # 用id()确保即使时间相同也能区分不同仿真器
            heapq.heappush(event_heap, (self.sim_time, id(simulator.entity_ext.entity), simulator, internal_step))

        # 结束时间
        end_time = self.sim_time + self.sim_step

        while event_heap:  # 队列不为空就继续
            # 取出队列中时间最早的事件
            event_time, _, simulator, step = heapq.heappop(event_heap)

            # 如果这个事件的时间已经超过了结束时间，停止
            if event_time >= end_time:
                break

            # 更新仿真器到事件时间
            simulator.sim_time = event_time
            simulator.update()

            # 计算下次更新时间
            next_time = event_time + step

            # 如果下次更新时间还没到结束时间，放回队列
            if next_time < end_time:
                heapq.heappush(event_heap, (next_time, id(simulator), simulator, step))

        # 单位间探测共享
        # self.share_detect_between_missiles()

        # 处理指令
        self.simulator_factory.process_commands()

        self.current_step += 1
        self.sim_time += self.sim_step

        # 控制倍速
        if self.speed_multiplier > 0:
            elapsed = time.time() - start_time  # 计算当前步已经用了多久
            sleep_time = self.step_duration - elapsed  # 应该用多久 - 已经用了多久 = 还需要等多久
            if sleep_time > 0:  # 如果任务执行得快，就睡一会儿补齐时间
                time.sleep(sleep_time)

    def run(self, max_steps: int = None, step_callback: Callable[[int, dict], list[Command]] = None) -> None:
        """
        运行仿真
        :param max_steps: 最大步数（None则使用想定配置）
        :param step_callback: 每步回调函数 (step, situation) -> ai_commands
        :return: 最终态势
        """
        if max_steps is None:
            max_steps = self.total_steps

        logger.info(f"[Env引擎] 开始仿真，总步数: {max_steps}")

        for step in range(max_steps):
            # 如果有回调，通过回调获取AI指令
            if step_callback:
                current_situation = self._get_current_situation()
                ai_commands = step_callback(step, current_situation)
            else:
                ai_commands = []

            # 执行步进
            self.step(ai_commands)

            # 打印进度
            if (step + 1) % 10 == 0 or step == max_steps - 1:
                logger.info(f"[Env引擎] 仿真进度: {step + 1}/{max_steps}")

        logger.info("[Env引擎] 仿真结束")

    def _get_current_situation(self) -> dict:
        """获取当前态势摘要"""
        return {
            "step": self.current_step,
            "entity_count": self.simulator_factory.get_simulator_count(),
            "timestamp": self.current_step * self.profile.imagineProfile.simStep / 1000.0
        }

    def reset(self):
        """重置仿真到初始状态"""
        self.current_step = 0
        self.sim_step = self.profile.imagineProfile.simStep
        self.sim_end_time = self.profile.imagineProfile.simEndLogicTime
        self.sim_time = self.profile.imagineProfile.simTime
        # Simulator initialization and a later deployment-complete launch must
        # observe the new round's clock, never the previous round's final time.
        self.simulator_factory.update_sim_time(self.sim_time, self.current_step)
        self.simulator_factory.reset_all()
        # 计算总步数
        self.total_steps = int(self.sim_end_time // self.sim_step) if self.sim_step > 0 else 0
        # 计算每步需要的真实时间（秒）
        self.step_duration = (self.sim_step / 1000.0) / self.speed_multiplier if self.speed_multiplier > 0 else 0
        logger.info("[Env引擎] 仿真已重置")

    # 委托方法 - 方便直接访问工厂功能
    def get_simulator_by_id(self, entity_id: int) -> Optional[ISimulator]:
        """按ID获取仿真器"""
        return self.simulator_factory.get_simulator_by_id(entity_id)

    def get_simulators_by_type(self, entity_type: int) -> list[ISimulator]:
        """按类型获取仿真器"""
        return self.simulator_factory.get_simulators_by_type(entity_type)

    def get_simulators_by_side(self, side_id: int) -> list[ISimulator]:
        """按阵营获取仿真器"""
        return self.simulator_factory.get_simulators_by_side(side_id)

    ########################################## 单位间探测共享 ##################################################
    def share_detect_between_missiles(self):
        """Share timestamped red observations within current communication domains."""
        self.refresh_red_communications()

    def refresh_red_communications(self) -> tuple[tuple[int, ...], ...]:
        """Refresh the authoritative domains without running queued commands.

        Call before building player observations as well as after movement.
        Previously received tracks remain local memory after a domain splits.
        """
        groups = tuple(sorted(tuple(sorted(group)) for group in self.calculate_human_clusters()))
        self.distribute_cluster_result(groups, self.fuse_cluster_detection(groups))
        return groups

    # 1. 对所有人族单位进行通信组计算（并查集）
    def calculate_human_clusters(self) -> Any:
        """使用并查集计算人族单位通信分组"""
        # 获取所有人族单位
        hf_list: list[ISimulator] = self.simulator_factory.get_lived_simulators_by_type(21000)
        mf_list: list[ISimulator] = self.simulator_factory.get_lived_simulators_by_type(21001)
        lf_list: list[ISimulator] = self.simulator_factory.get_lived_simulators_by_type(21002)

        entities = []
        for missile in hf_list + mf_list + lf_list:
            entity = missile.entity_ext.entity
            if entity.sideId == 0 and entity.isVisible and entity.survivePoints > 0:
                entities.append(entity)

        ids = [entity.id for entity in entities]
        positions = [entity.posEcf for entity in entities]
        radii = [HUMAN_COMMUNICATION_RANGE_M[entity.entityType] for entity in entities]
        ds = fastdisjointset.DisjointSet()
        for missile_id in ids:
            ds.union(missile_id, missile_id)
        # A bidirectional link uses the shorter platform radius. Keep the
        # original pair order for union operations and communication snapshots.
        if len(ids) < 32 or type(self) is not Engine:
            for i, first in enumerate(positions):
                for j in range(i + 1, len(ids)):
                    if self.is_geometrically_visible(first, positions[j], min(radii[i], radii[j])):
                        ds.union(ids[i], ids[j])
        else:
            xyz = np.array([(pos.x, pos.y, pos.z) for pos in positions], dtype=np.float64)
            radius_squared = np.square(radii)
            # Process one row at a time. Preserve the scalar operation order
            # (dx² + dy²) + dz² and its inclusive range boundary.
            with np.errstate(over="ignore", invalid="ignore"):
                for i, first in enumerate(xyz[:-1]):
                    dx, dy, dz = (first - xyz[i + 1:]).T
                    distance_squared = (dx * dx + dy * dy) + dz * dz
                    limits = np.minimum(radius_squared[i], radius_squared[i + 1:])
                    for offset in np.flatnonzero(distance_squared <= limits).tolist():
                        ds.union(ids[i], ids[i + 1 + offset])
        groups = ds.sets()
        # 为每个单位赋值通信范围内实体id信息
        for group in groups:
            info = self._get_common_range_info(group)
            for i in group:
                self.simulator_factory.get_simulator_by_id(i).entity_ext.entity.commRangeInfo = info
        return groups

    def _get_common_range_info(self, group) -> Dict[int, Any]:
        result = {}
        for g in group:
            sim = self.simulator_factory.get_simulator_by_id(g)
            if sim is None:
                continue

            result[g] = {
                "pos": {
                    "x": sim.entity_ext.entity.posEcf.x,
                    "y": sim.entity_ext.entity.posEcf.y,
                    "z": sim.entity_ext.entity.posEcf.z,
                },
                "vel": {
                    "x": sim.entity_ext.entity.velEcf.x,
                    "y": sim.entity_ext.entity.velEcf.y,
                    "z": sim.entity_ext.entity.velEcf.z,
                },
            }

        return result

    # 2. 计算通信组内的探测结果（融合）
    def fuse_cluster_detection(self, groups: Any) -> dict[int, dict[int, DetectInfo]]:
        """融合每个通信组内的探测数据"""
        fuse_result: dict[int, dict[int, DetectInfo]] = {}

        # 红方天眼探测到的东西全局共享
        sta_detect_info:dict[int, DetectInfo] = {}
        sta_sims = self.simulator_factory.get_simulators_by_type(9202)
        for sta in sta_sims:
            entity = sta.entity_ext.entity
            if entity.sideId == 0 and entity.isVisible and entity.survivePoints > 0:
                for key, track in entity.detectInfo.items():
                    previous = sta_detect_info.get(key)
                    if previous is None or track.step > previous.step:
                        sta_detect_info[key] = track

        for idx, group in enumerate(groups):
            if idx not in fuse_result:
                fuse_result[idx] = {}
            for i in group:
                # 获取单位
                f: ISimulator | None = self.simulator_factory.get_simulator_by_id(i)
                if not f:
                    continue

                # 获取单位的感知信息
                # Do not mutate a platform's local track store while fusing.
                tracks = list(f.entity_ext.entity.detectInfo.items()) + list(sta_detect_info.items())
                for key, new_value in tracks:
                    old_value = fuse_result.get(idx).get(key)
                    # 如果不存在 或 新数据时间更新，则更新
                    if old_value is None or new_value.step > old_value.step:
                        fuse_result[idx][key] = new_value
        return fuse_result

    # 3. 分发感知结果到单个单位
    def distribute_cluster_result(self, groups: Any, fuse_result: dict[int, dict[int, DetectInfo]]):
        """将通信组融合结果分发给组内各单位"""
        for idx, group in enumerate(groups):
            for entity_id in group:
                simulator = self.simulator_factory.get_simulator_by_id(entity_id)
                if simulator is not None:
                    simulator.handel_detect_info(fuse_result[idx])

    @staticmethod
    def is_geometrically_visible(a_pos: Vector3d, b_pos: Vector3d, max_range: float,
                                 ignore_z: bool = False) -> bool:
        """
        判断目标是否可见（距离约束）
        """
        dx = a_pos.x - b_pos.x
        dy = a_pos.y - b_pos.y

        # 计算距离的平方，避免耗时的开平方运算
        distance_squared = dx * dx + dy * dy

        # 如果不忽略高度，则加上Z轴的差值平方
        if not ignore_z:
            dz = a_pos.z - b_pos.z
            distance_squared += dz * dz

        # 与最大距离的平方进行比较
        return distance_squared <= max_range * max_range
