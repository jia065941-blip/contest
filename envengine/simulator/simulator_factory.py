# -*-coding:utf-8 -*-
import json
import logging
import math
from copy import deepcopy
from numbers import Real
from typing import Optional

from envengine.action_validation import IllegalActionError
from envengine.sdk.base_struct.Message import Command
from envengine.sdk.base_struct.profile.profile import Profile
from envengine.sdk.base_struct.Entity.EntityExt import EntityExt
from envengine.common.BaseStruct import Vector3d
from .decorator.simulator_decorator import Simulator
from .interfaces.isimulator import ISimulator
from ..common import SimmerCommandType
from ..sdk.writer import write_event
from blue_defense.base import ThreatTrack, distance_m

logger = logging.getLogger(__name__)

class SimulatorFactory:
    """
    仿真器工厂
    负责创建、管理和查询仿真器实例

    Attributes:
        red_sat_max_use_count: 天眼最大使用次数
        red_sat_use_count: 天眼已使用次数
        sat_use_step: 天眼使用时间（时间步）
        _satellite_use_end_step: 本次天眼使用结束时间
    """

    ENTITY_SIMULATOR_MAP = {
        21000: "DestroyerSimulator",
        21001: "AssaultSimulator",
        21002: "ScavengerSimulator",
        9202: "EyeSimulator",
        9400: "HomeHiveSimulator",
        9500: "DarkHiveSimulator",
        9600: "SentryHiveSimulator",
        24000: "SwarmSimulator",
        44000: "DetectorSimulator",
        35000: "DefendCommanderSimulator"
    }

    def __init__(self, profile: Profile):
        self._profile = profile
        self._simulators: dict[int, ISimulator] = {}  # 按ID索引
        self._simulators_by_type: dict[int, list[ISimulator]] = {}  # 按类型索引
        self._simulators_by_side: dict[int, list[ISimulator]] = {}  # 按阵营索引
        self._command_queue: list[Command] = []  # 存储待处理的指令
        self.sim_step = profile.imagineProfile.simStep  # 引擎仿真步长
        self.sim_time = 0  # 当前仿真时间
        self.current_step = 0 # 当前时间步

        # 初始化所有仿真器
        self._initialize_simulators()
        self._capture_public_red_targets()

        # 当前仿真轮次
        self.current_round = 0

        # 目标命中关系，记录击中每个目标的飞行器信息
        self.target_hit_relation:dict[int, list] = {}

        # 天眼使用情况
        self.red_sat_use_count = 0
        self._satellite_use_end_step = 0
        if self.profile and self.profile.imagineProfile:
            # self.red_sat_max_use_count = max(0, self.profile.imagineProfile.satelliteMaxUseCount)
            self.red_sat_max_use_count = len(self.get_simulators_by_type(9202))
            self.sat_use_step = max(0, self.profile.imagineProfile.satelliteUseStep)

    @property
    def profile(self)->Profile:
        """当前想定"""
        return self._profile

    @property
    def command_queue(self):
        return self._command_queue

    def _blue_commander(self):
        commanders = self.get_simulators_by_type(35000)
        return commanders[0] if commanders else None

    @staticmethod
    def _validate_blue_track(track:ThreatTrack|None, observed_ids)->ThreatTrack|None:
        if track is None:
            return None
        if not isinstance(track, ThreatTrack):
            raise TypeError("blue target queries must return ThreatTrack records")
        if type(track.target_id) is not int or track.target_id not in observed_ids:
            return None
        for vector in (track.pos, track.vel):
            if not isinstance(vector, Vector3d):
                raise TypeError("blue target queries must return Vector3 positions and velocities")
            for value in (vector.x, vector.y, vector.z):
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    raise ValueError("blue target queries must return finite positions and velocities")
        return track

    def get_blue_track(self, target_id: int, sim_step: int):
        """向当前蓝方查询已探测目标；引擎不决定记忆时长或预测方法。"""
        commander = self._blue_commander()
        if commander is None or commander.defense_controller is None:
            return None
        if target_id not in commander._observed_target_ids:
            return None
        track = self._validate_blue_track(
            commander.defense_controller.get_track(target_id, sim_step),
            commander._observed_target_ids,
        )
        if track is not None and track.target_id != target_id:
            raise ValueError("blue target query returned a different target_id")
        return track

    def nearest_blue_track(self, position, max_range_m: float, sim_step: int):
        """从蓝方维护的目标状态中选择最近者，相同距离按编号排序。"""
        commander = self._blue_commander()
        if commander is None or commander.defense_controller is None:
            return None
        candidates = []
        for item in commander.defense_controller.get_tracks(sim_step):
            track:ThreatTrack|None = self._validate_blue_track(item, commander._observed_target_ids)
            if track is None:
                continue
            distance = distance_m(position, track.pos)
            if distance <= max_range_m:
                candidates.append((distance, track.target_id, track))
        return min(candidates, key=lambda item: item[:2])[2] if candidates else None

    def _initialize_simulators(self):
        """初始化所有仿真器"""
        entity_ids = set()
        for entity_ext in self._profile.imagineProfile.entityList:
            entity = entity_ext.entity
            if entity.id in entity_ids:
                raise ValueError(f"场景包含重复实体编号 {entity.id}（类型 {entity.entityType}）")
            entity_ids.add(entity.id)

        for entity_ext in self._profile.imagineProfile.entityList:
            # 创建仿真器实例（可以根据entityType创建不同类型的仿真器）
            entity_type: int = entity_ext.entity.entityType
            try:
                class_name: str | None = self._get_simulator_class_name_by_entity_type(entity_type)
                if class_name is None:
                    raise ValueError(f"未找到实体 {entity_ext.entity.id}（类型 {entity_type}）的仿真器类名")
                simulator = self._create_simulator(class_name, entity_ext)
                # 注册到工厂
                self._register_simulator(simulator)
            except Exception as exc:
                raise RuntimeError(
                    f"创建实体 {entity_ext.entity.id}（类型 {entity_type}）失败: {exc}"
                ) from exc

        logging.info(
            f"[仿真器工厂] 初始化完成: 共{len(self._simulators)}个实体, "
            f"分别是{[i.entity_ext.entity.nameChn for i in self._simulators.values()]}"
        )

    def _get_simulator_class_name_by_entity_type(self, entity_type: int) -> str | None:
        """
        根据实体类型获取对应的仿真器类名
        :param entity_type: 实体类型
        :return: 仿真器类名
        """
        if entity_type in self.ENTITY_SIMULATOR_MAP:
            return self.ENTITY_SIMULATOR_MAP[entity_type]

        return None

    def _create_simulator(self, class_name: str, entity_ext: EntityExt) -> ISimulator:
        """
        根据实体类型创建对应的仿真器
        :param entity_ext: 实体扩展信息
        :return: 仿真器实例
        """
        return Simulator.create(class_name, entity_ext, self._send_command_callback, self._send_events_callback,
                                simulator_factory=self)

    def _register_simulator(self, simulator: ISimulator):
        """注册仿真器到索引"""
        id = simulator.entity_ext.entity.id
        entity_type = simulator.entity_ext.entity.entityType
        side_id = simulator.entity_ext.entity.sideId

        if id in self._simulators:
            raise ValueError(f"实体编号 {id}（类型 {entity_type}）已注册")

        # 按ID存储
        self._simulators[id] = simulator

        # 按类型分组
        if entity_type not in self._simulators_by_type:
            self._simulators_by_type[entity_type] = []
        self._simulators_by_type[entity_type].append(simulator)

        # 按阵营分组
        if side_id not in self._simulators_by_side:
            self._simulators_by_side[side_id] = []
        self._simulators_by_side[side_id].append(simulator)

    def _send_command_callback(self, commands: list[Command]) -> None:
        """
        仿真器发送指令的回调，用于将指令加入待处理的指令队列
        :param commands:
        :return:
        """
        if commands:
            self._command_queue.extend(commands)

    def process_commands(self):
        """
        引擎调用： 分发并执行队列中的所有指令
        :return:
        """
        if not self._command_queue:
            return
        for command in self._command_queue:
            target_sim = self.get_simulator_by_id(command.executorId)
            if target_sim:
                if command.commandTypeId == SimmerCommandType.DAMAGE:
                    command = self.process_hit(command)

                    prev_trigger = self.get_simulator_by_id(command.prevTriggerId)
                    if prev_trigger:
                        self.target_hit_relation.setdefault(command.executorId,[]).append({
                            "id":prev_trigger.entity_ext.entity.id,
                            "entity_type":prev_trigger.entity_ext.entity.entityType,
                            "sim_step":prev_trigger.current_step,
                            "velEcf":prev_trigger.entity_ext.entity.velEcf,
                            "posEcf":prev_trigger.entity_ext.entity.posEcf,
                        })
                target_sim.command_received(command)
                # if command.commandTypeId == SimmerCommandType.DAMAGE:
                #     print(command)
        self._command_queue.clear()

    def process_hit(self, command):
        """
        命中率映射表：后序需要提取成配置文件，新增不同entityType模型不同模型
        :return:
        """

        """
        21000 毁灭者
        21001 突击者
        21002 清道夫
        
        9400 母巢
        9500 暗巢
        9600 哨卫巢
        
        1、使用天眼期间，全体人族伤害提升 20%
        2、夹击：毁灭者与突击者先后命中虫巢（母巢、哨卫巢、暗巢），且速度夹角大于30度，时间间隔小于20时间步，后命中者伤害提升20%
        """

        # 红方伤害数值表
        damage_point_table = {
            21000:{
                9400:15,
                9600:15,
                9500:0
            },
            21001:{
                9400:5,
                9600:5,
                9500:0
            },
            21002:{
                9400:0,
                9600:0,
                9500:1
            }
        }

        # 伤害来源
        prev_trigger_id = command.prevTriggerId
        prev_simulator = self.get_simulator_by_id(prev_trigger_id)
        if not prev_simulator:
            return command

        prev_simulator_type = prev_simulator.entity_ext.entity.entityType

        # 被击中的对象
        executor_id = command.executorId
        executor_simulator = self.get_simulator_by_id(executor_id)
        if not executor_simulator:
            return command
        executor_simulator_type = executor_simulator.entity_ext.entity.entityType

        # 排除人族自爆造成的友军伤害
        if prev_simulator_type not in damage_point_table:
            return command
        if executor_simulator_type not in damage_point_table[prev_simulator_type]:
            return command

        # 伤害提升
        hit_rate = self.recalculate_rate(prev_simulator, executor_simulator)

        # 记录伤害
        damage_point = damage_point_table[prev_simulator_type][executor_simulator_type]
        command.commandAttributes = json.dumps({"cmd": {"damagePoint": damage_point * hit_rate}})
        return command

    def recalculate_rate(self, prev_simulator: ISimulator | None, executor_simulator: ISimulator | None):
        """
        命中率调整
        :param prev_simulator:      进攻方
        :param executor_simulator:  被集中目标
        :return:
        """

        hit_rate = 1

        if not executor_simulator or not prev_simulator:
            return hit_rate

        # 使用天眼期间，全体人族伤害提升20%
        if self.is_using_satellite():
            hit_rate *= 1.2

        # 夹击，提升伤害 20%
        if self.is_pincer_attack(prev_simulator, executor_simulator):
            hit_rate *= 1.2

        return hit_rate

    def is_pincer_attack(self, prev_simulator: ISimulator, executor_simulator: ISimulator)->bool:
        """
        是否夹击
        毁灭者与突击者先后命中虫巢（母巢、哨卫巢、暗巢），且速度夹角大于一定角度，时间间隔小于等于一定时间步

        :param prev_simulator: 进攻方
        :param executor_simulator: 被击中目标
        :return: 新的命中率
        """

        """
        21000 毁灭者
        21001 突击者
        21002 清道夫
        
        9400 母巢
        9500 暗巢
        9600 哨卫巢
        """

        # 仅 毁灭者和突击者 可以夹击
        if prev_simulator.entity_ext.entity.entityType not in [21000, 21001]:
            return False

        # 第一个命中者
        if executor_simulator.entity_ext.entity.id not in self.target_hit_relation:
            return False

        # 时间间隔
        step_interval = self.profile.imagineProfile.pincerAttackIntervalStep
        min_angle = self.profile.imagineProfile.pincerAttackMinAngle # 最小入射夹角（度）

        for item in self.target_hit_relation[executor_simulator.entity_ext.entity.id]:
            if prev_simulator.current_step - item["sim_step"] <= step_interval and self.get_vector_angle(prev_simulator.entity_ext.entity.velEcf, item["velEcf"]) > min_angle:
                return True

        return False

    @staticmethod
    def get_vector_angle(vector1: Vector3d, vector2: Vector3d) -> float:
        """
        计算两个向量的夹角
        :param vector1: 向量1
        :param vector2: 向量2
        :return: 夹角（度）
        """
        # 点积
        dot = vector1.x * vector2.x + vector1.y * vector2.y + vector1.z * vector2.z
        # 模长
        norm1 = math.sqrt(vector1.x ** 2 + vector1.y ** 2 + vector1.z ** 2)
        norm2 = math.sqrt(vector2.x ** 2 + vector2.y ** 2 + vector2.z ** 2)
        # 零向量时夹角视为 0 度
        if norm1 == 0 or norm2 == 0:
            return 0.0
        # 余弦值（截断到 [-1, 1] 防止浮点误差）
        cos_theta = max(-1.0, min(1.0, dot / (norm1 * norm2)))
        return math.degrees(math.acos(cos_theta))

    def process_ai_commands(self, ai_commands: list[Command]):
        """Validate the complete red action batch before changing simulation state."""
        validated = [self.validate_red_command(command) for command in ai_commands]
        for ai_command in validated:
            target_sim = self.get_simulator_by_id(ai_command.executorId)
            if ai_command.commandTypeId == SimmerCommandType.EXECUTE_SATELLITE_DETECTION:
                # 使用天眼是一个全局计数、全局视角的事件
                self._process_missile_use_satellite(ai_command, target_sim)
            else:
                target_sim.command_received(ai_command)

    def _capture_public_red_targets(self) -> None:
        """Keep the opening public positions separate from live blue entities."""
        self._public_red_targets = {
            entity.id: (entity.entityType, deepcopy(entity.posEcf))
            for simulator in self.get_all_simulators()
            for entity in (simulator.entity_ext.entity,)
            if entity.sideId == 1 and entity.entityType in (9400, 9600)
        }

    def validate_red_command(self, command: Command) -> Command:
        """Resolve target intent using only the executor's legally received tracks.

        A track action names an entity; the environment supplies its last known
        position. A waypoint action names a map point and never queries hidden
        entities. Detection history remains usable when communication is lost.
        """
        if not isinstance(command, Command):
            raise IllegalActionError("Red actions must be converted into Command objects")
        if isinstance(command.executorId, bool) or not isinstance(command.executorId, int):
            raise IllegalActionError("A red command requires an integer executorId")
        simulator = self.get_simulator_by_id(command.executorId)
        if simulator is None:
            raise IllegalActionError(f"Unknown red executor: {command.executorId}")
        entity = simulator.entity_ext.entity
        if (entity.sideId != 0 or entity.entityType not in (21000, 21001, 21002)
                or not entity.isVisible or entity.survivePoints <= 0):
            raise IllegalActionError(f"Executor {entity.id} is not an active red combat unit")

        allowed = {
            SimmerCommandType.SET_DESIRED_ACC_Z,
            SimmerCommandType.SET_DESIRED_VEL_X,
            SimmerCommandType.EXECUTE_SATELLITE_DETECTION,
            SimmerCommandType.CHANGE_MISSILE_TARGET,
        }
        if command.commandTypeId not in allowed:
            raise IllegalActionError(f"Unsupported red command: {command.commandTypeId}")
        resolved = deepcopy(command)
        attributes = resolved.commandAttributes
        if not isinstance(attributes, dict):
            raise IllegalActionError("Red command attributes must be an object")

        if command.commandTypeId == SimmerCommandType.CHANGE_MISSILE_TARGET:
            intent = attributes.get("intent")
            if intent == "track":
                if attributes.get("target") is not None:
                    raise IllegalActionError("A track command supplies target_id, not a position")
                target_id = attributes.get("target_id")
                if isinstance(target_id, bool) or not isinstance(target_id, int):
                    raise IllegalActionError("A track command requires an integer target_id")
                track = entity.detectInfo.get(target_id)
                if track is not None:
                    target_type, target_pos = track.entity_type, track.pos
                elif target_id in self._public_red_targets:
                    target_type, target_pos = self._public_red_targets[target_id]
                else:
                    raise IllegalActionError(f"Target {target_id} is unknown to executor {entity.id}")
                target_types = (9400, 9600)
                if entity.entityType == 21002:
                    target_types = (9500,)

                if target_type not in target_types:
                    raise IllegalActionError(f"Target {target_id} has no valid attack role for executor {entity.id}")
                attributes["target"] = {
                    "x": float(target_pos.x), "y": float(target_pos.y), "z": float(target_pos.z),
                }
                self._validate_target_position(attributes["target"], check_bounds=False)
            elif intent == "waypoint":
                if attributes.get("target_id") is not None:
                    raise IllegalActionError("A waypoint command supplies a position, not target_id")
                self._validate_target_position(attributes.get("target"), check_bounds=True)
            else:
                raise IllegalActionError("A target command requires intent='track' or intent='waypoint'")
        elif command.commandTypeId in (SimmerCommandType.SET_DESIRED_ACC_Z, SimmerCommandType.SET_DESIRED_VEL_X):
            field = "acc_z" if command.commandTypeId == SimmerCommandType.SET_DESIRED_ACC_Z else "vel_x"
            value = attributes.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise IllegalActionError(f"{field} must be finite")
        return resolved

    def _validate_target_position(self, position, *, check_bounds: bool) -> None:
        if not isinstance(position, dict):
            raise IllegalActionError("A waypoint command requires a target position")
        for axis in ("x", "y", "z"):
            value = position.get(axis)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise IllegalActionError(f"Target {axis} must be finite")
        if check_bounds:
            area = self.profile.imagineProfile.mapArea
            if not (area.xMin <= position["x"] <= area.xMax
                    and area.yMin <= position["y"] <= area.yMax):
                raise IllegalActionError("Waypoint lies outside the map")

    def _process_missile_use_satellite(self, command: Command, target_simulator: ISimulator):
        """
        处理使用天眼的指令
        :param command:
        :return:
        """

        if self.red_sat_use_count >= self.red_sat_max_use_count:
            logger.warning(f"使用天眼次数已经超出最大使用次数，来自【{target_simulator.entity_ext.entity.nameChn}】的天眼使用指令无效")
            return

        self.red_sat_use_count += 1
        logger.info(f"entity_id:{target_simulator.entity_ext.entity.id}, name:{target_simulator.entity_ext.entity.nameChn} 使用天眼，剩余次数：{self.red_sat_max_use_count - self.red_sat_use_count}")

        # 每次指令可以使用天眼 Y 分钟
        self._satellite_use_end_step = self.current_step + self.sat_use_step

    def is_using_satellite(self) -> bool:
        """
        是否正在使用天眼
        :return:
        """
        # 结束步不包含在窗口内；初始及重置时结束步为零，天眼保持关闭。
        return self.red_sat_use_count > 0 and self.current_step < self._satellite_use_end_step

    def _send_events_callback(self, event: dict):
        """
        即时发送
        :param event: 事件
        :return:
        """
        write_event(event, str(self.current_round) + ".json")
        # logging.info(f"[仿真器工厂] 事件显示: {event}")

    def get_simulator_by_id(self, id: int) -> Optional[ISimulator]:
        """
        按ID获取仿真器
        :param id: 实体ID
        :return: 仿真器实例，不存在返回None
        """
        return self._simulators.get(id)

    def get_simulators_by_type(self, entity_type: int) -> list[ISimulator]:
        """
        按类型获取仿真器列表
        :param entity_type: 实体类型
        :return: 仿真器列表
        """
        return self._simulators_by_type.get(entity_type, [])

    def get_lived_simulators_by_type(self, entity_type: int) -> list[ISimulator]:
        """
        按类型获取有生命的仿真器列表
        :param entity_type: 实体类型
        :return: 仿真器列表
        """
        simulators: list[ISimulator] = self._simulators_by_type.get(entity_type, [])

        return [simulator for simulator in simulators if simulator.entity_ext.entity.survivePoints > 0]

    def get_simulators_by_side(self, side_id: int) -> list[ISimulator]:
        """
        按阵营获取仿真器列表
        :param side_id: 阵营ID
        :return: 仿真器列表
        """
        return self._simulators_by_side.get(side_id, [])

    def get_all_simulators(self) -> list[ISimulator]:
        """获取所有仿真器"""
        return list(self._simulators.values())

    def get_all_lived_simulators(self) -> list[ISimulator]:
        """获取所有有生命的仿真器"""
        simulators: list[ISimulator] = list(self._simulators.values())
        return [simulator for simulator in simulators if simulator.entity_ext.entity.survivePoints > 0]

    def get_simulator_count(self) -> int:
        """获取仿真器总数"""
        return len(self._simulators)

    def get_profile_entity_count_by_type(self, entity_type: int):
        """获取想定中的某种类型实体个数"""
        return sum(1 for e in self.profile.imagineProfile.entityList if e.entity.entityType == entity_type)

    def update_sim_time(self, sim_time:float, current_step:int):
        self.sim_time = sim_time
        self.current_step = current_step
        for simulator in self._simulators.values():
            simulator.sim_time = sim_time
            simulator.current_step = self.current_step

    def reset_all(self):
        """重置所有仿真器"""
        # 必须先重置所有仿真器，再统一进行初始化
        for simulator in self._simulators.values():
            simulator.reset()

        for simulator in self._simulators.values():
            simulator.init_model()

        self._capture_public_red_targets()

        self._command_queue.clear()
        self.current_round += 1
        self.target_hit_relation.clear()
        self._satellite_use_end_step = 0
        self.red_sat_use_count = 0
        logging.info("[仿真器工厂] 所有仿真器已重置")

    def start_red_missions(self) -> None:
        """Start every deployed red flight model exactly once."""

        for entity_type in (21000, 21001, 21002):
            for simulator in self.get_simulators_by_type(entity_type):
                simulator.start_mission()

    def remove_simulator(self, id: int) -> bool:
        """
        移除仿真器
        :param id: 实体ID
        :return: 是否成功移除
        """
        if id not in self._simulators:
            return False

        simulator = self._simulators.pop(id)

        # 从类型索引中移除
        if simulator.entity_ext.entity.entityType in self._simulators_by_type:
            self._simulators_by_type[simulator.entity_ext.entity.entityType] = [
                s for s in self._simulators_by_type[simulator.entity_ext.entity.entityType]
                if s.entity_ext.entity.id != id
            ]

        # 从阵营索引中移除
        if simulator.entity_ext.entity.sideId in self._simulators_by_side:
            self._simulators_by_side[simulator.entity_ext.entity.sideId] = [
                s for s in self._simulators_by_side[simulator.entity_ext.entity.sideId]
                if s.entity_ext.entity.id != id
            ]

        return True

    def modify_simulator_position(self, entity_id: int, pos: Vector3d) -> bool:
        """
        修改仿真器位置
        :param entity_id: 实体id
        :param pos: 新的位置
        :return:
        """
        if entity_id not in self._simulators:
            return False

        self._simulators[entity_id].set_position(pos)
        return True

    def modify_simulator_speed(self, entity_id: int, speed: float) -> bool:
        """
        修改仿真器速度
        :param entity_id: 模型id
        :param speed: 新的速度
        :return:
        """
        if entity_id not in self._simulators:
            return False

        self._simulators[entity_id].set_speed(speed)
        return True
