# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Mapping
from heapq import heapify, heappop, heappush

from .shared.config import BlueDefenseConfig
from .shared.controller import BlueDefenseController
from ..base import (
    BlueObservation,
    BluePolicy,
    InterceptorAssignment,
    ThreatTrack,
    distance_m,
    speed_mps,
)


class B3MinCostAssignmentPolicy(BluePolicy):
    name = "b3_min_cost_assignment"

    def decide(self, observation: BlueObservation) -> list[InterceptorAssignment]:
        # 按编号保存可用自爆虫，并统计各目标剩余需求和本轮分配数量。
        assignments: list[InterceptorAssignment] = []
        available_by_id = {
            item.interceptor_id: item
            for item in self.available_interceptors(observation)
        }
        remaining_need = {
            target.target_id: self.remaining_need(observation, target.target_id)
            for target in observation.targets
        }
        assigned_count = {target.target_id: 0 for target in observation.targets}

        # 距离和紧迫度在本次决策内不变；原遍历顺序作为同代价时的优先级。
        interceptors = list(available_by_id.values())
        pairs = []
        for target_index, target in enumerate(observation.targets):
            if remaining_need[target.target_id] <= 0 or not interceptors:
                continue
            asset_cost = self._nearest_asset_distance(observation, target) * 0.05
            urgency_cost = self._target_urgency(observation, target) * 100000.0
            for interceptor_index, interceptor in enumerate(interceptors):
                approach_cost = distance_m(interceptor.pos, target.pos) / 1200.0 * 1000.0 + asset_cost
                pairs.append((approach_cost + 0.0 - urgency_cost, target_index,
                              interceptor_index, 0, approach_cost, urgency_cost))
        heapify(pairs)

        while pairs and available_by_id:
            _, target_index, interceptor_index, count, approach_cost, urgency_cost = heappop(pairs)
            target = observation.targets[target_index]
            interceptor = interceptors[interceptor_index]
            if interceptor.interceptor_id not in available_by_id or remaining_need[target.target_id] <= 0:
                continue
            current_count = assigned_count[target.target_id]
            # 追加分配只会增加代价，取出旧候选时更新后重新排序。
            if count != current_count:
                cost = approach_cost + current_count * 50000.0 - urgency_cost
                heappush(pairs, (cost, target_index, interceptor_index, current_count,
                                approach_cost, urgency_cost))
                continue
            available_by_id.pop(interceptor.interceptor_id)
            remaining_need[target.target_id] -= 1
            assigned_count[target.target_id] += 1
            assignments.append(
                InterceptorAssignment(
                    interceptor_id=interceptor.interceptor_id,
                    target_id=target.target_id,
                )
            )

        return assignments

    @staticmethod
    def _nearest_asset_distance(observation: BlueObservation, target: ThreatTrack) -> float:
        if not observation.assets:
            return 0.0
        # 保护对象距离作为配对代价中的空间项。
        return min(distance_m(asset.pos, target.pos) for asset in observation.assets)

    @staticmethod
    def _target_urgency(observation: BlueObservation, target: ThreatTrack) -> float:
        if not observation.assets:
            return 1.0
        # 由最近保护对象价值与目标预计到达时间计算紧迫度。
        nearest_asset = min(observation.assets, key=lambda asset: distance_m(asset.pos, target.pos))
        eta = distance_m(nearest_asset.pos, target.pos) / speed_mps(target.vel, default=300.0)
        return nearest_asset.value / max(eta, 1.0)


class BlueDefense(BlueDefenseController):
    """当前蓝方算法的统一运行入口。"""

    def __init__(
        self,
        *,
        seed: int | None = None,
        asset_values: Mapping[int, float] | None = None,
    ):
        # 绑定本文件的策略名称，以共享种子和保护对象价值构造控制器。
        super().__init__(BlueDefenseConfig(
            policy_name="b3_min_cost_assignment",
            seed=seed,
            asset_values=dict(asset_values) if asset_values is not None else {},
        ))
