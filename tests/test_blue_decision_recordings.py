from dataclasses import asdict
from collections import Counter
import gzip
from importlib import import_module
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import envengine
from envengine.common.BaseStruct import Vector3d
from blue_defense.base import (
    BlueClock, DefendedAsset, InterceptorState, OwnEntityState,
    ScheduledInterceptorAssignment, ThreatTrack,
)
from blue_defense.shared.information import PolicyObservation
from blue_defense.shared.registry import build_blue_policy


def entity(cls, row):
    return cls(**{key: Vector3d(**value) if key in (
        'pos', 'vel', 'launch_pos', 'estimated_intercept_pos',
    ) and value is not None else value
                  for key, value in row.items()})


def observation(row):
    return PolicyObservation(
        step=row['step'], clock=BlueClock(**row['clock']),
        targets=tuple(entity(ThreatTrack, r) for r in row['targets']),
        interceptors=tuple(entity(InterceptorState, r) for r in row['interceptors']),
        own_entities=tuple(entity(OwnEntityState, r) for r in row['own_entities']),
        assets=tuple(entity(DefendedAsset, r) for r in row['assets']),
        launched_map={int(key): value for key, value in row['launched_map'].items()},
    )


class RecordedBlueDecisionTests(unittest.TestCase):
    def test_real_h03_b4_solver_limit_uses_valid_repeatable_b3_assignments(self):
        with gzip.open(ROOT / 'tests/fixtures/blue_decision_recordings.json.gz', 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
        case = next(case for case in data['cases']
                    if case['blue'] == 'B4' and case['observation']['step'] == 200)
        obs = observation(case['observation'])
        policy = build_blue_policy('b4_joint_timing_assignment')
        expected = build_blue_policy('b3_min_cost_assignment').decide(obs)
        self.assertTrue(expected)
        available_ids = {item.interceptor_id for item in obs.interceptors if item.available}
        target_ids = {item.target_id for item in obs.targets}
        # 使用真实求解器和真实观测，零秒预算直接覆盖限额分支，不模拟求解结果。
        policy.SOLVE_TIME_LIMIT_S = 0.0
        for _ in range(3):
            actual = policy.decide(obs)
            self.assertEqual(actual, expected)
            self.assertTrue(policy.last_solve_stats['fallback'])
            self.assertEqual(policy.last_solve_stats['solver_status'], 1)
            self.assertEqual(policy.last_solve_stats['fallback_reason'], 'solver_limit')
            # 候补没有最优性差距，不能用 Infinity 污染严格 JSON 日志。
            self.assertNotIn('mip_gap', policy.last_solve_stats)
            json.dumps(policy.last_solve_stats, allow_nan=False)
            self.assertEqual(len({item.interceptor_id for item in actual}), len(actual))
            self.assertTrue({item.interceptor_id for item in actual} <= available_ids)
            self.assertTrue({item.target_id for item in actual} <= target_ids)
            for target_id, count in Counter(item.target_id for item in actual).items():
                self.assertLessEqual(count + len(obs.launched_map.get(target_id, [])),
                                     policy.max_shots_per_target)

        # 恢复正式预算后，必须给出原有最优计划或明确的 B3 候补结果。
        policy.SOLVE_TIME_LIMIT_S = type(policy).SOLVE_TIME_LIMIT_S
        for _ in range(3):
            actual = policy.decide(obs)
            if policy.last_solve_stats['fallback']:
                self.assertEqual(actual, expected)
            else:
                self.assertTrue(policy.last_solve_stats['optimal'])
                self.assertEqual([asdict(item) for item in actual], case['expected'])

    def test_real_h03_optimal_decisions_preserve_reference_assignments(self):
        # 原版运动模型真实对局的决策输入；期望动作由优化前代码生成。
        with gzip.open(ROOT / 'tests/fixtures/blue_decision_recordings.json.gz', 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
        policies = {
            'B3': build_blue_policy('b3_min_cost_assignment'),
            'B4': build_blue_policy('b4_joint_timing_assignment'),
            'B5': build_blue_policy('b5_successive_depth_coordination'),
            'B6': build_blue_policy('b6_mixed_fire_coordination'),
        }
        # 精确指令回归比较最优解，单独提供测试求解预算；整局验证保留生产的3秒时限。
        for blue in ('B4', 'B5', 'B6'):
            policies[blue].SOLVE_TIME_LIMIT_S = 30.0
        self.assertEqual({case['blue'] for case in data['cases']}, {'B3', 'B4', 'B5', 'B6'})
        for case in data['cases'] + data['cases'][:1]:
            with self.subTest(blue=case['blue'], step=case['observation']['step']):
                policy = policies[case['blue']]
                if case['blue'] in ('B5', 'B6'):
                    # 还原该真实决策发生前的计划，比较相同输入与相同历史状态。
                    module = import_module(type(policy).__module__)
                    state_name = '_plans' if case['blue'] == 'B6' else '_engagements'
                    plan_type = module._TargetPlan if case['blue'] == 'B6' else module._Engagement
                    plans = {int(key): plan_type(**{
                        **value,
                        'first': entity(ScheduledInterceptorAssignment, value['first']),
                        'second': entity(ScheduledInterceptorAssignment, value['second']) if value['second'] else None,
                    }) for key, value in case['plans'].items()}
                    setattr(policy, state_name, plans)
                    policy._last_step = float('-inf') if case['last_step'] is None else case['last_step']
                actual = policy.decide(observation(case['observation']))
                if case['blue'] != 'B3' and case['expected']:
                    self.assertTrue(policy.last_solve_stats['optimal'], policy.last_solve_stats)
                self.assertEqual([asdict(item) for item in actual], case['expected'],
                                 getattr(policy, 'last_solve_stats', {}))
                if case['blue'] in ('B5', 'B6'):
                    self.assertEqual({str(key): asdict(value) for key, value in getattr(policy, state_name).items()},
                                     case['expected_plans'])


if __name__ == '__main__':
    unittest.main()
