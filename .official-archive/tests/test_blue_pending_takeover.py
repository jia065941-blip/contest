from collections import Counter
from importlib import import_module
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import envengine
from blue_defense.shared.registry import build_blue_policy
from simulator import Simulator


class NativePendingTakeoverTests(unittest.TestCase):
    def test_solver_limit_preserves_real_pending_launches(self):
        # 用真实 H03、R7 和 B6 运行产生未来协同计划，再验证同一执行器的 B4 候补接管。
        module = import_module(type(build_blue_policy('b6_mixed_fire_coordination')).__module__)
        sim = Simulator({
            'agent': ROOT / 'user_agents/example/coordination/r7_v4_0_search_recovery.py',
            'scenario': ROOT / 'scenarios/H03.json',
            'seed': 7,
            'blue_mode': Path(module.__file__),
            'render_mode': 'none',
            'logging': {'enabled': False},
        })
        try:
            sim._logger = sim._create_logger()
            sim._initialize()
            commander, = sim._env.engine.simulator_factory.get_simulators_by_type(35000)
            for _ in range(600):
                _, _, done, info = sim._step()
                if done:
                    break
                obs = commander._build_blue_observation()
                if commander.pending_launches and any(item.available for item in obs.interceptors):
                    break
            self.assertTrue(commander.pending_launches, info)
            pending = dict(commander.pending_launches)
            launched_before = {key: tuple(value) for key, value in commander.launched_list.items()}
            controller = commander.defense_controller
            # 只切换算法及其真实求解预算；单位状态、探测信息和排队计划全部来自刚运行的对局。
            controller._policy = build_blue_policy('b4_joint_timing_assignment')
            controller._policy.SOLVE_TIME_LIMIT_S = 0.0
            controller._last_decision_step = float('-inf')
            commander._decide_from_information()
            self.assertTrue(controller._policy.last_solve_stats['fallback'])
            self.assertEqual(commander.pending_launches, pending)
            new_launches = [item for target_id, ids in commander.launched_list.items()
                            for item in ids if item not in launched_before.get(target_id, ())]
            self.assertTrue(new_launches)
            self.assertEqual(len(new_launches), len(set(new_launches)))
            self.assertTrue(set(new_launches).isdisjoint(pending))
            counts = Counter(item.target_id for item in pending.values())
            counts.update({key: len(value) for key, value in commander.launched_list.items()})
            self.assertTrue(all(count <= controller._policy.max_shots_per_target
                                for count in counts.values()), counts)
        finally:
            sim._close()


if __name__ == '__main__':
    unittest.main()
