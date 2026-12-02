from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from research.qwen_shadow.features import serialize_chunk_observation, serialize_observation
from research.qwen_shadow.knowledge import KnowledgeBase
from research.qwen_shadow.counterfactual_data import (
    branch_return,
    checkpoint_config,
    mirror_environment,
    mirror_observation,
)


def observation() -> list[float]:
    values = [0.0] * 85
    values[0] = 1.0
    values[2] = 1.0
    values[5] = 1.0
    values[79] = 1.0
    values[82] = 1.0
    return values


class KnowledgeTests(unittest.TestCase):
    def test_no_threat_is_straight(self) -> None:
        decision = KnowledgeBase().decide(observation())
        self.assertEqual(decision.action, 1)
        self.assertEqual(decision.urgent_count, 0)

    def test_threat_mirror_swaps_left_and_right(self) -> None:
        left_side = observation()
        left_side[6:15] = [1.0, 0.05, 0.5, 0.866, 0.3, 0.5, 0.1, 0.05, 1.0]
        right_side = list(left_side)
        right_side[8] *= -1.0
        knowledge = KnowledgeBase()
        self.assertEqual(knowledge.decide(left_side).action, 2)
        self.assertEqual(knowledge.decide(right_side).action, 0)

    def test_symmetric_pincer_has_no_arbitrary_left_bias(self) -> None:
        pincer = observation()
        left = [1.0, 0.05, 0.5, 0.866, 0.3, 0.5, 0.1, 0.0, 1.0]
        right = list(left)
        right[2] *= -1.0
        pincer[6:15] = left
        pincer[15:24] = right
        self.assertEqual(KnowledgeBase().decide(pincer).action, 1)

    def test_serializer_uses_only_legal_vector(self) -> None:
        text = serialize_observation(observation())
        self.assertIn("SELF type=H", text)
        self.assertIn("THREATS none", text)
        self.assertIn("ANSWER one digit", text)

    def test_chunk_serializer_has_fixed_act_contract(self) -> None:
        text = serialize_chunk_observation(observation(), 4, [0, 2])
        self.assertIn("CURRENT_ALLOWED 0,2", text)
        self.assertIn("ACT: followed by 4 digits", text)
        self.assertNotIn("ANSWER one digit", text)

    def test_chunk_gate_interrupts_on_mask_change(self) -> None:
        from research.qwen_shadow.chunking import gate_snapshot, interruption_reason

        knowledge = KnowledgeBase()
        before = gate_snapshot(observation(), [True, True, True], knowledge)
        after = gate_snapshot(observation(), [True, False, True], knowledge)
        self.assertEqual(interruption_reason(before, after), "action_mask_changed")


class CaptureTests(unittest.TestCase):
    def test_capture_does_not_change_original_action(self) -> None:
        import research.qwen_shadow.capture as capture

        capture._INSTALLED = False

        class Policy:
            def select_action(self, actor, mask):
                return 2

        class Motion:
            def __init__(self):
                self.policy = Policy()

            def action(self, agent, goal):
                selected = self.policy.select_action(
                    np.asarray(observation(), dtype=np.float32),
                    np.asarray([True, True, True]),
                )
                return [0, agent.entity_id, (-1.0, 0.0, 1.0)[selected], 0]

        with tempfile.TemporaryDirectory() as directory:
            old = os.environ.get("QWEN_SHADOW_DURABLE_DIR")
            os.environ["QWEN_SHADOW_DURABLE_DIR"] = directory
            try:
                capture.install(SimpleNamespace(Motion=Motion))
                agent = SimpleNamespace(
                    latest_observation={"step": 4, "self": {"type": 21000}},
                    agent_id=7,
                    entity_id=11,
                )
                result = Motion().action(agent, [1.0, 2.0])
            finally:
                if old is None:
                    os.environ.pop("QWEN_SHADOW_DURABLE_DIR", None)
                else:
                    os.environ["QWEN_SHADOW_DURABLE_DIR"] = old
        self.assertEqual(result, [0, 11, 1.0, 0])
        files = list(Path(directory).glob("trace-*.jsonl")) if False else []
        # TemporaryDirectory has been removed; row validity is tested before exit below.

    def test_capture_row_is_written(self) -> None:
        import research.qwen_shadow.capture as capture

        capture._INSTALLED = False

        class Policy:
            def select_action(self, actor, mask):
                return 1

        class Motion:
            def __init__(self):
                self.policy = Policy()

            def action(self, agent, goal):
                selected = self.policy.select_action(
                    np.asarray(observation(), dtype=np.float32),
                    np.asarray([True, True, True]),
                )
                return [0, agent.entity_id, (-1.0, 0.0, 1.0)[selected], 0]

        with tempfile.TemporaryDirectory() as directory:
            os.environ["QWEN_SHADOW_DURABLE_DIR"] = directory
            capture.install(SimpleNamespace(Motion=Motion))
            agent = SimpleNamespace(
                latest_observation={"step": 8, "self": {"type": 21001}},
                agent_id=3,
                entity_id=5,
            )
            result = Motion().action(agent, [10.0, 20.0])
            path = next(Path(directory).glob("trace-*.jsonl"))
            row = json.loads(path.read_text().strip())
            os.environ.pop("QWEN_SHADOW_DURABLE_DIR", None)
        self.assertEqual(result[2], 0.0)
        self.assertEqual(row["ppo_action"], 1)
        self.assertEqual(row["knowledge_action"], 1)
        self.assertEqual(len(row["observation"]), 85)

    def test_capture_keeps_forced_mask_for_sequence_reconstruction(self) -> None:
        import research.qwen_shadow.capture as capture

        capture._INSTALLED = False

        class Policy:
            def select_action(self, actor, mask):
                return 1

        class Motion:
            def __init__(self):
                self.policy = Policy()

            def action(self, agent, goal):
                selected = self.policy.select_action(
                    np.asarray(observation(), dtype=np.float32),
                    np.asarray([False, True, False]),
                )
                return [0, agent.entity_id, (-1.0, 0.0, 1.0)[selected], 0]

        with tempfile.TemporaryDirectory() as directory:
            os.environ["QWEN_SHADOW_DURABLE_DIR"] = directory
            capture.install(SimpleNamespace(Motion=Motion))
            agent = SimpleNamespace(
                latest_observation={"step": 9, "self": {"type": 21001}},
                agent_id=3,
                entity_id=5,
            )
            Motion().action(agent, [10.0, 20.0])
            path = next(Path(directory).glob("trace-*.jsonl"))
            row = json.loads(path.read_text().strip())
            os.environ.pop("QWEN_SHADOW_DURABLE_DIR", None)
        self.assertTrue(row["forced_action"])
        self.assertEqual(row["legal_action_count"], 1)


class ChunkDataTests(unittest.TestCase):
    def test_windows_do_not_cross_missing_steps_or_entities(self) -> None:
        from research.qwen_shadow.build_chunk_sft_data import contiguous_windows

        rows = [
            {"entity_id": 1, "step": 1, "ppo_action": 0},
            {"entity_id": 1, "step": 2, "ppo_action": 1},
            {"entity_id": 1, "step": 4, "ppo_action": 2},
            {"entity_id": 2, "step": 1, "ppo_action": 2},
            {"entity_id": 2, "step": 2, "ppo_action": 2},
        ]
        windows = contiguous_windows(rows, 2)
        self.assertEqual(len(windows), 2)
        self.assertEqual(
            {(window[0]["entity_id"], window[0]["step"]) for window in windows},
            {(1, 1), (2, 1)},
        )


class QwenOverrideTests(unittest.TestCase):
    def test_chunk_cache_replaces_ppo_without_repeated_requests(self) -> None:
        import research.qwen_shadow.qwen_override as override

        override._INSTALLED = False
        requests = []
        original_predict = override.ChunkClient.predict

        def fake_predict(self, **kwargs):
            requests.append(kwargs["request_id"])
            return (0, 1, 2, 1), 5.0, 4.0

        override.ChunkClient.predict = fake_predict

        class Policy:
            def select_action(self, actor, mask):
                raise AssertionError("frozen PPO must not be called")

        class Motion:
            def __init__(self):
                self.policy = Policy()

            def action(self, agent, goal):
                selected = self.policy.select_action(
                    np.asarray(observation(), dtype=np.float32),
                    np.asarray([True, True, True]),
                )
                return [0, agent.entity_id, (-1.0, 0.0, 1.0)[selected], 0]

        try:
            with tempfile.TemporaryDirectory() as directory:
                os.environ["QWEN_CHUNK_OVERRIDE_DIR"] = directory
                override.install(SimpleNamespace(Motion=Motion))
                agent = SimpleNamespace(
                    latest_observation={"step": 1, "self": {"type": 21000}},
                    agent_id=7,
                    entity_id=11,
                )
                motion = Motion()
                executed = []
                for step in range(1, 5):
                    agent.latest_observation["step"] = step
                    executed.append(motion.action(agent, [1.0, 2.0])[2])
                rows = []
                for path in Path(directory).glob("trace-*.jsonl"):
                    rows.extend(json.loads(line) for line in path.read_text().splitlines())
        finally:
            override.ChunkClient.predict = original_predict
            os.environ.pop("QWEN_CHUNK_OVERRIDE_DIR", None)
        self.assertEqual(executed, [-1.0, 0.0, 1.0, 0.0])
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            [row["action_source"] for row in rows],
            ["qwen_new_chunk", "qwen_cached_chunk", "qwen_cached_chunk", "qwen_cached_chunk"],
        )
        self.assertTrue(all(not row["ppo_select_action_called"] for row in rows))


class CounterfactualDataTests(unittest.TestCase):
    def test_environment_clone_and_mirror_are_action_symmetric(self) -> None:
        from research.qwen_shadow.counterfactual_data import SetLocalAvoidEnv

        config, _ = checkpoint_config()
        environment = SetLocalAvoidEnv(
            config,
            stage=3,
            seed=41,
            threat_count_range=(2, 2),
            decoy_probability=0.0,
            delayed_wave_probability=0.0,
        )
        original, _ = environment.reset(seed=41)
        mirrored = mirror_environment(environment)
        np.testing.assert_allclose(
            mirrored.get_actor_obs(), mirror_observation(original), atol=2e-6, rtol=0
        )
        knowledge = KnowledgeBase()
        original_returns = [
            branch_return(environment, action, knowledge, horizon=8, gamma=0.99)[
                "discounted_return"
            ]
            for action in range(3)
        ]
        mirrored_returns = [
            branch_return(mirrored, action, knowledge, horizon=8, gamma=0.99)[
                "discounted_return"
            ]
            for action in range(3)
        ]
        np.testing.assert_allclose(
            original_returns, mirrored_returns[::-1], atol=2e-6, rtol=0
        )
        np.testing.assert_array_equal(environment.get_actor_obs(), original)


class LoraDataTests(unittest.TestCase):
    def test_evaluation_mirror_swaps_action_and_mask(self) -> None:
        from research.qwen_shadow.train_lora import _with_eval_mirrors

        row = {
            "sample_id": "example",
            "mirrored": False,
            "observation": observation(),
            "action_mask": [1, 1, 0],
            "teacher_action": 0,
            "source_state_sha256": "a" * 64,
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "state"},
                {"role": "assistant", "content": "0"},
            ],
        }
        original, mirrored = _with_eval_mirrors([row])
        self.assertIs(original, row)
        self.assertEqual(mirrored["teacher_action"], 2)
        self.assertEqual(mirrored["action_mask"], [0, 1, 1])
        self.assertEqual(mirrored["messages"][-1]["content"], "2")


if __name__ == "__main__":
    unittest.main()

