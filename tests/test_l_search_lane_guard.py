"""Contract tests for the component-local per-lane search guard."""

import unittest

from user_agents.cz_ppo.l_search.lane_guard import LaneSearchGuard


def _unit(key, lane, *, keeper=False, role="L"):
    return {
        "unit_key": key,
        "role": role,
        "task": {
            "kind": "search" if role == "L" else "attack",
            "lane": lane,
            "search_keeper": keeper,
        },
    }


def _report(*, kind="search", lane=0, target_id=None, visible=True, health=1):
    return {
        "visible": visible,
        "health": health,
        "task": {"kind": kind, "lane": lane, "target_id": target_id},
    }


class LaneSearchGuardTest(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "search": {"lane_count": 2},
            "units": [
                _unit("L000", 0, keeper=True),
                _unit("L001", 1, keeper=True),
                _unit("L002", 0),
                _unit("L003", 1),
                _unit("H000", 0, role="H"),
            ],
        }
        self.guard = LaneSearchGuard(self.plan, enabled=True)

    def test_one_static_keeper_is_protected_per_lane(self):
        decision = self.guard.decision({
            "L000": _report(lane=0),
            "L001": _report(lane=1),
            "L002": _report(lane=0),
            "L003": _report(lane=1),
        })
        self.assertEqual(decision.protected_keys, frozenset({"L000", "L001"}))
        self.assertEqual(decision.active_lanes, (0, 1))
        self.assertEqual(decision.borrowable_keys, frozenset({"L000", "L001"}))

    def test_next_same_lane_wave_inherits_when_keeper_is_absent(self):
        decision = self.guard.decision({
            "L002": _report(lane=0),
            "L003": _report(lane=1),
        })
        self.assertEqual(decision.protected_keys, frozenset({"L002", "L003"}))
        self.assertEqual(decision.borrowable_keys, frozenset())

    def test_committed_or_dead_units_are_not_search_keepers(self):
        decision = self.guard.decision({
            "L000": _report(kind="attack", lane=0, target_id=99),
            "L002": _report(lane=0),
            "L001": _report(lane=1, health=0),
        })
        self.assertEqual(decision.protected_keys, frozenset({"L002"}))

    def test_filter_preserves_three_role_proposal_for_prior_replacement(self):
        current = {
            "L000": _report(lane=0),
            "L002": _report(lane=0),
            "H000": {"visible": True, "health": 1, "task": {"kind": "attack"}},
        }
        response = {
            "memory": {"x": 1},
            "orders": {
                "L000": {"kind": "attack", "target_ref": "D9"},
                "L002": {"kind": "attack", "target_ref": "D9"},
                "H000": {"kind": "attack", "target_ref": "T1"},
            },
        }
        filtered, decision = self.guard.filter_orders(response, current)
        self.assertEqual(decision.protected_keys, frozenset({"L000"}))
        self.assertIn("L000", filtered["orders"])
        self.assertIn("L002", filtered["orders"])
        self.assertIn("H000", filtered["orders"])
        self.assertIn("L000", response["orders"])

    def test_prior_replacement_cannot_select_protected_key(self):
        decision = self.guard.decision({"L000": _report(lane=0)})
        self.assertFalse(self.guard.prior_eligible("L000", True, decision))
        self.assertFalse(self.guard.allow_replacement("L000", decision))
        self.assertTrue(self.guard.prior_eligible("L002", True, decision))


if __name__ == "__main__":
    unittest.main()
