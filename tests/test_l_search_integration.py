"""The opt-in route adapter must alter only L search waypoints."""

import copy
import unittest

from user_agents.cz_ppo.l_search.integration import (
    install_search_route_override,
    simplify_route_waypoints,
)
from user_agents.example.common.contracts import Position


class _IdentityAdapter:
    x_min, x_max, y_min, y_max = 0.0, 20_000.0, 0.0, 12_000.0

    @staticmethod
    def to_new_point(point):
        return [float(point[0]), float(point[1])]

    @staticmethod
    def to_old_point(point):
        return [float(point[0]), float(point[1]), float(point[2])]


class LSearchIntegrationTest(unittest.TestCase):
    def test_collinear_route_samples_are_removed_but_turn_is_retained(self):
        route = simplify_route_waypoints((
            Position(0, 0),
            Position(1, 0),
            Position(2, 0),
            Position(2, 1),
            Position(2, 2),
        ))
        self.assertEqual(route, (Position(0, 0), Position(2, 0), Position(2, 2)))

    def test_only_l_search_waypoints_change(self):
        plan = {
            "satellite": {"planned_trigger_s": 200},
            "units": [
                {
                    "unit_key": "H000",
                    "role": "H",
                    "deployment": [100.0, 100.0, 3000.0],
                    "task": {"kind": "attack", "target_ref": "T001"},
                },
                {
                    "unit_key": "L000",
                    "role": "L",
                    "deployment": [500.0, 1000.0, 2000.0],
                    "task": {
                        "kind": "search",
                        "waypoints": [[19_000.0, 1000.0]],
                        "search_keeper": True,
                    },
                },
                {
                    "unit_key": "L001",
                    "role": "L",
                    "deployment": [500.0, 11_000.0, 2000.0],
                    "task": {
                        "kind": "search",
                        "waypoints": [[19_000.0, 11_000.0]],
                        "search_keeper": False,
                    },
                },
            ],
        }
        before_h = copy.deepcopy(plan["units"][0])
        before_satellite = copy.deepcopy(plan["satellite"])
        summary = install_search_route_override(
            plan,
            {"H000": 10, "L000": 11, "L001": 12},
            _IdentityAdapter(),
        )
        self.assertTrue(summary["active"])
        self.assertEqual(plan["units"][0], before_h)
        self.assertEqual(plan["satellite"], before_satellite)
        self.assertTrue(plan["units"][1]["task"]["search_keeper"])
        self.assertFalse(plan["units"][2]["task"]["search_keeper"])
        self.assertIn("l_search_v1_route_id", plan["units"][1]["task"])
        self.assertNotEqual(
            plan["units"][1]["task"]["waypoints"],
            [[19_000.0, 1000.0]],
        )


if __name__ == "__main__":
    unittest.main()
