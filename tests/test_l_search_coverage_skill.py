"""Contract tests for the search-only first L skill."""

import math
import unittest

from user_agents.cz_ppo.l_search.coverage_skill import (
    LSearchCoverageSkill,
    LUnitReport,
    LUnitStart,
    effective_ground_radius_m,
)
from user_agents.example.common.contracts import Position


def _polygon():
    return (
        Position(0.0, 0.0),
        Position(20_000.0, 0.0),
        Position(20_000.0, 12_000.0),
        Position(0.0, 12_000.0),
    )


def _skill():
    return LSearchCoverageSkill(
        _polygon(),
        (
            LUnitStart(101, Position(500.0, 1_000.0, 2_000.0)),
            LUnitStart(102, Position(500.0, 11_000.0, 2_000.0)),
        ),
    )


class LSearchCoverageSkillTest(unittest.TestCase):
    def test_lane_generation_respects_documented_spacing_and_has_routes(self):
        skill = _skill()
        self.assertEqual(skill.route_unit_ids, (101, 102))
        self.assertLessEqual(skill.plan.lane_spacing_km, 3.6 + 1e-9)
        self.assertGreater(skill.plan.lane_spacing_km, 0.0)
        self.assertGreaterEqual(skill.plan.lane_count, 2)

    def test_planned_routes_do_not_create_coverage_credit(self):
        skill = _skill()
        self.assertEqual(skill.global_audit_snapshot().coverage_fraction, 0.0)

        commands = skill.step(
            0,
            (LUnitReport(101, Position(1_000.0, 1_000.0, 2_000.0), "west"),),
        )
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0].kind, "SEARCH_WAYPOINT")
        self.assertGreater(skill.global_audit_snapshot().coverage_fraction, 0.0)
        self.assertLess(skill.global_audit_snapshot().coverage_fraction, 1.0)

    def test_component_views_are_isolated_then_deterministically_merge(self):
        skill = _skill()
        skill.step(
            0,
            (
                LUnitReport(101, Position(1_000.0, 1_000.0, 2_000.0), "a"),
                LUnitReport(102, Position(19_000.0, 11_000.0, 2_000.0), "b"),
            ),
        )
        left = skill.component_snapshot("a")
        right = skill.component_snapshot("b")
        self.assertEqual(left.member_ids, (101,))
        self.assertEqual(right.member_ids, (102,))
        self.assertNotEqual(left.covered_cells, right.covered_cells)

        skill.step(
            1,
            (
                LUnitReport(101, Position(1_000.0, 1_000.0, 2_000.0), "joined"),
                LUnitReport(102, Position(19_000.0, 11_000.0, 2_000.0), "joined"),
            ),
        )
        joined = skill.component_snapshot("joined")
        self.assertEqual(joined.member_ids, (101, 102))
        self.assertEqual(
            joined.covered_cells,
            skill.global_audit_snapshot().covered_cells,
        )

    def test_report_gap_preserves_progress_without_drawing_unobserved_segment(self):
        skill = _skill()
        first = skill.step(
            0,
            (LUnitReport(101, Position(500.0, 1_000.0, 2_000.0), "a"),),
        )[0]
        before = skill.global_audit_snapshot().covered_cells
        skill.step(1, ())
        resumed = skill.step(
            2,
            (LUnitReport(101, Position(19_500.0, 11_000.0, 2_000.0), "a"),),
        )[0]
        after = skill.global_audit_snapshot().covered_cells

        self.assertEqual(resumed.segment_index, first.segment_index)
        # Two endpoint footprints are much smaller than a fabricated 21 km strip.
        self.assertLess(len(after - before), 100)

    def test_actual_waypoint_arrival_advances_route_segment(self):
        skill = _skill()
        command = skill.step(
            0,
            (LUnitReport(101, Position(500.0, 1_000.0, 2_000.0), "a"),),
        )[0]
        _, initial_index, waypoint_count = skill.route_progress(101)
        self.assertGreater(waypoint_count, 1)
        advanced = skill.step(
            1,
            (LUnitReport(101, command.waypoint, "a"),),
        )[0]
        self.assertEqual(advanced.segment_index, initial_index + 1)

    def test_ground_footprint_uses_actual_altitude(self):
        self.assertTrue(
            math.isclose(
                effective_ground_radius_m(3000.0, 2000.0),
                math.sqrt(5_000_000.0),
            )
        )
        self.assertEqual(effective_ground_radius_m(3000.0, 3000.0), 0.0)
        self.assertEqual(effective_ground_radius_m(3000.0, 3500.0), 0.0)


if __name__ == "__main__":
    unittest.main()
