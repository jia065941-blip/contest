"""Contract tests for feasible component-local coverage-hole repair."""

import unittest

from user_agents.cz_ppo.l_search.gap_repair import ComponentGapRepair


class _Adapter:
    x_min, x_max, y_min, y_max = 0.0, 20_000.0, 0.0, 10_000.0

    @staticmethod
    def to_new_point(point):
        return [float(point[0]), float(point[1])]

    @staticmethod
    def to_old_point(point):
        return [float(point[0]), float(point[1]), float(point[2])]


def _reports(count=12, x=12_000.0, remaining=1500):
    return {
        f"L{index:03d}": {
            "position": [x, 500.0 + index * 700.0, 0.0],
            "task": {"kind": "search", "target_id": None},
            "remaining_life_s": remaining,
        }
        for index in range(count)
    }


def _moving_observations(repair, current, step=10):
    previous = {
        key: {**value, "position": [value["position"][0] - 250.0, *value["position"][1:]]}
        for key, value in current.items()
    }
    repair.observe(step - 1, previous)
    repair.observe(step, current)


def _force_rectangular_gap(repair, current):
    """Replace synthetic ledgers with one known eastbound-reachable gap."""
    gap = {(ix, iy) for ix in range(6, 9) for iy in range(4, 7)}
    covered = {
        (ix, iy) for ix in range(9) for iy in range(repair.ny)
        if (ix, iy) not in gap
    }
    for key in current:
        repair.covered_by_unit[key] = set()
    repair.covered_by_unit["L000"] = covered


class ComponentGapRepairTest(unittest.TestCase):
    def test_no_assignment_before_time_or_normalized_progress(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, trigger_step=10, trigger_progress=0.80
        )
        current = _reports()
        # Keep two eastbound rear searchers behind the component's 65-percent
        # front so a still-unseen hole can genuinely be ahead of them.
        current["L010"]["position"][:2] = [5_000.0, 5_500.0]
        current["L011"]["position"][:2] = [5_000.0, 6_000.0]
        _moving_observations(repair, current, 10)
        _force_rectangular_gap(repair, current)
        self.assertEqual(repair.assign(9, current, frozenset()), ())
        self.assertEqual(repair.assign(10, current, frozenset()), ())

    def test_feasible_searchers_receive_short_scan_and_budget_cap(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, trigger_step=10, trigger_progress=0.35,
            max_assignments=12, assignments_per_component=4,
        )
        current = _reports()
        current["L010"]["position"][:2] = [5_000.0, 5_500.0]
        current["L011"]["position"][:2] = [5_000.0, 6_000.0]
        _moving_observations(repair, current, 10)
        _force_rectangular_gap(repair, current)
        rows = repair.assign(10, current, frozenset({"L000"}), repair_budget=2)
        self.assertGreaterEqual(len(rows), 1)
        self.assertLessEqual(len(rows), 2)
        self.assertNotIn("L000", {row.unit_key for row in rows})
        self.assertTrue(all(1 <= len(row.old_waypoints) <= 2 for row in rows))
        self.assertTrue(all(row.deadline_step == 160 for row in rows))
        self.assertEqual(repair.assign(10, current, frozenset()), ())
        self.assertEqual(
            repair.protected_keys(current),
            frozenset(row.unit_key for row in rows),
        )

    def test_westbound_or_expired_searcher_is_not_diverted(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, trigger_step=10, trigger_progress=0.35
        )
        current = _reports(12, remaining=10)
        previous = {
            key: {**value, "position": [value["position"][0] + 250.0, *value["position"][1:]]}
            for key, value in current.items()
        }
        repair.observe(9, previous)
        repair.observe(10, current)
        self.assertEqual(repair.assign(10, current, frozenset()), ())
        self.assertGreater(repair.metrics["candidates_rejected_heading"], 0)

    def test_timeout_releases_protection(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, trigger_step=10, trigger_progress=0.35,
            assignment_timeout_steps=5,
        )
        current = _reports()
        current["L010"]["position"][:2] = [5_000.0, 5_500.0]
        current["L011"]["position"][:2] = [5_000.0, 6_000.0]
        _moving_observations(repair, current, 10)
        _force_rectangular_gap(repair, current)
        rows = repair.assign(10, current, frozenset(), repair_budget=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(repair.protected_keys(current), frozenset({rows[0].unit_key}))
        later = _reports(x=12_500.0)
        repair.observe(15, later)
        self.assertEqual(repair.protected_keys(later), frozenset())
        self.assertEqual(repair.metrics["timed_out"], 1)

    def test_small_disconnected_component_cannot_consume_global_quota(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, trigger_step=10, trigger_progress=0.35,
            minimum_component_searchers=10,
        )
        current = _reports(4)
        _moving_observations(repair, current, 10)
        self.assertEqual(repair.assign(10, current, frozenset()), ())

    def test_coverage_is_kept_per_unit(self):
        repair = ComponentGapRepair(_Adapter(), enabled=True)
        current = _reports(2)
        repair.observe(1, current)
        self.assertEqual(set(repair.covered_by_unit), {"L000", "L001"})
        self.assertTrue(repair.covered_by_unit["L000"])

    def test_attack_ready_units_are_never_consumed_by_gap_repair(self):
        reserved = frozenset({"L000", "L001"})
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, trigger_step=10, trigger_progress=0.35,
            max_assignments=12, assignments_per_component=4,
            reserved_keys=reserved,
        )
        current = _reports()
        current["L010"]["position"][:2] = [5_000.0, 5_500.0]
        current["L011"]["position"][:2] = [5_000.0, 6_000.0]
        _moving_observations(repair, current, 10)
        _force_rectangular_gap(repair, current)
        rows = repair.assign(10, current, frozenset(), repair_budget=4)
        self.assertTrue(rows)
        self.assertTrue(reserved.isdisjoint(row.unit_key for row in rows))
        self.assertEqual(repair.audit()["reserved_keys"], ["L000", "L001"])

    def test_three_dimensional_coverage_shrinks_with_altitude(self):
        low = ComponentGapRepair(
            _Adapter(), enabled=True, conservative_coverage=True
        )
        high = ComponentGapRepair(
            _Adapter(), enabled=True, conservative_coverage=True
        )
        low.observe(1, {
            "L000": {"position": [10_000.0, 5_000.0, 0.0],
                     "task": {"kind": "search", "target_id": None}}
        })
        high.observe(1, {
            "L000": {"position": [10_000.0, 5_000.0, 2_500.0],
                     "task": {"kind": "search", "target_id": None}}
        })
        self.assertGreater(
            len(low.covered_by_unit["L000"]),
            len(high.covered_by_unit["L000"]),
        )

    def test_oversized_hole_is_split_into_bounded_scan_tiles(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, split_oversized_holes=True,
            max_hole_width_m=5_000.0, max_hole_height_m=5_000.0,
            max_hole_cells=25,
        )
        hole = [(ix, iy) for ix in range(12) for iy in range(8)]
        pieces = repair._split_hole(hole)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(repair._valid_geometry(piece) for piece in pieces))

    def test_powered_deadline_rejects_late_gap_route(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, trigger_step=10, trigger_progress=0.35,
            powered_deadline_step=20, powered_turn_reserve_steps=5,
        )
        current = _reports()
        current["L010"]["position"][:2] = [5_000.0, 5_500.0]
        current["L011"]["position"][:2] = [5_000.0, 6_000.0]
        _moving_observations(repair, current, 10)
        _force_rectangular_gap(repair, current)
        self.assertEqual(repair.assign(10, current, frozenset(), repair_budget=2), ())
        self.assertGreater(repair.metrics["powered_deadline_rejections"], 0)

    def test_extracted_search_corridor_is_prioritized_only_while_uncovered(self):
        repair = ComponentGapRepair(
            _Adapter(), enabled=True, extraction_corridor_priority=True,
            extraction_priority_steps=250,
        )
        repair.note_search_extraction(
            10, "L000", [5_000.0, 5_000.0, 0.0],
            [[15_000.0, 5_000.0]], 0,
        )
        debt = repair._active_extraction_debt(10)
        self.assertTrue(debt)
        debt_hole = [min(debt)]
        ordinary_hole = [(0, 9)]
        self.assertLess(
            repair._hole_priority(10, debt_hole, debt),
            repair._hole_priority(10, ordinary_hole, debt),
        )
        repair.covered_by_unit["L001"] = set(debt)
        self.assertEqual(repair._active_extraction_debt(11), set())
        self.assertEqual(repair.metrics["search_extractions"], 1)


if __name__ == "__main__":
    unittest.main()
