import copy
import math

from user_agents.cz_ppo.compat import CoordinateAdapter
from user_agents.cz_ppo.frontier_plan import apply_frontier_plan, l_frontier_budget


def _fixture():
    adapter = CoordinateAdapter("E01")
    polygon = [[-62747.211386, -20000], [-22747.79203, -20000],
               [-22747.79203, 20000], [-62747.211386, 20000]]
    targets = [
        {"ref": "T001", "type": 9400,
         "position": adapter.to_old_point([32000, -5000, 0]), "initial_health": 24},
        {"ref": "T002", "type": 9600,
         "position": adapter.to_old_point([18000, 8000, 0]), "initial_health": 12},
    ]
    units = []
    for role, count, reference in (("H", 3, "T001"), ("M", 4, "T002")):
        for index in range(count):
            units.append({
                "unit_key": f"{role}{index:03d}", "role": role,
                "deployment": adapter.to_old_point([-60000, 0, 3000]),
                "task": {"kind": "attack", "target_ref": reference,
                         "role": role, "planned_eta_s": 999},
                "target_eta_s": 999, "binding": "primary",
            })
    for index in range(12):
        units.append({
            "unit_key": f"L{index:03d}", "role": "L",
            "deployment": adapter.to_old_point([-60000, 0, 2000]),
            "task": {"kind": "search", "waypoints": [], "lane": 0,
                     "search_keeper": False, "role": "L"},
            "target_eta_s": 999, "binding": "search",
        })
    plan = {
        "units": units, "public_targets": targets,
        "satellite": {"planned_trigger_s": 500, "latest_trigger_s": 545},
        "search": {"lane_count": 1},
    }
    observation = {"coordinates": polygon, "entities": {}, "public_targets": {}}
    return adapter, plan, observation


def test_frontier_recompile_is_legal_and_preserves_roles_and_targets():
    adapter, plan, observation = _fixture()
    updated, audit = apply_frontier_plan(plan, observation, adapter)
    assert len(updated["units"]) == len(plan["units"])
    assert [(u["role"], u["task"].get("target_ref")) for u in updated["units"] if u["role"] != "L"] == [
        (u["role"], u["task"].get("target_ref")) for u in plan["units"] if u["role"] != "L"
    ]
    xmin, xmax = -62747.211386, -22747.79203
    for row in audit["assignments"]:
        x, y = row["deployment_m"]
        assert xmin <= x <= xmax and -20000 <= y <= 20000
    assert audit["all_hm_reachable"]
    assert audit["uses_hidden_target_truth"] is False
    assert updated["search"]["lane_count"] == 12
    assert all(u["task"]["waypoints"] for u in updated["units"] if u["role"] == "L")


def test_frontier_output_is_independent_of_unrecognized_hidden_fields():
    adapter, plan, observation = _fixture()
    first = apply_frontier_plan(plan, observation, adapter)
    altered = copy.deepcopy(observation)
    altered["hidden_truth_that_must_be_ignored"] = [{"pos": [1, 2, 3]}]
    second = apply_frontier_plan(plan, altered, adapter)
    assert first == second


def test_l_budget_uses_calibrated_range_and_late_turn_envelope():
    early = l_frontier_budget(600, [60000, 0, 0], [0, 0], "E")
    late = l_frontier_budget(950, [80000, 0, 0], [0, 0], "E")
    assert math.isclose(early["remaining_range_m"], 25000)
    assert math.isclose(late["remaining_range_m"], 5000)
    assert early["scheduling_budget_s"] > late["scheduling_budget_s"]
    assert late["reverse_reachable"] is False
