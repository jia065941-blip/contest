from user_agents.cz_ppo.l_search.frontier_compression import (
    apply_l_frontier_compression,
)


class IdentityAdapter:
    map_name = "E01"

    @staticmethod
    def to_new_point(point):
        return list(point)

    @staticmethod
    def to_old_point(point):
        return list(point)


def test_v2e_only_compresses_deep_l_x_positions():
    plan = {
        "satellite": {"planned_trigger_s": 10},
        "units": [
            {
                "unit_key": "L000",
                "role": "L",
                "deployment": [-49000, -5],
                "task": {"lane": 0, "waypoints": [[100, -5]]},
            },
            {
                "unit_key": "L001",
                "role": "L",
                "deployment": [-2500, 5],
                "task": {"lane": 1, "waypoints": [[100, 5]]},
            },
            {
                "unit_key": "H000",
                "role": "H",
                "deployment": [-49000, 0],
                "task": {"kind": "attack", "target_ref": "T001"},
            },
        ],
    }
    original_h = list(plan["units"][2]["deployment"])
    original_routes = [
        list(row["task"].get("waypoints", [])) for row in plan["units"]
    ]
    result, audit = apply_l_frontier_compression(
        plan,
        {"coordinates": [[-50000, -10], [-50000, 10], [0, 10], [0, -10]]},
        IdentityAdapter(),
        enabled=True,
    )
    assert result["units"][0]["deployment"][:2] == [-10000.0, -5.0]
    assert result["units"][1]["deployment"][:2] == [-2500.0, 5.0]
    assert result["units"][2]["deployment"] == original_h
    assert [
        row["task"].get("waypoints", []) for row in result["units"]
    ] == original_routes
    assert result["satellite"] == plan["satellite"]
    assert audit["moved_l_units"] == 1
    assert audit["resulting_maximum_depth_m"] == 10000.0
    assert not audit["uses_hidden_target_truth"]


def test_v2e_is_disabled_for_h():
    adapter = IdentityAdapter()
    adapter.map_name = "H01"
    plan = {"units": []}
    result, audit = apply_l_frontier_compression(
        plan,
        {"coordinates": [[-1, -1], [-1, 1], [0, 1], [0, -1]]},
        adapter,
        enabled=True,
    )
    assert result is plan
    assert not audit["enabled"]
