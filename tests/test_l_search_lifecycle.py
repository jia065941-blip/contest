from user_agents.cz_ppo.l_search.lifecycle import LSearchLifecycle


class Adapter:
    x_max = 50_000.0

    @staticmethod
    def to_new_point(point):
        return list(point)


def row(x, *, kind="search", target_id=None, remaining=500):
    return {
        "position": [x, 0.0, 2000.0],
        "remaining_life_s": remaining,
        "task": {"kind": kind, "target_id": target_id},
    }


def test_only_individual_searcher_reaching_public_boundary_becomes_ready():
    skill = LSearchLifecycle(Adapter(), enabled=True, boundary_margin_m=3000.0)
    ready = skill.observe(100, {
        "L1": row(46_999.0),
        "L2": row(47_001.0),
        "L3": row(49_000.0, kind="attack", target_id=9),
        "H1": row(49_000.0),
    })
    assert ready == frozenset({"L2"})
    assert skill.events[0].reason == "public_forward_boundary_reached"
    assert skill.metrics["boundary_transitions"] == 1


def test_boundary_transition_is_sticky_and_not_duplicated():
    skill = LSearchLifecycle(Adapter(), enabled=True)
    assert skill.observe(10, {"L1": row(48_000.0)}) == frozenset({"L1"})
    assert skill.observe(11, {"L1": row(45_000.0)}) == frozenset({"L1"})
    assert len(skill.events) == 1
