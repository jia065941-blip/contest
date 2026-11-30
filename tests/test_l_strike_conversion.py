from user_agents.cz_ppo.l_search.strike_conversion import LStrikeConversionSkill


def report(x, y, remaining=1000, target_id=None, velocity=None):
    row = {
        "position": [x, y, 0.0],
        "remaining_life_s": remaining,
        "task": {
            "kind": "attack" if target_id is not None else "search",
            "target_id": target_id,
        },
    }
    if velocity is not None:
        row["velocity"] = velocity
    return row


def target(observed_step):
    return {
        9001: {
            "type": 9500,
            "position": [1000.0, 0.0, 0.0],
            "observed_step": observed_step,
        }
    }


def target_at(observed_step, longitude):
    return {
        9001: {
            "type": 9500,
            "position": [longitude, 0.0, 0.0],
            "observed_step": observed_step,
        }
    }


def test_primary_wave_fills_three_nearest_legal_searchers():
    skill = LStrikeConversionSkill(enabled=True)
    reports = {
        "L1": report(0, 0),
        "L2": report(100, 0),
        "L3": report(200, 0),
        "L4": report(9000, 0),
    }
    rows = skill.assign(10, reports, target(10))
    assert [row.unit_key for row in rows] == ["L3", "L2", "L1"]
    assert {row.wave for row in rows} == {"primary"}


def test_existing_bindings_count_towards_primary_wave():
    skill = LStrikeConversionSkill(enabled=True)
    reports = {
        "L1": report(0, 0, target_id=9001),
        "L2": report(100, 0),
        "L3": report(200, 0),
    }
    rows = skill.assign(10, reports, target(10))
    assert len(rows) == 2
    assert {row.unit_key for row in rows} == {"L2", "L3"}


def test_topup_requires_fresh_post_eta_legal_track():
    skill = LStrikeConversionSkill(enabled=True, arrival_grace_steps=5)
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 7)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    # Second arrival is near step 10, plus five-step grace.  A stale track must
    # not be treated as proof that the target survived.
    assert skill.assign(20, reports, target(0)) == ()
    topup = skill.assign(21, reports, target(21))
    assert len(topup) == 2
    assert {row.wave for row in topup} == {"topup"}


def test_protected_and_unreachable_searchers_are_not_retasked():
    skill = LStrikeConversionSkill(enabled=True)
    reports = {
        "L1": report(0, 0),
        "L2": report(100, 0),
        "L3": report(200, 0, remaining=59),
        "L4": report(300, 0),
    }
    rows = skill.assign(10, reports, target(10), frozenset({"L1"}))
    assert {row.unit_key for row in rows} == {"L2", "L4"}
    assert skill.metrics["insufficient_candidates"] == 1


def test_joint_mode_borrows_only_bounded_replaceable_keepers():
    skill = LStrikeConversionSkill(enabled=True)
    reports = {f"L{i}": report(i * 100, 0) for i in range(1, 7)}
    rows = skill.assign(
        10,
        reports,
        target(10),
        protected_keys=frozenset({"L1", "L2", "L3", "L4"}),
        borrowable_keys=frozenset({"L1", "L2", "L3"}),
        borrow_limit=1,
    )
    # Ordinary free searchers are preferred, then at most one replaceable keeper.
    assert [row.unit_key for row in rows] == ["L6", "L5", "L3"]
    assert [row.borrowed_search_keeper for row in rows] == [False, False, True]
    assert skill.metrics["search_keeper_borrows"] == 1


def test_component_knowledge_prevents_duplicate_primary_after_regrouping():
    first = LStrikeConversionSkill(enabled=True)
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 7)}
    primary = first.assign(10, reports, target(10))
    knowledge = first.export_knowledge()
    assert len(primary) == 3

    regrouped = LStrikeConversionSkill(enabled=True)
    fresh_reports = {f"L{i}": report(i * 10, 0) for i in range(4, 7)}
    for row in fresh_reports.values():
        row["task"]["l_strike_knowledge"] = knowledge
    assert regrouped.assign(11, fresh_reports, target(10)) == ()
    assert len(regrouped.targets[9001].assigned_keys) == 3


def test_conservative_eta_margin_rejects_nominally_reachable_candidate():
    v3 = LStrikeConversionSkill(enabled=True)
    v4 = LStrikeConversionSkill(
        enabled=True,
        travel_time_factor=1.3,
        remaining_reserve_steps=120,
    )
    reports = {
        "L1": report(0, 0, remaining=160),
        "L2": report(10, 0, remaining=160),
        "L3": report(20, 0, remaining=160),
    }
    assert len(v3.assign(10, reports, target(10))) == 3
    assert v4.assign(10, reports, target(10)) == ()
    assert v4.metrics["insufficient_candidates"] == 1


def test_empty_topup_does_not_consume_retry():
    skill = LStrikeConversionSkill(enabled=True, recovery_enabled=True, arrival_grace_steps=5)
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    for row in skill.assign(0, reports, target(0)):
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    assert skill.assign(21, reports, target(21)) == ()
    assert not skill.targets[9001].topup_sent
    reports["L4"] = report(100, 0)
    assert len(skill.assign(22, reports, target(22))) == 1
    assert skill.targets[9001].topup_sent


def test_joint_empty_topup_retries_without_enabling_recovery():
    skill = LStrikeConversionSkill(
        enabled=True,
        retry_empty_topup=True,
        arrival_grace_steps=5,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    for row in skill.assign(0, reports, target(0)):
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    assert skill.assign(21, reports, target(21)) == ()
    assert not skill.targets[9001].topup_sent
    reports["L4"] = report(100, 0)
    row = skill.assign(22, reports, target(22))
    assert len(row) == 1 and row[0].wave == "topup"
    assert skill.targets[9001].topup_sent


def test_recovery_requires_fresh_track_deadline_and_no_active_attack():
    skill = LStrikeConversionSkill(enabled=True, recovery_enabled=True, arrival_grace_steps=5)
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 8)}
    for row in skill.assign(0, reports, target(0)):
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    for row in skill.assign(21, reports, target(21)):
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    assert skill.assign(50, reports, target(50)) == ()
    free = {k:v for k,v in reports.items() if v['task']['target_id'] is None}
    assert skill.assign(60, free, target(21)) == ()
    rows = skill.assign(62, free, target(62))
    assert len(rows) == 2 and all(row.wave == 'recovery' for row in rows)
    # Regrouping preserves the dispatched wave and prevents duplicate recovery.
    knowledge = skill.export_knowledge()
    next_reports = {f'L{i}': report(0, 0) for i in range(8, 12)}
    for r in next_reports.values():
        r['task']['l_strike_knowledge'] = knowledge
    regrouped = LStrikeConversionSkill(enabled=True, recovery_enabled=True, arrival_grace_steps=5)
    assert regrouped.assign(63, next_reports, target(63)) == ()
    assert len(regrouped.assign(80, next_reports, target(80))) == 2
    assert regrouped.assign(120, next_reports, target(120)) == ()


def test_turn_aware_admission_rejects_candidate_flying_away():
    skill = LStrikeConversionSkill(enabled=True, turn_aware=True)
    targets = {
        9001: {
            "type": 9500,
            "position": [0.01, 0.0, 0.0],
            "observed_step": 10,
        }
    }
    # At lon=lat=0, ECEF +Y is east and -Y is west.
    reports = {
        "L1": report(0.0, 0.0, velocity=[0.0, -100.0, 0.0]),
        "L2": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L3": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L4": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
    }
    rows = skill.assign(10, reports, targets)
    assert {row.unit_key for row in rows} == {"L2", "L3", "L4"}
    assert skill.metrics["turn_rejections"] >= 1


def test_progress_timeout_retires_nominal_wave_and_sends_recovery():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        progress_window_steps=20,
        arrival_grace_steps=5,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 7)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    recovery = skill.assign(21, reports, target(21))
    assert len(recovery) == 3
    assert {row.wave for row in recovery} == {"recovery"}
    assert len(skill.targets[9001].ineffective_keys) == 3


def test_scarcity_priority_reserves_unique_candidates_for_constrained_target():
    skill = LStrikeConversionSkill(enabled=True, scarcity_priority=True)
    reports = {
        **{f"L{i}": report(0, 0, remaining=100) for i in range(1, 4)},
        **{f"L{i}": report(5000, 0, remaining=70) for i in range(4, 7)},
    }
    targets = {
        9001: {"type": 9500, "position": [2500, 0, 0], "observed_step": 0},
        9002: {"type": 9500, "position": [0, 0, 0], "observed_step": 1},
    }
    rows = skill.assign(10, reports, targets)
    by_target = {
        target_id: {row.unit_key for row in rows if row.target_id == target_id}
        for target_id in targets
    }
    assert by_target[9002] == {"L1", "L2", "L3"}
    assert by_target[9001] == {"L4", "L5", "L6"}


def test_soft_heading_never_rejects_and_changes_eta_order():
    skill = LStrikeConversionSkill(
        enabled=True,
        turn_aware=True,
        soft_heading=True,
    )
    targets = {
        9001: {
            "type": 9500,
            "position": [0.01, 0.0, 0.0],
            "observed_step": 10,
        }
    }
    reports = {
        "L1": report(0.0, 0.0, velocity=[0.0, -100.0, 0.0]),
        "L2": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L3": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
    }
    rows = skill.assign(10, reports, targets)
    assert [row.unit_key for row in rows] == ["L2", "L3", "L1"]
    assert rows[-1].eta_steps > rows[0].eta_steps
    assert skill.metrics["turn_rejections"] == 0


def test_post_thrust_classifier_requires_completion_before_step_700():
    reports = {
        f"L{i}": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0])
        for i in range(1, 4)
    }
    distance = lambda a, b: abs(b[0]-a[0]) * 111_320.0
    near = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_classifier=True, distance_fn=distance,
    )
    assert len(near.assign(650, reports, target_at(650, 0.01))) == 3
    late = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_classifier=True, distance_fn=distance,
    )
    assert late.assign(650, reports, target_at(650, 0.02)) == ()
    assert late.metrics["phase_powered_deadline_rejections"] >= 3


def test_post_thrust_classifier_allows_only_aligned_age_bounded_coast_tasks():
    eastbound = {
        f"L{i}": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0])
        for i in range(1, 4)
    }
    distance = lambda a, b: abs(b[0]-a[0]) * 111_320.0
    aligned = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_classifier=True, distance_fn=distance,
    )
    assert len(aligned.assign(750, eastbound, target_at(750, 0.08))) == 3
    too_far = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_classifier=True, distance_fn=distance,
    )
    assert too_far.assign(750, eastbound, target_at(750, 0.10)) == ()
    assert too_far.metrics["phase_coast_distance_rejections"] >= 3
    reverse = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_classifier=True, distance_fn=distance,
    )
    assert reverse.assign(750, eastbound, target_at(750, -0.01)) == ()
    assert reverse.metrics["phase_coast_heading_rejections"] >= 3


def test_post_thrust_classifier_shrinks_coast_envelope_after_step_850():
    reports = {
        f"L{i}": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0])
        for i in range(1, 4)
    }
    distance = lambda a, b: abs(b[0]-a[0]) * 111_320.0
    near = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_classifier=True, distance_fn=distance,
    )
    assert len(near.assign(900, reports, target_at(900, 0.035))) == 3
    far = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_classifier=True, distance_fn=distance,
    )
    assert far.assign(900, reports, target_at(900, 0.05)) == ()
    assert far.metrics["phase_coast_distance_rejections"] >= 3


def test_post_thrust_soft_classifier_never_drops_lifetime_feasible_candidates():
    reports = {
        f"L{i}": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0])
        for i in range(1, 4)
    }
    distance = lambda a, b: abs(b[0]-a[0]) * 111_320.0
    powered = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_soft_classifier=True, distance_fn=distance,
    )
    assert len(powered.assign(650, reports, target_at(650, 0.02))) == 3
    coast = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_soft_classifier=True, distance_fn=distance,
    )
    assert len(coast.assign(750, reports, target_at(750, -0.01))) == 3
    assert coast.metrics["phase_soft_coast_deprioritizations"] >= 3


def test_post_thrust_soft_classifier_prefers_aligned_coast_candidate():
    reports = {
        "L1": report(0.0, 0.0, velocity=[0.0, -100.0, 0.0]),
        "L2": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L3": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L4": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0]),
    }
    skill = LStrikeConversionSkill(
        enabled=True, turn_aware=True, soft_heading=True,
        post_thrust_soft_classifier=True,
        distance_fn=lambda a, b: abs(b[0]-a[0]) * 111_320.0,
    )
    rows = skill.assign(750, reports, target_at(750, 0.08))
    assert [row.unit_key for row in rows] == ["L2", "L3", "L4"]


def test_effective_commitment_prefers_aligned_powered_completion():
    reports = {
        # L1 is closer, but points directly away from the target.  The other
        # three can complete an aligned powered-phase commitment.
        "L1": report(0.0, 0.0, velocity=[0.0, -100.0, 0.0]),
        "L2": report(-0.01, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L3": report(-0.02, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L4": report(-0.03, 0.0, velocity=[0.0, 100.0, 0.0]),
    }
    skill = LStrikeConversionSkill(
        enabled=True,
        turn_aware=True,
        soft_heading=True,
        post_thrust_soft_classifier=True,
        effective_commitment_classifier=True,
        distance_fn=lambda a, b: abs(b[0] - a[0]) * 111_320.0,
    )
    rows = skill.assign(500, reports, target_at(500, 0.01))
    assert [row.unit_key for row in rows] == ["L2", "L3", "L4"]
    assert skill.metrics["effective_heading_deprioritizations"] >= 1


def test_effective_commitment_is_soft_when_all_powered_arrivals_are_late():
    reports = {
        f"L{i}": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0])
        for i in range(1, 4)
    }
    skill = LStrikeConversionSkill(
        enabled=True,
        turn_aware=True,
        soft_heading=True,
        post_thrust_soft_classifier=True,
        effective_commitment_classifier=True,
        distance_fn=lambda a, b: abs(b[0] - a[0]) * 111_320.0,
    )
    rows = skill.assign(690, reports, target_at(690, 0.10))
    assert len(rows) == 3
    assert skill.metrics["effective_powered_late_deprioritizations"] >= 3


def test_v2d_replaces_commitments_without_effective_20_step_approach():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        two_hit_debt_enabled=True,
        debt_followup_budget=2,
        debt_commitment_replacement=True,
        dynamic_followup_feasibility=True,
        approach_confirmation_enabled=True,
        approach_confirmation_window_steps=20,
        approach_confirmation_min_progress_m=250.0,
        arrival_grace_steps=5,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    reports["L4"] = report(900, 0)
    reports["L5"] = report(800, 0)

    replacement = skill.assign(20, reports, target(0))
    assert len(replacement) == 2
    assert {row.unit_key for row in replacement} == {"L4", "L5"}
    assert {row.wave for row in replacement} == {"topup"}
    assert skill.metrics["approach_confirmation_checks"] == 3
    assert skill.metrics["approach_confirmation_retirements"] == 3
    assert skill.metrics["two_hit_debt_assignments"] == 2


def test_v2f_exposes_only_still_bound_20_step_ineffective_commitments():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        two_hit_debt_enabled=True,
        debt_followup_budget=2,
        debt_commitment_replacement=True,
        dynamic_followup_feasibility=True,
        approach_confirmation_enabled=True,
        approach_confirmation_window_steps=20,
        approach_confirmation_min_progress_m=250.0,
        arrival_grace_steps=5,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    reports["L4"] = report(900, 0)
    reports["L5"] = report(800, 0)

    skill.assign(20, reports, target(0))
    releases = skill.releasable_commitments(reports)
    assert {row.unit_key for row in releases} == {"L1", "L2", "L3"}
    assert {row.target_id for row in releases} == {9001}
    assert {row.reason for row in releases} == {"no_effective_approach"}
    assert {row.confirmation_step for row in releases} == {20}

    reports["L1"]["task"] = {"kind": "search", "target_id": None}
    assert {row.unit_key for row in skill.releasable_commitments(reports)} == {
        "L2", "L3"
    }


def test_v2d_keeps_commitments_that_make_measured_progress():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        two_hit_debt_enabled=True,
        debt_commitment_replacement=True,
        approach_confirmation_enabled=True,
        approach_confirmation_window_steps=20,
        approach_confirmation_min_progress_m=250.0,
        arrival_grace_steps=5,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
        reports[row.unit_key]["position"][0] += 500.0

    assert skill.assign(20, reports, target(0)) == ()
    assert not skill.targets[9001].ineffective_keys
    assert skill.metrics["approach_confirmation_passes"] == 3


def test_v2d_post_thrust_followup_requires_close_aligned_candidate():
    distance = lambda a, b: abs(b[0] - a[0]) * 111_320.0
    skill = LStrikeConversionSkill(
        enabled=True,
        turn_aware=True,
        soft_heading=True,
        post_thrust_soft_classifier=True,
        effective_commitment_classifier=True,
        two_hit_debt_enabled=True,
        debt_followup_budget=2,
        post_thrust_followup_gate=True,
        post_thrust_followup_heading_minimum=0.25,
        distance_fn=distance,
    )
    reports = {
        f"L{i}": report(0.0, 0.0, velocity=[0.0, 100.0, 0.0])
        for i in range(1, 4)
    }
    primary = skill.assign(650, reports, target_at(650, 0.01))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    reports.update({
        "L4": report(0.005, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L5": report(0.006, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L6": report(-0.10, 0.0, velocity=[0.0, 100.0, 0.0]),
        "L7": report(0.005, 0.0, velocity=[0.0, -100.0, 0.0]),
    })

    followup = skill.assign(700, reports, target_at(700, 0.01))
    assert {row.unit_key for row in followup} == {"L4", "L5"}
    assert skill.metrics["followup_gate_distance_rejections"] >= 1
    assert skill.metrics["followup_gate_heading_rejections"] >= 1


def test_new_primary_wave_precedes_all_followup_work():
    skill = LStrikeConversionSkill(
        enabled=True,
        arrival_grace_steps=5,
        scarcity_priority=True,
        primary_wave_priority=True,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 7)}
    first = skill.assign(0, reports, target(0))
    for row in first:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    targets = {
        **target(21),
        9002: {
            "type": 9500,
            "position": [2000.0, 0.0, 0.0],
            "observed_step": 21,
        },
    }
    rows = skill.assign(21, reports, targets)
    assert len(rows) == 3
    assert {row.target_id for row in rows} == {9002}
    assert {row.wave for row in rows} == {"primary"}


def test_recovery_is_one_bounded_two_unit_nearby_wave():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        progress_window_steps=1,
        recovery_guardrails=True,
        recovery_max_distance_m=10_000.0,
        arrival_grace_steps=5,
    )
    targets = {
        9001: {
            "type": 9500,
            "position": [5000.0, 0.0, 0.0],
            "observed_step": 0,
        }
    }
    reports = {
        "L1": report(0, 0),
        "L2": report(10, 0),
        "L3": report(20, 0),
        "L4": report(14_000, 0),
        "L5": report(14_500, 0),
        "L6": report(16_000, 0),
    }
    primary = skill.assign(0, reports, targets)
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    targets[9001]["observed_step"] = 2
    recovery = skill.assign(2, reports, targets)
    assert [row.unit_key for row in recovery] == ["L4", "L5"]
    assert {row.wave for row in recovery} == {"recovery"}
    assert max(row.distance_m for row in recovery) <= 10_000.0
    assert skill.metrics["recovery_distance_rejections"] >= 1
    assert skill.targets[9001].recovery_sent

    reports["L7"] = report(13_000, 0)
    reports["L8"] = report(13_500, 0)
    targets[9001]["observed_step"] = 3
    assert skill.assign(3, reports, targets) == ()
    assert skill.metrics["recovery_assignments"] == 2

    knowledge = skill.export_knowledge()
    regrouped_reports = {"L9": report(13_000, 0), "L10": report(13_500, 0)}
    for row in regrouped_reports.values():
        row["task"]["l_strike_knowledge"] = knowledge
    regrouped = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        recovery_guardrails=True,
        recovery_max_distance_m=10_000.0,
        arrival_grace_steps=5,
    )
    targets[9001]["observed_step"] = 4
    assert regrouped.assign(4, regrouped_reports, targets) == ()
    assert regrouped.targets[9001].recovery_sent


def test_sustained_away_requires_full_120_step_window():
    flat = LStrikeConversionSkill(
        enabled=True,
        maximum_total=3,
        progress_recovery_enabled=True,
        recovery_guardrails=True,
        sustained_away_progress=True,
        progress_window_steps=60,
        arrival_grace_steps=5,
    )
    targets = {
        9001: {
            "type": 9500,
            "position": [5000.0, 0.0, 0.0],
            "observed_step": 0,
        }
    }
    flat_reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    for row in flat.assign(0, flat_reports, targets):
        flat_reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    for step in range(1, 131):
        targets[9001]["observed_step"] = step
        assert flat.assign(step, flat_reports, targets) == ()
    assert flat.progress_window_steps == 120
    assert not flat.targets[9001].ineffective_keys

    away = LStrikeConversionSkill(
        enabled=True,
        maximum_total=3,
        progress_recovery_enabled=True,
        recovery_guardrails=True,
        sustained_away_progress=True,
        progress_window_steps=120,
        arrival_grace_steps=5,
    )
    away_reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    primary = away.assign(0, away_reports, targets)
    for row in primary:
        away_reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    away_reports.update({"L4": report(7000, 0), "L5": report(7500, 0)})
    for step in range(1, 120):
        for index in range(1, 4):
            away_reports[f"L{index}"]["position"][0] = -5.0 * step - index * 10
        targets[9001]["observed_step"] = step
        assert away.assign(step, away_reports, targets) == ()
    for index in range(1, 4):
        away_reports[f"L{index}"]["position"][0] = -5.0 * 120 - index * 10
    targets[9001]["observed_step"] = 120
    recovery = away.assign(120, away_reports, targets)
    assert len(recovery) == 2
    assert {row.wave for row in recovery} == {"recovery"}
    assert all(
        away.targets[9001].progress_by_key[key]["retired_reason"] == "sustained_away"
        for key in ("L1", "L2", "L3")
    )


def test_conservative_recovery_waits_for_two_hit_deadline_and_needs_fewer_than_two_active():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        progress_window_steps=1,
        recovery_guardrails=True,
        minimum_active_for_recovery=2,
        recovery_not_before_two_hit=True,
        arrival_grace_steps=5,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 8)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    # The stalled primary may be classified early, but no recovery is legal
    # before the conservative second-arrival deadline.
    assert skill.assign(2, reports, target(2)) == ()
    deadline = skill.targets[9001].expected_two_hit_step
    assert deadline is not None and deadline > 2
    rows = skill.assign(deadline, reports, target(deadline))
    assert len(rows) == 2
    assert {row.wave for row in rows} == {"recovery"}


def test_topup_distance_cap_rejects_far_followup_units():
    skill = LStrikeConversionSkill(
        enabled=True,
        retry_empty_topup=True,
        arrival_grace_steps=5,
        followup_max_distance_m=10_000.0,
    )
    reports = {
        "L1": report(0, 0),
        "L2": report(10, 0),
        "L3": report(20, 0),
        "L4": report(20_000, 0),
        "L5": report(21_000, 0),
    }
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    deadline = skill.targets[9001].expected_two_hit_step
    assert deadline is not None
    assert skill.assign(deadline, reports, target(deadline)) == ()
    assert skill.metrics["topup_distance_rejections"] >= 2


def test_j42_current_component_activity_admits_one_bounded_followup():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        recovery_guardrails=True,
        arrival_grace_steps=5,
        minimum_active_for_recovery=2,
        recovery_not_before_two_hit=True,
        reported_active_for_recovery=True,
        single_followup_wave=True,
        maximum_followup_size=2,
        sustained_away_progress=True,
        progress_window_steps=120,
        recovery_max_distance_m=10_000.0,
        followup_max_distance_m=10_000.0,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 6)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    deadline = skill.targets[9001].expected_two_hit_step
    assert deadline is not None
    # Only one old attacker remains in the current legal component.  The
    # carried ledger proves prior assignment; the fresh surviving track and
    # elapsed two-hit ETA legally admit one nearby replacement wave.
    free = [key for key in reports if key not in {row.unit_key for row in primary}]
    current = {
        primary[0].unit_key: reports[primary[0].unit_key],
        free[0]: reports[free[0]],
        free[1]: reports[free[1]],
    }
    rows = skill.assign(deadline, current, target(deadline))
    assert len(rows) == 1
    assert rows[0].wave == "recovery"
    current[rows[0].unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    assert skill.assign(deadline + 1, current, target(deadline + 1)) == ()
    assert skill.targets[9001].recovery_sent


def test_j42_topup_is_capped_at_two_and_consumes_single_followup():
    skill = LStrikeConversionSkill(
        enabled=True,
        retry_empty_topup=True,
        arrival_grace_steps=5,
        single_followup_wave=True,
        maximum_followup_size=2,
        followup_max_distance_m=10_000.0,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 8)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    deadline = skill.targets[9001].expected_two_hit_step
    rows = skill.assign(deadline, reports, target(deadline))
    assert len(rows) == 2
    assert {row.wave for row in rows} == {"topup"}
    assert skill.assign(deadline + 1, reports, target(deadline + 1)) == ()


def test_j42_deferred_primary_keys_are_consumed_only_after_ordinary_candidates():
    skill = LStrikeConversionSkill(
        enabled=True,
        deferred_primary_keys=frozenset({"L1", "L2"}),
    )
    reports = {
        "L1": report(990, 0),
        "L2": report(980, 0),
        "L3": report(0, 0),
        "L4": report(10, 0),
        "L5": report(20, 0),
    }
    rows = skill.assign(0, reports, target(0))
    assert [row.unit_key for row in rows] == ["L5", "L4", "L3"]


def test_two_hit_debt_retries_partial_followup_and_uses_lifetime_feasibility():
    skill = LStrikeConversionSkill(
        enabled=True,
        arrival_grace_steps=5,
        two_hit_debt_enabled=True,
        debt_followup_budget=2,
        dynamic_followup_feasibility=True,
        followup_max_distance_m=10_000.0,
    )
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 5)}
    primary = skill.assign(0, reports, target(0))
    for row in primary:
        reports[row.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    deadline = skill.targets[9001].expected_two_hit_step
    assert deadline is not None

    # Only one free L exists at the first debt check.  The unused half of the
    # bounded follow-up budget must remain open.
    first = skill.assign(deadline, reports, target(deadline))
    assert len(first) == 1 and first[0].wave == "topup"
    reports[first[0].unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    assert not skill.targets[9001].topup_sent

    # A later candidate beyond the old 10 km hard cap is admitted because its
    # turn-aware ETA still fits inside its remaining lifetime.
    reports["L5"] = report(15_000, 0, remaining=1000)
    second = skill.assign(deadline + 1, reports, target(deadline + 1))
    assert len(second) == 1 and second[0].unit_key == "L5"
    assert second[0].distance_m > 10_000.0
    assert skill.targets[9001].topup_sent
    assert skill.metrics["two_hit_debt_assignments"] == 2

    reports["L6"] = report(0, 0)
    assert skill.assign(deadline + 2, reports, target(deadline + 2)) == ()


def test_two_hit_debt_replaces_sustained_away_commitments_without_fresh_target():
    skill = LStrikeConversionSkill(
        enabled=True,
        progress_recovery_enabled=True,
        recovery_guardrails=True,
        sustained_away_progress=True,
        progress_window_steps=120,
        two_hit_debt_enabled=True,
        debt_followup_budget=2,
        debt_commitment_replacement=True,
        dynamic_followup_feasibility=True,
        arrival_grace_steps=5,
    )
    targets = {
        9001: {"type": 9500, "position": [5000.0, 0.0, 0.0], "observed_step": 0}
    }
    reports = {f"L{i}": report(i * 10, 0) for i in range(1, 4)}
    primary = skill.assign(0, reports, targets)
    for item in primary:
        reports[item.unit_key]["task"] = {"kind": "attack", "target_id": 9001}
    reports["L4"] = report(4500, 0)

    for step in range(1, 120):
        for index in (1, 2):
            reports[f"L{index}"]["position"][0] = -5.0 * step - index * 10
        assert skill.assign(step, reports, targets) == ()
    for index in (1, 2):
        reports[f"L{index}"]["position"][0] = -5.0 * 120 - index * 10
    replacement = skill.assign(120, reports, targets)

    assert len(replacement) == 1
    assert replacement[0].unit_key == "L4"
    assert skill.targets[9001].last_seen_step == 0
    assert skill.metrics["two_hit_debt_failed_commitment_replacements"] >= 1
