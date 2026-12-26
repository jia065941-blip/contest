"""Return the first eligible temporary searcher at the half-interval review."""


def early_review(ledger, current, covered, key, lease, step, reason):
    if reason or getattr(ledger, "_j10_used", False):
        return reason
    if step - lease.assigned_step != ledger.evaluation_interval_steps // 2:
        return reason
    scope = ledger.leased_cells[key]
    remaining = len(scope - covered)
    row = current[key]
    task = row.get("task") or {}
    if (row.get("visible", True) and row.get("health", 1) > 0
            and ledger.latest_sample.get(key, (-1,))[0] == step
            and task.get("kind") == "search" and task.get("target_id") is None
            and task.get("l_search_gap_repair") and bool(task.get("l_search_original_waypoints"))
            and task.get("l_search_gap_deadline_step") == lease.deadline_step
            and bool(task.get("waypoint_index")) and not scope & ledger.covered_by_unit.get(key, set())
            and 0 < remaining * 2 <= len(scope)):
        ledger._j10_used = True
        return "j10_early"
    return reason
