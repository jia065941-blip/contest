"""Release a temporary search assignment at its first review, if warranted."""
def peer_review(ledger, current, covered, key, lease, step, reason):
    if reason or step - lease.assigned_step != ledger.evaluation_interval_steps:
        return reason
    row = current[key]
    task = row.get("task") or {}
    if not (row.get("visible", True) and row.get("health", 1) > 0
            and ledger.latest_sample.get(key, (-1,))[0] == step
            and task.get("kind") == "search" and task.get("target_id") is None
            and task.get("l_search_gap_repair") and task.get("l_search_original_waypoints")
            and task.get("l_search_gap_deadline_step") == lease.deadline_step
            and task.get("waypoint_index")):
        return reason
    scope = ledger.leased_cells[key]
    if scope & ledger.covered_by_unit.get(key, set()) or not scope & covered:
        return reason
    return "peer_partial"
