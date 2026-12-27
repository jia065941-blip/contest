"""J2 ends a search commitment at a narrowly defined first review."""


def review_task(ledger, current, covered, key, lease, step, reason, *, review_intervals=1):
    report = current[key]
    task = report.get("task") or {}
    if (reason or step != lease.assigned_step + review_intervals * ledger.evaluation_interval_steps
            or not (report.get("visible", True) and report.get("health", 1) > 0)
            or ledger.latest_sample.get(key, (-1, 0, 0))[0] != step
            or task.get("kind") != "search" or task.get("target_id") is not None
            or not task.get("l_search_gap_repair") or not task.get("l_search_original_waypoints")
            or task.get("l_search_gap_deadline_step") != lease.deadline_step
            or task.get("waypoint_index", 0) == 0
            or ledger.leased_cells[key] & covered):
        return reason, covered
    return "no_progress", covered
