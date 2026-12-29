"""Keep both regular J6 choices, adding at most one currently feasible job."""
from .j4_coverage_priority import rank, scope_counter


def extend(ledger, step, current, ranked, options, tiles, free, active, budget, limit):
    if (len(ranked) != 2 or budget is None or budget < 3 or len(free)//4 - len(active) < 3
            or getattr(ledger, "_j7_last_extra", None) == step):
        return ranked, limit
    used = {row[2] for row in ranked}
    occupied = {row[1] for row in ranked}
    candidates = []
    for row in options:
        key = row[2]
        if key in used or row[1] in occupied:
            continue
        report = current[key]
        task = report.get("task") or {}
        if (report.get("visible", True) and report.get("health", 1) > 0
                and ledger.latest_sample.get(key, (-1,))[0] == step
                and task.get("kind") == "search" and task.get("target_id") is None
                and not task.get("l_search_gap_repair")):
            candidates.append(row)
    if not candidates:
        return ranked, limit
    third = rank(candidates, scope_counter(tiles))[0]
    ledger._j7_last_extra = step
    return [*ranked, third], 3
