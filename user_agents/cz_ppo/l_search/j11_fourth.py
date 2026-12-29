"""Keep the three regular assignments and add one feasible job once per game."""
from .j4_coverage_priority import rank, scope_counter


def extend_once(ledger, step, current, ranked, options, tiles, free, active, budget, limit):
    if (len(ranked) != 3 or getattr(ledger, "_j11_used", False)
            or budget is None or min(budget, len(free)//4 - len(active)) < 4):
        return ranked, limit
    candidates = []
    for row in options:
        key = row[2]
        report = current[key]
        task = report.get("task") or {}
        if (report.get("visible", True) and report.get("health", 1) > 0
                and ledger.latest_sample.get(key, (-1,))[0] == step
                and task.get("kind") == "search" and task.get("target_id") is None
                and not task.get("l_search_gap_repair")
                and all(row[1] != r[1] and key != r[2] for r in ranked)):
            candidates.append(row)
    if not candidates:
        return ranked, limit
    extra = rank(candidates, scope_counter(tiles))[0]
    ledger._j11_used = True
    return [*ranked, extra], 4
