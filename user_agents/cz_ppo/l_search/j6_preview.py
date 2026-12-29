"""At most one extra search commitment at each of two early reviews."""
from copy import copy

from .j4_coverage_priority import rank, scope_counter


def select_preview(ledger, step, current, options, tiles):
    eligible = []
    for row in options:
        key = row[2]
        report = current[key]
        task = report.get("task") or {}
        if (report.get("visible", True) and report.get("health", 1) > 0
                and ledger.latest_sample.get(key, (-1,))[0] == step
                and task.get("kind") == "search" and task.get("target_id") is None
                and not task.get("l_search_gap_repair")):
            eligible.append(row)
    return rank(eligible, scope_counter(tiles))[:1]


def assign(ledger, step, current, protected_keys, repair_budget=None):
    offset = step - ledger.trigger_step
    interval = ledger.evaluation_interval_steps
    if offset >= 0:
        return ledger._j5_assign(step, current, protected_keys, repair_budget)
    if (not ledger.enabled or offset not in (-2 * interval, -interval)
            or not repair_budget or repair_budget < 0
            or step in getattr(ledger, "_j6_used", ())):
        return ()

    # Reuse J5 eligibility on a private queue without advancing its review clock.
    shadow = copy(ledger)
    shadow.trigger_step = step
    shadow.metrics = ledger.metrics.copy()
    shadow.history = []
    shadow.last_decision = {}
    shadow.assignments = dict(ledger.assignments)
    shadow.leased_cells = dict(ledger.leased_cells)
    shadow.cooldown = dict(ledger.cooldown)
    shadow.protected_keys = lambda reports: frozenset(k for k in reports if k in ledger.assignments)
    created = shadow._j5_assign(step, current, protected_keys, repair_budget, preview=True)
    if not created:
        return ()
    for lease in created:
        key = lease.unit_key
        if key in ledger.assignments or key in protected_keys:
            raise RuntimeError("Conflicting preview commitment")
        ledger.assignments[key] = lease
        ledger.leased_cells[key] = shadow.leased_cells[key]
        ledger.history.append(lease)
        ledger.metrics["assignments"] += 1
    if len(created) == 2:
        ledger._j8_used = True
    ledger._j6_used = (*getattr(ledger, "_j6_used", ()), step)
    return created
