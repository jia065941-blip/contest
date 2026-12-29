"""J3 gives only the first J2-eligible temporary search task a grace period."""

from .j2_search_review import review_task


class FirstReviewGrace:
    def __init__(self):
        self.lease = None
        self.review_step = None
        self.pending = False

    def review(self, ledger, current, covered, key, lease, step, reason):
        if lease is self.lease:
            if not self.pending:
                return reason, covered
            if reason or step > self.review_step:
                self.pending = False
                return reason, covered
            report = current[key]
            fresh = (report.get("visible", True) and report.get("health", 1) > 0
                     and ledger.latest_sample.get(key, (-1, 0, 0))[0] == step)
            if fresh and ledger.leased_cells[key] & covered:
                self.pending = False
                return reason, covered
            decision = review_task(ledger, current, covered, key, lease, step, reason, review_intervals=2)
            if decision[0] == "no_progress":
                self.pending = False
            return decision

        decision = review_task(ledger, current, covered, key, lease, step, reason)
        if self.lease is None and reason is None and decision[0] == "no_progress":
            self.lease = lease
            self.review_step = step + ledger.evaluation_interval_steps
            self.pending = True
            return reason, covered
        return decision


def review_first_grace(ledger, current, covered, key, lease, step, reason):
    state = getattr(ledger, "j3_first_review", None)
    if state is None:
        state = ledger.j3_first_review = FirstReviewGrace()
    return state.review(ledger, current, covered, key, lease, step, reason)
