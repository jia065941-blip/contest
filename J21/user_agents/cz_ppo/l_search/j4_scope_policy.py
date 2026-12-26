"""Continuous committed-scope priority with stable original ordering."""

from .j4_coverage_priority import rank, scope_counter, select


def choose_committed_scope(options, tiles, limit):
    native = select(sorted(options), limit)
    actual = select(rank(options, scope_counter(tiles)), limit)
    return actual if set(actual) != set(native) else native
