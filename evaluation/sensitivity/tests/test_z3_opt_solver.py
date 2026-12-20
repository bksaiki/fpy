"""
The `z3-opt` backend: each maximum from one `Optimize` check.

    pytest -n 8 evaluation/sensitivity/tests
"""

import math

from z3_opt_solver import Z3OptSolver

from fpy2.analysis.digit_bound.solver import BIG, Formula, TermManager


def _solver(*formulas: Formula, keep_trace: bool = False) -> Z3OptSolver:
    s = Z3OptSolver(keep_trace=keep_trace)
    for f in formulas:
        s.assume(f)
    return s


def test_one_check_answers_a_maximum():
    tm = TermManager()
    msb, lsb = tm.var('msb'), tm.var('lsb')
    s = _solver(tm.ge(msb, 0), tm.le(msb, 10), tm.ge(lsb, -5), tm.le(lsb, 5), tm.le(msb - lsb, 8))
    assert [s.maximize(t) for t in (msb - lsb + 1, -lsb, msb)] == [9, 5, 10]
    assert (s.stats.queries, s.stats.checks) == (3, 3)


def test_it_answers_as_the_search_does():
    """The floor where nothing is greater, the cap once reached, and past
    `BIG` unbounded."""
    tm = TermManager()
    x, y = tm.var('x'), tm.var('y')
    s = _solver(tm.le(x, 3), tm.ge(y, 0), tm.le(tm.var('z'), BIG + 1))
    assert s.maximize(x) == 3
    assert s.maximize(x, floor=5) == 5
    assert s.maximize(x, ceil=2) == 2
    assert s.maximize(y) == math.inf
    assert s.maximize(-y) == 0
    s.assume(tm.le(y, -1))
    assert s.maximize(y) == -math.inf


def test_a_literal_binds_only_when_assumed():
    tm = TermManager()
    x, g = tm.var('x'), tm.literal()
    s = _solver(tm.le(x, 10), tm.implies(tm.lit(g), tm.le(x, 3)))
    assert s.maximize(x) == 10
    assert s.maximize(x, frozenset({g})) == 3
    assert not s.reaches(x, 4, frozenset({g}))


def test_an_optimizer_learns_what_comes_after_it():
    """Formulas stated, and components merged in, after its first query."""
    tm = TermManager()
    x, y, z = tm.var('x'), tm.var('y'), tm.var('z')
    s = _solver(tm.le(x, 10))
    assert s.maximize(x) == 10
    s.assume(tm.le(x, 7))
    assert s.maximize(x) == 7
    s.assume(tm.le(y, 2))
    s.assume(tm.le(z, 9))
    s.assume(tm.le(x, y))   # merges `y` into `x`'s component
    assert (s.maximize(x), s.maximize(z)) == (2, 9)


def test_a_query_merges_the_components_it_names():
    tm = TermManager()
    x, y, z = tm.var('x'), tm.var('y'), tm.var('z')
    s = _solver(tm.le(x, 3), tm.le(y, x), tm.le(z, 9), keep_trace=True)
    assert s.maximize(y + z) == 12
    s.maximize(z)
    # one search answered the query, so its components stay merged
    assert [q.constraints for q in s.trace] == [3, 3]
