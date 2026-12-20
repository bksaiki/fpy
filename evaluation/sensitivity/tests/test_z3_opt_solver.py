"""
The `z3-opt` backend: each query's maxima from one `Optimize` check.

    pytest -n 8 evaluation/sensitivity/tests
"""

import math

from z3_opt_solver import Z3OptSolver

from fpy2.analysis.digit_bound.solver import Fact, Formula, TermManager


def _assume(s: Z3OptSolver, *formulas: Formula, guard: tuple[int, ...] = ()) -> None:
    for f in formulas:
        s.assume(Fact(f, guard))


def _tradeoff(tm: TermManager, s: Z3OptSolver):
    """Two variables whose extremes are never attained together."""
    msb, lsb = tm.var('msb'), tm.var('lsb')
    _assume(s, tm.ge(msb, 0), tm.le(msb, 10), tm.ge(lsb, -5), tm.le(lsb, 5), tm.le(msb - lsb, 8))
    return [msb - lsb + 1, -lsb, msb]


def test_one_check_answers_every_objective():
    tm, s = TermManager(), Z3OptSolver()
    checks = []
    check = s._check
    s._check = lambda *a: checks.append(a) or check(*a)
    assert s.maximize(_tradeoff(tm, s)) == [9, 5, 10]
    assert s.stats.queries == 1
    assert checks == []   # no bisection


def test_unbounded_and_unsatisfiable():
    tm, s = TermManager(), Z3OptSolver()
    x, y = tm.var('x'), tm.var('y')
    _assume(s, tm.le(x, 3), tm.ge(y, 0))
    assert s.maximize([x, y, -y]) == [3, math.inf, 0]
    _assume(s, tm.le(y, -1))
    assert s.maximize([x, y]) == [-math.inf, -math.inf]


def test_a_guard_binds_only_when_assumed():
    tm, s = TermManager(), Z3OptSolver()
    x, g = tm.var('x'), tm.literal()
    _assume(s, tm.le(x, 10))
    _assume(s, tm.le(x, 3), guard=(g,))
    assert s.maximize([x]) == [10]
    assert s.maximize([x], frozenset({g})) == [3]
    assert not s.reaches(x, 4, frozenset({g}))


def test_an_optimizer_learns_what_comes_after_it():
    """Constraints stated, and components merged in, after its first query."""
    tm, s = TermManager(), Z3OptSolver()
    x, y, z = tm.var('x'), tm.var('y'), tm.var('z')
    _assume(s, tm.le(x, 10))
    assert s.maximize([x]) == [10]
    _assume(s, tm.le(x, 7))
    assert s.maximize([x]) == [7]
    _assume(s, tm.le(y, 2), tm.le(z, 9))
    _assume(s, tm.le(x, y))   # merges `y` into `x`'s component
    assert s.maximize([x, z]) == [2, 9]


def test_a_query_merges_the_components_it_names():
    tm, s = TermManager(), Z3OptSolver(keep_trace=True)
    x, y, z = tm.var('x'), tm.var('y'), tm.var('z')
    _assume(s, tm.le(x, 3), tm.le(y, x), tm.le(z, 9))
    assert s.maximize([y, z]) == [3, 9]
    s.maximize([z + 1])
    # one search answered the query, so its components stay merged
    assert [q.constraints for q in s.trace] == [3, 3]
