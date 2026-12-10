"""
Unit tests for the CP-SAT digit-bound backend, with and without the z3
confirmation step.
"""

import math
from collections.abc import Iterator

import pytest

from fpy2.analysis.digit_bound import CpSatSolver, DigitBoundStore, solver_factory

from . import test_digit_bound
from .test_digit_bound_backends import _tradeoff


@pytest.fixture(params=[True, False], ids=['confirm', 'pure'])
def solver(request: pytest.FixtureRequest) -> Iterator[CpSatSolver]:
    # a stalled solve fails fast, as a degraded answer
    s = CpSatSolver(timeout_ms=2_000, confirm=request.param)
    yield s
    assert s.stats.invalid == s.stats.degraded == 0


@pytest.fixture
def s(solver: CpSatSolver) -> DigitBoundStore:
    return DigitBoundStore(solver=solver)


class TestAnswers:

    def test_a_guard_binds_only_when_assumed(self, s):
        x = s.var('x')
        s.le(x, 10)
        g = s.literal()
        s.le(x, 3, guard=(g,))
        assert s.maximum(x) == 10
        assert s.maximum(x, frozenset({g})) == 3

    def test_a_guarded_max(self, s):
        x, y = s.var('x'), s.var('y')
        s.le(y, 3)
        s.le_max(x, [y, y + 5])
        g = s.literal()
        s.le(x, 2, guard=(g,))
        assert s.maximum(x) == 8
        assert s.maximum(x, frozenset({g})) == 2
        assert s.maximum(x) == 8

    def test_a_max_under_a_guard(self, s):
        x, y = s.var('x'), s.var('y')
        s.le(y, 3)
        s.le(x, 100)
        g = s.literal()
        s.le_max(x, [y, y + 5], guard=(g,))
        assert s.maximum(x) == 100
        assert s.maximum(x, frozenset({g})) == 8

    def test_a_guard_of_two_literals(self, s):
        x = s.var('x')
        s.le(x, 10)
        g, h = s.literal(), s.literal()
        s.le(x, 3, guard=(g, h))
        assert s.maximum(x, frozenset({g})) == 10
        assert s.maximum(x, frozenset({h})) == 10
        assert s.maximum(x, frozenset({g, h})) == 3

    def test_a_min(self, s):
        x, y = s.var('x'), s.var('y')
        s.ge(y, 4)
        s.ge_min(x, [y, y - 3])
        assert s.maximum(-x) == -1

    def test_parity_through_an_equality(self, s):
        x, y = s.var('x'), s.var('y')
        s.eq(x, 3 - 2 * y)
        s.le(x, 100)
        assert s.maximum(x) == 99

    def test_a_maximum_propagation_cannot_bound(self, s):
        x, y = s.var('x'), s.var('y')
        s.le(x + y, 10)
        s.le(x - y, 0)
        assert s.maximum(x) == 5

    def test_a_constant_term(self, s):
        a = s.var('a')
        s.le(a, 1)
        assert s.maximum(a - a + 7) == 7

    def test_unbounded_and_unsatisfiable(self, s):
        x, y = s.var('x'), s.var('y')
        s.le(x, 3)
        s.ge(y, 0)
        assert s.maximums([x, y, -y]) == [3, math.inf, 0]
        s.le(y, -1)
        assert s.maximums([x, y]) == [3, -math.inf]

    def test_the_fused_sum(self, solver):
        for F in (13, 24, 35):
            with solver_factory(lambda: CpSatSolver(confirm=solver.confirm)):
                s, v = test_digit_bound.TestFusedSum._store(F)
            assert s.prec(v['lp'], v['n'] + 1) == F + 2
            assert s.prec(v['lc'], v['n'] + 1) == F + 1
            assert s._solver.stats.invalid == 0

    def test_a_model_learns_what_comes_after_it(self, s):
        x, y, z = s.var('x'), s.var('y'), s.var('z')
        s.le(x, 10)
        assert s.maximum(x) == 10
        s.le(x, 7)
        assert s.maximum(x) == 7
        s.le(y, 2)
        s.le(z, 9)
        s.le(x, y)   # merges `y` into `x`'s component
        assert s.maximums([x, z]) == [2, 9]


class TestMaximizeAll:

    def test_each_is_its_own_maximum(self, s):
        assert s.maximums(_tradeoff(s)) == [9, 5, 10]

    def test_an_unsatisfiable_system_bounds_every_one_below(self, s):
        terms = _tradeoff(s)
        s.le(terms[2], -1)
        assert s.maximums(terms) == [-math.inf] * 3

    def test_they_are_one_query(self, s, solver):
        s.maximums(_tradeoff(s))
        assert solver.stats.queries == 1


class TestRouting:
    """Which maxima CP-SAT answers, and how the rest degrade."""

    def test_pure_answers_without_bisection(self):
        solver = CpSatSolver(confirm=False)
        s = DigitBoundStore(solver=solver)
        assert s.maximums(_tradeoff(s)) == [9, 5, 10]
        assert solver.stats.checks == 3   # one solve per objective
        assert solver.stats.confirmed == 0

    def test_a_proven_bound_is_confirmed(self):
        solver = CpSatSolver()
        s = DigitBoundStore(solver=solver)
        x = s.var('x')
        s.le(x, 10)
        assert s.maximum(x) == 10
        assert solver.stats.confirmed == 1

    def test_a_constraint_past_the_limit_is_left_out(self):
        solver = CpSatSolver(confirm=False)
        s = DigitBoundStore(solver=solver)
        x, y = s.var('x'), s.var('y')
        s.le(x, 5)
        s.le(y, x - (1 << 50))
        assert s.maximum(x) == 5
        assert solver.stats.relaxed == 1

    def test_a_maximum_past_the_limit_is_inf(self):
        solver = CpSatSolver(confirm=False)
        s = DigitBoundStore(solver=solver)
        x, y = s.var('x'), s.var('y')
        s.le(x, 1 << 30)
        s.le(y, x + 1)
        assert s.maximums([x, y, x + (1 << 50)]) == [1 << 30, math.inf, (1 << 30) + (1 << 50)]

    def test_a_stopped_solve_degrades(self):
        solver = CpSatSolver(timeout_ms=0, confirm=False)
        s = DigitBoundStore(solver=solver)
        x, y, z = s.var('x'), s.var('y'), s.var('z')
        s.le(x + y, 10)
        s.le(x - y, 0)
        s.le(z, 4)
        assert s.maximums([x, z]) == [math.inf, 4]
        assert solver.stats.degraded == 1
