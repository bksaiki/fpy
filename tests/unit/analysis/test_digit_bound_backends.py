"""
Unit tests for the digit-bound solver: its answers and searches, its
statistics, how a system is given one, and its language's terms and formulas.
"""

import math
from functools import partial
from typing import Any

import pytest

from fpy2.analysis.digit_bound import (
    SolverStats,
    Z3Solver,
    default_solver,
    solver_factory,
)
from fpy2.analysis.digit_bound.solver import BIG, Formula, Status, Term, TermManager
from fpy2.analysis.digit_bound.system import System

from .digit_bound_oracle import Undecided


def _solver(*formulas: Formula) -> Z3Solver:
    s = Z3Solver()
    for f in formulas:
        s.assume(f)
    return s


def _checks(solver: Z3Solver) -> list[tuple[object, ...]]:
    """Every satisfiability check *solver* makes from here on."""
    made: list[tuple[object, ...]] = []
    check = solver._check

    def counted(*args: Any) -> Status:
        made.append(args)
        return check(*args)

    solver._check = counted  # type: ignore[method-assign]
    return made


def _fused_sum(tm: TermManager, F: int) -> tuple[Z3Solver, dict[str, Term]]:
    """``nv.t_fdpa``'s constraints, symbolic in `F`."""
    v = {n: tm.var(n) for n in ('la', 'lb', 'lc', 'ea', 'eb', 'e_c', 'es', 'e_max', 'n', 'lp')}
    s = _solver(tm.le(v['la'], 15), tm.le(v['lb'], 15),        # exact_logb on FP16
                tm.le(v['lc'], 127),                              # ... and on FP32
                tm.le(v['la'], v['ea']), tm.le(v['lb'], v['eb']),  # exponent(x,emin) >= logb x
                tm.le(v['lc'], v['e_c']),
                tm.le(v['lp'], v['la'] + v['lb'] + 1),            # logb(a*b) <= la + lb + 1
                tm.eq(v['es'], v['ea'] + v['eb']),                # the comprehension body
                tm.ge(v['e_max'], v['es']), tm.ge(v['e_max'], v['e_c']),  # max(max(es), e_c)
                tm.eq(v['n'], v['e_max'] - F - 1))                # the call-site argument
    return s, v


def _guarded_max(tm: TermManager) -> tuple[Z3Solver, Term, Term, int]:
    """`x <= max(y, y + 5)` with `y <= 3`, and `x <= 2` under a literal."""
    x, y, g = tm.var('x'), tm.var('y'), tm.literal()
    s = _solver(tm.le(y, 3), tm.or_(tm.le(x, y), tm.le(x, y + 5)), tm.implies(tm.lit(g), tm.le(x, 2)))
    return s, x, y, g


class TestAnswers:
    """The answers, on the shapes the analysis builds."""

    def test_a_guarded_max(self):
        """A `max` and a guard on one component, asked both ways around."""
        s, x, _, g = _guarded_max(TermManager())
        assert s.maximize(x) == 8
        assert s.maximize(x, frozenset({g})) == 2
        assert s.maximize(x) == 8      # the literal is released after its query

    def test_the_fused_sum(self):
        for F in (13, 24, 35):
            s, v = _fused_sum(TermManager(), F)
            assert (s.maximize(v['lp'] - v['n']), s.maximize(v['lc'] - v['n'])) == (F + 2, F + 1)

    def test_a_decision_agrees_with_the_maximum(self):
        tm = TermManager()
        s, x, y, g = _guarded_max(tm)
        for term, k, lits in ((x, 8, ()), (x, 9, ()), (x, 2, (g,)), (x, 3, (g,)),
                              (x - y, 5, ()), (x - y, 6, ())):
            assert s.reaches(term, k, frozenset(lits)) == (s.maximize(term, frozenset(lits)) >= k), (term, k, lits)
        # nothing constrains `z`; a constant is itself
        z = tm.var('z')
        assert s.reaches(z, 10**6) is True
        assert s.reaches(z - z + 3, 4) is False


class TestSearch:
    """A maximum: the last model's value, the cap, then a new model's value,
    then a nearer top, then halving; propagated bounds refute what they can
    without a check."""

    def test_a_refutation_past_a_propagated_bound_costs_none(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.le(x, 10))
        assert s.reaches(x, 11) is False
        assert s.find(x, 11) is None
        assert s.maximize(x, floor=20) == 20
        assert s.stats.checks == 0

    def test_a_cap_reached_costs_one_check(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.le(x, 10))
        assert s.maximize(x, ceil=5) == 5
        assert s.stats.checks == 1

    def test_a_cap_the_last_model_reaches_costs_none(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.le(x, 10))
        assert s.maximize(x, ceil=5) == 5      # its model has `x >= 5`
        assert s.maximize(x, ceil=3) == 3
        assert s.stats.checks == 1

    def test_the_last_model_is_dropped_with_a_new_formula(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.le(x, 10))
        assert s.maximize(x, ceil=5) == 5
        s.assume(tm.le(x, 2))
        assert s.maximize(x, ceil=5) == 2

    def test_the_last_model_is_not_read_where_a_literal_is_false(self):
        tm = TermManager()
        x, g = tm.var('x'), tm.literal()
        s = _solver(tm.le(x, 10), tm.implies(tm.lit(g), tm.le(x, 2)))
        assert s.maximize(x, ceil=5) == 5      # `g` is false in its model
        assert s.maximize(x, frozenset({g}), ceil=5) == 2

    def test_an_unbounded_objective_costs_one_check(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.ge(x, 0))
        assert s.maximize(x) == math.inf
        assert s.stats.checks == 1

    def test_nothing_holding_gives_the_floor(self):
        tm = TermManager()
        x, g = tm.var('x'), tm.literal()
        s = _solver(tm.le(x, 10), tm.implies(tm.lit(g), tm.ge(x, 11)))
        assert s.maximize(x, frozenset({g})) == -math.inf
        assert s.maximize(x, frozenset({g}), floor=3) == 3

    def test_an_unsatisfiable_cycle_stops(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        s = _solver(tm.le(x, 100), tm.le(y, x - 1), tm.le(x, y - 1))
        assert s.maximize(x) == -math.inf

    CASES = (
        # far below zero: reading it as unsatisfiable, or as anything below
        # itself, would be unsound
        ('deeply negative', lambda tm, x: ([tm.le(x, -5_000_000)], x), -5_000_000),
        ('large finite', lambda tm, x: ([tm.le(x, 900_000)], x), 900_000),
        ('past BIG', lambda tm, x: ([tm.le(x, BIG + 1)], x), math.inf),
        # a coefficient need not be a unit
        ('scaled objective', lambda tm, x: ([tm.le(x, 1), tm.ge(x, 0)], x * 100), 100),
        ('scaled constraint', lambda tm, x: ([tm.le(x * 7, 70), tm.ge(x, 0)], x), 10),
    )

    @pytest.mark.parametrize('name,build,want', CASES, ids=[c[0] for c in CASES])
    def test_bisection_finds_the_maximum(self, name, build, want):
        tm = TermManager()
        facts, obj = build(tm, tm.var('x'))
        assert _solver(*facts).maximize(obj) == want


class TestStatistics:
    """The solver counts what it was told and what it was asked."""

    def test_statements_and_queries_are_counted_and_timed(self):
        tm = TermManager()
        s, x, _, _ = _guarded_max(tm)
        assert (s.stats.constraints, s.stats.queries) == (3, 0)
        assert s.stats.solver_time > 0     # stating them is timed too
        s.maximize(x)
        s.reaches(x + 1, 2)
        assert s.stats.queries == 2
        assert s.stats.degraded == 0
        assert s.trace == []               # kept only when asked

    def test_each_query_is_traced(self):
        tm = TermManager()
        x, y, z = tm.var('x'), tm.var('y'), tm.var('z')
        s = Z3Solver(keep_trace=True)
        for f in (tm.le(x, 3), tm.le(y, x), tm.le(z, 9)):
            s.assume(f)
        s.maximize(y)
        s.maximize(z)
        # each query sees only its own component: {x, y}, then {z}
        assert [q.constraints for q in s.trace] == [2, 1]
        assert sum(q.seconds for q in s.trace) <= s.stats.solver_time

    def test_a_decision_is_one_check(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.le(x, 3))
        checks = _checks(s)
        assert s.reaches(x, 3)
        assert s.stats.queries == 1
        assert len(checks) == 1

    def test_they_add_field_by_field(self):
        a = SolverStats(solver_time=1.0, queries=2)
        b = SolverStats(solver_time=0.5, queries=1, degraded=1)
        assert sum((a, b), SolverStats()) == SolverStats(solver_time=1.5, queries=3, degraded=1)


class TestChoosingABackend:

    def test_a_block_chooses_and_keeps_its_solvers(self):
        assert isinstance(System().solver, Z3Solver)
        make = partial(Z3Solver, timeout_ms=5)
        with solver_factory(make) as solvers:
            a, b = System(), System()
        assert solvers == [a.solver, b.solver]
        assert isinstance(a.solver, Z3Solver) and a.solver.timeout_ms == 5
        # and only inside it
        assert default_solver().timeout_ms != 5

    def test_a_handed_solver_wins(self):
        solver = Z3Solver()
        with solver_factory(Z3Solver) as solvers:
            sys = System(solver)
        assert sys.solver is solver
        assert solvers == []


class TestTermManager:
    """Each node built once, and constants folded."""

    def test_an_equal_node_is_the_same_object(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        assert tm.le(x, y) is tm.le(x, y)
        assert tm.and_(tm.le(x, 1), tm.le(y, 2)) is tm.and_(tm.le(x, 1), tm.le(y, 2))
        assert tm.ite(tm.le(x, 1), x, y) == tm.ite(tm.le(x, 1), x, y)

    def test_constants_fold(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        f = tm.le(x, 1)
        assert tm.lt(x, 3) is tm.le(x, 2) and tm.gt(x, 3) is tm.ge(x, 4)
        assert tm.le(3, 4) is True and tm.eq(x - x, 1) is False
        assert tm.and_(True, f) is f and tm.and_(f, False) is False
        assert tm.or_(False, f) is f and tm.or_(f, True) is True
        assert tm.not_(tm.not_(f)) is f
        assert tm.ite(True, x, y) == x and tm.ite(f, y, y) == y
        assert tm.implies(True, f) is f and tm.implies(f, True) is True and tm.implies(False, f) is True
        assert tm.iff(f, f) is True and tm.iff(True, f) is f
        assert tm.select(True, f, tm.le(y, 1)) is f

    def test_names_never_share_an_index(self):
        tm = TermManager()
        indices = [tm.literal(), tm.function('f', 1).index, tm.lit(tm.literal()).index]
        indices += [a.index for t in (tm.var('x'), tm.var('y')) for a, _ in t.coeffs]
        assert len(set(indices)) == len(indices)


class TestFacts:
    """Each formula kind, stated and queried."""

    def test_a_disjunction(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.or_(tm.le(x, 3), tm.ge(x, 10)), tm.le(x, 12))
        assert s.maximize(x) == 12
        s.assume(tm.not_(tm.ge(x, 10)))
        assert s.maximize(x) == 3

    def test_an_ite_under_its_condition(self):
        tm = TermManager()
        x, g = tm.var('x'), tm.literal()
        s = _solver(tm.le(x, 10))
        t = tm.ite(tm.lit(g), x, 20)
        assert s.maximize(t) == 20
        assert s.maximize(t, frozenset({g})) == 10

    def test_equal_arguments_equal_results(self):
        tm = TermManager()
        f = tm.function('f', 1)
        i, j = tm.var('i'), tm.var('j')
        s = _solver(tm.le(tm.app(f, i), 5))
        assert s.maximize(tm.app(f, j)) == math.inf
        s.assume(tm.eq(i, j))
        assert s.maximize(tm.app(f, j)) == 5

    def test_a_literal_binds_only_when_assumed(self):
        tm = TermManager()
        x, g, h = tm.var('x'), tm.literal(), tm.literal()
        s = _solver(tm.le(x, 10), tm.implies(tm.lit(g), tm.le(x, 3)), tm.implies(tm.lit(h), tm.ge(x, 5)))
        assert s.maximize(x) == 10
        assert s.maximize(x, frozenset({g})) == 3
        assert s.reaches(x, 4, frozenset({g})) is False
        assert s.satisfiable(frozenset({g})) and s.satisfiable(frozenset({h}))
        assert not s.satisfiable(frozenset({g, h}))

    def test_false_refutes_everything(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.le(x, 10), tm.le(1, 0))
        assert s.maximize(x) == -math.inf
        assert s.reaches(x, 0) is False
        assert not s.satisfiable()

    def test_a_literal_joins_what_it_bears_on(self):
        """`g` relates `x` and `y`, so a query on `y` sees both; `z` stays
        apart."""
        tm = TermManager()
        x, y, z, g = tm.var('x'), tm.var('y'), tm.var('z'), tm.literal()
        s = Z3Solver(keep_trace=True)
        for f in (tm.implies(tm.lit(g), tm.le(x, 3)), tm.implies(tm.not_(tm.lit(g)), tm.le(y, 4)), tm.le(z, 9)):
            s.assume(f)
        s.maximize(y)
        s.maximize(z)
        assert [q.constraints for q in s.trace] == [2, 1]

    def test_a_deep_chain_of_ites(self):
        """Built and encoded without recursing once per level."""
        tm = TermManager()
        x = tm.var('x')
        t = x
        for k in range(1500):
            t = tm.ite(tm.le(x, k), t + 1, t)
        s = _solver(tm.le(x, 5), tm.ge(x, 5))
        assert s.maximize(t) == 5 + 1495

    def test_implication_equivalence_and_choice(self):
        tm = TermManager()
        x, y, g = tm.var('x'), tm.var('y'), tm.literal()
        s = _solver(tm.implies(tm.lit(g), tm.le(x, 3)), tm.iff(tm.le(y, 0), tm.lit(g)), tm.le(x, 10))
        assert s.maximize(x) == 10
        assert s.maximize(x, frozenset({g})) == 3
        h = tm.literal()
        s.assume(tm.select(tm.lit(h), tm.le(y, -5), tm.ge(y, 5)))
        assert s.maximize(y, frozenset({h})) == -5

    def test_a_boolean_function(self):
        """Equal arguments, equal truth values."""
        tm = TermManager()
        p = tm.function('p', 1, boolean=True)
        i, j, x = tm.var('i'), tm.var('j'), tm.var('x')
        s = _solver(tm.implies(tm.pred(p, i), tm.le(x, 2)), tm.le(x, 9), tm.eq(i, j), tm.pred(p, j))
        assert s.maximize(x) == 2

    def test_finding_a_value(self):
        tm = TermManager()
        x = tm.var('x')
        s = _solver(tm.and_(tm.ge(x, 0), tm.le(x, 7)))
        found = s.find(x, 5)
        assert found is not None and 5 <= found <= 7
        assert s.find(x, 8) is None


class TestTerm:
    """Affine arithmetic: ``==`` is structural, never a constraint."""

    def test_arithmetic_collects_coefficients(self):
        tm = TermManager()
        a, b = tm.var('a'), tm.var('b')
        assert a + a == a * 2
        assert a + b - b == a
        assert 3 - a == -a + 3
        # ordered by creation, not by `id()`
        assert b + a == a + b


class TestUndecided:
    """A backend that cannot decide refutes nothing."""

    def test_every_answer_is_the_loosest(self):
        tm, s = TermManager(), Undecided()
        x = tm.var('x')
        # a disjunction, which propagation does not read
        s.assume(tm.or_(tm.le(x, 3), tm.le(x, 2)))
        assert s.reaches(x, 4)
        assert s.find(x, 4) == math.inf
        assert s.maximize(x) == math.inf
        assert s.satisfiable()
        assert s.stats.degraded == 4
