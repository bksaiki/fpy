"""
Unit tests for the digit-bound solver: its answers, its statistics, how a
system is given one, and its language's terms and formulas.
"""

import math
from functools import partial

import pytest

from fpy2.analysis.digit_bound import (
    SolverStats,
    Z3Solver,
    default_solver,
    solver_factory,
)
from fpy2.analysis.digit_bound.solver import Fact, Formula, Term, TermManager
from fpy2.analysis.digit_bound.system import System

from .digit_bound_oracle import Undecided


def _assume(s: Z3Solver, *formulas: Formula, guard: tuple[int, ...] = ()) -> None:
    for f in formulas:
        s.assume(Fact(f, guard))


def _fused_sum(tm: TermManager, s: Z3Solver, F: int) -> dict[str, Term]:
    """``nv.t_fdpa``'s constraints, symbolic in `F`."""
    v = {n: tm.var(n) for n in ('la', 'lb', 'lc', 'ea', 'eb', 'e_c', 'es', 'e_max', 'n', 'lp')}
    _assume(s, tm.le(v['la'], 15), tm.le(v['lb'], 15),        # exact_logb on FP16
            tm.le(v['lc'], 127),                              # ... and on FP32
            tm.le(v['la'], v['ea']), tm.le(v['lb'], v['eb']),  # exponent(x,emin) >= logb x
            tm.le(v['lc'], v['e_c']),
            tm.le(v['lp'], v['la'] + v['lb'] + 1),            # logb(a*b) <= la + lb + 1
            tm.eq(v['es'], v['ea'] + v['eb']),                # the comprehension body
            tm.ge(v['e_max'], v['es']), tm.ge(v['e_max'], v['e_c']),  # max(max(es), e_c)
            tm.eq(v['n'], v['e_max'] - F - 1))                # the call-site argument
    return v


def _guarded_max(tm: TermManager, s: Z3Solver) -> tuple[Term, Term, int]:
    """`x <= max(y, y + 5)` with `y <= 3`, and `x <= 2` under a literal."""
    x, y, g = tm.var('x'), tm.var('y'), tm.literal()
    _assume(s, tm.le(y, 3), tm.or_(tm.le(x, y), tm.le(x, y + 5)))
    _assume(s, tm.le(x, 2), guard=(g,))
    return x, y, g


def _checks(solver) -> list:
    """Every satisfiability check *solver* makes from here on."""
    made: list = []
    check = solver._check
    solver._check = lambda *a: made.append(a) or check(*a)
    return made


class _Compacting(Z3Solver):
    """The backend with z3's own default, compacting each model it reads."""

    def _new(self):
        s = super()._new()
        s.set('model.compact', True)
        return s


class TestAnswers:
    """The answers, on the shapes the analysis builds."""

    def test_an_uncompacted_model_answers_alike(self):
        """`model.compact` is off for speed; the values read are the same."""
        answers = []
        for make in (Z3Solver, _Compacting):
            tm, s = TermManager(), make()
            v = _fused_sum(tm, s, 24)
            answers.append(tuple(s.maximize([v['lp'] - v['n'], v['lc'] - v['n']])))
        assert answers[0] == answers[1] == (26, 25)

    def test_a_guard_binds_only_when_assumed(self):
        tm, s = TermManager(), Z3Solver()
        x, g = tm.var('x'), tm.literal()
        _assume(s, tm.le(x, 10))
        _assume(s, tm.le(x, 3), guard=(g,))
        assert s.maximize([x]) == [10]
        assert s.maximize([x], frozenset({g})) == [3]

    def test_a_guarded_max(self):
        """A `max` and a guard on one component, asked both ways around."""
        tm, s = TermManager(), Z3Solver()
        x, _, g = _guarded_max(tm, s)
        assert s.maximize([x]) == [8]
        assert s.maximize([x], frozenset({g})) == [2]
        assert s.maximize([x]) == [8]      # the literal is released after its query

    def test_a_constant_term(self):
        tm, s = TermManager(), Z3Solver()
        a = tm.var('a')
        _assume(s, tm.le(a, 1))
        assert s.maximize([a - a + 7]) == [7]

    def test_the_fused_sum(self):
        for F in (13, 24, 35):
            tm, s = TermManager(), Z3Solver()
            v = _fused_sum(tm, s, F)
            assert s.maximize([v['lp'] - v['n'], v['lc'] - v['n']]) == [F + 2, F + 1]

    def test_a_decision_agrees_with_the_maximum(self):
        tm, s = TermManager(), Z3Solver()
        x, y, g = _guarded_max(tm, s)
        for term, k, lits in ((x, 8, ()), (x, 9, ()), (x, 2, (g,)), (x, 3, (g,)),
                              (x - y, 5, ()), (x - y, 6, ())):
            (most,) = s.maximize([term], frozenset(lits))
            assert s.reaches(term, k, frozenset(lits)) == (most >= k), (term, k, lits)

    def test_a_variable_nothing_constrains_reaches_anything(self):
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        assert s.reaches(x, 10**6) is True
        assert s.reaches(x - x + 3, 4) is False

    def test_an_unrelated_large_constant_costs_nothing(self):
        """A component's bounds come from its own constants: one far away
        must not widen another's search, or its box."""
        tm, s = TermManager(), Z3Solver()
        x, big = tm.var('x'), tm.var('big')
        _assume(s, tm.le(big, 1 << 50), tm.ge(big, -(1 << 50)), tm.le(x, 5))
        assert s.maximize([x]) == [5]


class TestStatistics:
    """The solver counts what it was told and what it was asked."""

    def test_stating_constraints_is_timed(self):
        tm, s = TermManager(), Z3Solver()
        _guarded_max(tm, s)
        assert s.stats.queries == 0
        assert s.stats.solver_time > 0     # stating them is timed too

    def test_queries_are_counted_and_timed(self):
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        _assume(s, tm.le(x, 3))
        s.maximize([x])
        s.maximize([x + 1, x + 2])
        assert s.stats.queries == 2
        assert s.stats.solver_time > 0
        assert s.stats.degraded == 0

    def test_each_query_is_traced(self):
        tm, s = TermManager(), Z3Solver(keep_trace=True)
        x, y, z = tm.var('x'), tm.var('y'), tm.var('z')
        _assume(s, tm.le(x, 3), tm.le(y, x), tm.le(z, 9))
        s.maximize([y])
        s.maximize([z])
        # each query sees only its own component: {x, y}, then {z}
        assert [q.constraints for q in s.trace] == [2, 1]
        assert sum(q.seconds for q in s.trace) <= s.stats.solver_time

    def test_a_query_leaves_components_apart(self):
        tm, s = TermManager(), Z3Solver(keep_trace=True)
        x, y, z = tm.var('x'), tm.var('y'), tm.var('z')
        _assume(s, tm.le(x, 3), tm.le(y, x), tm.le(z, 9))
        assert s.maximize([y, z]) == [3, 9]
        s.maximize([z + 1])
        # the query saw both components, and left them apart
        assert [q.constraints for q in s.trace] == [3, 1]

    def test_queries_are_traced_only_when_asked(self):
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        _assume(s, tm.le(x, 3))
        s.maximize([x])
        s.reaches(x, 9)
        assert s.stats.queries == 2
        assert s.trace == []

    def test_a_decision_is_one_query(self):
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        _assume(s, tm.le(x, 3))
        checks = _checks(s)
        assert s.reaches(x, 3)
        assert s.stats.queries == 1
        assert len(checks) == 1


class TestStatsSum:

    def test_they_add_field_by_field(self):
        a = SolverStats(solver_time=1.0, queries=2)
        b = SolverStats(solver_time=0.5, queries=1, degraded=1)
        assert sum((a, b), SolverStats()) == SolverStats(
            solver_time=1.5, queries=3, degraded=1)


class TestChoosingABackend:

    def test_z3_by_default(self):
        assert isinstance(System().solver, Z3Solver)

    def test_a_block_chooses_and_keeps_its_solvers(self):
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


def _tradeoff(tm: TermManager, s: Z3Solver) -> list[Term]:
    """Two variables whose extremes are never attained together: `msb` reaches
    10 only where `lsb >= 2`, and `lsb` reaches -5 only where `msb <= 3`."""
    msb, lsb = tm.var('msb'), tm.var('lsb')
    _assume(s, tm.ge(msb, 0), tm.le(msb, 10), tm.ge(lsb, -5), tm.le(lsb, 5), tm.le(msb - lsb, 8))
    return [msb - lsb + 1, -lsb, msb]


class TestMaximizeAll:
    """Several objectives asked together, each answered as if alone."""

    def test_each_is_its_own_maximum(self):
        tm, s = TermManager(), Z3Solver()
        terms = _tradeoff(tm, s)
        assert s.maximize(terms) == [9, 5, 10]
        tm, alone = TermManager(), Z3Solver()
        assert [alone.maximize([t])[0] for t in _tradeoff(tm, alone)] == [9, 5, 10]

    def test_an_unsatisfiable_system_bounds_every_one_below(self):
        tm, s = TermManager(), Z3Solver()
        terms = _tradeoff(tm, s)
        _assume(s, tm.le(terms[2], -1))
        assert s.maximize(terms) == [-math.inf] * 3

    def test_they_are_one_query(self):
        tm, s = TermManager(), Z3Solver()
        s.maximize(_tradeoff(tm, s))
        assert s.stats.queries == 1

    def test_bisection_searches_each_in_turn(self):
        tm, s = TermManager(), Z3Solver()
        terms = _tradeoff(tm, s)
        checks = _checks(s)
        assert s.maximize(terms) == [9, 5, 10]
        assert s.stats.queries == 1
        assert len(checks) > 3   # several checks per objective

    def test_an_unbounded_objective_is_inf(self):
        tm, s = TermManager(), Z3Solver()
        x, y = tm.var('x'), tm.var('y')
        _assume(s, tm.le(x, 3), tm.ge(y, 0))
        assert s.maximize([x, y, -y]) == [3, math.inf, 0]


class TestTermManager:
    """Each node built once, and constants folded."""

    def test_an_equal_node_is_the_same_object(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        assert tm.le(x, y) is tm.le(x, y)
        assert tm.and_(tm.le(x, 1), tm.le(y, 2)) is tm.and_(tm.le(x, 1), tm.le(y, 2))
        assert tm.ite(tm.le(x, 1), x, y) == tm.ite(tm.le(x, 1), x, y)

    def test_a_strict_comparison_is_a_weak_one_on_integers(self):
        tm = TermManager()
        x = tm.var('x')
        assert tm.lt(x, 3) is tm.le(x, 2)
        assert tm.gt(x, 3) is tm.ge(x, 4)

    def test_constants_fold(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        f = tm.le(x, 1)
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
    """Formulas stated into a solver, against z3 directly."""

    def test_a_disjunction(self):
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        s.assume(Fact(tm.or_(tm.le(x, 3), tm.ge(x, 10))))
        s.assume(Fact(tm.le(x, 12)))
        assert s.maximize([x]) == [12]
        s.assume(Fact(tm.not_(tm.ge(x, 10))))
        assert s.maximize([x]) == [3]

    def test_an_ite_under_its_condition(self):
        tm, s = TermManager(), Z3Solver()
        x, g = tm.var('x'), tm.literal()
        s.assume(Fact(tm.le(x, 10)))
        t = tm.ite(tm.lit(g), x, 20)
        assert s.maximize([t]) == [20]
        assert s.maximize([t], frozenset({g})) == [10]

    def test_a_literal_named_by_a_condition(self):
        """A query assumes a condition by the literal stated equal to it."""
        tm, s = TermManager(), Z3Solver()
        x, y, g = tm.var('x'), tm.var('y'), tm.literal()
        cond = tm.le(x, 3)
        s.assume(Fact(tm.and_(tm.implies(tm.lit(g), cond), tm.implies(cond, tm.lit(g)))))
        s.assume(Fact(tm.eq(y, x + 1)))
        s.assume(Fact(tm.le(x, 10)))
        assert s.maximize([y]) == [11]
        assert s.maximize([y], frozenset({g})) == [4]

    def test_equal_arguments_equal_results(self):
        tm, s = TermManager(), Z3Solver()
        f = tm.function('f', 1)
        i, j = tm.var('i'), tm.var('j')
        s.assume(Fact(tm.le(tm.app(f, i), 5)))
        assert s.maximize([tm.app(f, j)]) == [math.inf]
        s.assume(Fact(tm.eq(i, j)))
        assert s.maximize([tm.app(f, j)]) == [5]

    def test_a_guard_binds_only_when_assumed(self):
        tm, s = TermManager(), Z3Solver()
        x, g = tm.var('x'), tm.literal()
        s.assume(Fact(tm.le(x, 10)))
        s.assume(Fact(tm.le(x, 3), guard=(g,)))
        assert s.maximize([x]) == [10]
        assert s.maximize([x], frozenset({g})) == [3]
        assert s.reaches(x, 4, frozenset({g})) is False

    def test_false_refutes_everything(self):
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        s.assume(Fact(tm.le(x, 10)))
        s.assume(Fact(tm.le(1, 0)))
        assert s.maximize([x]) == [-math.inf]
        assert s.reaches(x, 0) is False

    def test_a_literal_joins_what_it_bears_on(self):
        """`g` relates `x` and `y`, so a query on `y` sees both; `z` stays
        apart."""
        tm, s = TermManager(), Z3Solver(keep_trace=True)
        x, y, z, g = tm.var('x'), tm.var('y'), tm.var('z'), tm.literal()
        s.assume(Fact(tm.implies(tm.lit(g), tm.le(x, 3))))
        s.assume(Fact(tm.implies(tm.not_(tm.lit(g)), tm.le(y, 4))))
        s.assume(Fact(tm.le(z, 9)))
        s.maximize([y])
        s.maximize([z])
        assert [q.constraints for q in s.trace] == [2, 1]

    def test_a_deep_chain_of_ites(self):
        """Built and encoded without recursing once per level."""
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        t = x
        for k in range(3000):
            t = tm.ite(tm.le(x, k), t + 1, t)
        s.assume(Fact(tm.le(x, 5)))
        s.assume(Fact(tm.ge(x, 5)))
        assert s.maximize([t]) == [5 + 2995]

    def test_implication_equivalence_and_choice(self):
        tm, s = TermManager(), Z3Solver()
        x, y, g = tm.var('x'), tm.var('y'), tm.literal()
        s.assume(Fact(tm.implies(tm.lit(g), tm.le(x, 3))))
        s.assume(Fact(tm.iff(tm.le(y, 0), tm.lit(g))))
        s.assume(Fact(tm.le(x, 10)))
        assert s.maximize([x]) == [10]
        assert s.maximize([x], frozenset({g})) == [3]
        h = tm.literal()
        s.assume(Fact(tm.select(tm.lit(h), tm.le(y, -5), tm.ge(y, 5))))
        assert s.maximize([y], frozenset({h})) == [-5]

    def test_a_boolean_function(self):
        """Equal arguments, equal truth values."""
        tm, s = TermManager(), Z3Solver()
        p = tm.function('p', 1, boolean=True)
        i, j, x = tm.var('i'), tm.var('j'), tm.var('x')
        s.assume(Fact(tm.implies(tm.pred(p, i), tm.le(x, 2))))
        s.assume(Fact(tm.le(x, 9)))
        s.assume(Fact(tm.eq(i, j)))
        s.assume(Fact(tm.pred(p, j)))
        assert s.maximize([x]) == [2]

    def test_finding_a_value(self):
        tm, s = TermManager(), Z3Solver()
        x = tm.var('x')
        s.assume(Fact(tm.and_(tm.ge(x, 0), tm.le(x, 7))))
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


class TestSearch:
    """A maximum starts from the bound propagation gives it, or a proven one
    handed in, and bisects from there; a decision past either needs no check."""

    @staticmethod
    def _solver(*facts: Formula) -> Z3Solver:
        s = Z3Solver()
        for f in facts:
            s.assume(Fact(f))
        return s

    def test_an_exact_propagated_bound_costs_one_check(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        s = self._solver(tm.le(x, 10), tm.le(y, x - 2))
        assert s.maximize([y]) == [8]
        assert (s.stats.checks, s.stats.confirmed) == (1, 1)

    def test_a_refutation_past_a_propagated_bound_costs_none(self):
        tm = TermManager()
        x = tm.var('x')
        s = self._solver(tm.le(x, 10))
        assert s.reaches(x, 11) is False
        assert s.stats.checks == 0

    def test_a_guarded_bound_propagates_where_its_literal_holds(self):
        tm = TermManager()
        x, y, g = tm.var('x'), tm.var('y'), tm.literal()
        s = self._solver(tm.le(x, 10), tm.le(y, x))
        s.assume(Fact(tm.le(x, 3), guard=(g,)))
        assert s.maximize([y]) == [10]
        assert s.maximize([y], frozenset({g})) == [3]
        s.establish(g)
        assert s.maximize([y]) == [3]
        assert s.stats.confirmed == 3

    def test_an_unbounded_objective_costs_two_checks(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        s = self._solver(tm.ge(x, 0), tm.le(y, 2 ** 400))
        assert s.maximize([x]) == [math.inf]
        assert s.stats.checks == 2

    def test_an_unsatisfiable_cycle_stops(self):
        tm = TermManager()
        x, y = tm.var('x'), tm.var('y')
        s = self._solver(tm.le(x, 100), tm.le(y, x - 1), tm.le(x, y - 1))
        assert s.maximize([x]) == [-math.inf]

    @staticmethod
    def _tradeoff(tm: TermManager) -> tuple[Z3Solver, Term, Term]:
        """`x <= 5`, which propagation alone puts at 10."""
        x, y = tm.var('x'), tm.var('y')
        s = TestSearch._solver(tm.le(x + y, 10), tm.le(x, y), tm.ge(x, 0), tm.ge(y, 0))
        return s, x, y

    def test_an_exact_bound_handed_in_costs_one_check(self):
        s, x, _ = self._tradeoff(TermManager())
        assert s.maximize([x], above=[5]) == [5]
        assert (s.stats.checks, s.stats.confirmed) == (1, 1)

    def test_a_loose_bound_handed_in_gives_the_same_answer(self):
        tm = TermManager()
        s, x, y = self._tradeoff(tm)
        s.assume(Fact(tm.le(x + y, 6)))
        assert s.maximize([x], above=[5]) == [3]
        assert s.stats.confirmed == 0

    CASES = (
        # far below where a probe starts: reading it as unsatisfiable, or as
        # anything below itself, would be unsound
        ('deeply negative', lambda tm, x: ([tm.le(x, -5_000_000)], x), -5_000_000),
        ('large finite', lambda tm, x: ([tm.le(x, 9_000_000)], x), 9_000_000),
        # a coefficient need not be a unit, and the ceiling must reach past one
        ('scaled objective', lambda tm, x: ([tm.le(x, 1), tm.ge(x, 0)], x * 100), 100),
        ('scaled constraint', lambda tm, x: ([tm.le(x * 7, 70), tm.ge(x, 0)], x), 10),
    )

    @pytest.mark.parametrize('name,build,want', CASES, ids=[c[0] for c in CASES])
    def test_bisection_finds_the_maximum(self, name, build, want):
        tm = TermManager()
        facts, obj = build(tm, tm.var('x'))
        assert self._solver(*facts).maximize([obj]) == [want]


class TestUndecided:
    """A backend that cannot decide refutes nothing."""

    def test_every_answer_is_the_loosest(self):
        tm, s = TermManager(), Undecided()
        x = tm.var('x')
        # a disjunction, which propagation does not read
        _assume(s, tm.or_(tm.le(x, 3), tm.le(x, 2)))
        assert s.reaches(x, 4)
        assert s.find(x, 4) == math.inf
        assert s.stats.degraded == 2
