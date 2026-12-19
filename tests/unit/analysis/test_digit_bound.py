"""
Unit tests for the digit-bound constraint store and the pass that fills it.

The first classes exercise the store directly, on hand-built constraint sets;
the later ones run :class:`DigitBoundInfer` over an AST.
"""

import math

import pytest

import fpy2 as fp
from fpy2.analysis import FormatInfer
from fpy2.analysis.format_infer import FormatAnalysis
from fpy2.analysis.digit_bound import (
    DigitBoundAnalysis,
    DigitBoundInfer,
    DigitBoundParams,
    DigitBoundStore,
    Term,
    Z3Solver,
    solver_factory,
    symbolic,
)
from fpy2.analysis.digit_bound.spaces import Binder, Key
from fpy2.analysis.define_use import AssignDef, PhiDef
from fpy2.ast.fpyast import Expr, If1Stmt
from fpy2.analysis.format_infer.analysis import Special
from fpy2.strategies import monomorphize
from fpy2.transform import CompToLoop
from fpy2.types import ListType, RealType

from .digit_bound_oracle import L4
from .test_digit_bound_oracle import (
    _FINITE,
    _abs_arm,
    _abs_below,
    _arm_inf_other,
    _arm_inf_same,
    _carried,
    _counter,
    _counter_maybe_empty,
    _nested_write_two_carries,
    _either_way,
    _destructured,
    _finite_sources,
    _int_max,
    _iterated_pairs,
    _outer_max,
    _paired_sums,
    _rescaled,
    _returned_pair,
    _returned_pair_fst,
    _reversed_write,
    _rounded_again,
    _running_max,
    _running_max_branch,
    _running_max_while,
    _running_min,
    _selections,
    _tuple_from_list,
)


@pytest.fixture(autouse=True)
def _the_store_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Format inference calls the analysis these tests are of."""
    monkeypatch.setattr(symbolic, 'SymbolicDigitBound', DigitBoundInfer)


def _analyze(fn, args, lower=None):
    """*fn* monomorphized at *args*, lowered by *lower*, and its digit bounds."""
    ast = monomorphize(fn, args=args).ast
    if lower is not None:
        ast = lower(ast)
    return ast, DigitBoundInfer.analyze(ast, FormatInfer.analyze(ast))


def _finite(store: DigitBoundStore, t: Term) -> frozenset[int]:
    """The literals saying *t* is finite."""
    return frozenset(store.high(t))


def _term(b, text: str):
    """The expression printing as *text*, and its terms."""
    return next((e, t) for e, t in b.by_expr.items() if e.format() == text)


class _FakeSolver:
    """A backend answering every objective with *answer*, recording what it
    is told, each query's objectives and each decision's threshold."""

    def __init__(self, answer):
        self.answer = answer
        self.assumed = []
        self.asked = []
        self.thresholds = []

    def assume(self, constraint):
        self.assumed.append(constraint)

    def establish(self, literal):
        pass

    def maximize(self, objectives, assuming=frozenset(), above=None):
        self.asked.append(list(objectives))
        return [self.answer] * len(objectives)

    def reaches(self, objective, k, assuming=frozenset()):
        self.thresholds.append(k)
        return self.answer >= k


class TestTerm:
    """Affine arithmetic.  ``==`` is structural, never a constraint."""

    def test_arithmetic_collects_coefficients(self):
        s = DigitBoundStore()
        a, b = s.var('a'), s.var('b')
        assert a + a == a * 2
        assert a + b - b == a
        assert (a + 1) - 1 == a
        assert 3 - a == -a + 3

    def test_ordering_is_deterministic(self):
        """Terms order by creation index, not by ``id()``."""
        s = DigitBoundStore()
        a, b = s.var('a'), s.var('b')
        assert (b + a).coeffs == (a + b).coeffs


class TestQueries:

    def test_a_constant_term_needs_no_constraints(self):
        s = DigitBoundStore()
        a = s.var('a')
        assert s.maximum(a - a + 7) == 7

    def test_precision_is_the_span(self):
        s = DigitBoundStore()
        l, g = s.var('l'), s.var('g')
        s.le(l, 15)
        s.ge(g, l - 10)      # an FP16 value: 11 significand bits
        assert s.prec(l, g) == 11


class TestFusedSum:
    """``nv.t_fdpa``: the store the emission rules build, symbolic in `F`."""

    @staticmethod
    def _store(F):
        s = DigitBoundStore()
        v = {n: s.var(n) for n in
             ('la', 'lb', 'lc', 'ea', 'eb', 'e_c', 'es', 'e_max', 'n', 'lp')}
        s.le(v['la'], 15)                             # exact_logb on FP16
        s.le(v['lb'], 15)
        s.le(v['lc'], 127)                            # ... and on FP32
        s.le(v['la'], v['ea'])                        # exponent(x,emin) >= logb x
        s.le(v['lb'], v['eb'])
        s.le(v['lc'], v['e_c'])
        s.le(v['lp'], v['la'] + v['lb'] + 1)          # logb(a*b) <= la + lb + 1
        s.eq(v['es'], v['ea'] + v['eb'])              # the comprehension body
        s.ge(v['e_max'], v['es'])                     # max(max(es), e_c)
        s.ge(v['e_max'], v['e_c'])
        s.eq(v['n'], v['e_max'] - F - 1)              # the call-site argument
        return s, v

    def test_a_product_is_F_plus_2_and_the_accumulator_F_plus_1(self):
        """`c` is bounded by its own `e_c <= e_max`, so it reaches one binade
        less far than a product does."""
        for F in (13, 24, 35):
            s, v = self._store(F)
            assert s.prec(v['lp'], v['n'] + 1) == F + 2
            assert s.prec(v['lc'], v['n'] + 1) == F + 1

    def test_dropping_the_max_ordering_loses_everything(self):
        """The two `max` facts are the whole content: without them every other
        bound is still tight and the answer is still unbounded."""
        s = DigitBoundStore()
        v = {n: s.var(n) for n in ('la', 'lb', 'ea', 'eb', 'es', 'e_max', 'n', 'lp')}
        s.le(v['la'], 15)
        s.le(v['lb'], 15)
        s.le(v['la'], v['ea'])
        s.le(v['lb'], v['eb'])
        s.le(v['lp'], v['la'] + v['lb'] + 1)
        s.eq(v['es'], v['ea'] + v['eb'])
        s.eq(v['n'], v['e_max'] - 24 - 1)
        assert s.prec(v['lp'], v['n'] + 1) == math.inf


class TestSelfAnchored:
    """``with fp.MPFixedContext(logb(x) - k): y = fp.round(x)`` keeps `k`
    digits.  A grid coarser than the value's whole reach (`k < 0`) keeps
    none: a count of digits floors at zero."""

    @pytest.mark.parametrize('k', [12, -5])
    def test_prec_is_k_floored_at_zero(self, k):
        s = DigitBoundStore()
        lx, n = s.var('lx'), s.var('n')
        s.le(lx, 127)
        s.eq(n, lx - k)
        assert s.prec(lx, n + 1) == max(k, 0)


class TestDisjunctiveBounds:
    """``le_max`` and ``ge_min``: the shape every bound through a `max` takes.

    ``y <= max(p, q)`` is a disjunction, not anything affine, so the store needs
    a constraint form of its own for it.
    """

    def test_le_max_takes_the_larger(self):
        s = DigitBoundStore()
        a, b, y = s.var('a'), s.var('b'), s.var('y')
        s.le(a, 10)
        s.le(b, 3)
        s.le_max(y, [a, b])
        assert s.maximum(y) == 10

    def test_ge_min_takes_the_smaller(self):
        s = DigitBoundStore()
        a, b, g = s.var('a'), s.var('b'), s.var('g')
        s.ge(a, -5)
        s.ge(b, -20)
        s.ge_min(g, [a, b])
        assert -s.maximum(-g) == -20

    def test_one_operand_needs_no_disjunction(self):
        """A single alternative is an ordinary bound, and aligned summands
        sharing a term is exactly that case."""
        s = DigitBoundStore()
        a, y = s.var('a'), s.var('y')
        s.le(a, 7)
        s.le_max(y, [a])
        assert s.maximum(y) == 7

    def test_no_operands_state_nothing(self):
        s = DigitBoundStore()
        y = s.var('y')
        s.le_max(y, [])
        assert s.maximum(y) == math.inf


class TestBackendIsReplaceable:
    """The store must not be tied to z3 -- the point of the ``Solver``
    interface is that the backend choice stays reversible."""

    def test_a_stub_solver_is_honoured(self):
        s = DigitBoundStore(solver=_FakeSolver(5))
        x = s.var('x')
        s.le(x, 3)   # constrain it, or the store answers `inf` without asking
        assert s.maximum(x) == 5

    def test_a_free_variable_needs_no_backend(self):
        """Nothing constrains it, so it is unbounded by inspection -- asking
        a solver could only reach the same answer more slowly."""
        solver = _FakeSolver(0)
        s = DigitBoundStore(solver=solver)
        x, y = s.var('x'), s.var('y')
        s.le(y, 3)
        assert s.maximum(x) == math.inf
        assert s.maximum(-x) == math.inf
        assert s.maximum(x + y) == math.inf
        assert solver.asked == []

    def test_every_constraint_reaches_the_backend(self):
        """The store states each constraint once, as it is made: a backend
        that only saw them at query time would have to be re-told the system
        on every objective."""
        solver = _FakeSolver(0)
        s = DigitBoundStore(solver=solver)
        x, y = s.var('x'), s.var('y')
        s.le(x, 3)
        s.eq(y, x)
        s.le_max(x, [y, 4])
        assert len(solver.assumed) == 3

    def test_a_decision_is_asked_as_one(self):
        """`reaches` hands the backend its threshold, not a search for a
        maximum."""
        solver = _FakeSolver(3)
        s = DigitBoundStore(solver=solver)
        x = s.var('x')
        s.le(x, 3)
        assert s.reaches([(x, 3)]) is True
        assert s.reaches([(x, 4)]) is False
        assert solver.thresholds == [3, 4]
        assert solver.asked == []


class TestReachesIsADecision:
    """`maximum` is an optimisation; where the answer is only compared
    against a threshold, one refutation settles it instead."""

    def test_it_agrees_with_the_maximum(self):
        s = DigitBoundStore()
        x, y = s.var('x'), s.var('y')
        s.le(x, 3)
        s.le(y, -2)
        for term, k in ((x, 3), (x, 4), (y, -2), (y, -1), (x + y, 1), (x + y, 2)):
            assert s.reaches([(term, k)]) == (s.maximum(term) >= k)

    def test_any_of_them(self):
        s = DigitBoundStore()
        x, y = s.var('x'), s.var('y')
        s.le(x, 3)
        s.le(y, 9)
        assert s.reaches([(x, 4), (y, 4)]) is True     # the second reaches
        assert s.reaches([(x, 4), (y, 10)]) is False
        assert s.reaches([]) is False

    def test_a_free_variable_reaches_anything(self):
        solver = _FakeSolver(0)
        s = DigitBoundStore(solver=solver)
        x = s.var('x')
        assert s.reaches([(x, 10**9)]) is True
        assert solver.thresholds == []

    def test_a_new_constraint_forgets_the_answer(self):
        s = DigitBoundStore()
        x = s.var('x')
        s.le(x, 9)
        assert s.reaches([(x, 4)]) is True
        s.le(x, 3)
        assert s.reaches([(x, 4)]) is False


class TestBisection:
    """Bisection finds the maximum.  Its upward probe needs somewhere to stop,
    and where it stops must only ever loosen the answer."""

    CASES = (
        # far below where the probe starts: reading it as unsatisfiable, or
        # as anything below itself, would be unsound
        ('deeply negative', lambda s, x, y: (s.le(x, -5_000_000), x), -5_000_000),
        ('large finite', lambda s, x, y: (s.le(x, 9_000_000), x), 9_000_000),
        ('through a chain', lambda s, x, y: ((s.le(y, 7), s.le(x, y)), x), 7),
        ('bounded below only', lambda s, x, y: (
            (s.le(y, 3), s.ge(x, y)), x), math.inf),
        ('over a max', lambda s, x, y: (
            (s.le(y, 3), s.le_max(x, [y, y + 5])), x), 8),
        ('unsatisfiable', lambda s, x, y: (
            (s.le(x, 1), s.ge(x, 2)), x), -math.inf),
        # nothing restricts a coefficient to a unit, and the probe's ceiling
        # has to reach far enough for one that is not
        ('scaled objective', lambda s, x, y: (
            (s.le(x, 1), s.ge(x, 0)), x * 100), 100),
        ('scaled constraint', lambda s, x, y: (
            (s.le(x * 7, 70), s.ge(x, 0)), x), 10),
    )

    @pytest.mark.parametrize('name,build,want', CASES, ids=[c[0] for c in CASES])
    def test_it_finds_the_maximum(self, name, build, want):
        s = DigitBoundStore()
        x, y = s.var('x'), s.var('y')
        _, obj = build(s, x, y)
        assert s.maximum(obj) == want


class TestAGuardedConstraint:
    """A constraint holding only where its literals do, and a query that says
    which it assumes."""

    def test_it_binds_only_when_assumed(self):
        s = DigitBoundStore()
        x = s.var('x')
        s.le(x, 10)
        g = s.literal()
        s.le(x, 3, guard=(g,))
        assert s.maximum(x) == 10
        assert s.maximum(x, frozenset({g})) == 3
        assert s.reaches([(x, 4)])
        assert not s.reaches([(x, 4)], frozenset({g}))

    def test_an_instance_keeps_one_its_copy_does_not_move(self):
        """"Every element of `xs` is finite" does not vary with `xs`'s
        elements, so a copy at another element is guarded by it too."""
        s = DigitBoundStore()
        b = Binder(0, 1)
        elt = s.var('elt')
        s.spaces.mint(elt.coeffs[0][0].index, [b])
        g = s.literal()
        s.le(elt, 3, guard=(g,))
        s.le(elt, 9)
        subst: dict[int, Term] = {v.index: s.var('elt@0') for v, _ in elt.coeffs}
        s.instance({s.spaces.find(b)}, subst, {}, set(), set(), '@0')
        part = elt.rename(subst)
        assert s.maximum(part, frozenset({g})) == 3
        assert s.maximum(part) == 9

    def test_an_instance_renames_one_varying_with_what_it_moves(self):
        """A literal varying with the copied binder is another one at the
        copy's point, as a variable is; a variable's own goes with it."""
        s = DigitBoundStore()
        b = Binder(0, 1)
        elt = s.var('elt')
        s.spaces.mint(elt.coeffs[0][0].index, [b])
        g = s.literal([b])
        s.le(elt, 3, guard=(g,))
        (h,) = s.high(elt)
        s.le(elt, 5, guard=(h,))
        s.le(elt, 9)
        subst: dict[int, Term] = {v.index: s.var('elt@0') for v, _ in elt.coeffs}
        s.instance({s.spaces.find(b)}, subst, {}, set(), set(), '@0')
        part = elt.rename(subst)
        assert s.maximum(part, frozenset({g, h})) == 9
        assert s.maximum(part, frozenset(s.high(part))) == 5


class TestALoopCarriedScalarIsNotItsBody:
    """A loop's phi is the value an iteration *starts* from: the pre-loop value
    on the first pass, and on every pass if the loop never runs.  Giving it the
    body's terms claims neither."""

    def test_the_pre_loop_value_survives(self):

        @fp.fpy(ctx=fp.REAL)
        def f(c, xs):
            d = c
            for i in range(len(xs)):
                d = xs[i]       # never reads `d`, so nothing mints the phi
            return d

        ast, b = _analyze(f, [RealType(fp.FP64), ListType(RealType(fp.FP16), 4)])
        ret = b.by_expr[ast.body.stmts[-1].expr]
        # `xs` tops out at 2**15 and `c` at 2**1023; `d` is `c` on the way in
        assert b.store.maximum(ret.msb, _finite(b.store, ret.msb)) == 1023


class TestAZeroArmStatesNoMagnitude:
    """A conditional's zero arm has no digits, so it neither raises the
    magnitude nor lowers the grid.  Joining it instead leaves the merge at its
    own seed, which spans the operand's whole reach."""

    def test_an_if_expression_takes_the_other_arm(self):

        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.MPFixedContext(fp.logb(x) - 12, fp.RM.RTZ):
                r = fp.round(x)
            y = 0 if x == 0 else r
            return y + r

        _, b = _analyze(f, [RealType(fp.FP32)])
        _, sel = _term(b, '(0 if x == 0 else r)')
        _, total = _term(b, '(y + r)')
        # `r` is 12 digits; the zero arm adds none, and the sum one more
        assert b.store.prec(sel.msb, sel.lsb) == 12
        assert b.store.prec(total.msb, total.lsb) == 13


class TestARoundingKeepsItsOperandsGrid:
    """Rounding at a quantum adds no digit below its operand's own lowest
    one: a value already on the grid rounds to itself.  So a truncation whose
    position can fall far below its operand still bottoms out there --
    ``max(l, τ)``, not ``τ`` alone."""

    def test_a_deep_truncation_stays_on_the_operands_grid(self):

        @fp.fpy(ctx=fp.REAL)
        def f(x, y):
            with fp.MPFixedContext(fp.logb(y) - 40, fp.RM.RTZ):
                r = fp.round(x)
            return r

        _, b = _analyze(f, [RealType(fp.FP16), RealType(fp.FP32)])
        _, x = _term(b, 'x')
        _, r = _term(b, 'fp.round(x)')
        # FP16's lowest digit is -24; the position alone reaches -149 - 40
        assert -b.store.maximum(-x.lsb) == -24
        assert -b.store.maximum(-r.lsb) == -24


class TestAFlushToZeroKeepsItsOperand:
    """`t = z * 0` where `abs(z) < tiny`, else `z`: the zero arm is zero or
    NaN, so has no digits, and `t` is finite only where `z` is -- the arm
    taking `z` passes it on, and the other runs only where `z` is finite.  So
    a finite `t` is bounded as a finite `z` is."""

    @staticmethod
    def _reach(f):
        ast, b = _analyze(f, [RealType(fp.FP64)])
        ret = b.by_expr[ast.body.stmts[-1].expr]
        _, x = _term(b, 'x')
        return b.store.maximum(ret.msb - x.msb, _finite(b.store, ret.msb))

    def test_a_finite_result_rounds_its_operand(self):

        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.FP32:
                z = fp.round(x)
            if abs(z) < 2 ** -126:
                t = z * 0
            else:
                t = z
            return t

        assert self._reach(f) == 1

    def test_not_where_a_finite_arm_replaces_an_infinity(self):

        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.FP32:
                z = fp.round(x)
            if fp.isinf(z):
                t = 0
            else:
                t = z
            return t

        assert self._reach(f) > 1


@fp.fpy(ctx=fp.FP64)
def _ident(x: fp.Real) -> fp.Real:
    """A callee that hands back the caller's own term."""
    return x


class TestARefinedBoundStaysOnItsPath:
    """A guard narrows a value only where the guard holds.  Binding a
    definition to the expression that gave it its value must not carry that
    narrower bound back onto the expression, whose term every use shares."""

    @staticmethod
    def _max_logb_of_x(fn):
        _, b = _analyze(fn, [RealType(fp.FP64)])
        logb = next(t.msb for d, t in b.by_def.items()
                    if str(d.name) == 'x' and t.msb is not None)
        return b.store.maximum(logb, _finite(b.store, logb))

    def test_an_assignment_does_not_export_the_guard(self):

        @fp.fpy(ctx=fp.FP64)
        def f(x):
            y = 0.0
            if x < 1:
                if x > -1:
                    y = x          # |x| <= 1 *here* only
            return x + y

        assert self._max_logb_of_x(f) == 1023   # x is an unrestricted FP64

    def test_a_call_returning_its_argument_does_not_either(self):

        ident = _ident

        @fp.fpy(ctx=fp.FP64)
        def f(x):
            y = 0.0
            if x < 1:
                if x > -1:
                    y = ident(x)   # the callee hands back the caller's term
            return x + y

        assert self._max_logb_of_x(f) == 1023


class TestRoundingAwayFromZeroLeavesTheBinade:
    """Every rule states the reach of the *exact* result, but an expression
    denotes that result rounded at its context -- and all but `trunc` can
    carry out of the binade the exact bound implies.  A rounding that format
    inference proves exact does not carry: `x * exp2(-15)` stays below 2."""

    @staticmethod
    def _max_logb(fn, text):
        _, b = _analyze(fn, [RealType(fp.FP16), RealType(fp.FP16)])
        _, t = _term(b, text)
        return b.store.maximum(t.msb, _finite(b.store, t.msb))

    def test_arithmetic_under_a_coarse_context_carries(self):

        @fp.fpy(ctx=fp.FP64)
        def f(x, y):
            a = x * fp.exp2(-15)          # a, b < 2
            b = y * fp.exp2(-15)
            with fp.MPFixedContext(0, fp.RM.RNE):   # quantum 2
                z = a + b
                p = abs(a)
            return z + p

        # at x = y = 57344 the operands are 1.75: quantum 2 carries both the
        # sum (3.5 to 4) and `abs(a)` (to 2) a binade
        assert self._max_logb(f, '(x * fp.exp2(-15))') == 0
        assert self._max_logb(f, '(a + b)') == 2
        assert self._max_logb(f, 'abs(a)') == 1

    def test_ceil_leaves_the_binade_and_trunc_does_not(self):

        @fp.fpy(ctx=fp.FP64)
        def up(x, y):
            return fp.ceil(x * fp.exp2(-15)) + y * 0

        @fp.fpy(ctx=fp.FP64)
        def down(x, y):
            return fp.trunc(x * fp.exp2(-15)) + y * 0

        # the one binade between them is the whole claim
        assert self._max_logb(up, 'fp.ceil((x * fp.exp2(-15)))') == 2
        assert self._max_logb(down, 'fp.trunc((x * fp.exp2(-15)))') == 1


class TestAPowerOfTwoThroughAName:
    """A power-of-two factor multiplies exactly whether written in place or
    bound to a name first, which is how `HoistInvariant` leaves it."""

    def test_it_bounds_like_the_factor_in_place(self):

        @fp.fpy(ctx=fp.REAL)
        def inline(x):
            k = fp.logb(x) - 10
            with fp.MPFixedContext(-1, fp.RM.RTZ):
                return fp.round(x * 2 ** -k)

        @fp.fpy(ctx=fp.REAL)
        def named(x):
            k = fp.logb(x) - 10
            s = 2 ** -k
            with fp.MPFixedContext(-1, fp.RM.RTZ):
                return fp.round(x * s)

        maxvals = []
        for fn in (inline, named):
            ast = monomorphize(fn, args=[RealType(fp.FP16)]).ast
            fa = FormatInfer.analyze(ast, use_digit_bounds=True)
            [fmt] = [f for e, f in fa.by_expr.items() if e.format().startswith('fp.round')]
            maxvals.append(fmt.pos_maxval)
        # `x * 2 ** -k` is below 2^11, so an 11-bit integer
        assert maxvals == [fp.RealFloat.from_int(2 ** 11 - 1)] * 2


class TestAPartOfAListKeepsItsPairing:
    """`for i in range(a, b, s)` visits part of a list, so `xs[i]` is an
    element of that part.  Two parts taken over the same range stay paired --
    which is what lets a `max` over one bound the other -- and a part taken
    over a different range does not."""

    @staticmethod
    def _precs(fn):
        # every form: the comprehension, the gather loop it lowers to, and
        # the counted loop `range(len(range(a, b, s)))` with index `a + s * k`
        out = []
        for lower in (
            None, CompToLoop.apply,
            lambda ast: CompToLoop.apply(ast, index_ranges=True),
        ):
            _, b = _analyze(fn, [ListType(RealType(fp.FP32), 8)], lower)
            out.append(max(
                b.store.prec(t.msb, t.lsb, b.query_at(e))
                for e, t in b.by_expr.items()
                if e.format().startswith('fp.round')
            ))
        return out

    def test_a_max_over_the_evens_places_the_evens(self):

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            n = len(xs)
            es = [fp.logb(xs[i]) for i in range(len(xs))]
            ev = max([es[i] for i in range(0, n, 2)])
            with fp.MPFixedContext(ev - 12, fp.RM.RTZ):
                ts = [fp.round(xs[i]) for i in range(0, n, 2)]
            return sum(ts)

        assert self._precs(f) == [12, 12, 12]

    def test_and_says_nothing_about_the_odds(self):

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            n = len(xs)
            es = [fp.logb(xs[i]) for i in range(len(xs))]
            ev = max([es[i] for i in range(0, n, 2)])
            with fp.MPFixedContext(ev - 12, fp.RM.RTZ):
                ts = [fp.round(xs[i]) for i in range(1, n, 2)]
            return sum(ts)

        # `ev` bounds no odd element, so the round spans fp32's whole reach:
        # digits -149 (its operand's floor) to 127
        assert self._precs(f) == [277, 277, 277]

    def test_with_the_step_bound_to_a_name(self):
        """`a + s * k` with `s * k` named first, as statement form leaves it."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            es = [fp.logb(xs[i]) for i in range(len(xs))]
            evs = fp.empty(4)
            for k in range(4):
                with fp.INTEGER:
                    j = 2 * k
                    i = 0 + j
                evs[k] = es[i]
            ev = max(evs)
            ts = fp.empty(4)
            for k in range(4):
                with fp.INTEGER:
                    j = 2 * k
                    i = 0 + j
                with fp.MPFixedContext(ev - 12, fp.RM.RTZ):
                    ts[k] = fp.round(xs[i])
            return sum(ts)

        assert self._precs(f) == [12, 12, 12]

    def test_but_not_across_nested_counts(self):
        """`1 + 2 * k1` and `1 + 2 * k2` are one index set, but not one index:
        only the innermost count's element is element `k` of it."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            es = [fp.logb(xs[i]) for i in range(len(xs))]
            ys = fp.empty(4)
            for k1 in range(4):
                with fp.INTEGER:
                    i1 = 1 + 2 * k1
                for k2 in range(4):
                    with fp.INTEGER:
                        i2 = 1 + 2 * k2
                    with fp.MPFixedContext(es[i1] - 12, fp.RM.RTZ):
                        ys[k2] = fp.round(xs[i2])
            return sum(ys)

        assert all(p > 12 for p in self._precs(f))


class TestReplayingAtAnIndexSet:
    """`instance` copies the facts naming a per-element variable onto fresh
    variables, and shares the rest: every fact holds at every index, since the
    walk states an aggregate's upper bound only on a copy of its own."""

    def test_an_element_fact_is_copied_and_the_rest_shared(self):
        s = DigitBoundStore()
        elt, other, top = s.var('elt'), s.var('other'), s.var('top')
        b = Binder(0, 1)
        for v, _ in (*elt.coeffs, *other.coeffs):
            s.spaces.mint(v.index, [b])     # per element; `top` is not
        s.le(elt, other + 1)         # per element
        s.le(elt, top)               # `top = max(xs)`, at every index
        s.le(other, 7)
        s.le(top, 5)

        subst: dict[int, Term] = {v.index: s.var('elt@0') for v, _ in elt.coeffs}
        s.instance({s.spaces.find(b)}, subst, {}, set(), set(), '@0')
        part = elt.rename(subst)

        assert part != elt                       # a copy, not the same variable
        assert s.maximum(part) == 5              # `<= other + 1 <= 8`, and `<= top <= 5`
        assert s.maximum(part - top) == 0        # `top` itself, shared


@fp.fpy(ctx=fp.REAL)
def _exponent0(x, emin):
    """`exponent`, with the early return the AMD models spell."""
    if not fp.isfinite(x):
        return -1
    return max(fp.logb(x), emin)


@fp.fpy(ctx=fp.REAL)
def _exponent0_zero(x, emin):
    if x == 0:
        return -1
    return max(fp.logb(x), emin)


class TestAPathOnlyANonFiniteValueReaches:
    """A return reached only where `x` is non-finite is not taken where it is
    finite -- which the callee says of its result, and a caller resolves where
    `x` is finite: past a check, or at a query about a finite rounding of it."""

    @staticmethod
    def _round_prec(callee, guarded: bool = True):

        @fp.fpy(ctx=fp.REAL)
        def checked(x):
            if fp.isfinite(x):
                e = callee(x, -126)
                with fp.MPFixedContext(e - 12, fp.RM.RTZ):
                    t = fp.round(x)
            else:
                t = 0
            return t

        @fp.fpy(ctx=fp.REAL)
        def unchecked(x):
            e = callee(x, -126)
            with fp.MPFixedContext(e - 12, fp.RM.RTZ):
                return fp.round(x)

        _, b = _analyze(checked if guarded else unchecked, [RealType(fp.FP32)])
        e, t = _term(b, 'fp.round(x)')
        return b.store.prec(t.msb, t.lsb, b.query_at(e))

    def test_the_early_return_does_not_join_the_exponent(self):
        # `e >= logb(x)` survives the merge, so the round spans one binade
        assert self._round_prec(_exponent0) == 12

    def test_nor_where_the_caller_does_not_check(self):
        assert self._round_prec(_exponent0, guarded=False) == 12

    def test_a_zero_guard_is_not_one(self):
        """A zero *is* a state the store describes, so its arm still joins."""
        assert self._round_prec(_exponent0_zero) > 12


class TestAFloatRoundingKeepsTheBinade:
    """Rounding to a float format reaches at most one binade past its operand,
    and toward zero not even that."""

    def test_nearest_carries_and_toward_zero_does_not(self):
        rz = fp.IEEEContext(8, 32, fp.RM.RTZ)

        @fp.fpy(ctx=fp.REAL)
        def f(x, y):
            with fp.FP32:
                a = fp.round(x)
            with rz:
                b = fp.round(y)
            return a + b

        _, b = _analyze(f, [RealType(fp.FP64), RealType(fp.FP64)])
        for text, arg, carry in (('fp.round(x)', 'x', 1), ('fp.round(y)', 'y', 0)):
            _, t = _term(b, text)
            _, a = _term(b, arg)
            assert b.store.maximum(t.msb - a.msb, _finite(b.store, t.msb)) == carry, text


class TestAnElementReadAnyWay:
    """`xs[0]` and `xs[k + 1]` are elements of parts too -- `{0}` and
    `{1, ..., n}` -- so a `max` over the whole list places them, wherever the
    `max` is stated."""

    @staticmethod
    def _prec(fn):
        _, b = _analyze(fn, [ListType(RealType(fp.FP32), 8)])
        return max(
            b.store.prec(t.msb, t.lsb, b.query_at(e))
            for e, t in b.by_expr.items()
            if e.format().startswith('fp.round')
        )

    def test_a_constant_index_read_before_the_max(self):

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            es = [fp.logb(x) for x in xs]
            t = xs[0]
            e = max(es)
            with fp.MPFixedContext(e - 12, fp.RM.RTZ):
                return fp.round(t)

        assert self._prec(f) == 12

    def test_an_inline_index(self):

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            es = [fp.logb(x) for x in xs]
            e = max(es)
            ys = fp.empty(7)
            for k in range(7):
                with fp.MPFixedContext(e - 12, fp.RM.RTZ):
                    ys[k] = fp.round(xs[k + 1])
            return sum(ys)

        assert self._prec(f) == 12

    def test_a_max_over_the_evens_does_not_place_an_odd_element(self):

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            n = len(xs)
            es = [fp.logb(xs[i]) for i in range(len(xs))]
            ev = max([es[i] for i in range(0, n, 2)])
            with fp.MPFixedContext(ev - 12, fp.RM.RTZ):
                return fp.round(xs[1])

        assert self._prec(f) > 12


class TestAnAggregateHasItsOwnWorstElement:
    """An upper bound on a sum is a fact about its worst element, so each sum
    is bounded on a copy of its own.  Two sums over paired lists whose maxima
    sit at different indices cannot share one: at `[2**60, 2**-60]` both are
    about `2**60`, their product about `2**120`."""

    def test_the_store_reaches_the_product(self):
        _, b = _analyze(_paired_sums, [ListType(RealType(fp.FP32), 2)])
        e, t = _term(b, '(s1 * s2)')
        assert 120 <= b.store.maximum(t.msb, b.query_at(e)) < math.inf   # E(p) is 120

    def test_the_formats_hold_the_values(self):
        ast = monomorphize(_paired_sums, args=[ListType(RealType(fp.FP32), 2)]).ast
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        fmt = next(b for e, b in info.by_expr.items() if e.format() == '(p + p)')
        assert fmt.representable_in(fp.REAL.round(2 * (2.0 ** 60 + 2.0 ** -60) ** 2))


class TestAnElementReadInsideAnOuterLoop:
    """The `max` moves with the outer loop and not with `xs`'s index, so a
    part of `xs` keeps it rather than a copy."""

    def test_the_max_reaches_the_part(self):
        assert TestAnElementReadAnyWay._prec(_outer_max) == 12


@fp.fpy(ctx=fp.REAL)
def _logbs(ys):
    return [fp.logb(y) for y in ys]


def _sig_of(b: DigitBoundAnalysis, t: Term) -> frozenset[Key]:
    """What *t*'s variables vary over."""
    return frozenset().union(*(b.store.spaces.signature(v.index) for v, _ in t.coeffs))


class TestIndexSpaces:
    """What each variable varies over, read off the index spaces the walk records."""

    @staticmethod
    def _sig(b: DigitBoundAnalysis, text: str, field: str = 'msb') -> frozenset[Key]:
        _, t = _term(b, text)
        return _sig_of(b, getattr(t, field))

    def test_a_comprehension_pairs_its_list_with_its_source(self):

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            es = [fp.logb(x) for x in xs]
            return es

        _, b = _analyze(f, [L4])
        assert self._sig(b, 'xs') <= self._sig(b, 'es')

    def test_a_list_of_lists_has_an_index_per_dimension(self):
        """The rows are the literal's own index; their elements, `ys`'s."""

        @fp.fpy(ctx=fp.REAL)
        def f(ys):
            xss = [[y * 2 for y in ys], [y for y in ys]]
            return xss

        _, b = _analyze(f, [L4])
        ys, xss = self._sig(b, 'ys'), self._sig(b, 'xss')
        assert ys < xss and len(xss) == len(ys) + 1

    def test_a_row_read_at_an_index_moves_the_rows_alone(self):
        """`xss[0]` is a copy over the rows; its elements still vary with
        `ys`'s index, which another read at index 0 does not move."""

        @fp.fpy(ctx=fp.REAL)
        def f(ys):
            xss = [[y * 2 for y in ys], [y for y in ys]]
            row = xss[0]
            return row

        _, b = _analyze(f, [L4])
        ys, xss, row = self._sig(b, 'ys'), self._sig(b, 'xss'), self._sig(b, 'xss[0]')
        assert ys <= row and not (row & (xss - ys))

    def test_an_outer_loops_max_varies_with_the_loop_alone(self):
        """`e` is minted under `j`, and is a reduction over `es`: it varies
        with `j` and not with `xs`'s index."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            out = fp.empty(2)
            for j in range(2):
                es = [fp.logb(x) for x in xs]
                e = max(es)
                out[j] = e
            return out

        _, b = _analyze(f, [L4])
        elements, e = self._sig(b, 'xs'), self._sig(b, 'max(es)', 'value')
        assert e and not (e & elements)
        assert elements <= self._sig(b, 'es') and e <= self._sig(b, 'es')

    def test_a_value_after_its_loop_varies_with_it_no_longer(self):
        """Inside the loop `acc` is an iteration's start, which varies with
        `i` and so with `xs`'s index; after it, the last iteration's, which
        does not."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            acc = xs[0]
            for i in range(len(xs)):
                acc = acc + xs[i]
            return acc * 2

        _, b = _analyze(f, [L4])
        elements = self._sig(b, 'xs[i]')
        uses = [_sig_of(b, t.msb) for e, t in b.by_expr.items() if e.format() == 'acc']
        assert len(uses) == 2
        assert any(u & elements for u in uses) and any(not (u & elements) for u in uses)

    def test_a_callee_analyzed_alone_knows_the_loop_around_its_call(self):
        """The C++ backend analyzes a callee alone, continuing its caller's
        store.  The loop around the call is one the callee runs inside, not
        its list's index: the result's elements do not correspond with it."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            out = fp.empty(2)
            for j in range(2):
                ys = [x * 2 for x in xs]
                es = _logbs(ys)
                out[j] = es[0]
            return out

        _, b = _analyze(f, [L4])
        sub = next(iter(b.by_call.values())).params
        assert sub.outer
        callee = monomorphize(_logbs, args=[L4]).ast
        alone = DigitBoundInfer.analyze(
            callee, FormatInfer.analyze(callee),
            DigitBoundParams(b.store, sub.args, frozenset(), sub.outer))
        spaces = alone.store.spaces
        _, t = _term(alone, '[fp.logb(y) for y in ys]')
        clause = {k for v, _ in t.msb.coeffs for k in spaces.keys(v.index)} - set(sub.outer)
        assert clause and all(spaces.find(k) != spaces.find(sub.outer[0]) for k in clause)

    def test_a_callee_corresponds_with_its_caller(self):
        """A callee's comprehension over its parameter pairs with the caller's
        list, and what it mints varies with the loop around the call."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            out = fp.empty(2)
            for j in range(2):
                es = _logbs(xs)
                out[j] = es[0]
            return out

        _, b = _analyze(f, [L4])
        es = self._sig(b, '_logbs(xs)')
        assert self._sig(b, 'xs') <= es
        assert len(es) > len(self._sig(b, 'xs'))   # and the loop's class


class TestAJoinHoldsAtAnotherIndex:
    """A loop's phi is the value from the iteration *before*, and an element
    written at another index is from whichever iteration wrote it: neither
    join is a fact about the index read."""

    BIG = (2 ** 24 - 1) * 2.0 ** 76

    def test_a_carried_value_is_from_the_iteration_before(self):
        ast = monomorphize(_carried, args=[L4]).ast
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        fmt = next(v for e, v in info.by_expr.items() if e.format() == 'fp.round(prev)')
        xs = [fp.FP32.round(self.BIG), *(fp.FP32.round(1.0) for _ in range(3))]
        assert fmt.representable_in(_carried(xs)[1])

    def test_a_write_at_another_index_is_from_another_iteration(self):
        """`out[i]` is `2 * xs[n - 1 - i]`, which no bound on `xs[i]` reaches."""
        _, b = _analyze(_reversed_write, [L4])
        _, out = _term(b, 'out[i]')
        _, xs = _term(b, 'xs[i]')
        lits = frozenset(b.store.not_neg_inf(xs.msb))
        bound = b.store.maximum(out.msb - xs.msb, lits)
        # at `[2**-149, 1, 1, 2**128 - 2**104]`, `out[0]` has msb 128 and `xs[0]` -149
        assert bound >= 128 + 149


@fp.fpy(ctx=fp.REAL)
def _zero_then_sum(x, z):
    n = fp.logb(x) + 5
    with fp.MPFixedContext(n, fp.RM.RTZ):
        r = fp.round(x)     # the grid is above `x`'s reach: always zero
    y = r + z               # so `y` is exactly `z`
    m = fp.logb(z) - 8
    with fp.MPFixedContext(m, fp.RM.RTZ):
        w = fp.round(y)
    return w


class TestRefinementReachesAFixpoint:
    """One exchange of facts is not a fixpoint: digit bounds prove `r` zero,
    format inference then gives `y` the range of `z`, and that range is a
    format bound the rule for `+` cannot derive."""

    def test_a_later_rounding_takes_the_tighter_range(self):
        ast = monomorphize(_zero_then_sum, args=[RealType(fp.FP32), RealType(fp.FP16)]).ast
        db = FormatInfer.analyze(ast, use_digit_bounds=True).digit_bound
        assert db is not None
        e, _ = _term(db, 'fp.round(y)')
        bounds = db.bounds(e)
        assert bounds is not None
        assert bounds.mag <= 15 and bounds.prec <= 40


class TestRefineRestatesFormatBounds:
    """`refine` restates each format bound from a later view of the same
    function, appending only those strictly tighter."""

    @staticmethod
    def _walk():
        ast = monomorphize(_zero_then_sum, args=[RealType(fp.FP32), RealType(fp.FP16)]).ast
        first = FormatInfer.analyze(ast)
        with solver_factory(Z3Solver) as solvers:
            db = DigitBoundInfer.analyze(ast, first)
        return ast, first, db, solvers[0]

    def test_the_view_it_was_walked_with_appends_nothing(self):
        _, first, db, solver = self._walk()
        stated = solver.stats.constraints
        assert not db.refine(first)
        assert solver.stats.constraints == stated

    def test_a_tighter_view_gives_the_next_round(self):
        """Round 2's formats, restated, give what a fresh walk from them
        gives: `y` has `z`'s range."""
        ast, _, db, solver = self._walk()
        second = FormatInfer.analyze(ast, use_digit_bounds=True)
        assert db.refine(second)
        e, _ = _term(db, 'fp.round(y)')
        bounds = db.bounds(e)
        assert bounds is not None
        assert bounds.mag <= 15 and bounds.prec <= 40
        stated = solver.stats.constraints
        assert not db.refine(second)
        assert solver.stats.constraints == stated


_SAT8 = fp.MPBFixedContext(-1, fp.RealFloat(c=127), overflow=fp.OverflowMode.SATURATE)
"""Integers to 127, saturating: an integer result is exact only where its
range shows it is in range."""


@fp.fpy(ctx=fp.REAL)
def _exact_by_range(x):
    k = fp.logb(x)
    with _SAT8:
        n = k + 1
    with fp.MPFixedContext(n, fp.RM.RTZ):
        y = fp.round(x)
    return y


@fp.fpy(ctx=fp.REAL)
def _position_from_elements(xs):
    e = max([fp.logb(x) for x in xs])
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ys = [fp.round(x) for x in xs]
    return sum(ys)


@fp.fpy(ctx=fp.REAL)
def _phi_of_two(x, z, c):
    if c > 0:
        y = x
    else:
        y = z
    return y


@fp.fpy(ctx=fp.REAL)
def _two_returns(x, z, c):
    if c > 0:
        return x
    else:
        return z


@fp.fpy(ctx=fp.REAL)
def _overflowing_product(x, z):
    with fp.FP16:
        y = x * z
    return y


class _RefinedView:
    """A view agreeing with *fixed* on which terms exist, and taking its
    bounds and facts from *refined*; *int_ranges* replace *refined*'s
    integer ranges at the expressions they name, *finite* claims the values
    it holds finite, *no_digits* those with no finite non-zero value, and
    *no_finite* those with no finite value."""

    def __init__(self, fixed, refined, int_ranges=None, finite=frozenset(),
                 no_digits=frozenset(), no_finite=frozenset()):
        self._fixed = fixed
        self._refined = refined
        self._int_ranges = int_ranges or {}
        self._finite = finite
        self._no_digits = no_digits
        self._no_finite = no_finite
        self.type_info = fixed.type_info
        self.ctx_use = fixed.ctx_use
        self.array_size = fixed.array_size
        self.scopes = fixed.scopes

    def int_value(self, loc):
        return self._fixed.int_value(loc)

    def int_range(self, loc):
        if self._fixed.int_range(loc) is None:
            return None
        return self._int_ranges.get(loc, self._refined.int_range(loc))

    def view_of_call(self, e):
        return None

    def logb_range(self, loc):
        return self._refined.logb_range(loc)

    def has_finite(self, loc):
        return loc not in self._no_finite and self._refined.has_finite(loc)

    def has_non_finite(self, loc):
        return loc not in self._finite and self._refined.has_non_finite(loc)

    def has_digits(self, loc):
        return loc not in self._no_digits and self._refined.has_digits(loc)

    def rounds_exactly(self, e):
        return self._refined.rounds_exactly(e)


class TestTheWalkIsIndependentOfItsView:
    """Two views agreeing on which terms exist give one walk: walking with
    either and refining with the other gives the same bounds everywhere."""

    @staticmethod
    def _commutes(ast, first, refined):
        a = DigitBoundInfer.analyze(ast, first)
        a.refine(refined)
        b = DigitBoundInfer.analyze(ast, refined)
        b.refine(first)
        assert a.by_expr.keys() == b.by_expr.keys()
        for e in a.by_expr:
            assert a.bounds(e) == b.bounds(e), e.format()

    def test_a_later_round_s_formats(self):
        ast = monomorphize(_zero_then_sum, args=[RealType(fp.FP32), RealType(fp.FP16)]).ast
        first = FormatInfer.analyze(ast)
        self._commutes(ast, first, _RefinedView(first, FormatInfer.analyze(ast, use_digit_bounds=True)))

    def test_finiteness_a_later_round_proves_reaches_the_copies(self):
        """A fact proved only by `refine` states what waited on it then, at the
        element and at the copies of it the walk made: each magnitude, asked
        assuming nothing, as when the walk proved it."""
        ast = monomorphize(_position_from_elements, args=[L4]).ast
        first = FormatInfer.analyze(ast)
        elements = {loc for loc in (*first.by_expr, *first.by_def)
                    if (loc.format() if isinstance(loc, Expr) else str(loc.name)) in ('x', 'xs')}
        finite = _RefinedView(first, first, finite=elements)
        late = DigitBoundInfer.analyze(ast, first)
        late.refine(finite)
        early = DigitBoundInfer.analyze(ast, finite)
        assert late.by_expr.keys() == early.by_expr.keys()
        for e, t in late.by_expr.items():
            if t.msb is not None:
                assert late.store.maximum(t.msb) == early.store.maximum(early.by_expr[e].msb), e.format()

    @staticmethod
    def _late_as_early(ast, first, proving):
        """A fact *proving* proves only in `refine` states what waited on it:
        every magnitude and grid, and the return's, asked assuming nothing and
        where the magnitude is finite, as when the walk proved it."""
        late = DigitBoundInfer.analyze(ast, first)
        late.refine(proving)
        early = DigitBoundInfer.analyze(ast, proving)
        pairs = [(late.ret, early.ret)]
        pairs += [(t, early.by_expr[e]) for e, t in late.by_expr.items()]
        pairs += [(t, early.by_def[d]) for d, t in late.by_def.items() if d in early.by_def]
        for a, b in pairs:
            if a.msb is None:
                continue
            for x, y in ((frozenset(), frozenset()),
                         (frozenset(late.store.high(a.msb)), frozenset(early.store.high(b.msb)))):
                assert late.store.maximum(a.msb, x) == early.store.maximum(b.msb, y)
                if a.lsb is not None:
                    assert late.store.maximum(-a.lsb, x) == early.store.maximum(-b.lsb, y)

    @staticmethod
    def _named(first, name):
        return {loc for loc in (*first.by_expr, *first.by_def)
                if (loc.format() if isinstance(loc, Expr) else str(loc.name)) == name}

    def test_an_arm_with_no_digits_a_later_round_proves(self):
        args = [RealType(fp.FP16), RealType(fp.FP32), RealType(fp.FP32)]
        ast = monomorphize(_phi_of_two, args=args).ast
        first = FormatInfer.analyze(ast)
        # the `else` arm's `y`
        gone = {d for d in self._named(first, 'y')
                if isinstance(d, AssignDef) and d.site.expr.format() == 'z'}
        assert gone
        self._late_as_early(ast, first, _RefinedView(first, first, no_digits=gone, finite=gone))

    def test_a_return_with_no_finite_value_a_later_round_proves(self):
        args = [RealType(fp.FP16), RealType(fp.FP32), RealType(fp.FP32)]
        ast = monomorphize(_two_returns, args=args).ast
        first = FormatInfer.analyze(ast)
        self._late_as_early(ast, first, _RefinedView(first, first, no_finite=self._named(first, 'z')))

    def test_a_finite_result_a_later_round_proves(self):
        ast = monomorphize(_overflowing_product, args=[RealType(fp.FP32), RealType(fp.FP32)]).ast
        first = FormatInfer.analyze(ast)
        product = self._named(first, '(x * z)')
        assert product
        self._late_as_early(ast, first, _RefinedView(first, first, finite=product))

    def test_exactness_a_narrower_range_shows(self):
        """`k + 1` under `_SAT8` is exact only once its range is in range."""
        ast = monomorphize(_exact_by_range, args=[RealType(fp.FP32)]).ast
        first = FormatInfer.analyze(ast)
        add = next(e for e in first.by_expr if e.format() == '(k + 1)')
        assert first.int_range(add) is not None
        self._commutes(ast, first, _RefinedView(first, first, {add: (-8, 8)}))


class TestEpochs:
    """An answer is reused within the epoch it was asked in; a refutation
    outlives later statements, which only narrow; a maximum does not."""

    @staticmethod
    def _store():
        solver = Z3Solver()
        s = DigitBoundStore(solver)
        x = s.var('x')
        s.le(x, 10)
        return s, x, solver

    def test_within_an_epoch_an_answer_is_reused(self):
        s, x, solver = self._store()
        assert s.maximum(x) == 10
        checks = solver.stats.checks
        assert s.maximum(x) == 10
        assert solver.stats.checks == checks

    def test_a_maximum_is_asked_again_after_a_statement(self):
        s, x, _ = self._store()
        assert s.maximum(x) == 10
        s.le(x, 5)
        assert s.maximum(x) == 5

    def test_a_refutation_outlives_a_statement(self):
        s, x, solver = self._store()
        assert not s.reaches([(x, 11)])
        s.le(x, 5)
        checks = solver.stats.checks
        assert not s.reaches([(x, 11)])
        assert solver.stats.checks == checks
        assert s.reaches([(x, 5)])


class TestAWarmStart:
    """A stale answer still bounds its term: an exact one is confirmed in
    one check; a loose one gives the answer no bound would."""

    @staticmethod
    def _store():
        # `x <= 5`, which propagation alone puts at 10
        solver = Z3Solver()
        s = DigitBoundStore(solver)
        x, y = s.var('x'), s.var('y')
        s.le(x + y, 10)
        s.le(x, y)
        s.ge(x, 0)
        s.ge(y, 0)
        return s, x, y, solver

    def test_an_exact_one_costs_one_check(self):
        s, x, _, solver = self._store()
        assert s.maximum(x) == 5
        s.ge(x, 1)
        checks = solver.stats.checks
        assert s.maximum(x) == 5
        assert solver.stats.checks - checks == 1
        assert solver.stats.confirmed == 1

    def test_a_loose_one_gives_the_same_answer(self):
        s, x, y, solver = self._store()
        assert s.maximum(x) == 5
        s.le(x + y, 6)
        assert s.maximum(x) == 3
        assert solver.stats.confirmed == 0


class TestPropagatedBounds:
    """A search starts from the bound propagation gives its objective."""

    def test_an_exact_bound_costs_one_check(self):
        solver = Z3Solver()
        s = DigitBoundStore(solver)
        x, y = s.var('x'), s.var('y')
        s.le(x, 10)
        s.le(y, x - 2)
        assert s.maximum(y) == 8
        assert solver.stats.checks == 1
        assert solver.stats.confirmed == 1

    def test_a_refutation_past_the_bound_costs_none(self):
        solver = Z3Solver()
        s = DigitBoundStore(solver)
        x = s.var('x')
        s.le(x, 10)
        assert not s.reaches([(x, 11)])
        assert solver.stats.checks == 0

    def test_a_guarded_constraint_binds_where_its_literal_holds(self):
        solver = Z3Solver()
        s = DigitBoundStore(solver)
        x, y = s.var('x'), s.var('y')
        s.le(x, 10)
        s.le(y, x)
        g = s.literal()
        s.le(x, 3, guard=(g,))
        assert s.maximum(y) == 10
        assert s.maximum(y, frozenset({g})) == 3
        s.establish(g)
        assert s.maximum(y) == 3
        assert solver.stats.confirmed == 3

    def test_an_unbounded_objective_costs_two_checks(self):
        solver = Z3Solver()
        s = DigitBoundStore(solver)
        x, y = s.var('x'), s.var('y')
        s.ge(x, 0)
        s.le(y, 2 ** 400)   # a far ceiling
        assert s.maximum(x) == math.inf
        assert solver.stats.checks == 2

    def test_an_unsatisfiable_cycle_stops(self):
        s = DigitBoundStore(Z3Solver())
        x, y = s.var('x'), s.var('y')
        s.le(x, 100)
        s.le(y, x - 1)
        s.le(x, y - 1)
        assert s.maximum(x) == -math.inf


@fp.fpy(ctx=fp.REAL)
def _finite_on_one_arm(x, z, c):
    with fp.FP32:
        y = z * z
    t = 0.0
    if c > 0:
        with fp.MPFixedContext(-8):
            t = fp.round(y)
    p = max(-fp.logb(y), -200)
    with fp.MPFixedContext(p):
        r = fp.round(x)
    return r + t


@fp.fpy(ctx=fp.REAL)
def _never_finite(x):
    if x > 0:
        return fp.inf()
    return fp.nan()


@fp.fpy(ctx=fp.REAL)
def _round_never_finite(x):
    y = _never_finite(x)
    with fp.FP64:
        z = fp.round(y)
    return z


class TestAFactHoldsWhereItsValueRuns:
    """Format inference's fact about a value holds where that value runs,
    and nowhere else it might be read from."""

    def test_finite_on_one_arm_says_nothing_off_it(self):
        """`round(y)` under a fixed context is finite, but only on its arm:
        off it, `y` may be infinite, and `-logb(y)` far below."""
        ast = monomorphize(_finite_on_one_arm, args=[RealType(fp.FP32)] * 3).ast
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        fmt = next(v for e, v in info.by_expr.items() if e.format() == 'fp.round(x)')
        r = _finite_on_one_arm(fp.FP32.round(2.0 ** -149), fp.FP32.round(2.0 ** 100), fp.FP32.round(-1.0))
        assert fmt.representable_in(r)

    def test_a_value_with_no_finite_case_keeps_its_infinities(self):
        ast = monomorphize(_round_never_finite, args=[RealType(fp.FP32)]).ast
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        fmt = next(v for e, v in info.by_expr.items() if e.format() == 'fp.round(y)')
        assert _round_never_finite(fp.FP32.round(1.0)).isinf
        assert Special.POS_INF in fmt.values


# -- precision the store should reach ---------------------------------------
#
# Each bound is what a straight-line equivalent already reaches; the programs
# are shapes in `test_digit_bound_oracle`, which holds the store sound on them.

_F32 = RealType(fp.FP32)
_L4 = ListType(_F32, 4)


def _product(fn, args) -> FormatAnalysis:
    """*fn* monomorphized at *args*, through the reduced product."""
    ast = monomorphize(fn, args=args).ast
    return FormatInfer.analyze(ast, use_digit_bounds=True)


def _bounds(info: FormatAnalysis, text: str) -> list:
    db = info.digit_bound
    assert db is not None
    found = [db.bounds(e) for e in db.by_expr if e.format() == text]
    assert found, f'no expression {text}'
    return found


def _prec(info: FormatAnalysis, text: str) -> float:
    """The most digits the store allows any expression printing as *text*."""
    return max(math.inf if b is None else b.prec for b in _bounds(info, text))


def _mag(info: FormatAnalysis, text: str) -> float:
    return max(math.inf if b is None else b.mag for b in _bounds(info, text))


class TestASelectionIsOneOfItsOperands:
    """No finer than the finest operand, and an integer one no greater than
    the greatest (no less than the least)."""

    @pytest.mark.parametrize('text', ['max(a, b)', 'min(a, b)'])
    def test_a_real_one_keeps_its_operands_digits(self, text: str) -> None:
        # `a + b` at this position: 11
        assert _prec(_product(_selections, [_F32, _F32]), text) <= 11

    def test_an_integer_max_is_at_most_the_greater(self) -> None:
        # `d = i + 3 - i` in its place: 4
        assert _prec(_product(_int_max, [_F32, _F32]), 'fp.round(y)') <= 4


def _value(info: FormatAnalysis, text: str) -> Term:
    """The value of the one expression printing as *text*."""
    db = info.digit_bound
    assert db is not None
    (t,) = [ts.value for e, ts in db.by_expr.items() if e.format() == text and ts.value is not None]
    return t


def _never_above(info: FormatAnalysis, lo: Term, hi: Term) -> bool:
    """Does the store prove *lo* at most *hi*?"""
    assert info.digit_bound is not None
    return not info.digit_bound.store.reaches([(lo - hi, 1)])


class TestAMonotoneCarriedValue:
    """A carried value its body never lowers leaves a loop that surely runs at
    least every iteration's -- so a running max bounds what every iteration
    saw, as `max(xs)` does; dually a running min.  A loop that may not run
    leaves it at least the value before only."""

    def test_a_running_max(self) -> None:
        # `max([logb(x) for x in xs])` in its place: 9
        assert _prec(_product(_running_max, [_L4]), 'fp.round(x)') <= 9

    def test_a_running_min(self) -> None:
        # `min([logb(x) for x in xs])` in its place: 10
        assert _prec(_product(_running_min, [_L4]), 'fp.round(m)') <= 10

    def test_a_while_loop(self) -> None:
        """Its iterations may not run, so they bound nothing past it."""
        info = _product(_running_max_while, [_L4])
        out = _value(info, '(e - 8)') + 8
        assert not _never_above(info, _value(info, 'fp.logb(xs[i])'), out)
        assert _never_above(info, _value(info, 'fp.logb(xs[0])'), out)

    def test_an_empty_list(self) -> None:
        """Over no elements, `n` leaves the loop at 0."""
        info = _product(_counter_maybe_empty, [ListType(_F32, 0), _F32])
        db = info.digit_bound
        assert db is not None
        (n,) = [t.value for d, t in db.by_def.items()
                if isinstance(d, PhiDef) and d.name.base == 'n' and t.value is not None]
        assert db.store.reaches([(-n, 0)])

    def test_a_max_under_a_branch(self) -> None:
        info = _product(_running_max_branch, [_L4])
        db = info.digit_bound
        assert db is not None
        (merged,) = [t.value for d, t in db.by_def.items()
                     if isinstance(d, PhiDef) and d.name.base == 'e' and isinstance(d.site, If1Stmt)]
        assert merged is not None
        assert _never_above(info, merged, _value(info, '(e - 8)') + 8)

    def test_a_counter(self) -> None:
        info = _product(_counter, [_L4])
        assert _never_above(info, _value(info, '(n + 1)'), _value(info, '(n - 1)') + 1)

    def test_a_body_either_way_states_nothing(self) -> None:
        info = _product(_either_way, [_L4])
        out = _value(info, '(e - 8)') + 8
        assert not _never_above(info, _value(info, '(e + fp.logb(x))'), out)


class TestAnArmLeavingAValueNonFinite:
    """Where a value is finite, the arm that made it infinite did not run."""

    def test_another_value(self) -> None:
        # the kept arm alone: 11
        assert _prec(_product(_arm_inf_other, [_F32, _F32]), '(y * 1)') <= 11

    def test_the_value_itself(self) -> None:
        assert _prec(_product(_arm_inf_same, [_F32, _F32]), '(y * 1)') <= 11


class TestAnAbsTestBoundsTheExponent:
    def test_below_on_its_arm(self) -> None:
        """Each FP16 rounding of a value at least 1 is on a grid of `2 ** -10`."""
        assert _prec(_product(_abs_arm, [_F32, _F32]), '(y + w)') <= 27

    def test_above_on_its_arm(self) -> None:
        """`abs(x) < 1`: `logb(x) <= -1`, which no format states -- its bounds
        straddle zero -- but the refined bound on `x` reaches the store."""
        (b,) = _bounds(_product(_abs_below, [_F32]), 'fp.round(x)')
        assert b is not None and b.mag <= -1


class TestFinitenessFollowsTheOperands:
    """A value whose every source is finite is finite to the store."""

    @pytest.mark.parametrize('name', ['x', 'a', 'm', 'l'])
    def test_the_store_knows(self, name: str) -> None:
        info = _product(_finite_sources, [_FINITE, ListType(_FINITE, 4), _F32])
        db = info.digit_bound
        assert db is not None
        defs = {d: t for d, t in db.by_def.items() if d.name.base == name}
        # a merge's own definition, where the name has one
        (t,) = [t for d, t in defs.items() if isinstance(d, PhiDef)] or defs.values()
        assert t.msb is not None
        assert all(db.store.holds(lit) for lit in db.store.high(t.msb))


class TestRescaling:
    """`2 ** k * round(2 ** -k * x)` stays within a binade of `x`."""

    def test_it_keeps_x_s_range(self) -> None:
        # FP16's largest is below `2 ** 16`; the rounding may carry it there once
        assert _mag(_product(_rescaled, [RealType(fp.FP16)]), '((2 ** k) * q)') <= 16


class TestTupleFieldsKeepTheirRelations:

    @pytest.mark.parametrize('fn, text', [
        (_destructured, '(u + v)'),
        (_tuple_from_list, '(u + v)'),
        (_returned_pair, '(u + v)'),
        (_returned_pair_fst, '(fp.fst(p) + fp.snd(p))'),
    ], ids=['destructured', 'list', 'returned', 'fst-snd'])
    def test_a_pair(self, fn, text: str) -> None:
        # `a + b` in its place: 10
        assert _prec(_product(fn, [_F32, _F32]), text) <= 10

    def test_iterated_pairs(self) -> None:
        # `q * 2 ** -e` with `q` direct: 9
        assert _prec(_product(_iterated_pairs, [_L4]), '(q * (2 ** -k))') <= 9


class TestARoundingKeepsItsOperandsDigits:
    """Rounding a value already on a grid keeps it there."""

    @pytest.mark.parametrize('text, bound', [
        ('fp.round(a)', 11),          # `a * 1` in its place: 11
        ('fp.round((a + b))', 10),    # `a + b` under REAL: 10
    ], ids=['fixed', 'real'])
    def test_a_rounding(self, text: str, bound: int) -> None:
        assert _prec(_product(_rounded_again, [_F32, _F32]), text) <= bound


class TestACopyDoesNotDuplicateADuplicate:
    """A copy duplicates the constraints describing the program, not the ones
    other copies made: those would make each copy grow with every one before
    it, exponentially in the copies a list written in a nested loop draws."""

    def test_the_store_stays_the_program_s_size(self) -> None:
        with solver_factory(Z3Solver) as solvers:
            _product(_nested_write_two_carries, [_L4, _L4])
        assert sum(s.stats.variables for s in solvers) < 1000

