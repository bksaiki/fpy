"""
Unit tests for format analysis.

``TestFormatInfer`` covers handwritten cases; ``TestFormatInferOnGeneratedPrograms``
runs property tests driven by the type-directed FPy program generator.
"""

import fpy2 as fp
import math
import time

import pytest

from fpy2 import dim, size

from fractions import Fraction
from hypothesis import given, settings, strategies as st

from fpy2.analysis import FormatInfer
from fpy2.analysis.format_infer import (
    AbstractFormat,
    FormatBound,
    ListFormat,
    SetFormat,
    TupleFormat,
)
from fpy2.analysis.format_infer.analysis import _magnitude_constraint
from fpy2.utils import CompareOp
from fpy2.analysis.format_infer.analysis import (
    NEG_ZERO,
    VAR_FORMAT,
    Special,
    _INTEGER_FORMAT,
    _join_bounds,
    _meet,
    _set_widen,
    is_bottom,
)
from fpy2.analysis.alias import ELTS
from fpy2.analysis.reaching_defs import AssignDef
from fpy2.ast.fpyast import Empty, FuncDef, IndexedAssign, ListTypeAnn, RealTypeAnn
from fpy2.number import FixedContext
from fpy2.number.context.format import Format
from fpy2.number.context.real import REAL_FORMAT
from fpy2.strategies import monomorphize
from fpy2.types import BoolType, ContextType, ListType, RealType, TupleType

from ..generators import fpy_real_funcdef


class TestFormatInfer:
    """Unit tests for :class:`FormatInfer`."""

    # ------------------------------------------------------------------
    # Helper

    @staticmethod
    def _run(func: fp.Function):
        # the whole reduced product: `use_digit_bounds` is off by default, and these
        # tests are about what the two passes together infer
        return FormatInfer.analyze(func.ast, use_digit_bounds=True)

    # ------------------------------------------------------------------
    # Simple cases – no explicit rounding context

    def test_real_argument(self):
        """Function arguments have REAL_FORMAT (top of lattice)."""

        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            return x

        info = self._run(f)
        # All definitions should be REAL_FORMAT (no context)
        for fmt in info.by_def.values():
            assert fmt == REAL_FORMAT

    # ------------------------------------------------------------------
    # Format pinned by monomorphized argument types

    def test_monomorphized_list_arg_format(self):
        """
        Monomorphization propagates through structural types: a
        ``list[Real[FP32]]`` argument becomes ``ListFormat(IEEEFormat)``.
        """
        from fpy2.transform import Monomorphize
        from fpy2.types import RealType, ListType

        @fp.fpy
        def f(xs: list[fp.Real]) -> fp.Real:
            return xs[0]

        mono_ast = Monomorphize.apply(f.ast, None, [ListType(RealType(fp.FP32))])
        info = FormatInfer.analyze(mono_ast)
        xs_bounds = [b for d, b in info.by_def.items() if d.name.base == 'xs']
        assert ListFormat(fp.FP32.format()) in xs_bounds, (
            f'expected ListFormat(FP32) among xs bounds, got {xs_bounds}'
        )

    # ------------------------------------------------------------------
    # Arithmetic operations inside a context

    def test_add_in_context(self):
        """Addition inside an FP32 context produces FP32-format result."""

        @fp.fpy
        def f(x: fp.Real, y: fp.Real) -> fp.Real:
            with fp.FP32:
                return x + y

        info = self._run(f)
        expected = fp.FP32.format()
        # The return expression (x + y) is in by_expr; no assignment means no by_def entry
        fmt_set = set(info.by_expr.values())
        assert expected in fmt_set, f"expected FP32 format in by_expr, got {fmt_set}"

    # ------------------------------------------------------------------
    # Nested context blocks

    def test_nested_context(self):
        """Values computed in nested contexts carry the inner context's format."""

        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP64:
                a = fp.round(x)
                with fp.FP32:
                    b = fp.round(a)
                return b

        info = self._run(f)
        fp32_fmt = fp.FP32.format()
        fmt_set = set(info.by_def.values())
        assert fp32_fmt in fmt_set, (
            f"expected FP32 format for value from inner context, got {fmt_set}"
        )
        assert fp.FP64.format() in fmt_set

    # ------------------------------------------------------------------
    # While loop

    def test_while_loop_same_format(self):
        """
        A loop variable that is always assigned within the same context
        should retain that context's format (join of equal formats = same format).
        """

        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP32:
                i = fp.round(0)
                n = fp.round(10)
                acc = fp.round(0)
                while i < n:
                    acc = acc + x
                    i = i + fp.round(1)
                return acc

        info = self._run(f)
        fp32_fmt = fp.FP32.format()
        fmt_set = set(info.by_def.values())
        assert fp32_fmt in fmt_set, (
            f"expected FP32 format among loop variable definitions, got {fmt_set}"
        )

    def test_while_body_revisit_propagates_widened_phi(self):
        """
        A read of a loop-carried variable inside the body must observe the
        phi bound widened by the back-edge, not just the pre-loop value.
        Here ``y = x`` reads x's phi; x is further widened by ``x = 2`` in
        the body's if-branch, so the back-edge widens x's phi to {0, 2}.
        Without a fixpoint, the recorded bound for ``y`` (and for y's loop
        phi) keeps x's pre-loop bound (``SetFormat({0})``).
        """

        @fp.fpy
        def f(cond: bool) -> fp.Real:
            x = 0
            y = 0
            while cond:
                y = x
                if cond:
                    x = 2
            return y

        info = self._run(f)
        expected = SetFormat(frozenset((Fraction(0), Fraction(2))))
        # Every definition of ``y`` (the in-body assign and the while-phi)
        # must reflect x's widened bound.
        y_bounds = [b for d, b in info.by_def.items() if d.name.base == 'y']
        assert expected in y_bounds, (
            f"expected SetFormat({{0, 2}}) among y bounds, got {y_bounds}"
        )

    def test_for_body_revisit_propagates_widened_phi(self):
        """``for`` analogue of :meth:`test_while_body_revisit_propagates_widened_phi`."""

        @fp.fpy
        def f(xs: list[fp.Real], cond: bool) -> fp.Real:
            x = 0
            y = 0
            for _ in xs:
                y = x
                if cond:
                    x = 2
            return y

        info = self._run(f)
        expected = SetFormat(frozenset((Fraction(0), Fraction(2))))
        y_bounds = [b for d, b in info.by_def.items() if d.name.base == 'y']
        assert expected in y_bounds, (
            f"expected SetFormat({{0, 2}}) among y bounds, got {y_bounds}"
        )

    # ------------------------------------------------------------------
    # Join lattice semantics

    def test_join_same_format(self):
        """
        ``join(f, f) == f``:
        formats from two sources with the same format join to that format.
        """
        fmt = fp.FP32.format()
        assert _join_bounds(fmt, fmt) == fmt

    def test_join_different_formats(self):
        """
        Joining two distinct abstractable Formats goes through
        ``AbstractFormat`` and yields a single :class:`Format` whose
        representable set contains both inputs (rather than widening
        immediately to ``REAL_FORMAT``).
        """
        fmt1 = fp.FP16.format()
        fmt2 = fp.BF16.format()
        joined = _join_bounds(fmt1, fmt2)
        assert isinstance(joined, Format)
        assert joined != REAL_FORMAT
        # The joined format must contain every value representable by either
        # input. Pick concrete witnesses near the bounds of FP16 / BF16.
        for fmt in (fmt1, fmt2):
            sample = fmt.maxval()._real
            assert joined.representable_in(sample)

    def test_widening_keeps_a_set_that_is_already_a_fixed_point(self):
        """Widening exists to cut infinite ascending chains, and a join with
        itself does not ascend.  Collapsing it discarded the bound for nothing
        -- and the ``Format`` case beside it already short-circuits this way."""
        s = SetFormat(frozenset({Fraction(1), Fraction(2)}))
        assert _join_bounds(s, s, widen=True) == s
        # a set that really does grow still collapses, or the chain is infinite
        t = SetFormat(frozenset({Fraction(3)}))
        assert _join_bounds(s, t, widen=True) == REAL_FORMAT

    def test_a_set_meets_a_format_through_its_abstraction(self):
        """``SetFormat ⊔ Format`` where a value does not fit *fmt* still has a
        bound short of the top: the same ``AbstractFormat`` union that
        ``Format ⊔ Format`` uses.  The arithmetic path has bridged a set into
        ``AbstractFormat`` all along; the join had not."""
        fp32 = fp.FP32.format()
        # a value FP32 cannot hold exactly -- the join must not be the top
        big = SetFormat(frozenset({Fraction(2) ** 200}))
        joined = _join_bounds(big, fp32)
        assert joined != REAL_FORMAT
        assert joined.representable_in(fp32.maxval()._real)
        assert _join_bounds(fp32, big) == joined      # symmetric

    def test_join_real_is_top(self):
        """
        ``join(REAL_FORMAT, f) == REAL_FORMAT``:
        REAL_FORMAT is the top element of the lattice.
        """
        fmt = fp.FP32.format()
        assert _join_bounds(REAL_FORMAT, fmt) == REAL_FORMAT
        assert _join_bounds(fmt, REAL_FORMAT) == REAL_FORMAT

    def test_branch_distinct_formats_joins_to_containing_format(self):
        """
        End-to-end: a function whose ``if`` branches are typed under FP32 and
        FP64 should produce a single, containing :class:`Format` for the
        merged value, not ``REAL_FORMAT``.
        """
        @fp.fpy
        def f(cond: bool, x: fp.Real) -> fp.Real:
            if cond:
                with fp.FP32:
                    y = fp.round(x)
            else:
                with fp.FP64:
                    y = fp.round(x)
            return y

        info = self._run(f)
        # Find the phi merging the two branches.
        y_bounds = [b for d, b in info.by_def.items() if d.name.base == 'y']
        merged = [b for b in y_bounds if isinstance(b, Format) and b != REAL_FORMAT]
        assert merged, f"expected a containing Format among y bounds, got {y_bounds}"
        # Whichever specific Format we pick, it must contain both FP32 and FP64.
        joined = merged[-1]
        for fmt in (fp.FP32.format(), fp.FP64.format()):
            assert joined.representable_in(fmt.maxval()._real)

    def test_join_subsumed_format_returns_wider_input(self):
        """
        When one Format is contained in the other (e.g., FP32 ⊆ FP64), the
        join short-circuits to the wider input Format directly rather than
        projecting through ``(af1 | af2).format()``.  This preserves the
        original Format's identity (e.g., ``IEEEFormat`` not
        ``MPBFloatFormat``) when no widening is needed.
        """
        fp32 = fp.FP32.format()
        fp64 = fp.FP64.format()
        # FP32 ⊆ FP64 → join returns FP64 in either order.
        assert _join_bounds(fp32, fp64) == fp64
        assert _join_bounds(fp64, fp32) == fp64

    def test_abstract_format_round_trip(self):
        """
        ``AbstractFormat.from_format(f).format()`` produces a :class:`Format`
        whose representable set contains every value of *f*.
        """
        for ctx in (fp.FP32, fp.FP64):
            fmt = ctx.format()
            roundtripped = AbstractFormat.from_format(fmt).format()
            assert isinstance(roundtripped, Format)
            assert roundtripped.representable_in(fmt.maxval()._real)
            assert roundtripped.representable_in(fmt.minval()._real)

    def test_join_saturates_to_real(self):
        """
        Joining a concrete Format with ``REAL_FORMAT`` (the saturated
        abstract format) collapses to ``REAL_FORMAT``.
        """
        af_fp32 = AbstractFormat.from_format(fp.FP32.format())
        af_real = AbstractFormat.from_format(REAL_FORMAT)
        assert (af_fp32 | af_real).format() == REAL_FORMAT

    def test_loop_format_join_converges(self):
        """
        A loop whose body produces a different concrete Format than the
        pre-loop binding must reach a fixpoint with the joined containing
        Format (not diverge, not silently widen to ``REAL_FORMAT``).
        """
        @fp.fpy
        def f(cond: bool, x: fp.Real) -> fp.Real:
            with fp.FP32:
                y = fp.round(x)
            while cond:
                with fp.FP64:
                    y = fp.round(x)
            return y

        info = self._run(f)
        y_bounds = [b for d, b in info.by_def.items() if d.name.base == 'y']
        # The phi merging the FP32 pre-loop value with the FP64 body value
        # must be a containing Format that is neither FP32 nor REAL_FORMAT.
        joined = [
            b for b in y_bounds
            if isinstance(b, Format) and b not in (fp.FP32.format(), REAL_FORMAT)
        ]
        assert joined, f"expected a widened Format among y bounds, got {y_bounds}"
        for fmt in (fp.FP32.format(), fp.FP64.format()):
            assert joined[-1].representable_in(fmt.maxval()._real)

    # ------------------------------------------------------------------
    # Exact arithmetic under a concrete REAL context

    def test_exact_add_under_real(self):
        """
        ``a + b`` under ``with fp.REAL`` (no rounding) where both operands
        are FP32 should produce a Format strictly tighter than ``REAL_FORMAT``
        whose bounds contain ``2 * FP32_MAX``.
        """
        @fp.fpy
        def f(x: fp.Real, y: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
                b = fp.round(y)
            with fp.REAL:
                return a + b

        info = self._run(f)
        adds = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Add']
        assert adds, 'expected an Add expression in by_expr'
        result = adds[-1]
        assert isinstance(result, Format)
        assert result != REAL_FORMAT
        fp32_max = fp.FP32.format().maxval()._real
        assert result.representable_in(fp32_max + fp32_max)

    def test_exact_mul_under_real(self):
        """
        ``a * b`` under ``with fp.REAL`` produces a Format that contains
        ``FP32_MAX**2`` (which itself does not fit in FP32 / FP64 ranges
        cleanly, but does fit in the AbstractFormat-derived bound).
        """
        @fp.fpy
        def f(x: fp.Real, y: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
                b = fp.round(y)
            with fp.REAL:
                return a * b

        info = self._run(f)
        muls = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Mul']
        assert muls and isinstance(muls[-1], Format)
        assert muls[-1] != REAL_FORMAT

    def test_exact_neg_under_real(self):
        """``-a`` under REAL preserves a's format (up to the sign-flip)."""
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
            with fp.REAL:
                return -a

        info = self._run(f)
        negs = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Neg']
        assert negs and isinstance(negs[-1], Format)
        assert negs[-1] != REAL_FORMAT
        # Negation cannot widen beyond ±FP32_MAX.
        fp32_max = fp.FP32.format().maxval()._real
        assert negs[-1].representable_in(-fp32_max)

    def test_exact_arith_skipped_under_symbolic_context(self):
        """
        When the active context is a symbolic / unresolved variable (the
        default top-level scope), exact arithmetic is *not* applied — we
        cannot assume the rounding is the identity.  Result falls back to
        ``REAL_FORMAT``.
        """
        @fp.fpy
        def f(x: fp.Real, y: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
                b = fp.round(y)
            return a + b  # default top-level scope, symbolic ctx

        info = self._run(f)
        adds = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Add']
        assert adds and adds[-1] == REAL_FORMAT

    def test_loop_iter_limit_zero_widens_immediately(self):
        """
        ``loop_iter_limit=0`` forces every loop join to widen on the very
        first iteration — distinct scalar Formats merge to ``REAL_FORMAT``
        without going through ``AbstractFormat``.
        """
        @fp.fpy
        def f(cond: bool, x: fp.Real) -> fp.Real:
            with fp.FP32:
                y = fp.round(x)
            while cond:
                with fp.FP64:
                    y = fp.round(x)
            return y

        info = FormatInfer.analyze(f.ast, loop_iter_limit=0)
        y_bounds = [b for d, b in info.by_def.items() if d.name.base == 'y']
        # The loop phi should be REAL_FORMAT (widen-mode forced join of
        # FP32 and FP64 to top), not an MPB-float containing both.
        assert REAL_FORMAT in y_bounds, (
            f"expected REAL_FORMAT among y bounds with limit=0, got {y_bounds}"
        )

    def test_nested_loop_widens_only_what_grows(self):
        """
        Widening is per phi: an outer ``while`` whose ``x = x + x`` diverges
        widens ``x``, but the inner loop's ``z``, which merges two constants
        and holds after one step, keeps its set.
        """
        @fp.fpy
        def f(n: fp.Real, m: fp.Real, c: bool) -> fp.Real:
            with fp.FP32:
                x = fp.round(1)
                z = fp.round(0)
            while n > 0:
                with fp.REAL:
                    x = x + x  # diverges → forces outer widen
                while m > 0:
                    if c:
                        with fp.FP32:
                            z = fp.round(1)
                    else:
                        with fp.FP64:
                            z = fp.round(2)
            return x + z

        info = FormatInfer.analyze(f.ast, loop_iter_limit=2)
        z_bounds = [b for d, b in info.by_def.items() if d.name.base == 'z']
        assert REAL_FORMAT not in z_bounds, z_bounds
        x_bounds = [b for d, b in info.by_def.items() if d.name.base == 'x']
        assert REAL_FORMAT in x_bounds

    @pytest.mark.parametrize('f', ['_max_const_beside_counter', '_max_logb_beside_counter'])
    def test_a_counter_does_not_widen_what_holds(self, f: str):
        """A counter grows until the limit; a running `max` beside it holds."""
        g = globals()[f]
        info = FormatInfer.analyze(monomorphize(g, args=[ListType(RealType(fp.FP32), 4)]).ast)
        e_bounds = [b for d, b in info.by_def.items() if d.name.base == 'e']
        assert REAL_FORMAT not in e_bounds, e_bounds

    # ------------------------------------------------------------------
    # Bounded-iteration mode for for-loops with statically known length

    def test_for_loop_with_known_count_is_unrolled_precisely(self):
        """
        ``for _ in range(0, N)`` where ``N`` is a static int: the analysis
        drives the phi update for exactly ``N`` body executions instead of
        iterating to a fixpoint.  Under a body that uses exact arithmetic
        (``z = z + a`` under ``with fp.REAL``) this avoids the
        widen-to-REAL_FORMAT fall-back and produces a precise containing
        Format — the AbstractFormat-mediated bound after exactly N
        iterations.
        """
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
            z = a
            for _ in range(0, 3):
                with fp.REAL:
                    z = z + a
            return z

        info = self._run(f)
        z_bounds = [b for d, b in info.by_def.items() if d.name.base == 'z']
        # The loop phi must be a precise Format containing FP32, *not*
        # REAL_FORMAT (which would happen if widening kicked in).
        precise = [
            b for b in z_bounds
            if isinstance(b, Format) and b != REAL_FORMAT
        ]
        assert precise, (
            f'expected a precise (non-REAL_FORMAT) z bound, got {z_bounds}'
        )
        assert REAL_FORMAT not in z_bounds, (
            f'bounded iteration must not widen to REAL_FORMAT, got {z_bounds}'
        )

    def test_for_loop_with_unknown_count_still_widens(self):
        """
        Counterpart: when the iterable's length is *not* statically
        known (here: ``range(0, n)`` with symbolic ``n``), the analysis
        falls back to fixpoint+widening and the loop phi widens to
        ``REAL_FORMAT`` because exact arithmetic produces an
        infinite-height chain.
        """
        @fp.fpy
        def f(x: fp.Real, n: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
            z = a
            for _ in range(0, n):  # n symbolic → unknown size
                with fp.REAL:
                    z = z + a
            return z

        info = self._run(f)
        z_bounds = [b for d, b in info.by_def.items() if d.name.base == 'z']
        assert REAL_FORMAT in z_bounds, (
            f'expected fixpoint+widen to widen to REAL_FORMAT, got {z_bounds}'
        )

    def test_for_loop_with_zero_count_keeps_pre_loop_bound(self):
        """
        ``for _ in range(0, 0)`` runs 0 iterations.  The body never
        executes, so the loop phi stays at the pre-loop value (no
        widening to REAL).  The body itself is still visited once so
        its inner definitions receive bounds — the backend emits the
        body even when the loop is statically empty — but those bounds
        are *not* folded into the phi.
        """
        from fpy2.analysis.reaching_defs import PhiDef

        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
            z = a
            for _ in range(0, 0):
                with fp.REAL:
                    z = z + a
            return z

        info = self._run(f)
        fp32 = fp.FP32.format()
        # The loop phi (and thus the post-loop value of z) must stay
        # FP32 — the body's REAL context must not leak into the result.
        z_phis = [
            b for d, b in info.by_def.items()
            if d.name.base == 'z' and isinstance(d, PhiDef) and d.is_loop
        ]
        assert z_phis and all(b == fp32 for b in z_phis), (
            f'expected loop phi for z to stay FP32 with N=0, got {z_phis}'
        )

    # ------------------------------------------------------------------
    # Exact arithmetic with SetFormat operands

    def test_exact_add_setformat_with_format(self):
        """
        ``acc + x`` under REAL where ``acc`` starts as ``SetFormat({0})``
        and ``x`` has a concrete Format.  The SetFormat operand must be
        lifted to an :class:`AbstractFormat`, allowing exact-arith to
        produce a precise containing Format instead of falling back to
        ``REAL_FORMAT``.
        """
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
            with fp.REAL:
                acc = 0
                acc = acc + a
            return acc

        info = self._run(f)
        # The Add expression's format should be a precise Format
        # (containing FP32), not REAL_FORMAT.
        adds = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Add']
        assert adds, 'expected an Add expression'
        result = adds[-1]
        assert isinstance(result, Format)
        assert result != REAL_FORMAT, (
            f'expected SetFormat({{0}}) + FP32 to lift through AbstractFormat, '
            f'got {result}'
        )

    def test_exact_add_two_setformats_stays_precise(self):
        """
        ``SetFormat({a}) + SetFormat({b})`` under REAL stays a SetFormat
        with the pairwise sum — strictly more precise than going through
        AbstractFormat.
        """
        @fp.fpy
        def f() -> fp.Real:
            with fp.REAL:
                z = 1.0 + 2.0
            return z

        info = self._run(f)
        adds = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Add']
        assert adds, 'expected an Add expression'
        result = adds[-1]
        assert isinstance(result, SetFormat), f'expected SetFormat, got {result}'
        assert result.values == frozenset((Fraction(3),)), (
            f'expected SetFormat({{3}}), got {result}'
        )

    def test_exact_sub_setformat_with_format(self):
        """``a - SetFormat({0})`` under REAL preserves a's format."""
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
            with fp.REAL:
                z = a - 0
            return z

        info = self._run(f)
        subs = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Sub']
        assert subs, 'expected a Sub expression'
        assert isinstance(subs[-1], Format) and subs[-1] != REAL_FORMAT

    def test_exact_mul_setformat_with_format(self):
        """``a * SetFormat({2})`` under REAL produces a containing Format."""
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
            with fp.REAL:
                z = a * 2.0
            return z

        info = self._run(f)
        muls = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Mul']
        assert muls, 'expected a Mul expression'
        assert isinstance(muls[-1], Format) and muls[-1] != REAL_FORMAT

    def test_exact_arith_setformat_accumulator_pattern(self):
        """
        End-to-end: the user's block-accumulator pattern.  ``block_acc =
        0; for j in range(K): block_acc += block[j]`` under REAL must
        produce a precise containing Format for ``block_acc``, not
        ``REAL_FORMAT`` (which would happen if ``SetFormat({0}) +
        EFloatFormat`` bailed to the scope's format).
        """
        @fp.fpy(ctx=fp.REAL)
        def f(xs: list[fp.Real]) -> fp.Real:
            with fp.MX_E4M3:
                ys = [fp.round(x) for x in xs]
            block_acc = 0
            for j in range(0, 4):
                block_acc = block_acc + ys[j]
            return block_acc

        info = self._run(f)
        block_acc_bounds = [
            b for d, b in info.by_def.items() if d.name.base == 'block_acc'
        ]
        # The loop phi must be a precise (non-REAL_FORMAT) format
        # containing MX_E4M3 — the SetFormat({0}) initial value lifted
        # through AbstractFormat into the inner-loop accumulation.
        assert REAL_FORMAT not in block_acc_bounds, (
            f'expected block_acc to stay precise, got {block_acc_bounds}'
        )

    # ------------------------------------------------------------------
    # Sum reduction

    def test_sum_under_real_with_known_size(self):
        """
        ``sum(ys)`` under ``with fp.REAL`` over a known-size list of
        MX_E4M3 elements: simulate ``n - 1`` exact pairwise additions
        through :class:`AbstractFormat`.  Result is a precise containing
        Format, not ``REAL_FORMAT``.
        """
        @fp.fpy(ctx=fp.REAL)
        def f() -> fp.Real:
            with fp.MX_E4M3:
                ys = [fp.round(0.1), fp.round(0.2),
                      fp.round(0.3), fp.round(0.4)]
            return sum(ys)

        info = self._run(f)
        sums = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Sum']
        assert sums and isinstance(sums[-1], Format) and sums[-1] != REAL_FORMAT, (
            f'expected precise Sum bound under REAL, got {sums}'
        )
        # Bound must contain a single MX_E4M3 element.
        mx_e4m3 = fp.MX_E4M3.format()
        assert sums[-1].representable_in(mx_e4m3.maxval()._real)

    def test_sum_under_concrete_ctx_tightens_when_fits(self):
        """
        Under a concrete non-REAL scope, ``sum(ys)`` reports a tight
        format whenever the simulated unrounded accumulator is
        contained in the scope's format — every per-step ``round_C``
        is then the identity, so the precise format is sound.

        Here the four MX_E4M3 elements summed produce a format with
        precision and range comfortably inside FP32, so the analysis
        is free to report the tight bound rather than widening to
        FP32 itself.
        """
        @fp.fpy
        def f() -> fp.Real:
            with fp.MX_E4M3:
                ys = [fp.round(0.1), fp.round(0.2),
                      fp.round(0.3), fp.round(0.4)]
            with fp.FP32:
                return sum(ys)

        info = self._run(f)
        sums = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Sum']
        assert sums, 'expected at least one Sum bound'
        bound = sums[-1]
        # Tightening fired: the bound is strictly narrower than FP32.
        assert bound != fp.FP32.format(), (
            f'expected tight bound narrower than FP32, got the scope format'
        )
        # Soundness: the tight bound is contained in FP32 — every
        # value representable under *bound* is also representable
        # under FP32, so the implicit round-to-FP32 is the identity.
        from fpy2.analysis.format_infer.format import (
            AbstractFormat, AbstractableFormat,
        )
        assert isinstance(bound, AbstractableFormat), (
            f'expected an abstractable format, got {bound!r}'
        )
        assert AbstractFormat.from_format(bound) <= AbstractFormat.from_format(
            fp.FP32.format()
        )

    def test_sum_unknown_size_keeps_only_its_quantum(self):
        """
        ``sum(xs)`` over a symbolic-size list under REAL: the iteration
        count isn't known, so neither precision nor magnitude is bounded,
        but every term is a multiple of E4M3's quantum, and so is the sum.
        """
        @fp.fpy(ctx=fp.REAL)
        def f(xs: list[fp.Real]) -> fp.Real:
            with fp.MX_E4M3:
                ys = [fp.round(x) for x in xs]
            return sum(ys)

        info = self._run(f)
        sums = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Sum']
        af = AbstractFormat.from_format(sums[-1])
        assert (af.prec, af.exp, af.bound) == (math.inf, -9, math.inf)

    def test_sum_empty_list_returns_zero_set_format(self):
        """
        Regression: ``sum([])`` under REAL must report ``SetFormat({0})``
        regardless of the element format.  An earlier version short-
        circuited to ``REAL_FORMAT`` via the abstractability guard
        before checking the ``n == 0`` case.
        """
        @fp.fpy(ctx=fp.REAL)
        def f() -> fp.Real:
            xs: list[fp.Real] = []
            return sum(xs)

        info = self._run(f)
        sums = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Sum']
        assert sums, 'expected a Sum expression in by_expr'
        assert sums[-1] == SetFormat(frozenset((Fraction(0),))), (
            f'expected SetFormat({{0}}) for sum([]) under REAL, got {sums[-1]}'
        )

    def test_sum_grows_with_known_size(self):
        """
        Sanity: larger N produces a wider precise format under REAL.
        """
        @fp.fpy(ctx=fp.REAL)
        def small() -> fp.Real:
            with fp.FP32:
                ys = [fp.round(1.0), fp.round(1.0)]
            return sum(ys)

        @fp.fpy(ctx=fp.REAL)
        def big() -> fp.Real:
            with fp.FP32:
                ys = [fp.round(1.0), fp.round(1.0), fp.round(1.0),
                      fp.round(1.0), fp.round(1.0), fp.round(1.0),
                      fp.round(1.0), fp.round(1.0)]
            return sum(ys)

        small_sum = [
            b for e, b in self._run(small).by_expr.items()
            if type(e).__name__ == 'Sum'
        ][-1]
        big_sum = [
            b for e, b in self._run(big).by_expr.items()
            if type(e).__name__ == 'Sum'
        ][-1]
        # Both must be precise (non-REAL_FORMAT).
        assert isinstance(small_sum, Format) and small_sum != REAL_FORMAT
        assert isinstance(big_sum, Format) and big_sum != REAL_FORMAT
        # Size-8 sum's bound must contain size-2 sum's max value
        # (since both bounds are non-negative and big_sum is wider).
        # Concretely: big_sum.representable_in(small_sum.maxval) holds.
        small_max = small_sum.maxval()._real
        assert big_sum.representable_in(small_max)

    # ------------------------------------------------------------------
    # Integer-producing operations report INTEGER format

    def test_len_returns_integer_format_under_concrete_ctx(self):
        """
        ``len(xs)`` always returns an integer; the format must be
        ``INTEGER``, *not* the active rounding context's format.
        """
        @fp.fpy
        def f(xs: list[fp.Real]) -> fp.Real:
            with fp.FP32:
                n = len(xs)
            return n

        info = self._run(f)
        # The Len expression must be the INTEGER format, not FP32.
        len_bounds = [
            b for e, b in info.by_expr.items() if type(e).__name__ == 'Len'
        ]
        integer_fmt = _INTEGER_FORMAT
        assert len_bounds and len_bounds[0] == integer_fmt, (
            f'expected Len to report INTEGER format, got {len_bounds}'
        )
        # And the binding for ``n`` must inherit that.
        n_bounds = [b for d, b in info.by_def.items() if d.name.base == 'n']
        assert integer_fmt in n_bounds, (
            f'expected INTEGER among n bounds, got {n_bounds}'
        )

    def test_range1_returns_listformat_of_integer(self):
        """``range(n)`` produces a list of integers."""
        @fp.fpy
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            ys = [0.0 for _ in range(len(xs))]
            return ys

        info = self._run(f)
        range_bounds = [
            b for e, b in info.by_expr.items() if type(e).__name__ == 'Range1'
        ]
        integer_fmt = _INTEGER_FORMAT
        assert range_bounds, 'expected a Range1 expression'
        assert range_bounds[0] == ListFormat(integer_fmt), (
            f'expected ListFormat(INTEGER) for Range1, got {range_bounds}'
        )

    def test_range2_returns_exact_value_set(self):
        """A small concrete ``range(start, stop)`` pins its exact values."""
        @fp.fpy
        def f() -> list[fp.Real]:
            return [0.0 for _ in range(0, 10)]

        info = self._run(f)
        range_bounds = [
            b for e, b in info.by_expr.items() if type(e).__name__ == 'Range2'
        ]
        expected = ListFormat(SetFormat(frozenset(Fraction(v) for v in range(0, 10))))
        assert range_bounds and range_bounds[0] == expected

    def test_range3_returns_exact_value_set(self):
        """A small concrete ``range(start, stop, step)`` pins its exact values."""
        @fp.fpy
        def f() -> list[fp.Real]:
            return [0.0 for _ in range(0, 10, 2)]

        info = self._run(f)
        range_bounds = [
            b for e, b in info.by_expr.items() if type(e).__name__ == 'Range3'
        ]
        expected = ListFormat(SetFormat(frozenset(Fraction(v) for v in range(0, 10, 2))))
        assert range_bounds and range_bounds[0] == expected

    def test_range_large_uses_bounded_integer(self):
        """A range past the set threshold uses the bounded integer format."""
        @fp.fpy
        def f() -> list[fp.Real]:
            return [0.0 for _ in range(1000)]

        info = self._run(f)
        range_bounds = [
            b for e, b in info.by_expr.items() if type(e).__name__ == 'Range1'
        ]
        # values 0..999 -> the integers of [0, 999]; quantum 1, none negative
        expected_elt = AbstractFormat(
            float('inf'), 0, fp.RealFloat.from_int(999), neg_bound=fp.RealFloat.from_int(0)
        ).format()
        assert range_bounds and range_bounds[0] == ListFormat(expected_elt)

    @pytest.mark.parametrize('bounds', [(5, 5), (5, 0, 1), (0, 10, -1)])
    def test_an_empty_range_has_no_element(self, bounds: tuple[int, ...]) -> None:
        """A range that yields nothing has the empty set for its element."""
        bound = _range_bound(*bounds)
        assert bound == ListFormat(SetFormat.bottom())

    @pytest.mark.parametrize('bounds, lo, hi', [
        ((-500, 500), -500, 499),
        ((999, -1, -1), 0, 999),
        ((-1000, 0), -1000, -1),
    ])
    def test_range_large_spans_its_interval(self, bounds: tuple[int, ...], lo: int, hi: int) -> None:
        """A large range's element is the integers of the interval it spans."""
        bound = _range_bound(*bounds)
        expected = AbstractFormat(float('inf'), 0, fp.RealFloat.from_int(max(hi, 0)),
                                  neg_bound=fp.RealFloat.from_int(min(lo, 0))).format()
        assert bound == ListFormat(expected)

    def test_a_static_loop_stops_at_its_fixed_point(self) -> None:
        """An `FP32` sum over a million elements: the phi stops changing
        within a few iterations, and the rest are not visited."""
        @fp.fpy
        def f(xs: list[fp.Real]):
            with fp.FP32:
                acc = fp.round(0)
                for i in range(len(xs)):
                    acc = acc + xs[i]
            return acc

        # a static trip count that partial evaluation does not enumerate
        f.ast.args[0].type = ListTypeAnn(RealTypeAnn(None, None), 1000000, None)
        start = time.perf_counter()
        info = self._run(f)
        assert time.perf_counter() - start < 10
        assert all(b is not None for d, b in info.by_def.items() if d.name.base == 'acc')

    def test_a_store_through_an_alias_keeps_a_loop_going(self) -> None:
        """`ys[0] = t * 10` writes `xs` through `ys`, so `xs` grows while no phi
        changes: the loop has not converged until the store record stops
        growing, with a static count or not."""
        @fp.fpy
        def static(c: bool, n: fp.Real):
            with fp.INTEGER:
                xs = [fp.round(1)]
                zs = [fp.round(0)]
                ys = xs if c else zs
                for _ in range(3):
                    t = xs[0]
                    ys[0] = t * 10
                return xs[0]

        @fp.fpy
        def runtime(c: bool, n: fp.Real):
            with fp.INTEGER:
                xs = [fp.round(1)]
                zs = [fp.round(0)]
                ys = xs if c else zs
                for _ in range(n):
                    t = xs[0]
                    ys[0] = t * 10
                return xs[0]

        for f in (static, runtime):
            actual = f(True, 3)
            (bound,) = [b.elt for d, b in self._run(f).by_def.items() if d.name.base == 'xs']
            if isinstance(bound, SetFormat):
                assert actual.as_rational() in bound.values, f.name
            else:
                assert bound.representable_in(actual), f.name

    def test_range_set_threshold_is_tunable(self):
        """``range_set_threshold`` controls the set-vs-bounded split."""
        @fp.fpy
        def f() -> list[fp.Real]:
            return [0.0 for _ in range(100)]

        # threshold below the count -> bounded integer
        low = FormatInfer.analyze(f.ast, range_set_threshold=10)
        bounded = [b for e, b in low.by_expr.items() if type(e).__name__ == 'Range1'][0]
        assert isinstance(bounded, ListFormat) and not isinstance(bounded.elt, SetFormat)
        # threshold at/above the count -> exact value set
        high = FormatInfer.analyze(f.ast, range_set_threshold=100)
        exact = [b for e, b in high.by_expr.items() if type(e).__name__ == 'Range1'][0]
        assert isinstance(exact, ListFormat) and isinstance(exact.elt, SetFormat)

    @staticmethod
    def _last_acc(info):
        return [b for e, b in info.by_expr.items()
                if type(e).__name__ == 'Var' and str(e.name) == 'acc'][-1]

    def test_set_format_threshold_caps_growth(self):
        """A SetFormat grown past the cap collapses to a bounded format."""
        @fp.fpy
        def f():
            with fp.REAL:
                acc = 0
                for i in range(10):
                    acc += i
                return acc

        # accumulates to a 91-value set — kept when the cap is high
        high = FormatInfer.analyze(f.ast, set_format_threshold=256)
        acc_hi = self._last_acc(high)
        assert isinstance(acc_hi, SetFormat) and len(acc_hi.values) == 91
        # collapses to a bounded (non-Set) format when the cap is low
        low = FormatInfer.analyze(f.ast, set_format_threshold=8)
        assert not isinstance(self._last_acc(low), SetFormat)

    def test_multiplicative_reduction_stays_bounded(self):
        """A multiplicative reduction must not blow up into a huge SetFormat
        (without the cap this hangs the analysis)."""
        @fp.fpy
        def f():
            with fp.REAL:
                acc = 1
                for p in [2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0]:
                    for i in range(8):
                        acc = acc * p
                return acc

        info = self._run(f)
        assert not isinstance(self._last_acc(info), SetFormat)

    def test_len_pins_known_size(self):
        """``len(xs)`` pins the exact size when it is statically known."""
        @fp.fpy
        def f() -> fp.Real:
            xs = [1.0, 2.0, 3.0, 4.0, 5.0]
            return len(xs)

        info = self._run(f)
        lens = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Len']
        assert lens and lens[0] == SetFormat.from_value(Fraction(5))

    def test_dim_pins_nesting_depth(self):
        """``dim(xs)`` always pins the (static) nesting depth."""
        @fp.fpy
        def f(xs: list[list[fp.Real]]) -> fp.Real:
            return dim(xs)

        info = self._run(f)
        dims = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Dim']
        assert dims and dims[0] == SetFormat.from_value(Fraction(2))

    def test_size_pins_known_dimension(self):
        """``size(xs, d)`` pins the length along a statically-known dimension."""
        @fp.fpy
        def f() -> fp.Real:
            xs = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            return size(xs, 1)

        info = self._run(f)
        sizes = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Size']
        assert sizes and sizes[0] == SetFormat.from_value(Fraction(3))

    def test_enumerate_index_pinned_when_size_known(self):
        """``enumerate(xs)`` pins the index projection to ``range(len(xs))``."""
        @fp.fpy
        def f() -> fp.Real:
            xs = [1.0, 2.0, 3.0]
            for i, x in enumerate(xs):
                pass
            return 0.0

        info = self._run(f)
        enums = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Enumerate']
        assert enums and isinstance(enums[0], ListFormat)
        idx_fmt = enums[0].elt.elts[0]
        assert idx_fmt == SetFormat(frozenset(Fraction(v) for v in range(3)))

    def test_enumerate_returns_listformat_of_int_value_tuple(self):
        """
        ``enumerate(xs)`` produces a list of (int, x) tuples — the int
        component is INTEGER, the value component preserves ``xs``'s
        element format.
        """
        @fp.fpy
        def f(xs: list[fp.Real]) -> fp.Real:
            with fp.FP32:
                ys = [fp.round(x) for x in xs]
            for i, y in enumerate(ys):
                pass
            return 0.0

        info = self._run(f)
        enum_bounds = [
            b for e, b in info.by_expr.items() if type(e).__name__ == 'Enumerate'
        ]
        assert enum_bounds, 'expected an Enumerate expression'
        bound = enum_bounds[0]
        # Outer: ListFormat. Element: TupleFormat((INTEGER, FP32)).
        integer_fmt = _INTEGER_FORMAT
        fp32_fmt = fp.FP32.format()
        assert isinstance(bound, ListFormat)
        assert isinstance(bound.elt, TupleFormat)
        assert bound.elt.elts == (integer_fmt, fp32_fmt), (
            f'expected TupleFormat((INTEGER, FP32)), got {bound.elt}'
        )

    def test_blockwise_quantized_accumulator_end_to_end(self):
        """
        Regression: a realistic blockwise quantized-accumulator pattern.

        - ``ys`` is quantized to MX_E4M3.
        - Outer loop iterates blocks of K=32; each iteration takes a
          slice ``block = ys[i:i+K]`` and accumulates K elements under
          REAL into ``block_acc``.
        - The block accumulator is then added into ``acc`` under FP32.

        This exercises every load-bearing piece of the analysis at once:

        - ``ListSize`` resolution for ``range(K)`` (= 32) so the inner
          loop is unrolled exactly 32 times instead of fixpoint+widening.
        - ``SetFormat({0}) + EFloatFormat`` lifted through
          :class:`AbstractFormat` so the inner accumulator stays precise.
        - The FP32 ``with`` block forcing a clean rounded format on
          ``acc`` regardless of the symbolic outer-loop count.

        Before the SetFormat → AbstractFormat lift and the bounded-iter
        mode, ``block_acc`` widened to ``REAL_FORMAT`` on the first
        body pass and contaminated everything downstream.
        """
        @fp.fpy(ctx=fp.REAL)
        def foo(xs: list[fp.Real]):
            # block size
            K = 32

            # quantize to E4M3
            with fp.MX_E4M3:
                ys = [fp.round(x) for x in xs]
            # accumulate in blocks of K
            acc = 0
            for i in range(0, len(ys), K):
                block = ys[i : i + K]
                block_acc = 0
                for j in range(K):
                    block_acc += block[j]
                # quantize block accumulation to FP32
                with fp.FP32:
                    acc += block_acc
            # return final result in FP32
            return acc

        info = self._run(foo)

        # 1. block_acc must stay precise (no REAL_FORMAT contamination
        #    from the inner accumulator).
        block_acc_bounds = [
            b for d, b in info.by_def.items() if d.name.base == 'block_acc'
        ]
        assert REAL_FORMAT not in block_acc_bounds, (
            f'expected block_acc to stay precise, got {block_acc_bounds}'
        )
        # And it must reach a Format strictly tighter than REAL_FORMAT
        # at the loop phi (the bounded-iter mode produced an
        # MPB-Float-shaped accumulator that contains 32 × MX_E4M3_max).
        widened = [
            b for b in block_acc_bounds
            if isinstance(b, Format) and b != REAL_FORMAT
        ]
        assert widened, (
            f'expected a precise containing Format among block_acc bounds, '
            f'got {block_acc_bounds}'
        )

        # 2. acc must reach a bound contained in FP32 — every write is
        #    inside ``with fp.FP32``, so the FP32 round dominates
        #    regardless of the outer loop's symbolic iteration count.
        #    Note: the analysis may return a *strict subset* of FP32
        #    (e.g., narrower subnormal range) when it can prove the
        #    accumulated magnitudes never reach FP32's full range —
        #    this is sound (image of the rounded result is contained
        #    in FP32) and strictly more precise than widening to FP32.
        from fpy2.analysis.format_infer.format import (
            AbstractFormat,
            AbstractableFormat,
        )
        fp32_af = AbstractFormat.from_format(fp.FP32.format())
        acc_bounds = [
            b for d, b in info.by_def.items() if d.name.base == 'acc'
        ]
        def _contained_in_fp32(b):
            if b == fp.FP32.format():
                return True
            if isinstance(b, AbstractableFormat):
                return AbstractFormat.from_format(b) <= fp32_af
            return False
        assert any(_contained_in_fp32(b) for b in acc_bounds), (
            f'expected acc to reach a Format contained in FP32, '
            f'got {acc_bounds}'
        )

        # 3. ys is the rounded list — its element format is MX_E4M3.
        ys_bounds = [
            b for d, b in info.by_def.items() if d.name.base == 'ys'
        ]
        mx_e4m3 = fp.MX_E4M3.format()
        assert any(
            isinstance(b, ListFormat) and b.elt == mx_e4m3
            for b in ys_bounds
        ), f'expected ListFormat(MX_E4M3) among ys bounds, got {ys_bounds}'

    def test_exact_arith_skipped_under_concrete_round(self):
        """
        Under a concrete non-REAL context (e.g., FP32), arithmetic results
        are rounded to that format — exact-arithmetic widening would be
        unsound.  The visitor must still return the scope's format.
        """
        @fp.fpy
        def f(x: fp.Real, y: fp.Real) -> fp.Real:
            with fp.FP32:
                a = fp.round(x)
                b = fp.round(y)
                return a + b

        info = self._run(f)
        adds = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Add']
        assert adds and adds[-1] == fp.FP32.format()

    # ------------------------------------------------------------------
    # SetFormat semantics

    def test_join_set_with_set(self):
        """``join(SetFormat(a), SetFormat(b)) == SetFormat(a ∪ b)``."""
        a = SetFormat(frozenset((Fraction(1), Fraction(2))))
        b = SetFormat(frozenset((Fraction(2), Fraction(3))))
        assert _join_bounds(a, b) == SetFormat(
            frozenset((Fraction(1), Fraction(2), Fraction(3)))
        )

    def test_join_set_with_compatible_format(self):
        """``join(SetFormat(s), fmt) == fmt`` when every value is representable."""
        fmt = fp.FP32.format()
        s = SetFormat(frozenset((Fraction(1), Fraction(2), Fraction(0.5))))
        assert _join_bounds(s, fmt) == fmt
        assert _join_bounds(fmt, s) == fmt

    def test_join_set_with_incompatible_format(self):
        """A non-dyadic value cannot fit in a binary FP format → REAL_FORMAT."""
        fmt = fp.FP32.format()
        s = SetFormat(frozenset((Fraction(1, 3),)))  # 1/3 is not dyadic
        assert _join_bounds(s, fmt) == REAL_FORMAT
        assert _join_bounds(fmt, s) == REAL_FORMAT

    def test_join_set_with_real_format(self):
        """Any set is contained in REAL_FORMAT, so the join is REAL_FORMAT."""
        s = SetFormat(frozenset((Fraction(1, 3),)))
        assert _join_bounds(s, REAL_FORMAT) == REAL_FORMAT
        assert _join_bounds(REAL_FORMAT, s) == REAL_FORMAT

    def test_loop_under_real_with_set_init_terminates(self):
        """A loop body that performs exact arithmetic ``with fp.REAL:``
        starting from a ``SetFormat`` literal init must terminate via
        widening rather than loop forever.  The exact format grows one
        precision bit per iteration, so without the widen short-circuit
        in :meth:`_bound_if_fits` the phi never stabilizes.
        """
        @fp.fpy
        def foo(a: list[fp.Real], b: list[fp.Real]) -> fp.Real:
            s = 0
            with fp.REAL:
                for ai, bi in zip(a, b):
                    s += ai * bi
            return fp.round(s)

        info = FormatInfer.analyze(foo.ast, loop_iter_limit=2)
        s_bounds = [b for d, b in info.by_def.items() if d.name.base == 's']
        assert REAL_FORMAT in s_bounds, (
            f'expected REAL_FORMAT among s bounds with widening, got {s_bounds}'
        )

    def test_integer_valued_ops_do_not_inherit_a_signed_zero(self):
        """A *count* has one zero -- a list length is an integer, which is what
        `INTEGER` describes, so `_INTEGER_FORMAT` need not be distinct from it.
        """
        from fpy2.analysis.format_infer.format import AbstractFormat
        assert _INTEGER_FORMAT == fp.INTEGER.format()
        assert not AbstractFormat.from_format(_INTEGER_FORMAT).has_neg_zero

    def test_an_integer_count_keeps_an_integer_storage(self):
        """The consequence at the backend: `len(xs)` stays an integer."""
        from fpy2.backend.cpp.storage import choose_storage_scalar
        from fpy2.backend.cpp.types import CppScalar
        assert choose_storage_scalar(_INTEGER_FORMAT) != CppScalar.F32

    def test_literal_bound_states_a_signed_zero_exactly(self):
        """A ``-0.0`` literal gets ``SetFormat({NEG_ZERO})`` -- an exact bound.

        The discriminator is the literal's **value**, not the type ``as_real``
        returns.  ``as_real`` returns a ``Float`` only for a signed zero today,
        but that invariant lives in ``fpy2.ast.fpyast`` and ``_literal_bound``
        cannot enforce it: ``1e-400`` is a ``Float`` and is not a zero, so
        answering ``NEG_ZERO`` for it would be a false bound no consumer could
        detect.
        """
        from fpy2.analysis.format_infer.analysis import NEG_ZERO, _literal_bound
        from fpy2.number import Float

        class _FakeLiteral:
            """A literal whose ``as_real`` hands back the value given."""
            def __init__(self, real, rational):
                self._real, self._rational = real, rational

            def as_real(self):
                return self._real

            def as_rational(self):
                return self._rational

        neg_zero = _FakeLiteral(Float(s=True, exp=0, c=0), Fraction(0))
        assert _literal_bound(neg_zero) == SetFormat.from_value(NEG_ZERO)
        # `+0.0` is exactly the integer 0 and keeps its `Fraction`.
        pos_zero = _FakeLiteral(Float(s=False, exp=0, c=0), Fraction(0))
        assert _literal_bound(pos_zero) == SetFormat.from_value(Fraction(0))
        # A finite non-zero `Float` is an exact rational, so it takes that path.
        tiny = Float(s=False, exp=-400, c=1)
        assert _literal_bound(_FakeLiteral(tiny, tiny.as_rational())) == \
            SetFormat.from_value(tiny.as_rational())
        # No rational value at all: the honest bound is the scalar top.
        assert _literal_bound(_FakeLiteral(Float(isinf=True), None)) == REAL_FORMAT
        assert _literal_bound(_FakeLiteral(Float(isnan=True), None)) == REAL_FORMAT

    def test_a_negative_zero_literal_keeps_its_sign_end_to_end(self):
        """Through the real AST: the two zeros get *different* bounds.

        This is what a `Fraction`-only set could not do, and why `-0.0` used to
        report a whole format instead.
        """
        from fpy2.analysis.format_infer.analysis import NEG_ZERO

        @fp.fpy
        def neg() -> fp.Real:
            with fp.FP64:
                return -0.0

        @fp.fpy
        def pos() -> fp.Real:
            with fp.FP64:
                return 0.0

        assert FormatInfer.analyze(neg.ast).fn_fmt.ret_fmt == \
            SetFormat.from_value(NEG_ZERO)
        assert FormatInfer.analyze(pos.ast).fn_fmt.ret_fmt == \
            SetFormat.from_value(Fraction(0))

    def test_neg_of_a_zero_set_is_exactly_the_other_zero(self):
        """``-(+0.0)`` is ``-0.0``, stated exactly.

        This was the original wrong answer: `z = 0.0; return -z` inferred
        ``{0}``, stored as ``uint8_t``, and the emitted C++ returned ``+0.0``
        where the interpreter returns ``-0.0``.
        """
        from fpy2.analysis.format_infer.analysis import NEG_ZERO, exact_unop
        import operator
        zero = SetFormat(frozenset((Fraction(0),)))
        assert exact_unop(zero, operator.neg) == SetFormat.from_value(NEG_ZERO)
        # ...and back again.
        assert exact_unop(SetFormat.from_value(NEG_ZERO), operator.neg) == zero
        # A set with no zero in it negates exactly, as before.
        assert exact_unop(SetFormat(frozenset((Fraction(2),))), operator.neg) \
            == SetFormat(frozenset((Fraction(-2),)))

    def test_abs_of_a_zero_set_stays_a_set(self):
        """``abs`` can never produce a negative zero, so it keeps its
        precision -- the widening is targeted, not blanket."""
        from fpy2.analysis.format_infer.analysis import exact_unop
        zero = SetFormat(frozenset((Fraction(0),)))
        assert exact_unop(zero, abs) == zero

    def test_mul_to_zero_follows_the_ieee_sign_rule(self):
        """IEEE 754 §6.3: a product's zero sign is the XOR of the operand signs,
        in every rounding mode -- so a negative operand and a ``+0.0`` give
        ``-0.0`` even though neither operand is a signed zero."""
        from fpy2.analysis.format_infer.analysis import NEG_ZERO, exact_binop
        import operator
        zero = SetFormat(frozenset((Fraction(0),)))
        nzero = SetFormat.from_value(NEG_ZERO)
        pos = SetFormat(frozenset((Fraction(2),)))
        neg = SetFormat(frozenset((Fraction(-2),)))
        assert exact_binop(zero, pos, operator.mul) == zero
        assert exact_binop(zero, neg, operator.mul) == nzero
        assert exact_binop(neg, zero, operator.mul) == nzero
        assert exact_binop(nzero, pos, operator.mul) == nzero
        assert exact_binop(nzero, neg, operator.mul) == zero      # signs agree

    def test_a_constant_with_no_zero_signs_a_zero_product_alone(self):
        """Times a constant with no zero, a product is ``-0.0`` only from the
        other operand's zero: ``+0`` times a negative, ``-0`` times a positive.
        So a count times a stride holds no ``-0``, and stores as an integer."""
        from fpy2.analysis.format_infer.analysis import _INTEGER_FORMAT, exact_binop
        import operator
        stride = SetFormat(frozenset((Fraction(32),)))
        back = SetFormat(frozenset((Fraction(-32),)))
        assert not exact_binop(_INTEGER_FORMAT, stride, operator.mul).has_neg_zero
        assert not exact_binop(stride, _INTEGER_FORMAT, operator.mul).has_neg_zero
        assert exact_binop(_INTEGER_FORMAT, back, operator.mul).has_neg_zero
        assert exact_binop(fp.FP32.format(), stride, operator.mul).has_neg_zero
        with_zero = SetFormat(frozenset((Fraction(0), Fraction(32))))
        assert exact_binop(_INTEGER_FORMAT, with_zero, operator.mul).has_neg_zero

    def test_add_and_sub_to_zero_follow_the_ieee_sign_rule(self):
        """A sum is ``-0.0`` only when both addends are; ``a - b`` is
        ``a + (-b)``, which derives every subtraction case without a special
        rule."""
        from fpy2.analysis.format_infer.analysis import NEG_ZERO, exact_binop
        import operator
        zero = SetFormat(frozenset((Fraction(0),)))
        nzero = SetFormat.from_value(NEG_ZERO)
        one = SetFormat(frozenset((Fraction(1),)))
        neg_one = SetFormat(frozenset((Fraction(-1),)))
        assert exact_binop(zero, zero, operator.add) == zero
        assert exact_binop(nzero, nzero, operator.add) == nzero
        assert exact_binop(nzero, zero, operator.add) == zero
        assert exact_binop(one, neg_one, operator.add) == zero
        assert exact_binop(nzero, zero, operator.sub) == nzero
        assert exact_binop(zero, zero, operator.sub) == zero
        assert exact_binop(nzero, nzero, operator.sub) == zero
        assert exact_binop(one, one, operator.sub) == zero
        assert exact_binop(one, one, operator.add) \
            == SetFormat(frozenset((Fraction(2),)))

    def test_an_accumulator_starting_at_zero_keeps_its_set(self):
        """Regression against over-widening.

        ``acc = 0`` then ``acc += i`` puts a zero in every intermediate set, so
        a rule keyed on "the result contains zero" widens the whole
        accumulation.  The rule is keyed on the *operands* that produced each
        zero instead: here the only zero comes from ``0 + 0``, which IEEE makes
        ``+0.0`` in every mode.
        """
        @fp.fpy
        def f():
            with fp.REAL:
                acc = 0
                for i in range(10):
                    acc += i
                return acc

        info = FormatInfer.analyze(f.ast, set_format_threshold=256)
        acc = self._last_acc(info)
        assert isinstance(acc, SetFormat), acc
        assert Fraction(0) in acc.values, acc

    def test_a_negative_zero_free_variable_keeps_its_sign(self):
        """A captured ``-0.0`` is statable, so it gets a set like any capture.

        The old code handed it ``SetFormat({0})`` via ``as_rational``, which said
        it was ``+0.0``."""
        from fpy2.analysis.format_infer.analysis import NEG_ZERO, _free_var_format
        from fpy2.number import Float
        assert _free_var_format(Float(s=True, exp=0, c=0)) \
            == SetFormat.from_value(NEG_ZERO)
        # A `+0.0` capture is exactly the integer 0 and keeps its `Fraction`.
        assert _free_var_format(Float(s=False, exp=0, c=0)) \
            == SetFormat(frozenset((Fraction(0),)))

    def test_exact_binop_mul_by_zero_names_the_three_results(self):
        """``Mul(loose_format, SetFormat({0}))`` must not answer ``{0}``.

        IEEE 754 makes ``0 * x`` a NaN for an infinite or NaN *x* and ``-0.0``
        for a negative *x*.  Answering ``{0}`` is what made ``0.0 * inf``
        compile to ``static_cast<uint8_t>(NaN)``.

        All three are :data:`SetValue`\\s, so the set states them exactly --
        far tighter than the abstract path, which would bound the product by
        zero on both sides and drive a later ``add``/``sub``'s ``prec`` to 0.
        """
        from fpy2.analysis.format_infer.analysis import exact_binop
        import operator
        fp32_fmt = fp.FP32.format()
        zero = SetFormat(frozenset((Fraction(0),)))
        both = SetFormat(frozenset((Fraction(0), NEG_ZERO, Special.NAN)))
        assert exact_binop(fp32_fmt, zero, operator.mul) == both
        assert exact_binop(zero, fp32_fmt, operator.mul) == both

    def test_exact_binop_mul_by_zero_drops_nan_when_unreachable(self):
        """A format with no NaN and no infinity cannot produce one, so the
        product is just the two zeros."""
        import operator

        from fpy2.analysis.format_infer.analysis import exact_binop
        from fpy2.number import RealFloat
        finite = fp.MPBFloatContext(
            24, -126, RealFloat(s=False, exp=104, c=(1 << 24) - 1),
            enable_nan=False, enable_inf=False,
        ).format()
        zero = SetFormat(frozenset((Fraction(0),)))
        assert exact_binop(finite, zero, operator.mul) \
            == SetFormat(frozenset((Fraction(0), NEG_ZERO)))

    def test_exact_binop_add_zero_set_is_identity(self):
        """``Add(F, SetFormat({0}))`` and ``Sub(F, SetFormat({0}))``
        return ``F`` (lifted to ``AbstractFormat`` when ``F`` is a
        ``Format``), not a recomputed bound.
        """
        from fpy2.analysis.format_infer.analysis import exact_binop
        from fpy2.analysis.format_infer.format import AbstractFormat
        import operator
        fp32_fmt = fp.FP32.format()
        zero = SetFormat(frozenset((Fraction(0),)))
        af_fp32 = AbstractFormat.from_format(fp32_fmt)
        assert exact_binop(fp32_fmt, zero, operator.add) == af_fp32
        assert exact_binop(zero, fp32_fmt, operator.add) == af_fp32
        assert exact_binop(fp32_fmt, zero, operator.sub) == af_fp32

    def test_format_infer_arith_with_zero_round_does_not_crash(self):
        """Format inference on ``round(0.01) * round(0.0) + round(0.0)``
        under FP32 must complete without raising ``prec must be
        positive`` from the abstract-format arithmetic.
        """
        @fp.fpy(ctx=fp.FP32)
        def foo():
            return fp.round(0.01) * fp.round(0.0) + fp.round(0.0)

        info = FormatInfer.analyze(foo.ast)
        ret_fmts = list(info.by_expr.values())
        assert ret_fmts, 'expected non-empty by_expr'

    def test_loop_under_integer_with_set_init_keeps_scope_format(self):
        """A loop accumulating integers under ``with fp.INTEGER:`` from
        a ``SetFormat`` literal init must converge to ``INTEGER``'s
        ``MPFixedFormat`` at widen time, not collapse to ``REAL_FORMAT``.
        """
        @fp.fpy
        def f():
            with fp.INTEGER:
                x = fp.round(0)
            while x < 5:
                with fp.INTEGER:
                    x += 1
            return x

        info = FormatInfer.analyze(f.ast, loop_iter_limit=2)
        x_bounds = {b for d, b in info.by_def.items() if d.name.base == 'x'}
        int_fmt = _INTEGER_FORMAT
        assert int_fmt in x_bounds, (
            f'expected INTEGER MPFixedFormat among x bounds, got {x_bounds}'
        )
        assert REAL_FORMAT not in x_bounds, (
            f'integer-bounded loop should not widen to REAL_FORMAT, '
            f'got {x_bounds}'
        )

    def test_literal_produces_set_shape(self):
        """A numeric literal expression has a singleton ``SetFormat``."""
        @fp.fpy
        def f() -> fp.Real:
            return 42

        info = self._run(f)
        literal_shapes = [
            shape for shape in info.by_expr.values()
            if isinstance(shape, SetFormat)
        ]
        assert SetFormat(frozenset((Fraction(42),))) in literal_shapes

    # ------------------------------------------------------------------
    # Functional-update (``IndexedAssign``) semantics

    # A store mutates the list *every* name in its alias region refers to, so
    # each of their bounds has to admit the inserted value.  `reaching_defs`
    # only refreshes the name written through, which is why `format_infer`
    # consults `Alias`; see `docs/todos/backend-cpp.md`.

    _NARROW = SetFormat(frozenset((Fraction(1), Fraction(2))))

    def test_a_store_through_an_alias_widens_the_original(self):
        """`ys = xs; ys[0] = y` leaves `xs[0]` holding `y`.

        The bug this fixes: only `ys` was widened, so `xs` kept the literal
        element set and the analysis reported a bound the program exceeds.
        Every consumer inherited that, not just the C++ backend.
        """
        @fp.fpy
        def f(y: fp.Real) -> fp.Real:
            xs = [1.0, 2.0]
            ys = xs
            ys[0] = y
            return xs[0]

        info = FormatInfer.analyze(f.ast)
        assert info.fn_fmt.ret_fmt == REAL_FORMAT, info.fn_fmt.ret_fmt

    def test_a_read_only_alias_does_not_widen(self):
        """The precision side: aliasing alone changes nothing.

        Only a *store* widens, so a name that merely shares a list keeps the
        exact element set.  A blanket "aliased names share one bound" rule would
        lose this for every consumer even where nothing is ever written.
        """
        @fp.fpy
        def f(y: fp.Real) -> fp.Real:
            xs = [1.0, 2.0]
            ys = xs
            return ys[0]

        info = FormatInfer.analyze(f.ast)
        assert info.fn_fmt.ret_fmt == self._NARROW, info.fn_fmt.ret_fmt

    def test_a_read_before_the_store_keeps_its_narrow_bound(self):
        """Flow-sensitivity: `a` is read before the store, so it really is
        narrow -- it holds the element the list had at that point.

        This is what excluding the two defs `reaching_defs` already refreshes
        buys.  Widening them instead marks the list's *pre-store* state with the
        inserted format, which over-widens even a direct `xs[0] = x`.
        """
        @fp.fpy
        def f(y: fp.Real) -> fp.Real:
            xs = [1.0, 2.0]
            ys = xs
            a = xs[0]
            ys[0] = y
            return a

        info = FormatInfer.analyze(f.ast)
        assert info.fn_fmt.ret_fmt == self._NARROW, info.fn_fmt.ret_fmt
        # ...while `xs` itself is widened, since after the store it does hold `y`.
        xs_bounds = [b for d, b in info.by_def.items()
                     if getattr(d.name, 'base', None) == 'xs']
        assert xs_bounds == [ListFormat(REAL_FORMAT)], xs_bounds

    def test_a_read_after_a_store_across_a_back_edge_is_widened(self):
        """The case that would be a *wrong answer* rather than a refusal.

        Iteration 2's read sees what iteration 1 stored, so `a` must admit the
        inserted format.  It only does if the widening survives the loop
        fixpoint -- which is why the region record is replayed on every bound
        write instead of editing bounds in place.
        """
        @fp.fpy
        def f(y: fp.Real) -> fp.Real:
            xs = [1.0, 2.0]
            ys = xs
            a = 0.0
            for _ in range(2):
                a = xs[0]
                ys[0] = y
            return a

        info = FormatInfer.analyze(f.ast)
        assert info.fn_fmt.ret_fmt == REAL_FORMAT, info.fn_fmt.ret_fmt

    def test_indexed_assign_widens_format_at_fresh_def(self):
        """
        ``xs[i] = x`` creates a *fresh* SSA def of ``xs`` (per
        ``reaching_defs``'s treatment of indexed assignment as
        ``xs = update(xs, [i], x)``).  The new def's format must be
        widened to match the inserted value's format.
        """
        @fp.fpy
        def f(x: fp.Real) -> list[fp.Real]:
            xs = [1.0, 2.0]
            xs[0] = x
            return xs

        info = FormatInfer.analyze(f.ast)

        # Two distinct defs for xs: the original Assign-sited binding and
        # the IndexedAssign-sited fresh def.
        xs_defs = [d for d in info.by_def if d.name.base == 'xs']
        assert len(xs_defs) == 2, f"expected 2 xs defs, got {xs_defs}"

        # Identify each by site kind.
        assign_defs = [
            d for d in xs_defs
            if isinstance(d, AssignDef) and not isinstance(d.site, IndexedAssign)
        ]
        idx_defs = [
            d for d in xs_defs
            if isinstance(d, AssignDef) and isinstance(d.site, IndexedAssign)
        ]
        assert len(assign_defs) == 1, f"expected 1 Assign-sited xs def, got {assign_defs}"
        assert len(idx_defs) == 1, f"expected 1 IndexedAssign-sited xs def, got {idx_defs}"

        # Pre-mutation: ListFormat over the literal element SetFormat.
        pre_bound = info.by_def[assign_defs[0]]
        assert isinstance(pre_bound, ListFormat)
        assert isinstance(pre_bound.elt, SetFormat)

        # Post-mutation (the fresh def at the IndexedAssign): the element
        # format must widen to REAL_FORMAT (the format of x).
        post_bound = info.by_def[idx_defs[0]]
        assert post_bound == ListFormat(REAL_FORMAT), (
            f"expected fresh IndexedAssign-sited xs def to widen to "
            f"ListFormat(REAL_FORMAT), got {post_bound}"
        )

    def test_set_widen_helper_nested(self):
        """``_set_widen`` peels one layer per step: a list's elements or a
        tuple's field."""
        leaf = SetFormat(frozenset((Fraction(1),)))
        nested = ListFormat(ListFormat(leaf))
        # Joining at the leaf keeps both values.
        insert = SetFormat(frozenset((Fraction(1, 3),)))
        widened = ListFormat(ListFormat(
            SetFormat(frozenset((Fraction(1), Fraction(1, 3))))
        ))
        assert _set_widen(nested, (ELTS, ELTS), insert) == widened
        pair = TupleFormat((nested, leaf))
        assert _set_widen(pair, (0, ELTS, ELTS), insert) == TupleFormat((widened, leaf))

    # ------------------------------------------------------------------
    # Error handling

    def test_type_error_on_non_funcdef(self):
        """``FormatInfer.analyze`` raises ``TypeError`` for non-FuncDef input."""
        with pytest.raises(TypeError, match="expected a 'FuncDef'"):
            FormatInfer.analyze("not a FuncDef")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Property tests driven by the type-directed generator
# ---------------------------------------------------------------------------

# Generator config used across the property tests. Every statement kind
# enabled so the analysis sees branches, loops, with-blocks, and compound
# locals.
_GEN_KWARGS = dict(
    num_args=st.integers(0, 2),
    max_depth=st.integers(0, 2),
    max_assigns=st.integers(0, 2),
    max_contexts=st.integers(0, 1),
    max_ifs=st.integers(0, 1),
    max_loops=st.integers(0, 1),
    max_whiles=st.integers(0, 1),
)


def _format_kind_matches_type(fmt, ty) -> bool:
    """Predicate: does the FormatBound ``fmt`` match the basic Type ``ty``?

    Per the format-lattice documentation:
      - RealType    → scalar Format or SetFormat
      - BoolType    → None
      - ListType    → ListFormat
      - TupleType   → TupleFormat
      - ContextType → None
    """
    if isinstance(ty, RealType):
        return isinstance(fmt, (Format, SetFormat))
    if isinstance(ty, BoolType):
        return fmt is None
    if isinstance(ty, ListType):
        return isinstance(fmt, ListFormat)
    if isinstance(ty, TupleType):
        return isinstance(fmt, TupleFormat)
    if isinstance(ty, ContextType):
        return fmt is None
    # Unknown type — be lenient (don't fail the test on something we
    # haven't characterised yet).
    return True


class TestFormatInferOnGeneratedPrograms:
    """``FormatInfer`` driven by the type-directed FPy program generator.

    The ``with``-block contexts are concrete (``ForeignVal`` of a
    :class:`Context`), so partial evaluation should always resolve them --
    exercising the "concrete" rather than "symbolic" code paths.  One test,
    since generating the program is nearly all of the cost; running at all
    covers the pre-analysis chain (``DefineUse`` -> ``TypeInfer`` ->
    ``ContextUse`` -> ``ArraySize`` -> ``FormatInfer``).
    """

    @given(fpy_real_funcdef(**_GEN_KWARGS))
    @settings(max_examples=100, deadline=None)
    def test_generated_programs(self, fd: FuncDef) -> None:
        info = FormatInfer.analyze(fd)
        types = info.type_info

        # a format-bound's kind agrees with its type's: a real-typed expression
        # with a `TupleFormat` would be a soundness break between the two.
        # Some generator-emitted nodes (`Var` carriers for symbol names) are not
        # typed values.
        for expr, fmt in info.by_expr.items():
            if expr in types.by_expr:
                ty = types.by_expr[expr]
                assert _format_kind_matches_type(fmt, ty), (
                    f'format kind mismatch on {type(expr).__name__}: '
                    f'type={ty.format()} format={type(fmt).__name__}'
                )
        assert len(info.fn_fmt.arg_fmts) == len(fd.args)
        assert _format_kind_matches_type(info.fn_fmt.ret_fmt, types.return_type)

        # no state carried between runs; keys are AST nodes, so compare sizes
        again = FormatInfer.analyze(fd)
        assert len(again.by_def) == len(info.by_def)
        assert len(again.by_expr) == len(info.by_expr)
        assert len(again.by_call) == len(info.by_call)
        assert again.fn_fmt.arg_fmts == info.fn_fmt.arg_fmts
        assert again.fn_fmt.ret_fmt == info.fn_fmt.ret_fmt


class TestTupleAccessorFormats:
    """``fst`` / ``snd`` project the operand's :class:`TupleFormat`, so a
    per-element precision survives a tuple access."""

    @staticmethod
    def _bounds(info, name):
        return [b for d, b in info.by_def.items() if d.name.base == name]

    def test_fst_projects_first_format(self):
        from fpy2.transform import Monomorphize

        @fp.fpy
        def f(x: fp.Real, y: fp.Real):
            t = (x, y)
            u = fp.fst(t)
            return u

        mono = Monomorphize.apply(f.ast, None, [RealType(fp.FP32), RealType(fp.FP64)])
        info = FormatInfer.analyze(mono)
        assert fp.FP32.format() in self._bounds(info, 'u')

    def test_snd_of_pair_projects_second_format(self):
        from fpy2.transform import Monomorphize

        @fp.fpy
        def f(x: fp.Real, y: fp.Real):
            t = (x, y)
            u = fp.snd(t)        # pair -> bare second element
            return u

        mono = Monomorphize.apply(f.ast, None, [RealType(fp.FP32), RealType(fp.FP64)])
        info = FormatInfer.analyze(mono)
        assert fp.FP64.format() in self._bounds(info, 'u')


class TestEmptyIsBottom:
    """``empty(...)`` allocates; it does not compute.

    Every element is ``UNINIT``, so it holds no number and the bound is the
    empty set.  Reporting the type-derived ``REAL_FORMAT`` instead is not
    merely imprecise: the top is absorbing under join, so a list written
    entirely by the loops below would stay unconstrained.
    """

    @staticmethod
    def _empty_bound(info):
        """The bound inferred for the (single) ``Empty`` node."""
        bounds = [b for e, b in info.by_expr.items() if isinstance(e, Empty)]
        assert len(bounds) == 1, f'expected one Empty node, got {len(bounds)}'
        return bounds[0]

    @staticmethod
    def _bounds(info, name):
        return [b for d, b in info.by_def.items() if d.name.base == name]

    def test_allocation_is_bottom_and_stores_join_over_it(self):
        @fp.fpy
        def f():
            xs = fp.empty(10)
            for i in range(10):
                xs[i] = 0
            return xs

        info = FormatInfer.analyze(f.ast)
        assert self._empty_bound(info) == ListFormat(SetFormat.bottom())
        # ``∅ ⊔ {0} = {0}``, where the top would have swallowed the store.
        assert ListFormat(SetFormat.from_value(Fraction(0))) in \
            self._bounds(info, 'xs')

    def test_nested_allocation_is_bottom_at_the_leaf(self):
        """The recursion is over the result *type*, so a multi-dimensional
        ``empty`` is bottom at the leaf rather than at the outer list."""

        @fp.fpy
        def f():
            xs = fp.empty(2, 3)
            for i in range(2):
                for j in range(3):
                    xs[i][j] = 1
            return xs

        info = FormatInfer.analyze(f.ast)
        assert self._empty_bound(info) == ListFormat(ListFormat(SetFormat.bottom()))

    def test_tuple_elements_are_bottom_per_slot(self):
        """``list[tuple[real, real]]`` allocates to ``list[tuple[∅, ∅]]``: each
        slot starts empty and is joined independently by the stores."""

        @fp.fpy
        def f():
            xs = fp.empty(4)
            for i in range(4):
                xs[i] = (1, 2)
            return xs

        info = FormatInfer.analyze(f.ast)
        bottom = SetFormat.bottom()
        assert self._empty_bound(info) == ListFormat(TupleFormat((bottom, bottom)))
        assert ListFormat(TupleFormat((
            SetFormat.from_value(Fraction(1)),
            SetFormat.from_value(Fraction(2)),
        ))) in self._bounds(info, 'xs')

    def test_unresolved_element_type_is_unknown(self):
        """Nothing constrains the element type of an allocation that is never
        written, so the leaf is :data:`VAR_FORMAT` — not ``None``, which would claim
        the element is not a number, and not the scalar bottom, which would claim
        it is a real with no values.  Both are kind claims; there is no kind."""

        @fp.fpy
        def f():
            xs = fp.empty(4)
            return xs

        info = FormatInfer.analyze(f.ast)
        assert self._empty_bound(info) == ListFormat(VAR_FORMAT)
        assert is_bottom(self._empty_bound(info))


class TestVarFormat:
    """An unresolved type variable has no *kind*, so its bottom cannot be
    ``None`` (a known non-number) or ``SetFormat.bottom()`` (a real with no
    values).  :data:`VAR_FORMAT` is the bottom of every lattice, and the first
    store decides the kind.

    The crash this fixes: a generic callee that allocates with ``fp.empty`` and
    fills by ``IndexedAssign`` gets its element format from the *type* (an
    unsubstituted ``VarType``) while the stored value gets its own from the
    *caller's* instantiation.  Format instantiation crosses a call edge; type
    instantiation does not, so the two disagreed and the join had no case.
    """

    @staticmethod
    def _generic_fill():
        @fp.fpy(ctx=fp.REAL)
        def fill(xs, ys):
            n = len(xs)
            m = len(ys)
            zs = fp.empty(n + m)
            for i in range(n):
                zs[i] = xs[i]
            for i in range(m):
                zs[n + i] = ys[i]
            return zs

        return fill

    def test_the_join_is_the_stored_kind(self):
        """`VAR_FORMAT ⊔ x = x`, in either order and at either kind."""
        assert _join_bounds(VAR_FORMAT, REAL_FORMAT) == REAL_FORMAT
        assert _join_bounds(REAL_FORMAT, VAR_FORMAT) == REAL_FORMAT
        assert _join_bounds(VAR_FORMAT, None) is None
        assert _join_bounds(None, VAR_FORMAT) is None
        assert _join_bounds(VAR_FORMAT, VAR_FORMAT) == VAR_FORMAT

    def test_a_real_comprehension_across_a_call_edge(self):
        """The reported crash.  The element format resolves from the caller, so
        the store decides the kind and the result is a list of reals."""
        fill = self._generic_fill()

        @fp.fpy(ctx=fp.FP32)
        def caller(A, c):
            return fill([x * x for x in A], [c])

        info = FormatInfer.analyze(caller.ast)
        calls = [b for e, b in info.by_expr.items() if isinstance(b, ListFormat)]
        assert ListFormat(REAL_FORMAT) in calls

    def test_a_boolean_comprehension_across_a_call_edge(self):
        """The mirror: the stored kind is *not* numeric, and survives just as
        well.  A scalar bottom for the allocation would have crashed here."""
        fill = self._generic_fill()

        @fp.fpy(ctx=fp.REAL)
        def caller(A, c):
            return fill([x < c for x in A], [c < c])

        FormatInfer.analyze(caller.ast)      # no exception is the assertion

    def test_one_resolved_argument_is_enough_to_break_it(self):
        """It crashed whenever *one* side resolved.  `fill(A, A)` was the only
        combination that worked, both sides being unresolved — so a test using
        only that shape would have missed this entirely."""
        fill = self._generic_fill()

        @fp.fpy(ctx=fp.REAL)
        def literal_only(A, c):
            return fill(A, [c])

        @fp.fpy(ctx=fp.REAL)
        def comprehension_only(A, c):
            return fill([x * x for x in A], A)

        @fp.fpy(ctx=fp.REAL)
        def neither(A, c):
            return fill(A, A)

        for fn in (literal_only, comprehension_only, neither):
            FormatInfer.analyze(fn.ast)


class TestRoundIntoAFixedScope:
    """A partial-overlap round must not materialize past its scope.

    ``round_SINT64(x: FP32)`` intersects to integers of 24 bits with no ``-0``,
    which has no *fixed* spelling -- so it materialized as a float format,
    admitting a ``-0`` SINT64 does not, and the cpp ladder then had to store the
    value as ``float``.
    """

    @staticmethod
    def _bound(info, cls):
        return next(b for e, b in info.by_expr.items() if isinstance(e, cls))

    def test_the_bound_admits_no_negative_zero(self):
        from fpy2.ast.fpyast import Round
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.SINT64)
        def f(x: fp.Real) -> fp.Real:
            return fp.round(x)

        mono = Monomorphize.apply(f.ast, fp.SINT64, [RealType(fp.FP32)])
        bound = self._bound(FormatInfer.analyze(mono), Round)
        af = AbstractFormat.from_format(bound)
        assert not af.has_neg_zero, bound
        assert af.contained_in(AbstractFormat.from_format(fp.SINT64.format())), bound

    def test_the_interpreter_agrees(self):
        """The counterweight: the ``-0`` really is unreachable, so the bound
        above is a fact about the program and not about the analysis."""
        assert not fp.SINT64.round(fp.Float(-0.5)).s
        assert not fp.SINT64.round(fp.Float(-0.0)).s


class TestSumOverAJoinedList:
    """`_sum_bound` needs a concrete count, so the bound over
    ``join(prods, [d])`` is only as good as the length that crosses the call --
    without one it is top."""

    def test_the_count_bounds_the_sum(self):
        @fp.fpy(ctx=fp.REAL)
        def join(xs: list[fp.Real], ys: list[fp.Real]) -> list[fp.Real]:
            zs = fp.empty(len(xs) + len(ys))
            for i, x in enumerate(xs):
                zs[i] = x
            for i, y in enumerate(ys):
                zs[i + len(xs)] = y
            return zs

        @fp.fpy(ctx=fp.REAL)
        def total(c: fp.Real) -> fp.Real:
            with fp.FP32:
                d = fp.round(c)
            prods = [d for _ in range(8)]
            return sum(join(prods, [d]))

        fmt = FormatInfer.analyze(total.ast).fn_fmt.ret_fmt
        assert fmt is not REAL_FORMAT, fmt
        # nine FP32 values, so the sum is bounded by nine times the largest
        af = AbstractFormat.from_format(fmt)
        assert af.pos_bound == fp.FP32.maxval()._real * 9, fmt


class TestOverlapKeepsTheScopeSpecials:
    """The intersection's specials come from the scope, which the image lies
    inside: a magnitude past the scope's bound lands on its infinity, and a
    negative value rounding to zero keeps its ``-0``."""

    @staticmethod
    def _ret_fmt(src, scope):
        @fp.fpy(ctx=fp.REAL)
        def h(x: fp.Real) -> fp.Real:
            with src:
                y = fp.round(x)
            with scope:
                return fp.round(y)

        return FormatInfer.analyze(h.ast).fn_fmt.ret_fmt

    def test_a_negative_underflow_keeps_the_scope_s_neg_zero(self):
        # quantum 2**11: -1 rounds to -0, FP16's largest does not round to 0
        scope = fp.MPFixedContext(10)
        fmt = self._ret_fmt(fp.FP16, scope)
        assert fmt.representable_in(scope.round(fp.Float(-1.0)))

    def test_an_overflow_keeps_the_scope_s_infinity(self):
        fmt = self._ret_fmt(fp.BF16, fp.FP16)   # BF16_MAX overflows FP16
        assert fmt.representable_in(fp.FP16.round(fp.BF16.maxval()))


class TestRoundOntoACoarseGrid:
    """A round whose scope has the coarser quantum must keep the value.

    The intersection `F & C` clips the bound to `min(F.bound, C.bound)`, but
    `round_C` carries a bound off `C`'s grid *up* to the next point on it: at
    quantum ``2 ** 128``, ``round(FP32_MAX)`` is ``2 ** 128``, above `FP32_MAX`.
    Clipping alone leaves a set holding only zero -- the one value the program
    cannot produce.
    """

    @staticmethod
    def _ret_fmt(nmin: int):
        C = fp.MPFixedContext(nmin)

        @fp.fpy(ctx=fp.REAL)
        def h(x: fp.Real) -> fp.Real:
            with fp.FP32:
                y = fp.round(x)
            with C:
                return fp.round(y)

        return FormatInfer.analyze(h.ast).fn_fmt.ret_fmt, C

    @pytest.mark.parametrize('nmin', [-10, 127])
    def test_the_bound_admits_the_rounded_maxval(self, nmin):
        """Sound at every quantum; the hazard starts about eight binades below
        the operand's bound (``nmin`` 120 and up)."""
        fmt, C = self._ret_fmt(nmin)
        assert isinstance(fmt, Format), fmt
        assert fmt.representable_in(C.round(fp.FP32.maxval())), fmt

    def test_the_interpreter_agrees(self):
        """The counterweight: the value really does leave `FP32`'s range, so
        the bound above is a fact about the program."""
        rounded = fp.MPFixedContext(127).round(fp.FP32.maxval())
        assert rounded > fp.FP32.maxval()

    def test_the_bound_is_not_widened_to_top(self):
        """Rounding the bound outward, not dropping it: the scope is unbounded
        above, so only the operand's (widened) bound states anything here."""
        fmt, _ = self._ret_fmt(127)
        assert fmt is not REAL_FORMAT, fmt


class TestInnerSymbolicScope:
    """A ``with`` whose context does not reduce is not the caller's context.

    ``_resolve_active_ctx`` substituted the caller's active context for *every*
    unresolved scope, not just the callee's function-level one.  An inner
    ``with fp.MPFixedContext(n):`` then read as the caller's ``REAL``, the
    rounding looked like the identity, and the callee's result inherited the
    argument's format -- a bound that excludes the value the program computes.
    """

    @staticmethod
    def _call_bound(info):
        from fpy2.ast.fpyast import Call
        return next(b for e, b in info.by_expr.items() if isinstance(e, Call))

    @staticmethod
    def _admits(bound, value):
        """Does *bound* describe a set containing *value*?  Pinning the
        callee's position makes the bound a ``SetFormat``, so this has to ask
        the question in a way that does not assume a scalar ``Format``."""
        if isinstance(bound, SetFormat):
            return value.as_rational() in bound.values
        return bound.representable_in(value)

    def test_bound_admits_the_actual_result(self):
        """A ``with`` on a context *variable*: nothing about it is known, so
        the fallback has to be ``REAL_FORMAT`` and not the caller's context."""
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def g(x, c):
            with c:
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def f(x, c):
            return g(x, c)

        mono = Monomorphize.apply(f.ast, fp.REAL, [RealType(fp.FP32), None])
        bound = self._call_bound(FormatInfer.analyze(mono))
        # a caller passing `MPFixedContext(127)` rounds at a quantum of 2^128
        actual = fp.MPFixedContext(127).round(fp.FP32.round(3.4028234663852886e38))
        assert self._admits(bound, actual), bound

    def test_the_interpreter_agrees(self):
        """The counterweight: rounding FP32's largest value at ``2^128`` really
        does leave the source format, so the bound above is a fact about the
        program rather than about the analysis."""
        actual = fp.MPFixedContext(127).round(fp.FP32.round(3.4028234663852886e38))
        assert int(fp.logb(actual)) == 128
        assert not fp.FP32.representable_under(actual)


class TestPinnedArgumentsCloseAContext:
    """A callee's ``with fp.MPFixedContext(n, rm):`` closes when the call site
    pins ``n`` and ``rm``.

    Formats alone cannot do this -- a rounding mode has no numeric format, so
    ``arg_fmts`` carries ``None`` for one -- which is why the instantiation
    signature also carries argument *values*.
    """

    @staticmethod
    def _round_bound(info):
        from fpy2.ast.fpyast import Call, Round
        sub = next(s for e, s in info.by_call.items() if isinstance(e, Call))
        return next(b for e, b in sub.by_expr.items() if isinstance(e, Round))

    def test_pinned_position_and_mode_give_a_fixed_format(self):
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def g(x, n, rm):
            with fp.MPFixedContext(n, rm):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def f(x):
            return g(x, -10, fp.RM.RTZ)

        mono = Monomorphize.apply(f.ast, fp.REAL, [RealType(fp.FP32)])
        bound = self._round_bound(FormatInfer.analyze(mono))
        assert bound != REAL_FORMAT, bound
        af = AbstractFormat.from_format(bound)
        assert af.exp == -9, bound        # MPFixedContext(-10) quantum is 2^-9

    def test_an_open_position_stays_open(self):
        """The counterweight: a position the call site cannot pin keeps the
        context open, and the format stays unconstrained."""
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def g(x, n):
            with fp.MPFixedContext(n):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def f(x, n):
            return g(x, n)

        mono = Monomorphize.apply(
            f.ast, fp.REAL, [RealType(fp.FP32), RealType(fp.INTEGER)]
        )
        assert self._round_bound(FormatInfer.analyze(mono)) == REAL_FORMAT


class TestSelfAnchoredRounding:
    """``with fp.MPFixedContext(logb(x) - k): y = fp.round(x)``.

    The position is a run-time value, so the scope never resolves -- but it is
    derived from the exponent of the very value being rounded, and the two
    cancel.  Expected widths are ``min(k + carry, prec_x)``.
    """

    @staticmethod
    def _round_bound(k, rm):
        from fpy2.ast.fpyast import Round
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def f(x):
            e = fp.logb(x)
            with fp.MPFixedContext(e - k, rm):
                return fp.round(x)

        mono = Monomorphize.apply(f.ast, fp.REAL, [RealType(fp.FP32)])
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        return next(b for e, b in info.by_expr.items() if isinstance(e, Round))

    @pytest.mark.parametrize(('k', 'prec'), [(1, 1), (23, 23)])
    def test_truncating_width_is_k(self, k, prec):
        assert self._round_bound(k, fp.RM.RTZ).pmax == prec

    @pytest.mark.parametrize(('k', 'prec'), [(1, 2), (12, 13)])
    def test_nearest_costs_one_more_bit(self, k, prec):
        """`RNE` can carry out of the top binade onto `2 ** (e + 1)`."""
        assert self._round_bound(k, fp.RM.RNE).pmax == prec

    def test_the_width_saturates_at_the_operand(self):
        """Rounding never adds significand bits, so a quantum finer than the
        operand's own grid stops buying width."""
        assert self._round_bound(30, fp.RM.RTZ).pmax == 24

    def test_a_quantum_past_the_value_leaves_only_zero(self):
        """At `k = 0` the quantum is `2 ** (logb(x) + 1)`, which every value
        truncates below -- to `-0.0` where it was negative, which the set has
        to keep."""
        assert self._round_bound(0, fp.RM.RTZ) == SetFormat(
            frozenset({Fraction(0), NEG_ZERO}))

    @pytest.mark.parametrize('k', [0, -1, -5])
    def test_a_grid_past_the_value_keeps_the_away_modes_honest(self, k):
        """`RAZ` reaches one quantum however coarse the grid is, so the result
        is not zero -- and the quantum, not the operand, sets its magnitude."""
        bound = self._round_bound(k, fp.RM.RAZ)
        x = fp.FP32.round(1.5)
        actual = fp.MPFixedContext(int(fp.logb(x)) - k, fp.RM.RAZ).round(x)
        assert bound.pmax == 1
        assert bound.representable_in(actual), (k, bound)

    def test_an_unrelated_position_keeps_only_the_operand_s_digits(self):
        """The counterweight: without the `logb` tie there is nothing to
        cancel, so nothing places the result's digits -- only `x`'s own: a
        truncation keeps at most its 24, down to its finest."""
        from fpy2.ast.fpyast import Round
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def f(x, n):
            with fp.MPFixedContext(n, fp.RM.RTZ):
                return fp.round(x)

        mono = Monomorphize.apply(
            f.ast, fp.REAL, [RealType(fp.FP32), RealType(fp.INTEGER)]
        )
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        bound = next(b for e, b in info.by_expr.items() if isinstance(e, Round))
        af = AbstractFormat.from_format(bound)
        assert (af.prec, af.exp) == (24, -149)


class TestElementWiseFrames:
    """``max([logb(x) for x in xs])`` bounds a rounding in a *later*
    comprehension over the same ``xs``.

    A list has one element term, and a fact about it is a claim about every
    element -- which is what lets two comprehensions share it.
    """

    L32 = ListType(RealType(fp.FP32), 32)

    @staticmethod
    def _round_bound(fn, arg_types):
        from fpy2.ast.fpyast import Round
        from fpy2.transform import Monomorphize

        mono = Monomorphize.apply(fn.ast, fp.REAL, arg_types)
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        return next(b for e, b in info.by_expr.items() if isinstance(e, Round))

    def test_max_over_a_list_bounds_a_later_comprehension(self):
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            e = max([fp.logb(x) for x in xs])
            with fp.MPFixedContext(e - 12):
                ys = [fp.round(x) for x in xs]
            return sum(ys)

        # 12 for the binade, plus the carry the default `RM.RNE` allows
        assert self._round_bound(f, [self.L32]).pmax == 13

    def test_a_product_spans_one_more_binade(self):
        """Two `logb`s cancel against the `max` of their sum, and `m_x * m_y`
        reaches 4 where a single mantissa reaches 2."""
        @fp.fpy(ctx=fp.REAL)
        def g(xs, ys):
            ps = [x * y for x, y in zip(xs, ys)]
            e = max([fp.logb(x) + fp.logb(y) for x, y in zip(xs, ys)])
            with fp.MPFixedContext(e - 12):
                zs = [fp.round(p) for p in ps]
            return sum(zs)

        assert self._round_bound(g, [self.L32, self.L32]).pmax == 14

    def test_a_subset_shares_nothing(self):
        """Soundness: a `max` over *some* elements says nothing about the rest.

        A slice is not a whole list, so its comprehension target gets a term of
        its own and the ordering never reaches the rounding.  What is left is
        the non-relational answer -- the operand's own precision -- which is far
        looser than the 13 the whole-list version gives, and has to be, because
        the elements the `max` never saw can be arbitrarily larger.
        """
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            e = max([fp.logb(x) for x in xs[0:16]])
            with fp.MPFixedContext(e - 12):
                ys = [fp.round(x) for x in xs]
            return sum(ys)

        assert self._round_bound(f, [self.L32]).pmax == 24

    def test_the_subset_bound_really_is_needed(self):
        """The counterweight: elements outside the `max` push the true
        precision past what the whole-list rule would have claimed."""
        xs = [fp.FP32.round(2.0 ** -60)] * 16 + [fp.FP32.round(1.5 * 2 ** 60)] * 16
        e = max(int(fp.logb(x)) for x in xs[0:16])
        ys = [fp.MPFixedContext(e - 12).round(x) for x in xs]
        assert max(y.c.bit_length() for y in ys) > 13

    def test_the_interpreter_agrees(self):
        """The counterweight: the inferred precisions are reached."""
        xs = [fp.FP32.round((2 - 2 ** -20) * 2 ** 5) for _ in range(32)]
        e = max(int(fp.logb(x)) for x in xs)
        ys = [fp.MPFixedContext(e - 12).round(x) for x in xs]
        assert max(y.c.bit_length() for y in ys) == 13   # 12, plus the carry

        ps = [fp.REAL.round(x.as_rational() * x.as_rational()) for x in xs]
        e = max(2 * int(fp.logb(x)) for x in xs)
        zs = [fp.MPFixedContext(e - 12).round(p) for p in ps]
        assert max(z.c.bit_length() for z in zs) == 14


class TestFramesOnDesugaredLoops:
    """The same frames, on the form the C++ backend analyzes.

    Comprehension elimination rewrites a comprehension into ``fp.empty`` plus an
    indexed ``for``, and storage selection runs on *that*.  These pin that the
    precisions survive the rewrite -- without it the analysis is a checker the
    backend never sees.
    """

    L32 = ListType(RealType(fp.FP32), 32)

    @staticmethod
    def _desugared_round(fn, arg_types, name):
        from fpy2.ast.fpyast import Round

        mod = fp.Module()
        mod.add(fn, arg_types=arg_types)
        spec = next(f for f in fp.CppCompiler().specialize(mod)
                    if f.name.startswith(name))
        info = FormatInfer.analyze(spec.ast, use_digit_bounds=True)
        return next(b for e, b in info.by_expr.items() if isinstance(e, Round))

    def test_an_indexed_loop_is_the_same_frame(self):
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            e = max([fp.logb(x) for x in xs])
            with fp.MPFixedContext(e - 12):
                ys = [fp.round(x) for x in xs]
            return sum(ys)

        assert self._desugared_round(f, [self.L32], 'f').pmax == 13

    def test_a_zip_survives_its_materialized_range(self):
        """`zip` desugars to `i = t[j]` over `t = range(len(xs))`.  Since
        `range(n)[i] == i`, `i` is a full index too."""
        @fp.fpy(ctx=fp.REAL)
        def g(xs, ys):
            ps = [x * y for x, y in zip(xs, ys)]
            e = max([fp.logb(x) + fp.logb(y) for x, y in zip(xs, ys)])
            with fp.MPFixedContext(e - 12):
                zs = [fp.round(p) for p in ps]
            return sum(zs)

        assert self._desugared_round(g, [self.L32, self.L32], 'g').pmax == 14

    def test_a_subset_still_shares_nothing(self):
        """Soundness survives the rewrite too: a slice is not a whole list."""
        @fp.fpy(ctx=fp.REAL)
        def h(xs):
            e = max([fp.logb(x) for x in xs[0:16]])
            with fp.MPFixedContext(e - 12):
                ys = [fp.round(x) for x in xs]
            return sum(ys)

        assert self._desugared_round(h, [self.L32], 'h').pmax == 24


class TestAlignedSumPrecision:
    """An exact sum of aligned terms keeps its summands' grid.

    ``_sum_bound`` simulates pairwise additions over the element *format*, which
    is sound but drops what makes the answer small -- every summand sits on one
    grid, so the sum does too.  Tracking ``lsb`` is what states that, and the
    store answers the sum directly rather than re-deriving it from a
    materialized format.
    """

    L32 = ListType(RealType(fp.FP32), 32)

    @staticmethod
    def _sum_bound(fn, arg_types):
        from fpy2.ast.fpyast import Sum
        from fpy2.transform import Monomorphize

        mono = Monomorphize.apply(fn.ast, fp.REAL, arg_types)
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        fmt = next(b for e, b in info.by_expr.items() if isinstance(e, Sum))
        return AbstractFormat.from_format(fmt).prec

    @staticmethod
    def _sum_bounds(fn, arg_types):
        """Each `sum`'s precision, by the name of what it sums."""
        from fpy2.ast.fpyast import Sum
        from fpy2.transform import Monomorphize

        mono = Monomorphize.apply(fn.ast, fp.REAL, arg_types)
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        return {
            e.arg.format(): AbstractFormat.from_format(b).prec
            for e, b in info.by_expr.items() if isinstance(e, Sum)
        }

    def test_the_sum_keeps_the_alignment(self):
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            e = max([fp.logb(x) for x in xs])
            with fp.MPFixedContext(e - 12):
                ys = [fp.round(x) for x in xs]
            return sum(ys)

        # 13 per term, plus ceil(log2 32) for summing 32 of them
        assert self._sum_bound(f, [self.L32]) == 18

    def test_the_interpreter_agrees(self):
        """The counterweight: 32 aligned terms reach exactly 18 digits, so the
        bound is attained and not an artifact."""
        xs = [fp.FP32.round((2 - 2 ** -20) * 2 ** 5) for _ in range(32)]
        e = max(int(fp.logb(x)) for x in xs)
        ys = [fp.MPFixedContext(e - 12).round(x) for x in xs]
        total = sum((y.as_rational() for y in ys), start=0)
        assert abs(int(total / 2 ** (e - 11))).bit_length() == 18

    def test_a_per_element_position_is_not_a_shared_grid(self):
        """The counterweight for the relation: each term rounds at *its own*
        exponent, so the grid is one element's rather than one they share, and
        reading it as shared would claim the smallest term sits as high as the
        widest."""
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            ys = fp.empty(len(xs))
            for i in range(len(xs)):
                e = fp.logb(xs[i])
                with fp.MPFixedContext(e - 12):
                    ys[i] = fp.round(xs[i])
            return sum(ys)

        assert self._sum_bound(f, [self.L32]) > 200

    def test_a_gathered_part_is_no_more_shared(self):
        """The same, over a part of the list: the terms an index set copies
        describe an element of that part, so a grid built from them is one
        element's however it was minted."""
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            n = len(xs)
            ys = fp.empty(n)
            for i in range(0, n, 2):
                e = fp.logb(xs[i])
                with fp.MPFixedContext(e - 12):
                    ys[i] = fp.round(xs[i])
            for i in range(1, n, 2):   # the sum reads every slot
                ys[i] = xs[i] * 0
            return sum(ys)

        assert self._sum_bound(f, [self.L32]) > 200

    def test_a_callee_rounding_per_element_is_no_more_shared(self):
        """... and through a call, where the callee sees a scalar and cannot
        know its argument varies with the index.  The comprehension feeds the
        list summary directly, so the check cannot live at the assignment."""
        @fp.fpy(ctx=fp.REAL)
        def g(x: fp.Real) -> fp.Real:
            with fp.MPFixedContext(fp.logb(x) - 12):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            return sum([g(x) for x in xs])

        assert self._sum_bound(f, [self.L32]) > 200

    def test_an_outer_loop_does_not_share_an_inner_grid(self):
        """A position uniform over the list it rounds is still one element's
        to the list *outside* it.  Every `ws` shares a grid, so the inner sum
        may exploit it; each `ys[i]` sits on a grid of its own, so the outer
        sum may not."""
        @fp.fpy(ctx=fp.REAL)
        def f(xss):
            ys = fp.empty(len(xss))
            for i in range(len(xss)):
                xs = xss[i]
                e = max([fp.logb(x) for x in xs])
                with fp.MPFixedContext(e - 12):
                    ws = [fp.round(x) for x in xs]
                ys[i] = sum(ws)
            return sum(ys)

        bounds = self._sum_bounds(f, [ListType(self.L32, 4)])
        assert bounds['ws'] == 18    # the position is one value for all of `xs`
        assert bounds['ys'] > 200    # ... and a different one for each `i`

    def test_an_arm_holding_only_infinities_is_not_joined(self):
        """An arm that is `inf` has no digits, as a zero arm has none, so it
        must not widen the products the guard later proves finite."""
        @fp.fpy(ctx=fp.REAL)
        def f(A, B, c):
            prods = fp.empty(len(A))
            for k in range(len(A)):
                p = A[k] * B[k]
                if abs(p) >= 340282366920938463463374607431768211456:
                    t = fp.inf()
                else:
                    t = p
                prods[k] = t
            if any([not fp.isfinite(p) for p in prods]) or not fp.isfinite(c):
                return c
            e = max([max(fp.logb(a), -14) + max(fp.logb(b), -14)
                     for a, b in zip(A, B)])
            with fp.MPFixedContext(e - 25, fp.RM.RTZ):
                ts = [fp.round(p) for p in prods]
            return sum(ts)

        L16 = ListType(RealType(fp.FP16), 8)
        assert self._sum_bounds(f, [L16, L16, RealType(fp.FP32)])['ts'] <= 29

    def test_a_zero_test_on_one_element_zeroes_that_element(self):
        """`c = cs[0]` has terms of its own, so `c == 0` zeroes `c` alone --
        and the guard aligns as it does for a scalar."""
        @fp.fpy(ctx=fp.REAL)
        def f(cs, x):
            c = cs[0]
            e = (-139 if c == 0 else max(fp.logb(c), -126))
            e2 = max(e, max(fp.logb(x), -126))
            with fp.MPFixedContext(e2 - 24, fp.RM.RTZ):
                t0 = fp.round(c)
                t1 = fp.round(x)
            ts = [t0, t1]
            return sum(ts)

        R = RealType(fp.FP32)
        assert self._sum_bounds(f, [ListType(R, 1), R])['ts'] <= 26

    def test_one_elements_exponent_does_not_bound_another(self):
        """A constant read is one element, not the list's summary: `logb(A[0])`
        must not bound `A[1] * B[1]`."""
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def f(A, B):
            e = fp.logb(A[0]) + fp.logb(B[0])
            with fp.MPFixedContext(e - 5, fp.RM.RTZ):
                t = fp.round(A[1] * B[1])
            return t

        L = ListType(RealType(fp.FP16), 2)
        ast = Monomorphize.apply(f.ast, fp.REAL, [L, L])
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        bound = next(b for d, b in info.by_def.items() if str(d.name) == 't')
        v = f([2.0 ** -10, 1000.5], [1.0, 1000.5])
        assert v == fp.Float.from_float(1001000.25)
        assert bound.representable_in(v)

    def test_a_list_of_tests_changed_through_an_alias(self):
        """`all(bs)` reads `bs` as it is, not as the literal it was bound to."""
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def f(xs, scale):
            t = sum(xs) * scale
            bs = [scale == 0]
            ys = bs
            ys[0] = True
            if all(bs):
                e = -200
            else:
                e = fp.logb(scale)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                r = fp.round(t)
            return r

        H = RealType(fp.FP16)
        ast = Monomorphize.apply(f.ast, fp.REAL, [ListType(H, 4), H])
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        bound = next(b for d, b in info.by_def.items() if str(d.name) == 'r')
        F = fp.Float.from_float
        v = f([F(2.0 ** 15), F(2.0 ** -24), F(0.0), F(0.0)], F(1 + 2 ** -10))
        assert bound.representable_in(v)

    def test_an_unaligned_sum_gets_nothing(self):
        """The counterweight for soundness: without a shared grid there is no
        alignment to exploit, and the answer stays the non-relational one."""
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            return sum(xs)

        assert self._sum_bound(f, [self.L32]) > 200


class TestAnchorsAcrossACall:
    """A callee's rounding cancels against a position its *caller* built.

    ``_analyze_callee`` re-instantiates per call site, so the callee shares the
    caller's store and its parameters carry the caller's terms.  This is the
    shape ``examples/mmasim``'s ``round_down_at`` takes, which the self-anchored
    rule cannot reach because the ``logb`` and the rounding sit in different
    functions.
    """

    @staticmethod
    def _bounds(caller):
        from fpy2.ast.fpyast import Call, Round
        from fpy2.transform import Monomorphize

        mono = Monomorphize.apply(caller.ast, fp.REAL, [RealType(fp.FP32)])
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        sub = next(iter(info.by_call.values()))
        inner = next(b for e, b in sub.by_expr.items() if isinstance(e, Round))
        outer = next(b for e, b in info.by_expr.items() if isinstance(e, Call))
        return inner, outer

    def test_the_position_crosses_the_edge(self):
        @fp.fpy(ctx=fp.REAL)
        def round_at(x, n):
            with fp.MPFixedContext(n, fp.RM.RTZ):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return round_at(x, fp.logb(x) - 12)

        inner, outer = self._bounds(caller)
        assert inner.pmax == 12
        # and the callee's answer comes back out
        assert outer.pmax == 12

    def test_an_unrelated_position_still_says_nothing(self):
        """The counterweight: crossing the edge carries terms, not licence.
        A position the caller did not build from the argument cancels with
        nothing."""
        @fp.fpy(ctx=fp.REAL)
        def round_at(x, n):
            with fp.MPFixedContext(n, fp.RM.RTZ):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return round_at(x, fp.logb(x * 3.0) - 12)

        inner, _ = self._bounds(caller)
        assert inner.pmax == 24     # the operand's own precision, no relation


class TestRescaledRounding:
    """A rounding `rescale_fixed` moved to digit position zero.

    That is how a run-time position reaches the backend: scale in under `REAL`,
    round at a *concrete* position, scale back.  The precision has to survive
    the rewrite, which needs the scale to cancel against the `logb` it was
    built from.
    """

    @staticmethod
    def _round_bound(k):
        import fpy2.strategies as st
        from fpy2.ast.fpyast import Round
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def direct(x):
            with fp.MPFixedContext(fp.logb(x) - k, fp.RM.RTZ):
                return fp.round(x)

        r = st.simplify(st.rescale_fixed(direct))
        mono = Monomorphize.apply(r.ast, fp.REAL, [RealType(fp.FP32)])
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        return next(b for e, b in info.by_expr.items() if isinstance(e, Round))

    @pytest.mark.parametrize('k', [12, 23])
    def test_the_precision_survives_the_rescale(self, k):
        assert AbstractFormat.from_format(self._round_bound(k)).effective_prec() == k

    def test_the_interpreter_agrees(self):
        """The counterweight: the rescaled program really does reach `k`."""
        from fractions import Fraction

        k, x = 12, fp.FP32.round(1.9375 * 2 ** 7)
        scale = int(fp.logb(x)) - k + 1
        t = fp.REAL.round(x.as_rational() * Fraction(2) ** -scale)
        y = fp.MPFixedContext(-1, fp.RM.RTZ).round(t)
        assert y.c.bit_length() == k

    def test_a_power_of_two_costs_no_binade(self):
        """Why the answer is `k` and not `k + 1`: two mantissas in `[1, 2)`
        multiply below 4, but a power of two's is exactly 1."""
        from fpy2.ast.fpyast import Mul
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.REAL:
                return (2 ** fp.logb(x)) * x

        mono = Monomorphize.apply(f.ast, fp.REAL, [RealType(fp.FP32)])
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        bound = next(b for e, b in info.by_expr.items() if isinstance(e, Mul))
        # |2**logb(x) * x| < 2**(2*logb(x)+1), so one binade, not two
        assert AbstractFormat.from_format(bound).prec <= 24


class TestUnfoldedOverflowBound:
    """A bounded rounding lowered as the backends lower it: one exact test on
    the operand, then `x` rounded by the ladder `FloatToFixed` and
    `RescaleFixed` leave.  Its result stays at the format's largest value --
    a strict test stops a step short of the threshold, and the ladder is one
    rounding of `x`, so it is bounded by the rounding of `x`'s bound."""

    @pytest.mark.parametrize('ctx, src', [
        (fp.IEEEContext(8, 22, fp.RM.RNE), fp.FP64),
        (fp.IEEEContext(8, 22, fp.RM.RTZ), fp.FP64),
        (fp.FP16, fp.FP32),
    ], ids=['e8m13-rne', 'e8m13-rtz', 'fp16'])
    def test_the_bound_survives_the_lowering(self, ctx, src):
        from fpy2.transform import (
            FloatToFixed, Monomorphize, RescaleFixed, UnfoldOverflow, UnfoldSpecial,
        )

        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            with ctx:
                y = fp.round(x)
            return y

        func = Monomorphize.apply(f.ast, fp.REAL, [RealType(src)])
        for step in (UnfoldSpecial, UnfoldOverflow, FloatToFixed, RescaleFixed):
            func = step.apply(func)
        info = FormatInfer.analyze(func, use_digit_bounds=True)
        finite = [AbstractFormat.from_format(b) for d, b in info.by_def.items()
                  if d.name.base == 'y' and not isinstance(b, SetFormat)]
        assert finite
        for af in finite:
            assert af.pos_bound <= ctx.maxval().as_real()
            assert af.neg_bound >= ctx.maxval(s=True).as_real()


class TestBoundsThroughAMax:
    """Operators whose upper bound goes through a `max`."""

    @staticmethod
    def _prec(fn):
        from fpy2.ast.fpyast import Round
        from fpy2.transform import Monomorphize

        mono = Monomorphize.apply(fn.ast, fp.REAL, [RealType(fp.FP32)])
        info = FormatInfer.analyze(mono, use_digit_bounds=True)
        return next(b for e, b in info.by_expr.items() if isinstance(e, Round)).pmax

    def test_a_sum_reaches_one_binade_past(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.MPFixedContext(fp.logb(x) - 12, fp.RM.RTZ):
                return fp.round(x + x)

        assert self._prec(f) == 13

    def test_a_max_is_one_of_its_operands(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.MPFixedContext(fp.logb(x) - 12, fp.RM.RTZ):
                return fp.round(max(x, x))

        assert self._prec(f) == 12

    def test_hypot_behaves_like_a_sum(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.MPFixedContext(fp.logb(x) - 12, fp.RM.RTZ):
                return fp.round(fp.hypot(x, x))

        assert self._prec(f) == 13

    def test_the_baseline_is_unchanged(self):
        """The counterweight: the extra binade is the operator's, not noise."""
        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.MPFixedContext(fp.logb(x) - 12, fp.RM.RTZ):
                return fp.round(x)

        assert self._prec(f) == 12


class TestRoundCarry:
    """Which rounding modes can carry out of the top binade.

    Only `RTZ` never increases a magnitude; every other mode carries on at
    least one sign, and this domain bounds a magnitude without tracking sign.

    `RTO` looks like a second exception -- carrying out lands on a power of
    two, whose significand is even, and round-to-odd never produces one --
    but that fails exactly where the value truncates away entirely, since the
    candidates are then zero and one quantum and *one* is odd.  Taking the
    exception needs proof the value **never** truncates, which the store
    cannot give (it answers the greatest precision, not the least), so `RTO`
    carries with the rest.
    """

    @pytest.mark.parametrize('rm', [fp.RM.RTP, fp.RM.RTN])
    def test_modes_that_can(self, rm):
        assert TestSelfAnchoredRounding._round_bound(5, rm).pmax == 6

    def test_round_to_odd_carries_at_precision_zero(self):
        """The case that rules `RTO` out: at precision 0 the carried count is
        1, which is odd, so `RTO` takes it and the result is not zero."""
        assert TestSelfAnchoredRounding._round_bound(0, fp.RM.RTO).pmax == 1
        assert TestSelfAnchoredRounding._round_bound(0, fp.RM.RTZ) == \
            SetFormat(frozenset({Fraction(0), NEG_ZERO}))

    def test_the_interpreter_agrees_at_precision_zero(self):
        """The counterweight, at a quantum one binade above the value."""
        x = fp.FP32.round(1.75 * 2 ** 10)
        assert float(fp.MPFixedContext(10, fp.RM.RTO).round(x)) == 2 ** 11
        assert fp.MPFixedContext(10, fp.RM.RTZ).round(x).is_zero()

    @pytest.mark.parametrize('rm', [fp.RM.RTP, fp.RM.RTN])
    def test_the_interpreter_agrees_on_the_directed_modes(self, rm):
        """The counterweight: each really does carry, on one sign."""
        x = [fp.FP32.round(s * 1.75 * 2 ** 10) for s in (1, -1)]
        carried = [
            abs(int(fp.MPFixedContext(9, rm).round(v).as_rational() / 2 ** 10)) > 1
            for v in x
        ]
        assert any(carried) and not all(carried)


class TestSpecialSentinels:
    """The ``Special`` members of ``SetValue``.  Nothing produces them yet --
    these pin the value domain itself."""

    def test_the_sentinels_are_distinct(self):
        from fpy2.analysis.format_infer.analysis import NEG_ZERO, Special

        members = frozenset([*Special, NEG_ZERO, Fraction(0)])
        assert len(members) == 5

    def test_equality_is_identity(self):
        from fpy2.analysis.format_infer.analysis import Special

        assert Special.POS_INF == Special.POS_INF
        assert Special.POS_INF != Special.NAN
        assert Special.POS_INF != Fraction(0)

    def test_repr(self):
        """A `SetFormat` repr should read `POS_INF`, not `<Special.POS_INF: 0>`."""
        from fpy2.analysis.format_infer.analysis import Special

        assert [repr(v) for v in Special] == ['POS_INF', 'NEG_INF', 'NAN']
        assert repr(SetFormat.from_value(Special.NAN)) == \
            'SetFormat(values=frozenset({NAN}))'

    def test_as_fraction_refuses_a_special(self):
        """Reading an infinity as ``0`` would be silently unsound, so callers
        are forced to dispatch on it first."""
        from fpy2.analysis.format_infer.analysis import Special, _set_as_fraction

        for v in Special:
            with pytest.raises(TypeError, match='no rational form'):
                _set_as_fraction(v)

    def test_as_fraction_still_handles_the_finite_domain(self):
        from fpy2.analysis.format_infer.analysis import NEG_ZERO, _set_as_fraction

        assert _set_as_fraction(Fraction(3, 2)) == Fraction(3, 2)
        assert _set_as_fraction(NEG_ZERO) == Fraction(0)

    def test_is_negative(self):
        from fpy2.analysis.format_infer.analysis import (
            NEG_ZERO, Special, _set_is_negative,
        )
        assert _set_is_negative(Special.NEG_INF)
        assert _set_is_negative(NEG_ZERO)
        assert not _set_is_negative(Special.POS_INF)
        # a NaN is unsigned here; every sign rule short-circuits on it first
        assert not _set_is_negative(Special.NAN)


class TestSpecialConversions:
    """Lifting a special-bearing ``SetFormat`` and asking a format whether it
    holds one."""

    def test_lift_sets_the_membership_flags(self):
        from fpy2.analysis.format_infer.analysis import (
            Special, _setformat_to_abstract,
        )
        for member, attr in (
            (Special.POS_INF, 'has_pos_inf'),
            (Special.NEG_INF, 'has_neg_inf'),
            (Special.NAN, 'has_nan'),
        ):
            af = _setformat_to_abstract(SetFormat.from_value(member))
            assert af is not None
            assert getattr(af, attr), f'{member!r} did not set {attr}'

    def test_a_special_stays_outside_the_finite_range(self):
        """An infinity must not widen the bounds -- the finite part of
        ``{1, +inf}`` is still just ``1``."""
        from fpy2.analysis.format_infer.analysis import (
            Special, _setformat_to_abstract,
        )
        finite = _setformat_to_abstract(SetFormat.from_value(Fraction(1)))
        with_inf = _setformat_to_abstract(
            SetFormat(frozenset((Fraction(1), Special.POS_INF)))
        )
        assert finite is not None and with_inf is not None
        assert with_inf.pos_bound == finite.pos_bound
        assert with_inf.prec == finite.prec
        assert with_inf.has_pos_inf and not finite.has_pos_inf

    def test_an_all_special_set_lifts_to_an_empty_finite_range(self):
        from fpy2.analysis.format_infer.analysis import (
            Special, _setformat_to_abstract,
        )
        af = _setformat_to_abstract(SetFormat.from_value(Special.NAN))
        assert af is not None
        assert af.pos_bound.is_zero() and af.neg_bound.is_zero()
        assert af.prec == 1 and af.has_nan

    @pytest.mark.parametrize('ctx, expect', [
        (fp.FP64, True),
        (fp.INTEGER, False),
        (fp.SINT8, False),
    ])
    def test_representable_in(self, ctx, expect):
        from fpy2.analysis.format_infer.analysis import (
            Special, _all_representable_in,
        )
        for member in Special:
            got = _all_representable_in(frozenset((member,)), ctx.format())
            assert got is expect, f'{member!r} under {ctx}'

    def test_round_is_identity_follows(self):
        """``round_is_identity`` routes through ``_all_representable_in``, so a
        float context is the identity on a special and an integer one is not."""
        from fpy2.analysis.format_infer.analysis import (
            Special, round_is_identity,
        )
        s = SetFormat.from_value(Special.POS_INF)
        assert round_is_identity(s, fp.FP64)
        assert not round_is_identity(s, fp.INTEGER)


class TestSpecialArithmetic:
    """IEEE rules for the ``Special`` members of ``SetValue``."""

    @pytest.mark.parametrize('a, b, expect', [
        ('NEG_INF', 'NEG_INF', 'NEG_INF'),
        ('NAN', 'POS_INF', 'NAN'),
    ])
    def test_add_of_two_specials(self, a, b, expect):
        from fpy2.analysis.format_infer.analysis import Special, _set_add

        assert _set_add(Special[a], Special[b]) is Special[expect]

    def test_add_of_an_infinity_and_a_finite_value(self):
        from fpy2.analysis.format_infer.analysis import Special, _set_add

        for finite in (Fraction(0), Fraction(3), Fraction(-3)):
            assert _set_add(Special.NEG_INF, finite) is Special.NEG_INF
            assert _set_add(finite, Special.NEG_INF) is Special.NEG_INF

    def test_sub_of_equal_infinities_is_nan(self):
        """``_set_sub`` routes through ``neg`` + ``add``, so this falls out."""
        from fpy2.analysis.format_infer.analysis import Special, _set_sub

        assert _set_sub(Special.POS_INF, Special.POS_INF) is Special.NAN
        assert _set_sub(Special.NEG_INF, Special.NEG_INF) is Special.NAN
        assert _set_sub(Special.POS_INF, Special.NEG_INF) is Special.POS_INF

    @pytest.mark.parametrize('a, b, expect', [
        ('NEG_INF', 'NEG_INF', 'POS_INF'),
        ('NAN', 'POS_INF', 'NAN'),
    ])
    def test_mul_of_two_specials(self, a, b, expect):
        from fpy2.analysis.format_infer.analysis import Special, _set_mul

        assert _set_mul(Special[a], Special[b]) is Special[expect]

    def test_mul_of_an_infinity_by_zero_is_nan(self):
        """The one undefined product -- and the case where the set path is
        exact where ``AbstractFormat.__mul__`` must be conservative, since that
        one only knows an operand *may* be zero."""
        from fpy2.analysis.format_infer.analysis import (
            NEG_ZERO, Special, _set_mul,
        )
        for zero in (Fraction(0), NEG_ZERO):
            assert _set_mul(Special.POS_INF, zero) is Special.NAN
            assert _set_mul(zero, Special.NEG_INF) is Special.NAN

    def test_mul_of_an_infinity_by_a_nonzero_keeps_the_xor_sign(self):
        from fpy2.analysis.format_infer.analysis import Special, _set_mul

        assert _set_mul(Special.POS_INF, Fraction(2)) is Special.POS_INF
        assert _set_mul(Special.POS_INF, Fraction(-2)) is Special.NEG_INF
        assert _set_mul(Special.NEG_INF, Fraction(-2)) is Special.POS_INF

    def test_neg_and_abs(self):
        from fpy2.analysis.format_infer.analysis import (
            Special, _set_abs, _set_neg,
        )
        assert _set_neg(Special.POS_INF) is Special.NEG_INF
        assert _set_neg(Special.NEG_INF) is Special.POS_INF
        assert _set_neg(Special.NAN) is Special.NAN
        assert _set_abs(Special.NEG_INF) is Special.POS_INF
        assert _set_abs(Special.NAN) is Special.NAN

    def test_the_finite_domain_is_untouched(self):
        from fpy2.analysis.format_infer.analysis import (
            NEG_ZERO, _set_add, _set_mul,
        )
        assert _set_add(Fraction(1), Fraction(2)) == Fraction(3)
        assert _set_mul(Fraction(3), Fraction(-2)) == Fraction(-6)
        # the signed-zero rules still hold
        assert _set_add(NEG_ZERO, NEG_ZERO) is NEG_ZERO
        assert _set_mul(Fraction(-1), Fraction(0)) is NEG_ZERO


class TestSpecialConstants:
    """``inf()`` / ``nan()`` report a precise bound under ``REAL``, where the
    scope format is ``REAL_FORMAT`` and no finite type can store it."""

    @staticmethod
    def _nullary_bound(func):
        from fpy2.ast.fpyast import NullaryOp

        info = FormatInfer.analyze(func.ast)
        [bound] = [
            b for e, b in info.by_expr.items() if isinstance(e, NullaryOp)
        ]
        return bound

    def test_nan_under_real(self):
        from fpy2.analysis.format_infer.analysis import Special

        @fp.fpy(ctx=fp.REAL)
        def f():
            return fp.nan()

        assert self._nullary_bound(f) == SetFormat.from_value(Special.NAN)

    def test_a_concrete_scope_still_reports_its_own_format(self):
        """Narrowing to ``{+inf}`` here would retype an ``FP64`` function's
        result as the smallest float holding an infinity."""
        @fp.fpy(ctx=fp.FP64)
        def f():
            return fp.inf()

        assert self._nullary_bound(f) == fp.FP64.format()

    def test_an_irrational_constant_under_real_is_still_unbounded(self):
        """``const_pi()`` is not a special value -- no finite format holds it,
        and it must keep saying so."""
        @fp.fpy(ctx=fp.REAL)
        def f():
            return fp.const_pi()

        assert self._nullary_bound(f) == REAL_FORMAT

    def test_negating_an_infinity_under_real(self):
        """``-fp.inf()`` goes through ``_set_neg``, so the sign follows."""
        from fpy2.analysis.format_infer.analysis import Special

        @fp.fpy(ctx=fp.REAL)
        def f():
            return -fp.inf()

        info = FormatInfer.analyze(f.ast)
        [neg] = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Neg']
        assert neg == SetFormat.from_value(Special.NEG_INF)


class TestExponentOps:
    """``logb`` and ``2 ** n`` — the two operations that let a scaled rounding
    have a bounded format at all.  Without them every step lands on
    ``RealFormat`` and storage selection has nothing to pick."""

    @staticmethod
    def _defs(func, name):
        info = FormatInfer.analyze(func.ast)
        return [b for d, b in info.by_def.items() if d.name.base == name]

    # ------------------------------------------------------------------
    # logb

    @pytest.mark.parametrize('ctx, lo, hi', [
        (fp.FP16, -24, 15),
        (fp.IEEEContext(4, 8), -9, 7),
    ], ids=['fp16', 'ieee_4_8'])
    def test_logb_range_comes_from_the_argument(self, ctx, lo, hi):
        """The result is an integer fixed by the argument's *range*, not its
        precision: the smallest non-zero magnitude is ``2 ** exp`` and the
        largest is the bound."""
        from fpy2.analysis.format_infer.analysis import exact_logb
        claim = exact_logb(ctx.format())
        assert claim is not None
        assert int(claim.neg_bound) == lo
        assert int(claim.pos_bound) == hi
        assert claim.exp == 0, 'the result is an integer'

    def test_logb_admits_the_edges_it_can_produce(self):
        """``logb(±0)`` is ``-inf`` and every format represents a zero, so the result
        always admits one; ``+inf`` and NaN only when the argument does."""
        from fpy2.analysis.format_infer.analysis import exact_logb
        claim = exact_logb(fp.FP16.format())
        assert claim is not None
        assert claim.has_neg_inf, 'logb(0) is -inf, and 0 is always representable'
        assert claim.has_pos_inf and claim.has_nan

        # a fixed-point format has neither infinity nor NaN to pass on
        claim = exact_logb(fp.FixedContext(True, -8, 16).format())
        assert claim is not None
        assert claim.has_neg_inf and not claim.has_pos_inf and not claim.has_nan

    @pytest.mark.parametrize('ctx', [
        fp.INTEGER, fp.MPFloatContext(11), fp.MPSFloatContext(11, -14),
    ], ids=['integer', 'mp_float', 'mps_float'])
    def test_logb_declines_an_unbounded_argument(self, ctx):
        """An unbounded argument reports an unbounded exponent."""
        from fpy2.analysis.format_infer.analysis import exact_logb
        assert exact_logb(ctx.format()) is None

    # ------------------------------------------------------------------
    # 2 ** n

    def test_exp2_is_a_power_of_two(self):
        """``prec`` is 1 however wide the exponent range — that is the whole
        value of knowing the base."""
        from fpy2.analysis.format_infer.analysis import exact_exp2
        arg = AbstractFormat(8, 0, fp.RealFloat.from_int(127),
                             neg_bound=fp.RealFloat.from_int(-149))
        claim = exact_exp2(arg.format())
        assert claim is not None
        assert claim.prec == 1
        assert claim.exp == -149
        assert claim.pos_bound == fp.RealFloat(exp=127, c=1)
        assert claim.neg_bound == fp.RealFloat.from_int(0), 'never negative'

    def test_exp2_declines_a_non_integer_exponent(self):
        """``2 ** 0.5`` is irrational, so no format states it.  A format whose
        finest digit is below position zero represents such an exponent."""
        from fpy2.analysis.format_infer.analysis import exact_exp2
        half = AbstractFormat(4, -1, fp.RealFloat.from_int(4),
                              neg_bound=fp.RealFloat.from_int(-4))
        assert exact_exp2(half.format()) is None
        assert exact_exp2(fp.FP32.format()) is None

    def test_exp2_declines_an_unbounded_exponent(self):
        from fpy2.analysis.format_infer.analysis import exact_exp2
        assert exact_exp2(fp.INTEGER.format()) is None

    # ------------------------------------------------------------------
    # in a program

    def test_pow_of_two_in_a_program(self):
        """``2 ** n`` is the spelling `rescale_fixed` emits; only base two is
        recognised, since a general power is irrational."""
        from fpy2.transform import Monomorphize
        from fpy2.types import RealType

        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            with fp.REAL:
                e = fp.logb(x)
                s = 2 ** e
            return s

        info = FormatInfer.analyze(
            Monomorphize.apply(f.ast, None, [RealType(fp.FP32)]))
        s_bounds = [b for d, b in info.by_def.items() if d.name.base == 's']
        assert s_bounds and REAL_FORMAT not in s_bounds
        af = AbstractFormat.from_format(s_bounds[0])
        assert af.prec == 1, 'a power of two needs one significand bit'

    def test_a_general_power_is_declined(self):
        """Base three has no exact format, so the scope's answer stands."""
        from fpy2.transform import Monomorphize
        from fpy2.types import RealType

        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            with fp.REAL:
                e = fp.logb(x)
                s = 3 ** e
            return s

        info = FormatInfer.analyze(
            Monomorphize.apply(f.ast, None, [RealType(fp.FP32)]))
        s_bounds = [b for d, b in info.by_def.items() if d.name.base == 's']
        assert REAL_FORMAT in s_bounds


class TestSelectTightens:
    """``min``/``max`` select *and* order.  The join records the first; without
    the second a clamp against a constant bounds nothing."""

    @staticmethod
    def _bound_of(expr_src, src=None):
        from fpy2.transform import Monomorphize
        from fpy2.types import RealType
        src = src or fp.FP64
        info = FormatInfer.analyze(
            Monomorphize.apply(expr_src.ast, None, [RealType(src)]))
        return {
            d.name.base: b for d, b in info.by_def.items()
            if isinstance(b, Format) and b is not REAL_FORMAT
        }

    def test_clamp_against_a_constant(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            with fp.REAL:
                e = fp.logb(x)
                hi = min(e, 5)
                lo = max(e, -24)
                both = min(max(e, -24), 5)
            return both

        got = self._bound_of(f)
        for name, lo, hi in (('hi', -1074, 5), ('lo', -24, 1023), ('both', -24, 5)):
            af = AbstractFormat.from_format(got[name])
            assert int(af.neg_bound) == lo, f'{name} lower bound'
            assert int(af.pos_bound) == hi, f'{name} upper bound'

    def test_selection_still_covers_both_operands(self):
        """The result is one of the operands, so it has to represent every
        value either could take -- only the *bounds* tighten.

        Checked as containment rather than as ``prec >= max(prec)``: the join
        reads a fixed-point shape's effective precision, so it can cover both
        operands with fewer digits than either nominally has.
        """
        from fpy2.analysis.format_infer.analysis import exact_select
        a = AbstractFormat(4, -2, fp.RealFloat.from_int(8),
                           neg_bound=fp.RealFloat.from_int(-8))
        b = AbstractFormat(9, 0, fp.RealFloat.from_int(3),
                           neg_bound=fp.RealFloat.from_int(0))
        for is_min in (True, False):
            got = exact_select([a.format(), b.format()], is_min=is_min)
            assert got is not None
            assert got.exp <= min(a.exp, b.exp)
            # every value of either operand, inside the tightened bounds
            for operand in (a, b):
                clipped = operand & AbstractFormat(
                    got.prec, got.exp, got.pos_bound, neg_bound=got.neg_bound,
                )
                assert clipped.contained_in(got), (operand, got)
        assert exact_select([a.format(), b.format()], is_min=True).pos_bound \
            == fp.RealFloat.from_int(3)
        assert exact_select([a.format(), b.format()], is_min=False).neg_bound \
            == fp.RealFloat.from_int(0)


class TestMagnitudeRefinement:
    """``abs(x)`` compared against a literal says more than ``x`` does.

    An upper bound holds on both sides at once, and a lower bound -- which no
    bound in this domain can state -- still pins the finest digit ``x`` carries,
    the same fact `logb(x) >= k` gives.
    """

    @staticmethod
    def _defs(func, src=fp.FP32):
        from fpy2.transform import Monomorphize
        info = FormatInfer.analyze(
            Monomorphize.apply(func.ast, None, [RealType(src)]))
        return {d.name.base: b for d, b in info.by_def.items()}

    @staticmethod
    def _af(bound) -> AbstractFormat:
        return AbstractFormat.from_format(bound)

    def test_an_upper_test_bounds_both_sides(self):
        """What ``x < c`` cannot do: it leaves the negative side at the
        operand's own bound."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if abs(x) < 64:
                with fp.REAL:
                    y = x * 1
            else:
                y = 0
            return y

        af = self._af(self._defs(f)['y'])
        # strict, so a step short on `x`'s grid
        assert float(af.pos_bound) == 64 - 2 ** -18
        assert float(af.neg_bound) == -(64 - 2 ** -18)

    def test_a_lower_test_pins_the_finest_digit(self):
        """``abs(x) >= 2 ** -14`` with 24 bits of precision leaves no digit
        below ``2 ** -37``."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if abs(x) < fp.rational(1, 16384):
                y = 0
            else:
                with fp.REAL:
                    y = x * 1
            return y

        assert self._af(self._defs(f)['y']).exp == -14 - 24 + 1

    def test_a_lower_test_bounds_logb(self):
        """``abs(x) >= 2 ** -14``, so ``logb(x) >= -14``, not ``x``'s finest
        digit; on the other arm, ``x``'s finest digit."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if abs(x) < fp.rational(1, 16384):
                e = fp.logb(x)
            else:
                d = fp.logb(x)
            return x

        defs = self._defs(f)
        assert float(self._af(defs['d']).neg_bound) == -14.0
        assert float(self._af(defs['e']).neg_bound) == -149.0

    def test_a_signed_test_bounds_logb(self):
        """``x >= 2 ** -14``, ``x <= -2 ** -14``, and the else arms of their
        converses, say as much of ``abs(x)``; ``x <= 2 ** -14`` nothing."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if x >= fp.rational(1, 16384):
                a = fp.logb(x)
            if x < fp.rational(1, 16384):
                pass
            else:
                b = fp.logb(x)
            if x <= fp.rational(-1, 16384):
                c = fp.logb(x)
            if x > fp.rational(-1, 16384):
                pass
            else:
                d = fp.logb(x)
            if x <= fp.rational(1, 16384):
                e = fp.logb(x)
            return x

        defs = self._defs(f)
        for v in 'abcd':
            assert float(self._af(defs[v]).neg_bound) == -14.0, v
        assert float(self._af(defs['e']).neg_bound) == -149.0

    def test_a_strict_test_stops_a_step_short(self):
        """``x < 1024`` with 24 bits leaves ``x <= 1024 - 2 ** -14``, the step
        below; ``x > -1024`` the same below zero; ``x <= 1024`` only 1024."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if x < 1024:
                with fp.REAL:
                    a = x * 1
            if x > -1024:
                with fp.REAL:
                    b = x * 1
            if x <= 1024:
                with fp.REAL:
                    c = x * 1
            return x

        defs = self._defs(f)
        assert float(self._af(defs['a']).pos_bound) == 1024 - 2 ** -14
        assert float(self._af(defs['b']).neg_bound) == -(1024 - 2 ** -14)
        assert float(self._af(defs['c']).pos_bound) == 1024

    def test_a_non_dyadic_literal_refines_nothing(self):
        """A rounded bound could be tighter than the truth."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if abs(x) < fp.rational(1, 3):
                with fp.REAL:
                    y = x * 1
            else:
                y = 0
            return y

        assert float(self._af(self._defs(f)['y']).pos_bound) == float(fp.FP32.maxval())


class TestBranchRefinement:
    """A comparison against a literal bounds the variable it tests, in the arm
    where the comparison holds.

    Only the direction that shrinks a bound *toward* zero is statable:
    ``pos_bound >= 0 >= neg_bound`` holds by convention, so ``x < 5`` narrows
    and ``x > 5`` -- which bounds ``x`` away from zero -- has nowhere to go.
    """

    @staticmethod
    def _defs(func, src=fp.FP64):
        from fpy2.transform import Monomorphize
        info = FormatInfer.analyze(
            Monomorphize.apply(func.ast, None, [RealType(src)]))
        return {d.name.base: b for d, b in info.by_def.items()}

    @staticmethod
    def _pos(bound) -> float:
        return float(AbstractFormat.from_format(bound).pos_bound)

    def test_the_failing_arm_of_an_upper_test_bounds_the_operand(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if x >= 65536:
                y = 0
            else:
                with fp.REAL:
                    y = x * 1
            return y

        y = self._defs(f)['y']
        # strict, so a step short on `x`'s grid
        assert self._pos(y) == 65536 - 2 ** -37
        # a NaN fails every ordering, so it reaches this arm too
        af = AbstractFormat.from_format(y)
        assert af.has_nan and af.has_pos_inf

    def test_a_two_sided_guard_compounds(self):
        """The `unfold_overflow` shape: both comparisons fail in the same arm."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if x >= 65536:
                y = 0
            elif x <= -65536:
                y = 0
            else:
                with fp.REAL:
                    y = x * 1
            return y

        af = AbstractFormat.from_format(self._defs(f)['y'])
        assert float(af.pos_bound) == 65536 - 2 ** -37
        assert float(af.neg_bound) == -(65536 - 2 ** -37)

    def test_a_named_condition_refines_as_its_definition(self):
        """`SimplifyIf` binds every condition to a name, so reading only a
        literal comparison would see nothing in its output."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            c = abs(x) < 65536
            if c:
                with fp.REAL:
                    y = x * 1
            else:
                y = 0
            return y

        af = AbstractFormat.from_format(self._defs(f)['y'])
        assert float(af.pos_bound) == 65536 - 2 ** -37
        assert float(af.neg_bound) == -(65536 - 2 ** -37)

    def test_a_named_condition_negates(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            c = x >= 65536
            if not c:
                with fp.REAL:
                    y = x * 1
            else:
                y = 0
            return y

        assert self._pos(self._defs(f)['y']) == 65536 - 2 ** -37

    def test_a_named_condition_does_not_refine_a_reassigned_operand(self):
        """The fact is about the `x` the condition read, not the one after."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            c = abs(x) < 65536
            with fp.REAL:
                x = x * 2 ** 20
            if c:
                with fp.REAL:
                    y = x * 1
            else:
                y = 0
            return y

        af = AbstractFormat.from_format(self._defs(f)['y'])
        assert af.pos_bound.as_rational() > 2 ** 1000

    def test_a_reassigned_condition_refines_by_the_reaching_definition(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            c = abs(x) < 65536
            c = x != 0
            if c:
                with fp.REAL:
                    y = x * 1
            else:
                y = 0
            return y

        assert self._pos(self._defs(f)['y']) > 1e300

    def test_the_refinement_does_not_escape_the_arm(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if x >= 65536:
                z = 0
            else:
                z = 1
            with fp.REAL:
                y = x * 1
            return y

        assert self._pos(self._defs(f)['y']) > 1e300

    def test_a_lower_test_states_nothing(self):
        """``x > 5`` bounds the operand away from zero, which this domain cannot
        express: writing 5 into ``neg_bound`` would claim the *most negative*
        value is +5, breaking `pos_bound >= 0 >= neg_bound`.  Both bounds have to
        come back untouched, so the check reads both."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if x > 5:
                with fp.REAL:
                    y = x * 1
            else:
                y = 0
            return y

        af = AbstractFormat.from_format(self._defs(f)['y'])
        assert float(af.pos_bound) > 1e300
        assert float(af.neg_bound) < -1e300

    @pytest.mark.parametrize('op, c, states', [
        (CompareOp.LT, 5, 'pos'), (CompareOp.GE, -5, 'neg'),
        # the away-from-zero direction: `pos_bound >= 0 >= neg_bound` leaves it
        # nowhere to go, so it must be declined rather than written to the
        # opposite bound
        (CompareOp.GT, 5, None), (CompareOp.LE, -5, None),
        # neither negation of these bounds a magnitude
        (CompareOp.NE, 5, None),
    ])
    def test_which_comparisons_state_a_bound(self, op, c, states):
        """The rule itself, since the analysis falls back to the unrefined bound
        wherever a constraint fails to materialize -- which would hide a wrong
        one behind an exception rather than a wrong answer."""
        cons = _magnitude_constraint(op, Fraction(c))
        if states is None:
            assert cons is None
            return
        assert cons is not None
        pinned = cons.pos_bound if states == 'pos' else cons.neg_bound
        free = cons.neg_bound if states == 'pos' else cons.pos_bound
        assert float(pinned) == float(c)
        assert isinstance(free, float)      # this domain's spelling of unbounded

    def test_a_non_dyadic_literal_stops_on_the_operands_grid(self):
        """``x < 1/3`` cannot be stated exactly, but `x` is on a grid, and the
        step below ``1/3`` on it is exact."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            if x >= fp.rational(1, 3):
                y = 0
            else:
                with fp.REAL:
                    y = x * 1
            return y

        below = fp.IEEEContext(11, 64, fp.RM.RTN).round(Fraction(1, 3))
        assert self._pos(self._defs(f)['y']) == float(below)

    def test_a_lower_bound_on_logb_raises_the_operands_finest_digit(self):
        """The backward rule.  ``logb(x) >= -14`` gives ``|x| >= 2 ** -14``, and
        a value that large with 53 significant bits has no digit below
        ``-14 - 52``.  A bound alone cannot reach this: `FP64`'s digit stays at
        ``2 ** -1074`` however tightly its magnitude is bounded above."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            with fp.REAL:
                e = fp.logb(x)
            if e < -14:
                y = 0
            else:
                with fp.REAL:
                    y = x * 1
            return y

        assert AbstractFormat.from_format(self._defs(f)['y']).exp == -66

    def test_an_upper_bound_on_logb_moves_nothing(self):
        """``logb(x) <= -14`` says `x` is *small*, and the rule only runs on the
        direction that says it is large.  Using it here would claim a finest
        digit of ``-66`` for values that go all the way down to ``2 ** -1074``."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real) -> fp.Real:
            with fp.REAL:
                e = fp.logb(x)
            if e > -14:
                y = 0
            else:
                with fp.REAL:
                    y = x * 1
            return y

        assert AbstractFormat.from_format(self._defs(f)['y']).exp == -1074

    def test_the_backward_rule_needs_the_defining_logb(self):
        """It runs backwards from `logb`, not from any variable that happens to
        be compared -- so a bound on something else moves nothing."""
        @fp.fpy(ctx=fp.REAL)
        def f(x: fp.Real, k: fp.Real) -> fp.Real:
            if k < -14:
                y = 0
            else:
                with fp.REAL:
                    y = x * 1
            return y

        from fpy2.transform import Monomorphize
        info = FormatInfer.analyze(Monomorphize.apply(
            f.ast, None, [RealType(fp.FP64), RealType(fp.FP64)]))
        got = {d.name.base: b for d, b in info.by_def.items()}
        assert AbstractFormat.from_format(got['y']).exp == -1074

    def test_an_fp64_source_now_has_storage(self):
        """Gap 1: both facts together, end to end.  Neither alone suffices --
        the bound leaves the digit position at ``2 ** -1090``, and the position
        alone leaves the magnitude at ``2 ** 2108``."""
        import fpy2.strategies as strat
        from fpy2.backend.cpp import CppCompiler

        @fp.fpy(ctx=fp.REAL)
        def q(x: fp.Real) -> fp.Real:
            with fp.FP16:
                y = fp.round(x)
            return y

        ref = strat.monomorphize(q, args=[RealType(fp.FP64)])
        low = strat.rescale_fixed(strat.float_to_fixed(
            strat.unfold_overflow(ref)))
        assert CppCompiler().compile(low)

    def test_it_tightens_the_lowered_scale_in(self):
        """The payoff: on an `FP64` source the scale-in was inferred at `2**2108`
        against a true `[2**10, 2**11)`; the bound check brings it inside
        what `F64` holds."""
        import fpy2.strategies as strat

        @fp.fpy(ctx=fp.REAL)
        def q(x: fp.Real) -> fp.Real:
            with fp.FP16:
                y = fp.round(x)
            return y

        ref = strat.monomorphize(q, args=[RealType(fp.FP64)])
        low = strat.rescale_fixed(strat.float_to_fixed(
            strat.unfold_overflow(ref)))
        info = FormatInfer.analyze(low.ast)
        scale_in = next(b for d, b in info.by_def.items() if str(d.name) == 't7')
        assert self._pos(scale_in) < 2.0 ** 64


class TestZeroOnlyIntersection:
    """An intersection can leave nothing but zero, and no `Format` says that.

    Every format represents *some* non-zero value, so the shape has no concrete
    counterpart -- `MPBFixedFormat` refuses a bound finer than its finest digit
    outright, which used to surface as a `ValueError` out of the analysis.  A
    `SetFormat` says it exactly.

    It arises from a branch a value never reaches: the `FP16` lowering's
    subnormal arm scales by ``2 ** 24`` under a context bounded at ``1024``, and
    for an integer-valued operand ``logb(x) < -14`` means ``x == 0``, which the
    zero branch has already taken.
    """

    @staticmethod
    def _lower(src):
        import fpy2.strategies as strat

        @fp.fpy(ctx=fp.REAL)
        def q(x: fp.Real) -> fp.Real:
            with fp.FP16:
                y = fp.round(x)
            return y

        return strat.rescale_fixed(strat.float_to_fixed(strat.unfold_overflow(
            strat.unfold_special(strat.monomorphize(q, args=[RealType(src)])))))

    def test_the_empty_overlap_reports_only_zero(self):
        info = FormatInfer.analyze(self._lower(fp.SINT32).ast)
        zeros = [b for b in info.by_def.values()
                 if isinstance(b, SetFormat) and b.values
                 and all(v == 0 or v is NEG_ZERO for v in b.values)]
        assert zeros, 'the unreachable branch should report only zero'

    @pytest.mark.parametrize(
        'src',
        [fp.SINT16, fp.SINT32, fp.UINT8],
        ids=['sint16', 'sint32', 'uint8'],
    )
    def test_an_integer_source_compiles(self, src):
        """An unsigned source used to stop here too: the scale-out's overlap
        cannot be materialized inside an unsigned scope, and the fall-back was
        the scope format -- `REAL`, so top.  `logb` reads a range off a
        one-signed format now, which leaves nothing unconstrained."""
        from fpy2.backend.cpp import CppCompiler

        info = FormatInfer.analyze(self._lower(src).ast)
        assert not any(b is REAL_FORMAT for b in info.by_def.values())
        assert CppCompiler().compile(self._lower(src))

    @pytest.mark.parametrize('src', [fp.SINT16, fp.SINT32], ids=['sint16', 'sint32'])
    def test_a_signed_integer_source_is_bit_exact(self, src):
        """Compiling is not the property; agreeing is."""
        import fpy2.strategies as strat

        def same(a, b):
            if a.isnan or b.isnan:
                return a.isnan and b.isnan
            if a.isinf or b.isinf:
                return a.isinf and b.isinf and a.s == b.s
            return a.as_rational() == b.as_rational() and a.s == b.s

        @fp.fpy(ctx=fp.REAL)
        def q(x: fp.Real) -> fp.Real:
            with fp.FP16:
                y = fp.round(x)
            return y

        ref = strat.monomorphize(q, args=[RealType(src)])
        low = self._lower(src)
        for x in (0, 1, 2, 3, -1, -3, 1023, 1024, 1025, 2049, 2051,
                  32767, -32768):
            assert same(low(x), ref(x)), x

    def test_format_itself_states_the_zero(self):
        """`format()` clamps a bound short of the finest digit to zero, which is
        exact."""
        af = AbstractFormat(float('inf'), 24, fp.RealFloat(exp=0, c=1024),
                            neg_bound=fp.RealFloat(s=True, exp=0, c=1024))
        fmt = af.format()
        assert fmt.representable_in(fp.Float(0))
        assert not fmt.representable_in(
            fp.Float(x=fp.RealFloat(exp=24, c=1), ctx=fp.FP64))

    def test_a_bound_off_the_grid_reduces_to_its_own_maximum(self):
        """A different shape: the bound is above the finest digit but not one of
        the values, so clamping to zero would drop everything it holds.

        `exp` and the bounds are independent, and a meet takes the coarser grid
        with the tighter bound -- `A(inf, 4, +127, -128)` is a multiple of 16
        bounded by 127.  The bound reduces to the largest such multiple, 112,
        which is exact: it used to raise instead.  See
        `test_format_roundtrip.py`.
        """
        af = AbstractFormat(float('inf'), 4, fp.RealFloat(exp=0, c=127),
                            neg_bound=fp.RealFloat(s=True, exp=0, c=128))
        fmt = af.format()
        holds = lambda v: fmt.representable_in(
            fp.Float(0) if v == 0
            else fp.Float(x=fp.RealFloat.from_int(v), ctx=fp.FP64))
        assert holds(0) and holds(112) and holds(-128)
        assert not holds(127)    # not a multiple of 16
        assert not holds(128)    # a multiple of 16, but past the bound


def _fmt_of(analysis, text: str):
    """The inferred format of the one expression printing as *text*."""
    for e, fmt in analysis.by_expr.items():
        if e.format() == text:
            return fmt
    raise AssertionError(f'no expression prints as {text!r}')


class TestMulByZeroNarrowsToTheOperand:
    """`0 * x` names only the results *x* can actually produce."""

    def test_an_unsigned_operand_keeps_the_exact_zero(self):
        """No negative value, no NaN, no infinity -- so the product is `{0}`,
        and a `{+0, -0}` guess would not even fit an unsigned format."""
        u8 = FixedContext(False, 0, 8)

        @fp.fpy(ctx=u8)
        def f(x):
            return x * 0

        g = monomorphize(f, args=[fp.types.RealType(u8)])
        fmt = _fmt_of(FormatInfer.analyze(g.ast), '(x * 0)')
        assert fmt == SetFormat(frozenset((Fraction(0),)))

    def test_a_float_operand_keeps_all_three(self):
        @fp.fpy(ctx=fp.REAL)
        def f(x):
            return x * 0

        g = monomorphize(f, args=[fp.types.RealType(fp.FP32)])
        fmt = _fmt_of(FormatInfer.analyze(g.ast), '(x * 0)')
        assert fmt == SetFormat(frozenset((Fraction(0), NEG_ZERO, Special.NAN)))


class TestMinMaxOverKnownValues:
    """`min`/`max` return one operand, but *which* is decided by the order --
    so over known values the result is the pointwise selection, not the union
    the join gives."""

    def test_a_clamp_against_a_constant_is_exact(self):
        @fp.fpy(ctx=fp.REAL)
        def g(xs):
            n = len(xs)
            return min(n, 4), max(n, 4)

        g = monomorphize(g, args=[fp.types.ListType(fp.types.RealType(fp.FP16), 8)])
        fi = FormatInfer.analyze(g.ast)
        assert _fmt_of(fi, 'min(n, 4)') == SetFormat(frozenset((Fraction(4),)))
        assert _fmt_of(fi, 'max(n, 4)') == SetFormat(frozenset((Fraction(8),)))

    def test_it_bounds_a_loop_variable_and_its_clamp(self):
        """`L` exact makes `range(0, k, L)` concrete, which bounds `i`, which
        bounds the clamp -- the chain that leaves a slice length unknown."""
        @fp.fpy(ctx=fp.REAL)
        def g(xs):
            k = len(xs)
            L = min(k, 4)
            acc = 0
            for i in range(0, k, L):
                hi = min(i + L, k)
                acc = acc + hi
            return acc

        g = monomorphize(g, args=[fp.types.ListType(fp.types.RealType(fp.FP16), 8)])
        fi = FormatInfer.analyze(g.ast)
        seen = {str(d.name): v for d, v in fi.by_def.items()}
        assert seen['L'] == SetFormat(frozenset((Fraction(4),)))
        assert seen['hi'] == SetFormat(frozenset((Fraction(4), Fraction(8))))

    def test_a_tied_zero_admits_both_signs(self):
        """The interpreter breaks the `min(+0.0, -0.0)` tie by sign only when
        both operands are floats -- a literal arrives as a `Fraction` and the
        `-0.0` survives -- so a format that claimed the IEEE answer would drop
        a value the program produces."""
        from fpy2.analysis.format_infer.analysis import _set_pick
        pos, neg = Fraction(0), NEG_ZERO
        both = frozenset((pos, neg))
        for least in (True, False):
            assert _set_pick(pos, neg, least=least) == both
            assert _set_pick(neg, pos, least=least) == both

    def test_a_nan_propagates(self):
        """Unlike IEEE-754 `minNum`, which returns the non-NaN operand."""
        from fpy2.analysis.format_infer.analysis import _set_pick
        nan = frozenset((Special.NAN,))
        assert _set_pick(Special.NAN, Fraction(1), least=True) == nan
        assert _set_pick(Fraction(1), Special.NAN, least=True) == nan
        assert _set_pick(Special.NAN, Fraction(1), least=False) == nan

    def test_infinities_order_as_extremes(self):
        from fpy2.analysis.format_infer.analysis import _set_pick
        one = frozenset((Fraction(1),))
        assert _set_pick(Special.POS_INF, Fraction(1), least=True) == one
        assert _set_pick(Special.NEG_INF, Fraction(1), least=True) \
            == frozenset((Special.NEG_INF,))
        assert _set_pick(Special.POS_INF, Fraction(1), least=False) \
            == frozenset((Special.POS_INF,))

    def test_a_signed_zero_the_interpreter_keeps_is_not_dropped(self):
        """The regression this guards: `x * 0` can be `-0.0`, and `max` with a
        literal leaves it standing."""
        @fp.fpy(ctx=fp.REAL)
        def g(x: fp.Real):
            z = x * 0
            return max(z, 0.0)

        g = monomorphize(g, args=[fp.types.RealType(fp.FP32)])
        fi = FormatInfer.analyze(g.ast)
        fmt = _fmt_of(fi, 'max(z, 0)')
        assert isinstance(fmt, SetFormat) and NEG_ZERO in fmt.values


class TestAnOpenParameterStaysTrivial:
    """Digit bounds that leave one parameter open still bound the others: the
    open one is trivial (an infinite magnitude, an unbounded quantum), as in
    A(prec, l, 2^(m+1), S) with m unbounded (§4.3)."""

    def test_a_self_anchored_rounding_keeps_its_precision(self):

        @fp.fpy(ctx=fp.REAL)
        def f(x):
            with fp.MPFixedContext(fp.logb(x) - 12, fp.RM.RTN):
                r = fp.round(x)
            return r

        g = monomorphize(f, args=[RealType(fp.REAL)])
        # `x` is unbounded, so the result's magnitude and quantum are too
        assert _fmt_of(FormatInfer.analyze(g.ast), 'fp.round(x)') == REAL_FORMAT
        fmt = _fmt_of(FormatInfer.analyze(g.ast, use_digit_bounds=True), 'fp.round(x)')
        af = AbstractFormat.from_format(fmt)
        assert (af.prec, af.exp, af.bound) == (13, -math.inf, math.inf)


class TestPartialFramesBoundAFilledList:
    """A loop that fills only part of a list still bounds it: an element no
    write reaches is uninitialized, so no bound has to cover it."""

    def test_a_concatenation_carries_its_operands_reach(self):
        """`zs` holds `xs` twice, so a rounding ten binades below the widest
        element leaves ten digits.  The sum keeps its reach, eight times the
        largest term, but not its digits: the relation runs through a copy of
        a copy, which the store does not make."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            k = max([fp.logb(x) for x in xs])
            n = len(xs)
            zs = fp.empty(n + n)
            for i in range(n):
                zs[i] = xs[i]
            for i in range(n):
                zs[n + i] = xs[i]
            with fp.MPFixedContext(k - 10, fp.RM.RTZ):
                ts = [fp.round(z) for z in zs]
            return sum(ts)

        g = monomorphize(f, args=[ListType(RealType(fp.FP16), 4)])
        fmt = _fmt_of(FormatInfer.analyze(g.ast, use_digit_bounds=True), 'sum(ts)')
        af = AbstractFormat.from_format(fmt)
        assert (af.exp, float(af.pos_bound)) == (-24, 8 * 65472)


class TestAZeroGuardDischargesABranch:
    """A branch guarded by `x == 0` is reached only where `x` is zero, and a
    zero's `logb` is below every bound -- so the other arm is what relates a
    rounding position back to the value being rounded."""

    def test_an_exponent_behind_a_zero_test_still_anchors(self):
        """`e` is `logb(c)` wherever `c` has one, so rounding ten binades
        below it leaves ten digits.  Taking `-200` as the lesser disjunct instead would
        put the grid 200 binades down and say nothing."""

        @fp.fpy(ctx=fp.REAL)
        def f(c):
            if c == 0:
                e = -200
            else:
                e = fp.logb(c)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                return fp.round(c)

        g = monomorphize(f, args=[RealType(fp.FP16)])
        fmt = _fmt_of(FormatInfer.analyze(g.ast, use_digit_bounds=True), 'fp.round(c)')
        assert fmt.pmax == 11

    def test_the_sentinel_stands_when_another_value_is_rounded(self):
        """The same shape, rounding a value the guard says nothing about.

        Reading `logb(c)` in the sibling arm floors `L(c)` at `c`'s minimum
        exponent *on every path*, this one included -- where `c` is zero and
        has no exponent at all.  Offering that floor as the merge's lesser disjunct
        would size the round for `expmin(c) - 1` instead of for the `-20` the
        arm carries, and `z` needs every one of the 40 digits between `-25`
        and its own top binade.  Sized for 22, the emitted C++ rounds
        `65535.999999940395` to `65536`.
        """
        small = fp.IEEEContext(2, 4)        # expmin -1
        wide = fp.IEEEContext(5, 58)        # emax 15, 53 bits

        @fp.fpy(ctx=fp.REAL)
        def f(c, z):
            if c == 0:
                e = -20
            else:
                e = fp.logb(c)
            with fp.MPFixedContext(e - 5, fp.RM.RTZ):
                return fp.round(z)

        g = monomorphize(f, args=[RealType(small), RealType(wide)])
        fmt = _fmt_of(FormatInfer.analyze(g.ast, use_digit_bounds=True), 'fp.round(z)')
        assert AbstractFormat.from_format(fmt).effective_prec() == 40


class TestAZeroGuardNoPathNames:
    """`all(...) or scale == 0` zeroes `sum(xs) * scale` on both paths, though
    neither disjunct names it -- one annihilation step from either."""

    def test_a_guard_reached_two_ways_still_anchors(self):
        """The store satisfies a disjunction *once*, so a term only one path
        zeroes lets it drive the merge down while the value the bound is about
        stays high.  What is usable is the term every path zeroes."""

        @fp.fpy(ctx=fp.REAL)
        def f(xs, scale, c):
            t = sum(xs) * scale
            if all([x == 0 for x in xs]) or scale == 0:
                e = -200
            else:
                e = fp.logb(scale)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                return fp.round(t) + fp.round(c)

        g = monomorphize(f, args=[ListType(RealType(fp.FP16), 4),
                                  RealType(fp.FP16), RealType(fp.FP16)])
        fmt = _fmt_of(FormatInfer.analyze(g.ast, use_digit_bounds=True), 'fp.round(t)')
        assert fmt.pmax == 28


class TestALogbOfZeroHasNoFloor:
    """`logb(0)` is `-inf`, so `x`'s least exponent bounds `logb(x)` only where
    `x` is non-zero -- and a program may read `logb(0)` and go on."""

    TINY = fp.FP32.round(2 ** -149)

    @staticmethod
    def _holds(f, arg_types, args) -> bool:
        """Does each inferred format of *f*'s `fp.round(y)` hold *f*(*args*)?"""
        g = monomorphize(f, args=arg_types)
        info = FormatInfer.analyze(g.ast, use_digit_bounds=True)
        fmts = [b for e, b in info.by_expr.items() if e.format() == 'fp.round(y)']
        assert fmts
        return all(b.representable_in(f(*args)) for b in fmts)

    def test_selection_passes_over_an_infinity(self):
        """At `x = 0` the `max` is `-1000`, below every exponent `x` has, and
        the `min` is `1000`, above every one."""

        @fp.fpy(ctx=fp.REAL)
        def lo(x):
            return max(fp.logb(x), -1000)

        @fp.fpy(ctx=fp.REAL)
        def hi(x):
            return min(-fp.logb(x), 1000)

        zero = fp.FP16.round(0)
        for f, src in ((lo, 'max(fp.logb(x), -1000)'), (hi, 'min(-fp.logb(x), 1000)')):
            g = monomorphize(f, args=[RealType(fp.FP16)])
            fmt = _fmt_of(FormatInfer.analyze(g.ast), src)
            assert fmt.representable_in(f(zero)), src

    def test_a_position_through_that_max_keeps_its_grid(self):
        """Directly, and through a `min`, whose finite range bounds it only
        where `x` is non-zero."""

        @fp.fpy(ctx=fp.REAL)
        def direct(x, y):
            e = max(fp.logb(x), -1000)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                return fp.round(y)

        @fp.fpy(ctx=fp.REAL)
        def through_min(x, y):
            e = max(min(fp.logb(x), 5), -1000)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                return fp.round(y)

        types = [RealType(fp.FP16), RealType(fp.FP32)]
        for f in (direct, through_min):
            assert self._holds(f, types, [fp.FP16.round(0), self.TINY]), f.name

    def test_a_failed_and_proves_neither_operand_non_zero(self):
        """`t` is `a == 0 and b == 0` as lowering leaves it, a phi: false at
        `a = 5, b = 0`."""

        @fp.fpy(ctx=fp.REAL)
        def f(a, b, y):
            t = a == 0
            if t:
                t = b == 0
            e = 0 if t else max(fp.logb(b), -1000)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                return fp.round(y)

        h = fp.FP16
        types = [RealType(h), RealType(h), RealType(fp.FP32)]
        assert self._holds(f, types, [h.round(5), h.round(0), self.TINY])

    def test_one_element_says_nothing_of_another(self):
        """`xs[i]` and `x` share `xs`'s summary, and at `xs = [1, 0]` one is
        non-zero where the other is not -- whether a failed test or a `with`
        says so."""

        @fp.fpy(ctx=fp.REAL)
        def tested(xs, y):
            acc = 3
            for i in range(len(xs)):
                for x in xs:
                    e = 0 if xs[i] == 0 else max(fp.logb(x), -1000)
                    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                        r = fp.round(y)
                    if e < -500:
                        acc = r
            return acc

        @fp.fpy(ctx=fp.REAL)
        def rounded(xs, y):
            acc = y
            for i in range(len(xs)):
                if i == 0:
                    with fp.MPFixedContext(fp.logb(xs[i]) - 10, fp.RM.RTZ):
                        z = fp.round(xs[i])
                    for x in xs:
                        e = max(fp.logb(x), -1000)
                        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                            acc = fp.round(y)
            return acc

        xs = [fp.FP16.round(1), fp.FP16.round(0)]
        types = [ListType(RealType(fp.FP16), 2), RealType(fp.FP32)]
        for f in (tested, rounded):
            assert self._holds(f, types, [xs, self.TINY]), f.name

    def test_a_zero_sentinel_below_the_floor_still_anchors(self):
        """T-FDPA's alignment, in which a zero reads as exponent `e_zero`.  A
        zero has no digits to place, so the sum is as wide at any `e_zero` --
        not only down to FP16's floor, `-24`, less one."""
        e_zero = -26

        @fp.fpy(ctx=fp.REAL)
        def f(a, c):
            e_a = e_zero if a == 0 else max(fp.logb(a), -14)
            e_c = e_zero if c == 0 else max(fp.logb(c), -14)
            with fp.MPFixedContext(max(e_a, e_c) - 12, fp.RM.RTZ):
                ta = fp.round(a)
                tc = fp.round(c)
            return ta + tc

        g = monomorphize(f, args=[RealType(fp.FP16), RealType(fp.FP16)])
        fmt = _fmt_of(FormatInfer.analyze(g.ast, use_digit_bounds=True), '(ta + tc)')
        assert fmt.pmax == 14


class TestFinitenessSentinel:
    """`exponent0` reads a non-finite exponent as `-1`; a merge keeps it
    wherever it is reached."""

    def test_the_sentinel_path_is_in_the_bound(self):
        """At `x = inf` the position is `-1 - 10`, and `c` keeps digits to
        `2 ** -10`.  A merge that forgot the sentinel would take `r >= 5` and
        put `t` on a `2 ** -4` grid, which does not hold `341 / 1024`."""
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def f(x, c):
            if not fp.isfinite(x):
                r = -1
            else:
                r = max(fp.logb(x), 5)
            with fp.MPFixedContext(r - 10, fp.RM.RTZ):
                t = fp.round(c)
            return t

        ast = Monomorphize.apply(
            f.ast, fp.REAL, [RealType(fp.FP16), RealType(fp.FP32)])
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        bound = next(b for d, b in info.by_def.items() if str(d.name) == 't')
        v = f(fp.Float(isinf=True), fp.FP32.round(1 / 3))
        assert v == fp.Float.from_float(341 / 1024)
        assert bound.representable_in(v)

    def test_the_sentinel_path_is_in_the_bound_across_a_call(self):
        """The same, with the sentinel returned by a callee."""
        from fpy2.transform import Monomorphize

        @fp.fpy(ctx=fp.REAL)
        def exp0(x):
            if not fp.isfinite(x):
                return -1
            return max(fp.logb(x), 5)

        @fp.fpy(ctx=fp.REAL)
        def f(x, c):
            r = exp0(x)
            with fp.MPFixedContext(r - 10, fp.RM.RTZ):
                t = fp.round(c)
            return t

        ast = Monomorphize.apply(
            f.ast, fp.REAL, [RealType(fp.FP16), RealType(fp.FP32)])
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        bound = next(b for d, b in info.by_def.items() if str(d.name) == 't')
        v = f(fp.Float(isinf=True), fp.FP32.round(1 / 3))
        assert v == fp.Float.from_float(341 / 1024)
        assert bound.representable_in(v)

    def test_not_where_the_check_does_not_reach(self):
        """Without a finiteness check around the sum, nothing says the
        sentinel arm was not taken, so the merge stays a merge."""
        @fp.fpy(ctx=fp.REAL)
        def f(A, B):
            a0 = A[0]
            b0 = B[0]
            p0 = a0 * b0
            p2 = A[2] * B[2]
            if not fp.isfinite(a0):
                r1 = -1
            else:
                r1 = max(fp.logb(a0), -15)
            if not fp.isfinite(b0):
                r2 = -1
            else:
                r2 = max(fp.logb(b0), -15)
            e0 = (-35 if p0 == 0 else r1 + r2)
            e2 = (-35 if p2 == 0 else
                  max(fp.logb(A[2]), -15) + max(fp.logb(B[2]), -15))
            e = max([e0, e2])
            with fp.MPFixedContext(e - 25, fp.RM.RTZ):
                t0 = fp.round(p0)
                t1 = fp.round(p2)
            ts = [t0, t1]
            return sum(ts)

        L = ListType(RealType(fp.S1E5M2), 4)
        assert TestAlignedSumPrecision._sum_bounds(f, [L, L])['ts'] > 27

    @staticmethod
    def _holds(f, arg_types, args, name: str) -> None:
        """Every bound on *name* holds *f(*args)*."""
        from fpy2.transform import Monomorphize
        ast = Monomorphize.apply(f.ast, fp.REAL, arg_types)
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        v = f(*args)
        for d, b in info.by_def.items():
            if str(d.name) == name and hasattr(b, 'representable_in'):
                assert b.representable_in(v), (d, b, v)

    _LOOP_TYPES = [ListType(RealType(fp.FP16), 2), RealType(fp.FP32)]
    _LOOP_ARGS = ([fp.Float(isinf=True), fp.Float.from_float(64.0)],
                  fp.FP32.round(1 / 3))

    def test_an_earlier_iterations_sentinel_is_kept(self):
        """In the second iteration `x` is finite, but `ys[0]` was rounded in
        the first, at the sentinel's position."""
        @fp.fpy(ctx=fp.REAL)
        def f(xs, c):
            ys = fp.empty(2)
            s = 0
            for i in range(2):
                x = xs[i]
                if not fp.isfinite(x):
                    r = -1
                else:
                    r = max(fp.logb(x), 5)
                with fp.MPFixedContext(r - 10, fp.RM.RTZ):
                    ys[i] = fp.round(c)
                if fp.isfinite(x):
                    s = ys[0] + ys[1]
            return s

        self._holds(f, self._LOOP_TYPES, self._LOOP_ARGS, 's')


@fp.fpy(ctx=fp.REAL)
def _cpp_exponent0(x, emin):
    if not fp.isfinite(x):
        return -1
    return max(fp.logb(x), emin)


@fp.fpy(ctx=fp.REAL)
def _cpp_exponent(x, emin):
    return max(fp.logb(x), emin)


@fp.fpy(ctx=fp.REAL)
def _cpp_fused_sum(xs, n):
    ts = fp.empty(4)
    for i in range(4):
        with fp.MPFixedContext(n, fp.RM.RTZ):
            ts[i] = fp.round(xs[i])
    return sum(ts)


def _cpp_block(exponent, *, checked: int = 4, check_first: bool = True):
    """A block dot product in the shape the C++ backend keeps: loops, a call
    per element, the check an early return, and the fused sum in a callee.
    *checked* is how many products the check covers."""
    @fp.fpy(ctx=fp.REAL)
    def checked_first(A, B):
        prods = fp.empty(4)
        for i in range(4):
            prods[i] = A[i] * B[i]
        es = fp.empty(4)
        for i in range(4):
            if prods[i] == 0:
                t = -35
            else:
                t = exponent(A[i], -15) + exponent(B[i], -15)
            es[i] = t
        e = max(es)
        m = fp.empty(checked)
        for i in range(checked):
            p = prods[i]
            m[i] = not fp.isfinite(p)
        if any(m):
            return 0
        return _cpp_fused_sum(prods, e - 25)

    @fp.fpy(ctx=fp.REAL)
    def checked_after(A, B):
        prods = fp.empty(4)
        for i in range(4):
            prods[i] = A[i] * B[i]
        es = fp.empty(4)
        for i in range(4):
            if prods[i] == 0:
                t = -35
            else:
                t = exponent(A[i], -15) + exponent(B[i], -15)
            es[i] = t
        e = max(es)
        m = fp.empty(checked)
        for i in range(checked):
            p = prods[i]
            m[i] = not fp.isfinite(p)
        s = _cpp_fused_sum(prods, e - 25)
        if any(m):
            return 0
        return s

    return checked_first if check_first else checked_after


def _cpp_block_inline(exponent, *, checked: int = 4):
    """:func:`_cpp_block` with the fused sum written in the caller."""
    @fp.fpy(ctx=fp.REAL)
    def f(A, B):
        prods = fp.empty(4)
        for i in range(4):
            prods[i] = A[i] * B[i]
        es = fp.empty(4)
        for i in range(4):
            if prods[i] == 0:
                t = -35
            else:
                t = exponent(A[i], -15) + exponent(B[i], -15)
            es[i] = t
        e = max(es)
        m = fp.empty(checked)
        for i in range(checked):
            p = prods[i]
            m[i] = not fp.isfinite(p)
        if any(m):
            return 0
        ts = fp.empty(4)
        for i in range(4):
            with fp.MPFixedContext(e - 25, fp.RM.RTZ):
                ts[i] = fp.round(prods[i])
        return sum(ts)
    return f


class TestTheCheckInCppShape:
    """C++ keeps `exponent0` a call and the fused sum a callee; a finite sum's
    summands are finite, so each aligns with or without the check."""

    _L = ListType(RealType(fp.S1E5M2), 4)

    @classmethod
    def _fused_prec(cls, f) -> int:
        """The widest fused-sum precision over its specializations, each
        analyzed with its caller's params."""
        from fpy2.ast.fpyast import Sum
        from fpy2.module import Module
        from fpy2.transform import ConstFold, FreeVarElim, Specialize

        mod = Module()
        mod.add(f, ctx=fp.REAL, arg_types=[cls._L, cls._L])
        # `checked` is a closure value, where a design's bounds are literals
        mod = mod.map(lambda f: f.with_ast(ConstFold.apply(FreeVarElim.apply(f.ast))))
        params: dict = {}
        out = Specialize.apply(mod, size_key=True, bound_params=params)
        out_precs = []
        for spec in out.functions():
            if spec.name.startswith('_cpp_fused_sum'):
                info = FormatInfer.analyze(
                    spec.ast, use_digit_bounds=True,
                    digit_bound_params=params.get(spec.name))
                out_precs += [AbstractFormat.from_format(b).prec
                              for e, b in info.by_expr.items() if isinstance(e, Sum)]
        return max(out_precs)

    def test_written_directly(self):
        assert self._fused_prec(_cpp_block(_cpp_exponent)) <= 28

    @pytest.mark.parametrize('kw', [{}, {'check_first': False}, {'checked': 3}],
                             ids=['check-first', 'check-after', 'check-misses-one'])
    def test_through_the_sentinel(self, kw):
        assert self._fused_prec(_cpp_block(_cpp_exponent0, **kw)) <= 28

    @classmethod
    def _inline_prec(cls, f) -> int:
        from fpy2.transform import ConstFold, FreeVarElim, Monomorphize
        ast = Monomorphize.apply(f.ast, fp.REAL, [cls._L, cls._L])
        ast = ConstFold.apply(FreeVarElim.apply(ast))
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
        from fpy2.ast.fpyast import Sum
        return next(AbstractFormat.from_format(b).prec
                    for e, b in info.by_expr.items() if isinstance(e, Sum))

    def test_inline_written_directly(self):
        assert self._inline_prec(_cpp_block_inline(_cpp_exponent)) <= 28

    @pytest.mark.parametrize('checked', [4, 3])
    def test_inline_through_the_sentinel(self, checked):
        """`exponent0`'s guarded return resolves."""
        assert self._inline_prec(_cpp_block_inline(_cpp_exponent0, checked=checked)) <= 28

    def test_also_where_one_call_is_unchecked(self):
        """Each call aligns, the unchecked one too: the sum it returns is
        finite only where its summands are."""
        @fp.fpy(ctx=fp.REAL)
        def f(A, B):
            prods = fp.empty(4)
            for i in range(4):
                prods[i] = A[i] * B[i]
            es = fp.empty(4)
            for i in range(4):
                if prods[i] == 0:
                    t = -35
                else:
                    t = _cpp_exponent0(A[i], -15) + _cpp_exponent0(B[i], -15)
                es[i] = t
            e = max(es)
            m = fp.empty(4)
            for i in range(4):
                p = prods[i]
                m[i] = not fp.isfinite(p)
            if not any(m):
                s = _cpp_fused_sum(prods, e - 25)
            else:
                s = _cpp_fused_sum(prods, e - 25)
            return s

        assert self._fused_prec(f) <= 28


class TestNegationOfZero:
    """`-(0)` is `-0.0` under `REAL`, even from a system with one zero."""

    @staticmethod
    def _neg(ctx):
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.SINT8:
                a = fp.round(x)
            with ctx:
                return -a

        info = FormatInfer.analyze(f.ast, use_digit_bounds=True)
        [neg] = [b for e, b in info.by_expr.items() if type(e).__name__ == 'Neg']
        return AbstractFormat.from_format(neg)

    def test_admitted_under_real(self):
        assert (-AbstractFormat.from_format(fp.SINT8.format())).has_neg_zero
        assert self._neg(fp.REAL).has_neg_zero

    def test_dropped_under_the_integers(self):
        neg = self._neg(fp.SINT8)
        assert not neg.has_neg_zero
        assert neg.exp == 0


def _range_bound(*bounds: int) -> FormatBound:
    """The inferred format of `range(*bounds)`, two or three arguments."""
    if len(bounds) == 2:
        a, b = bounds

        @fp.fpy
        def f() -> list[fp.Real]:
            return [0.0 for _ in range(a, b)]
    else:
        a, b, c = bounds

        @fp.fpy
        def f() -> list[fp.Real]:
            return [0.0 for _ in range(a, b, c)]
    info = FormatInfer.analyze(f.ast)
    (bound,) = [b for e, b in info.by_expr.items() if type(e).__name__.startswith('Range')]
    return bound


# -- formats against runs -------------------------------------------------


@fp.fpy(ctx=fp.REAL)
def _sum_of_one(xs):
    with fp.MPFixedContext(-1, fp.RM.RTZ):
        s = sum(xs)
    return s


_ONE_DIGIT = fp.MPBFloatContext(1, -20, fp.RealFloat(c=1, exp=4), fp.RM.RAZ)


@fp.fpy(ctx=fp.REAL)
def _sum_carrying(xs):
    ys = [fp.digits(1025, -10, 2) for x in xs]
    with _ONE_DIGIT:
        s = sum(ys)
    return s


@fp.fpy(ctx=fp.REAL)
def _scale(zs):
    for i in range(4):
        zs[i] = zs[i] * 1024
    return 0


@fp.fpy(ctx=fp.REAL)
def _callee_writes(xs):
    ys = [x * 1 for x in xs]
    t = _scale(ys)  # noqa: F841 -- the call's store is what is tested
    rs = fp.empty(4)
    for i in range(4):
        rs[i] = ys[i] + xs[i]
    return rs


@fp.fpy(ctx=fp.REAL)
def _iterate_written(xs):
    rs = fp.empty(4)
    k = 0
    for x in xs:
        xs[3] = x * 1024
        rs[k] = x * 2
        with fp.INTEGER:
            k = k + 1
    return rs


@fp.fpy(ctx=fp.REAL)
def _row_alias(xss):
    row = xss[0]
    row[1] = xss[1][0] * 1024
    return xss[0][1]


@fp.fpy(ctx=fp.REAL)
def _row_iterated(xss):
    for row in xss:
        row[1] = row[0] * 1024
    return xss[0][1]


@fp.fpy(ctx=fp.REAL)
def _row_shared(xs):
    a = [x for x in xs]
    xss = [a, a]
    a[1] = xs[0] * 1024
    return xss[0][1]


@fp.fpy(ctx=fp.REAL)
def _row_held(xss):
    r = xss[0]
    xss[0][1] = xss[1][0] * 1024
    return r[1]


@fp.fpy(ctx=fp.REAL)
def _same(xs):
    return xs


@fp.fpy(ctx=fp.REAL)
def _returned_alias(xs):
    r = _same(xs)
    r[1] = xs[0] * 1024
    return xs[1]


@fp.fpy(ctx=fp.REAL)
def _put(yss, xs):
    yss[0] = xs
    return 0


@fp.fpy(ctx=fp.REAL)
def _linked_by_call(yss, xs):
    t = _put(yss, xs)  # noqa: F841 -- the call's link is what is tested
    xs[1] = xs[0] * 1024
    return yss[0][1]


@fp.fpy(ctx=fp.REAL)
def _write_held(t):
    ys, k = t  # noqa: F841
    ys[1] = ys[0] * 1024
    return 0


@fp.fpy(ctx=fp.REAL)
def _callee_writes_in_tuple(xs):
    ys = [x * 1 for x in xs]
    w = _write_held((ys, 1))  # noqa: F841
    return ys[1]


@fp.fpy(ctx=fp.REAL)
def _keep_held(t):
    ys, k = t  # noqa: F841
    return ys


@fp.fpy(ctx=fp.REAL)
def _callee_keeps_from_tuple(xs):
    ys = [x * 1 for x in xs]
    r = _keep_held((ys, 1))
    r[1] = xs[0] * 1024
    return ys[1]


@fp.fpy(ctx=fp.REAL)
def _callee_writes_a_held_row(xss):
    row = xss[0]
    w = _row_iterated(xss)  # noqa: F841
    return row[1]


@fp.fpy(ctx=fp.REAL)
def _scale_last(zs):
    zs[3] = zs[0] * 1024
    return 0


@fp.fpy(ctx=fp.REAL)
def _comprehension_written(xs):
    ys = [x * 1 for x in xs]
    return [_scale_last(ys) + y for y in ys]


@fp.fpy(ctx=fp.REAL)
def _store_one_read_other(a, b):
    b[0] = b[1] * 1024
    return a[0]


@fp.fpy(ctx=fp.REAL)
def _same_list_twice(xs):
    ys = [x * 1 for x in xs]
    return _store_one_read_other(ys, ys)


@fp.fpy(ctx=fp.REAL)
def _same_row_twice(xss):
    return _store_one_read_other(xss[0], xss[0])


@fp.fpy(ctx=fp.REAL)
def _iterate_written_row(xss):
    rs = fp.empty(4)
    k = 0
    for x in xss[0]:
        xss[0][3] = x * 1024
        rs[k] = x * 2
        with fp.INTEGER:
            k = k + 1
    return rs


def _fp32s(n: int) -> list[ListType]:
    return [ListType(RealType(fp.FP32), n)]


def _fp32_rows(m: int, n: int) -> list[ListType]:
    return [ListType(ListType(RealType(fp.FP32), n), m)]


_BIG = fp.FP32.maxval()


_RUNS = [
    # the fold rounds only what it adds to the first element
    (_sum_of_one, _fp32s(1), [[fp.Float(c=1, exp=-10)]]),
    # each of the seven roundings away doubles the sum, overflowing past 16,
    # though the exact total, about 8, fits
    (_sum_carrying, _fp32s(8), [[_BIG] * 8]),
    # the callee's store reaches the caller's list
    (_callee_writes, _fp32s(4), [[_BIG] * 4]),
    # a loop over a list reads what its body stored into it
    (_iterate_written, _fp32s(4), [[_BIG] * 4]),
    # a store through one reference reaches every other reference to the list
    (_row_alias, _fp32_rows(2, 4), [[[_BIG] * 4] * 2]),
    (_row_iterated, _fp32_rows(2, 4), [[[_BIG] * 4] * 2]),
    (_row_shared, _fp32s(4), [[_BIG] * 4]),
    (_row_held, _fp32_rows(2, 4), [[[_BIG] * 4] * 2]),
    (_returned_alias, _fp32s(4), [[_BIG] * 4]),
    (_iterate_written_row, _fp32_rows(2, 4), [[[_BIG] * 4] * 2]),
    (_linked_by_call, [*_fp32_rows(2, 4), *_fp32s(4)], [[[_BIG] * 4] * 2, [_BIG] * 4]),
    # through a tuple, and into a row the caller holds
    (_callee_writes_in_tuple, _fp32s(4), [[_BIG] * 4]),
    (_callee_keeps_from_tuple, _fp32s(4), [[_BIG] * 4]),
    (_callee_writes_a_held_row, _fp32_rows(2, 4), [[[_BIG] * 4] * 2]),
    # a comprehension reads the live list, as a loop does
    (_comprehension_written, _fp32s(4), [[_BIG] * 4]),
    # a callee's parameters may name one list
    (_same_list_twice, _fp32s(4), [[_BIG] * 4]),
    (_same_row_twice, _fp32_rows(2, 4), [[[_BIG] * 4] * 2]),
]


@pytest.mark.parametrize('fn, arg_types, args', _RUNS, ids=[
    fn.name.lstrip('_').replace('_', '-') for fn, _, _ in _RUNS
])
@pytest.mark.parametrize('digit_bounds', [False, True], ids=['', 'digit-bounds'])
def test_the_returned_format_holds_a_run(fn, arg_types, args, digit_bounds):
    ast = monomorphize(fn, args=arg_types).ast
    (ret,) = [s.expr for s in ast.body.stmts if type(s).__name__ == 'ReturnStmt']
    fmt = FormatInfer.analyze(ast, use_digit_bounds=digit_bounds).by_expr[ret]
    v = fn(*args)
    for x in (v if isinstance(v, list) else [v]):
        assert (fmt.elt if isinstance(fmt, ListFormat) else fmt).representable_in(x), (fmt, x)


@fp.fpy
def _max_const_beside_counter(xs: list[fp.Real]):
    with fp.FP32:
        e = fp.logb(xs[0])
        i = 1
        while i < len(xs):
            e = max(e, 3)
            i += 1
    return e


@fp.fpy
def _max_logb_beside_counter(xs: list[fp.Real]):
    with fp.FP32:
        e = fp.logb(xs[0])
        i = 1
        while i < len(xs):
            e = max(e, fp.logb(xs[i]))
            i += 1
    return e


@fp.fpy
def _plus_zero(x: fp.Real, z: fp.Real):
    with fp.FP16:
        a = fp.round(x)
    with fp.REAL:
        s = a + z
    return s


@fp.fpy
def _plus_neg_zero(x: fp.Real):
    with fp.FP16:
        a = fp.round(x)
    z = -0.0
    with fp.REAL:
        s = a + z
    return s


@fp.fpy
def _plus_zeros(x: fp.Real, c: fp.Real):
    with fp.FP16:
        a = fp.round(x)
    if c > 0:
        z = 0
    else:
        z = -0.0
    with fp.REAL:
        s = a + z
    return s


@fp.fpy
def _plus_zero_or_nan(x: fp.Real, y: fp.Real):
    with fp.FP16:
        a = fp.round(x)
    with fp.FP32:
        z = 0 * y
    with fp.REAL:
        s = a + z
    return s


@fp.fpy
def _logb_of_zeros(c: fp.Real):
    if c > 0:
        z = 0
    else:
        z = -0.0
    with fp.FP32:
        k = fp.logb(z)
    return k


@fp.fpy
def _logb_of(z: fp.Real):
    with fp.FP32:
        k = fp.logb(z)
    return k


@fp.fpy
def _truncated_to_zero(x: fp.Real):
    with fp.FixedContext(True, 17, 8, fp.RM.RTZ):
        z = fp.round(x)
    return z


_ZEROS = RealType(fp.MPBFixedContext(-8, fp.RealFloat.from_int(0)))
"""A format holding only zeros."""


class TestAValueThatCanOnlyBeZero:
    """A value that can only be zero is the set of its zeros."""

    @staticmethod
    def _def(fn, args, name: str):
        """The format of the one assignment to *name*."""
        info = FormatInfer.analyze(monomorphize(fn, args=args).ast, use_digit_bounds=True)
        (fmt,) = [f for d, f in info.by_def.items() if isinstance(d, AssignDef) and d.name.base == name]
        return fmt

    @pytest.mark.parametrize('fn, args', [
        (_plus_neg_zero, [RealType(fp.FP32)]),
        (_plus_zeros, [RealType(fp.FP32), RealType(fp.FP32)]),
        (_plus_zero_or_nan, [RealType(fp.FP32), RealType(fp.FP32)]),
        (_plus_zero, [RealType(fp.FP32), _ZEROS]),
    ], ids=['-0', '+-0', '+-0-nan', 'zero-format'])
    def test_adding_it_gives_the_other_operand(self, fn, args) -> None:
        s, a = self._def(fn, args, 's'), self._def(fn, args, 'a')
        assert AbstractFormat.from_format(s) == AbstractFormat.from_format(a)

    @pytest.mark.parametrize('fn, args', [
        (_logb_of_zeros, [RealType(fp.FP32)]),
        (_logb_of, [_ZEROS]),
    ], ids=['set', 'format'])
    def test_its_logb_is_minus_infinity(self, fn, args) -> None:
        assert self._def(fn, args, 'k') == SetFormat.from_value(Special.NEG_INF)

    def test_a_rounding_to_it(self) -> None:
        """An FP16 value, below `2 ** 16`, truncated at `2 ** 17`."""
        fmt = self._def(_truncated_to_zero, [RealType(fp.FP16)], 'z')
        assert isinstance(fmt, SetFormat)
        assert fmt.values <= {Fraction(0), NEG_ZERO}


class TestMeet:
    """`_meet` of two bounds of one value: no wider than the first, and the
    first where no format states it."""

    def test_a_set_keeps_what_the_format_holds(self):
        s = SetFormat(frozenset({Fraction(1), Fraction(1, 3)}))
        assert _meet(s, fp.FP32.format()) == SetFormat(frozenset({Fraction(1)}))

    def test_two_sets_intersect(self):
        a = SetFormat(frozenset({Fraction(1), Fraction(2)}))
        b = SetFormat(frozenset({Fraction(2), Fraction(3)}))
        assert _meet(a, b) == SetFormat(frozenset({Fraction(2)}))

    def test_the_narrower_format_wins(self):
        assert _meet(REAL_FORMAT, fp.FP16.format()) != REAL_FORMAT
        assert _meet(fp.FP16.format(), REAL_FORMAT) == fp.FP16.format()

    def test_lists_meet_elementwise(self):
        a = ListFormat(SetFormat(frozenset({Fraction(1), Fraction(2)})))
        b = ListFormat(SetFormat(frozenset({Fraction(2)})))
        assert _meet(a, b) == ListFormat(SetFormat(frozenset({Fraction(2)})))

    def test_no_number_stays_as_it_is(self):
        assert _meet(None, fp.FP32.format()) is None


class TestContextArguments:
    """A `with`'s context expression is evaluated under `REAL`: the context is
    no number, but its arguments are, and each gets a format."""

    def test_a_context_argument_has_a_format(self):
        from fpy2.ast.fpyast import ContextStmt, Var
        from fpy2.transform import Monomorphize

        @fp.fpy
        def f(x: fp.Real, n: fp.Real) -> fp.Real:
            with fp.MPFixedContext(n - 1):  # type: ignore[arg-type]
                r = fp.round(x)
            return r

        mono = Monomorphize.apply(f.ast, None, [RealType(fp.FP64)] * 2)
        info = FormatInfer.analyze(mono)
        with_stmt = mono.body.stmts[0]
        assert isinstance(with_stmt, ContextStmt)
        ctor = with_stmt.ctx
        diff = ctor.args[0]
        n = diff.args[0]
        assert info.by_expr[ctor] is None
        assert isinstance(n, Var) and info.by_expr[n] == fp.FP64.format()
        assert info.by_expr[diff] is not None
