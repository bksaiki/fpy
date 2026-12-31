"""Unit tests for :class:`fpy2.transform.ConstFold`."""

import pytest

import fpy2 as fp

from fpy2.analysis import ArraySizeInfer, concrete_size
from fpy2.ast import (
    BinaryOp,
    BoolVal,
    ContextStmt,
    Decnum,
    Dim,
    ForeignVal,
    Integer,
    Len,
    ListTypeAnn,
    NullaryOp,
    Rational,
    RealTypeAnn,
    ReturnStmt,
    Size,
    Var,
    WhileStmt,
)
from fpy2.number import Context
from fpy2.transform import ConstFold, Simplify, UnfoldZip
from fpy2.transform.path import walk_stmts


def _return_expr(fd):
    """Innermost ``ReturnStmt`` expr; drills through ``ContextStmt``."""
    block = fd.body
    while True:
        last = block.stmts[-1]
        if isinstance(last, ReturnStmt):
            return last.expr
        if isinstance(last, ContextStmt):
            block = last.body
            continue
        raise AssertionError(
            f'unexpected statement kind in test fixture: {type(last).__name__}'
        )


def _fix_lengths(f, *sizes: int):
    """*f* with each list argument annotated at a concrete length — what an
    FPCore fixed dimension gives, stated directly."""
    for arg, n in zip(f.ast.args, sizes):
        arg.type = ListTypeAnn(RealTypeAnn(None, None), n, None)
    return f.ast


def _outer_context_stmt(fd) -> ContextStmt:
    [ctx_stmt] = [s for s in fd.body.stmts if isinstance(s, ContextStmt)]
    return ctx_stmt


class TestOpFolding:

    def test_add_folds_under_fp64(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 + 2.0

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer), f'expected Integer, got {type(e).__name__}'
        assert e.val == 3

    def test_no_fold_outside_context(self):
        """Op stays unfolded without an active rounding context."""
        @fp.fpy
        def f():
            return 1.0 + 2.0

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, BinaryOp), \
            f'op should not fold without ctx; got {type(e).__name__}'

    def test_round_folds(self):
        """``fp.round(1.5)`` under FP64 folds to its rounded value;
        the literal sits at the target context's format."""
        @fp.fpy
        def f():
            with fp.FP64:
                return fp.round(1.5)

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Rational), f'expected Rational; got {type(e).__name__}'
        assert e.p == 3 and e.q == 2

    def test_cast_folds(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return fp.cast(1.5)

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Rational), f'expected Rational; got {type(e).__name__}'
        assert e.p == 3 and e.q == 2

    def test_nested_op_folds(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return (1.0 + 2.0) * 3.0

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer)
        assert e.val == 9

    def test_fold_through_round(self):
        """Parent op folds *through* its ``Round`` child."""
        @fp.fpy
        def f():
            with fp.FP64:
                x = 1.5
                return fp.round(x) + 1.0

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Rational), f'expected Rational; got {type(e).__name__}'
        assert e.p == 5 and e.q == 2

    def test_compare_folds_to_bool(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 < 2.0

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, BoolVal), f'expected BoolVal; got {type(e).__name__}'
        assert e.val is True

    def test_list_ref_folds(self):
        @fp.fpy
        def f():
            with fp.FP64:
                xs = [10.0, 20.0, 30.0]
                return xs[1]

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer)
        assert e.val == 20

    def test_list_literal_substituted_at_var(self):
        @fp.fpy
        def f():
            with fp.FP64:
                xs = [1.0, 2.0]
                return min(xs)

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer)
        assert e.val == 1

    def test_tuple_destructure_folds(self):
        @fp.fpy
        def f():
            with fp.FP64:
                t = (1.0, 2.0)
                a, b = t
                return a + b

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer)
        assert e.val == 3


class TestContextFolding:
    def test_attribute_context_folded(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0

        folded = ConstFold.apply(f.ast)
        ctx_stmt = _outer_context_stmt(folded)
        assert isinstance(ctx_stmt.ctx, ForeignVal), \
            f'context should fold to ForeignVal; got {type(ctx_stmt.ctx).__name__}'
        assert isinstance(ctx_stmt.ctx.val, Context)

    def test_a_rounding_mode_in_a_name_folds(self):
        """A context constructor's rounding mode folds, as `Specialize` pins a
        rounding mode argument."""
        @fp.fpy
        def f(x: fp.Real, n: fp.Real):
            rm = fp.RM.RTZ
            with fp.MPFixedContext(n, rm):
                return fp.round(x)

        ctx_stmt = _outer_context_stmt(ConstFold.apply(f.ast))
        rm = ctx_stmt.ctx.args[1]
        assert isinstance(rm, ForeignVal) and rm.val is fp.RM.RTZ


class TestEnableFlags:
    """``enable_op`` and ``enable_context`` gate the two substitution
    families independently."""

    def test_enable_op_false_keeps_op(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 + 2.0

        folded = ConstFold.apply(f.ast, enable_op=False)
        e = _return_expr(folded)
        assert isinstance(e, BinaryOp), \
            f'op should not fold under enable_op=False; got {type(e).__name__}'

    def test_enable_op_false_still_folds_context(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 + 2.0

        folded = ConstFold.apply(f.ast, enable_op=False)
        ctx_stmt = _outer_context_stmt(folded)
        assert isinstance(ctx_stmt.ctx, ForeignVal)
        assert isinstance(ctx_stmt.ctx.val, Context)


class TestVariableSubstitution:

    def test_local_var(self):
        @fp.fpy
        def f():
            x = 3
            return x

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer), f'expected Integer; got {type(e).__name__}'
        assert e.val == 3

    def test_foreign_scalar_in_op(self):
        """Free Python ``float`` flows into an op fold."""
        K = 2.0

        @fp.fpy
        def f():
            with fp.FP64:
                return K + 1.0

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer)
        assert e.val == 3

    def test_foreign_int_var(self):
        K = 7

        @fp.fpy
        def f():
            with fp.FP64:
                return K

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer)
        assert e.val == 7

    def test_foreign_float_var(self):
        """Python ``float`` → dyadic-rational AST."""
        K = 2.5

        @fp.fpy
        def f():
            with fp.FP64:
                return K

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Rational), f'expected Rational; got {type(e).__name__}'
        assert e.p == 5 and e.q == 2

    def test_foreign_context_var(self):
        """Free ``Context`` substituted at the ``with`` block's
        ``Var`` so the body sees a concrete context."""
        CTX = fp.FP32

        @fp.fpy
        def f():
            with CTX:
                return 1.0 + 2.0

        folded = ConstFold.apply(f.ast)
        ctx_stmt = _outer_context_stmt(folded)
        assert isinstance(ctx_stmt.ctx, ForeignVal)
        assert isinstance(ctx_stmt.ctx.val, Context)
        e = _return_expr(folded)
        assert isinstance(e, Integer)
        assert e.val == 3

    def test_enable_op_false_blocks_numeric_var(self):
        """``enable_op=False`` suppresses numeric var-sub but still
        folds contexts."""
        K = 2.0

        @fp.fpy
        def f():
            with fp.FP64:
                return K + 1.0

        folded = ConstFold.apply(f.ast, enable_op=False)
        e = _return_expr(folded)
        assert isinstance(e, BinaryOp), \
            f'op should not fold under enable_op=False; got {type(e).__name__}'
        ctx_stmt = _outer_context_stmt(folded)
        assert isinstance(ctx_stmt.ctx, ForeignVal)


class TestNestedLoops:
    def test_an_inner_condition_is_not_folded_from_an_earlier_pass(self):
        """The inner loop's phi is constant only on the outer loop's first
        pass; folding its condition from that pass made the loop infinite."""
        @fp.fpy
        def f(n: fp.Real) -> fp.Real:
            x = 0
            while x < n:
                if x > 0:
                    y = x
                    while y < 1:
                        y = y
                x = x + 1
            return x

        g = ConstFold.apply(f.ast)
        inner = [s for _, s in walk_stmts(g) if isinstance(s, WhileStmt)][1]
        assert isinstance(inner.cond.args[0], Var), inner.cond.format()


class TestPhiMergeFolding:
    """SCCP-driven folds at phi nodes: ConstFold substitutes uses of
    a phi-defined variable when both incoming branches assign the
    same value."""

    def test_if_else_same_value(self):
        @fp.fpy
        def f(c: bool) -> fp.Real:
            with fp.FP64:
                if c:
                    x = 5.0
                else:
                    x = 5.0
                return x

        folded = ConstFold.apply(f.ast)
        e = _return_expr(folded)
        assert isinstance(e, Integer), f'expected Integer; got {type(e).__name__}'
        assert e.val == 5


class TestNonFiniteValues:
    """Inf and NaN have no literal form, so a fold that reaches one leaves
    the expression alone instead of failing."""

    def test_division_by_zero_does_not_fold(self):
        @fp.fpy
        def f():
            with fp.FP64:
                x = 1.0
                y = 0.0
                return x / y

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, BinaryOp), f'expected BinaryOp; got {type(e).__name__}'

    def test_overflow_does_not_fold(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1e308 * 1e308

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, BinaryOp), f'expected BinaryOp; got {type(e).__name__}'

    def test_a_non_finite_constant_does_not_fold(self):
        @fp.fpy
        def inf():
            with fp.FP64:
                return fp.inf()

        @fp.fpy
        def nan():
            with fp.FP64:
                return fp.nan()

        for fn in (inf, nan):
            e = _return_expr(ConstFold.apply(fn.ast))
            assert isinstance(e, NullaryOp), f'expected NullaryOp; got {type(e).__name__}'

    def test_foreign_non_finite_does_not_fold(self):
        """A captured Python ``float`` reaches the fold as a raw ``float``,
        not a ``Float``, so it needs its own guard."""
        INF = float('inf')

        @fp.fpy
        def f():
            with fp.FP64:
                return INF

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Var), f'expected Var; got {type(e).__name__}'

    def test_negative_zero_still_folds(self):
        """A signed zero is finite and keeps its own literal form."""
        @fp.fpy
        def f():
            with fp.FP64:
                return -0.0

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Decnum), f'expected Decnum; got {type(e).__name__}'
        assert e.val == '-0.0'


class TestLenFolding:
    """``len(xs)`` folds on a length `ArraySizeInfer` proves, even though
    `PartialEval` never has the list's value."""

    def test_argument_with_a_fixed_dimension(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            return len(xs)

        e = _return_expr(ConstFold.apply(_fix_lengths(f, 32)))
        assert isinstance(e, Integer), f'expected Integer; got {type(e).__name__}'
        assert e.val == 32

    def test_unknown_length_is_left_alone(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            return len(xs)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Len), f'expected Len; got {type(e).__name__}'

    def test_comprehension_bound_list(self):
        """The length is the analysis's alone: a comprehension binds ``xs``,
        so partial evaluation never holds its value."""
        @fp.fpy(ctx=fp.FP64)
        def f() -> list[fp.Real]:
            return [len(xs) for xs in [[1.0, 2.0], [3.0, 4.0]]]

        src = fp.Function(ConstFold.apply(f.ast), runtime=f.runtime).format()
        assert 'len(' not in src, src

    def test_impure_argument_is_not_dropped(self):
        """Substituting the literal deletes the argument, so an argument that
        does something may not be folded away -- however the callee reaches
        the list it writes."""
        @fp.fpy(ctx=fp.FP64)
        def direct(xs: list[fp.Real]) -> list[fp.Real]:
            xs[0] = 1.0
            return xs

        @fp.fpy(ctx=fp.FP64)
        def in_loop(xs: list[fp.Real]) -> list[fp.Real]:
            for i in range(len(xs)):
                xs[i] = 1.0
            return xs

        @fp.fpy(ctx=fp.FP64)
        def via_alias(xs: list[fp.Real]) -> list[fp.Real]:
            ys = xs
            ys[0] = 1.0
            return xs

        @fp.fpy(ctx=fp.FP64)
        def f1(xs: list[fp.Real]) -> fp.Real:
            return len(direct(xs))

        @fp.fpy(ctx=fp.FP64)
        def f2(xs: list[fp.Real]) -> fp.Real:
            return len(in_loop(xs))

        @fp.fpy(ctx=fp.FP64)
        def f3(xs: list[fp.Real]) -> fp.Real:
            return len(via_alias(xs))

        for f in (f1, f2, f3):
            e = _return_expr(ConstFold.apply(_fix_lengths(f, 32)))
            assert isinstance(e, Len), f'{f.name}: expected Len; got {type(e).__name__}'

    def test_enable_op_false_suppresses_it(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            return len(xs)

        e = _return_expr(ConstFold.apply(_fix_lengths(f, 32), enable_op=False))
        assert isinstance(e, Len), f'expected Len; got {type(e).__name__}'


class TestLenFoldingInAsserts:
    """An assertion is never discharged by a size the analysis learned from
    that same assertion — see `_fold_shape`."""

    def test_both_lengths_known_independently(self):
        """`UnfoldZip`'s assert, with both lengths fixed: it folds to a
        tautology and `DeadCodeEliminate` takes it."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real], ys: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x, y in zip(xs, ys):
                acc = acc + x * y
            return acc

        ast = _fix_lengths(f, 32, 32)
        out = Simplify.apply(UnfoldZip.apply(ast))
        src = fp.Function(out, runtime=f.runtime).format()
        assert 'assert' not in src, src
        assert 'range(32)' in src, src

    def test_the_assert_is_the_only_source_of_the_length(self):
        """Only ``xs`` is fixed, so ``len(ys)`` is 32 *because of* the assert.
        Folding it would delete the fact, so only ``len(xs)`` folds — and
        ``ys`` is still 32 afterwards."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real], ys: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x, y in zip(xs, ys):
                acc = acc + x * y
            return acc

        ast = _fix_lengths(f, 32)          # xs only
        out = Simplify.apply(UnfoldZip.apply(ast))
        src = fp.Function(out, runtime=f.runtime).format()
        assert 'assert len(ys) == 32' in src, src

        sizes = ArraySizeInfer.analyze(out)
        ys_bound = [b for d, b in sizes.by_def.items() if d.name.base == 'ys'][0]
        assert concrete_size(ys_bound.size) == 32

    def test_neither_length_known(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real], ys: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x, y in zip(xs, ys):
                acc = acc + x * y
            return acc

        src = fp.Function(
            Simplify.apply(UnfoldZip.apply(f.ast)), runtime=f.runtime
        ).format()
        assert 'assert len(ys) == len(xs)' in src, src


class TestDimFolding:
    """``dim(xs)`` is the type's list-nesting, cut short where `ops.dim`'s
    own descent through ``x[0]`` would stop at an empty level."""

    def test_nesting_the_type_settles(self):
        @fp.fpy(ctx=fp.FP64)
        def f() -> fp.Real:
            return fp.dim([[1.0, 2.0], [3.0, 4.0]])

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Integer), f'expected Integer; got {type(e).__name__}'
        assert e.val == 2

    def test_an_empty_level_cuts_the_descent(self):
        """The trap: the *type* nests twice, but the outer list is empty, so
        `ops.dim` never reaches the inner one and answers 1."""
        @fp.fpy(ctx=fp.FP64)
        def f() -> fp.Real:
            xs = [[1.0, 2.0], [3.0, 4.0]][0:0]
            return fp.dim(xs)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Integer), f'expected Integer; got {type(e).__name__}'
        assert e.val == 1, 'the type depth (2) is not the answer here'
        assert e.val == int(f()), 'must agree with the interpreter'

    def test_a_tuple_element_stops_the_descent(self):
        @fp.fpy(ctx=fp.FP64)
        def f() -> fp.Real:
            return fp.dim([(1.0, 2.0), (3.0, 4.0)])

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Integer), f'expected Integer; got {type(e).__name__}'
        assert e.val == 1

    def test_unknown_outer_length_is_left_alone(self):
        """An argument of unknown length might be empty, which would cut the
        descent, so the nesting alone does not settle ``dim``."""
        @fp.fpy(ctx=fp.FP64)
        def f(xss: list[list[fp.Real]]) -> fp.Real:
            return fp.dim(xss)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Dim), f'expected Dim; got {type(e).__name__}'

    def test_fixed_outer_length_settles_it(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xss: list[list[fp.Real]]) -> fp.Real:
            return fp.dim(xss)

        f.ast.args[0].type = ListTypeAnn(
            ListTypeAnn(RealTypeAnn(None, None), None, None), 4, None
        )
        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Integer), f'expected Integer; got {type(e).__name__}'
        assert e.val == 2


class TestSizeFolding:
    """``size(xs, n)`` is ``len(xs[0]...[0])``, *n* deep."""

    def test_outer_dimension(self):
        @fp.fpy(ctx=fp.FP64)
        def f() -> fp.Real:
            return fp.size([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 0)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Integer) and e.val == 2, e

    def test_inner_dimension(self):
        @fp.fpy(ctx=fp.FP64)
        def f() -> fp.Real:
            return fp.size([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 1)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Integer) and e.val == 3, e

    def test_it_will_not_read_past_an_empty_level(self):
        """``size(xs, 1)`` is ``len(xs[0])``, and ``xs[0]`` raises on an empty
        ``xs`` — a fold here would invent a value for a program that fails."""
        @fp.fpy(ctx=fp.FP64)
        def f() -> fp.Real:
            xs = [[1.0, 2.0], [3.0, 4.0]][0:0]
            return fp.size(xs, 1)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Size), f'expected Size; got {type(e).__name__}'
        with pytest.raises(IndexError):
            f()

    def test_unknown_index_is_left_alone(self):
        @fp.fpy(ctx=fp.FP64)
        def f(n: fp.Real) -> fp.Real:
            return fp.size([[1.0, 2.0], [3.0, 4.0]], n)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Size), f'expected Size; got {type(e).__name__}'

    def test_unknown_length_is_left_alone(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            return fp.size(xs, 0)

        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Size), f'expected Size; got {type(e).__name__}'

    def test_fixed_dimension_argument(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            return fp.size(xs, 0)

        f.ast.args[0].type = ListTypeAnn(RealTypeAnn(None, None), 32, None)
        e = _return_expr(ConstFold.apply(f.ast))
        assert isinstance(e, Integer) and e.val == 32, e
