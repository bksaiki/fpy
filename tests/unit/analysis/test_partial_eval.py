"""Unit tests for :class:`fpy2.analysis.PartialEval`.

Broader coverage (every example + library function) lives in
:mod:`tests.infra.analysis.partial_eval`.
"""

import pytest

import fpy2 as fp

from fpy2.analysis import PartialEval
from fpy2.ast import ContextStmt, ReturnStmt
from fpy2.interpret.byte import BytecodeCompiler
from fpy2.interpret.value import to_value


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


class TestCompareFolding:
    def test_lt_true(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 < 2.0

        info = PartialEval.apply(f.ast)
        assert info.by_expr.get(_return_expr(f.ast)) is True

    def test_lt_false(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 3.0 < 2.0

        info = PartialEval.apply(f.ast)
        assert info.by_expr.get(_return_expr(f.ast)) is False

    def test_chained_lt_true(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 0.0 < 1.0 < 2.0

        info = PartialEval.apply(f.ast)
        assert info.by_expr.get(_return_expr(f.ast)) is True

    def test_chained_lt_false_at_tail(self):
        """``0 < 1 < 1`` — chain fails at the last comparator."""
        @fp.fpy
        def f():
            with fp.FP64:
                return 0.0 < 1.0 < 1.0

        info = PartialEval.apply(f.ast)
        assert info.by_expr.get(_return_expr(f.ast)) is False

    def test_eq_with_signed_zero(self):
        """IEEE 754: ``-0.0 == 0.0`` is ``True``."""
        @fp.fpy
        def f():
            with fp.FP64:
                return -0.0 == 0.0

        info = PartialEval.apply(f.ast)
        assert info.by_expr.get(_return_expr(f.ast)) is True

    def test_no_fold_outside_context(self):
        @fp.fpy
        def f():
            return 1.0 < 2.0

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr


class TestListFolding:
    def test_list_literal_value(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return [1.0, 2.0, 3.0]

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert isinstance(v, list)
        assert len(v) == 3

    def test_list_ref_folds(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return [10.0, 20.0, 30.0][1]

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 20.0

    def test_list_min_folds(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return min([3.0, 1.0, 2.0])

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 1.0

    def test_list_with_unknown_elt_does_not_fold(self):
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP64:
                return min([1.0, x, 2.0])

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr


class TestIfExprFolding:
    """``IfExpr`` folds to the chosen branch's value when the
    condition is statically known."""

    def test_cond_true_picks_ift(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 if True else 2.0

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 1.0

    def test_cond_false_picks_iff(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 if False else 2.0

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 2.0

    def test_cond_unknown_does_not_fold(self):
        @fp.fpy
        def f(c: bool, x: fp.Real) -> fp.Real:
            with fp.FP64:
                return 1.0 if c else x

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_taken_branch_unknown_does_not_fold(self):
        """Cond is known True but the chosen branch (ift) isn't a
        value — no fold."""
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP64:
                return x if True else 2.0

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_unchosen_branch_unknown_still_folds(self):
        """When cond is True, the iff branch's value is irrelevant —
        fold still proceeds based on ift's value."""
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP64:
                return 7.0 if True else x

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 7.0


class TestPhiMerge:
    """SCCP phi-merge: a use reachable only via paths that assign the
    same value should fold to that value."""

    def test_if_else_same_value_folds(self):
        @fp.fpy
        def f(c: bool) -> fp.Real:
            with fp.FP64:
                if c:
                    x = 5.0
                else:
                    x = 5.0
                return x

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 5.0

    def test_if_else_different_values_no_fold(self):
        @fp.fpy
        def f(c: bool) -> fp.Real:
            with fp.FP64:
                if c:
                    x = 5.0
                else:
                    x = 7.0
                return x

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_if_else_one_unfoldable_no_fold(self):
        @fp.fpy
        def f(c: bool, dyn: fp.Real) -> fp.Real:
            with fp.FP64:
                if c:
                    x = 5.0
                else:
                    x = dyn
                return x

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_if1_pre_and_branch_same_value(self):
        """``If1Stmt``: phi merges the pre-if def with the in-branch
        def.  Same value → fold."""
        @fp.fpy
        def f(c: bool) -> fp.Real:
            with fp.FP64:
                x = 5.0
                if c:
                    x = 5.0
                return x

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 5.0

    def test_if1_pre_and_branch_differ_no_fold(self):
        @fp.fpy
        def f(c: bool) -> fp.Real:
            with fp.FP64:
                x = 5.0
                if c:
                    x = 7.0
                return x

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_nested_if_with_shared_constant(self):
        """Two nested if-else, all four leaves assign the same value."""
        @fp.fpy
        def f(c: bool, d: bool) -> fp.Real:
            with fp.FP64:
                if c:
                    if d:
                        x = 3.0
                    else:
                        x = 3.0
                else:
                    if d:
                        x = 3.0
                    else:
                        x = 3.0
                return x

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 3.0


class TestLoopPhiMerge:
    """SCCP loop fixpoint: header phi merges pre-loop value and
    post-body value.  Same value → fold; differing value → ``_TOP``."""

    def test_while_invariant_folds(self):
        """``x = 5; while c: x = 5; return x`` folds the return — the
        phi merges 5 (lhs) and 5 (rhs)."""
        @fp.fpy
        def f(c: bool) -> fp.Real:
            with fp.FP64:
                x = 5.0
                while c:
                    x = 5.0
                return x

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 5.0

    def test_while_mutating_no_fold(self):
        """Loop where the variable's body value differs from its
        pre-loop value — phi promotes to ``_TOP``."""
        @fp.fpy
        def f(n: fp.Real) -> fp.Real:
            with fp.FP64:
                i = 0
                while i < n:
                    i = i + 1
                return i

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_for_invariant_folds(self):
        @fp.fpy
        def f() -> fp.Real:
            with fp.FP64:
                x = 5.0
                for i in range(3):
                    x = 5.0
                return x

        info = PartialEval.apply(f.ast)
        v = info.by_expr.get(_return_expr(f.ast))
        assert v is not None and float(v) == 5.0


@fp.fpy
def _nullary():
    with fp.FP64:
        return fp.const_pi()

@fp.fpy
def _unary():
    with fp.FP64:
        return fp.sqrt(2.0)

@fp.fpy
def _neg():
    with fp.FP64:
        return -fp.sqrt(2.0)

@fp.fpy
def _cast():
    with fp.FP32:
        return fp.cast(1.5)

@fp.fpy
def _sum():
    with fp.FP64:
        return sum([1.0, 2.0, 3.0])

@fp.fpy
def _enumerate():
    with fp.FP64:
        return enumerate([1.0, 2.0])

@fp.fpy
def _binary():
    with fp.FP64:
        return 1.0 + 2.0

@fp.fpy
def _size():
    with fp.FP64:
        return fp.size([[1.0, 2.0, 3.0]], 1)

@fp.fpy
def _ternary():
    with fp.FP64:
        return fp.fma(2.0, 3.0, 1.0)

@fp.fpy
def _not():
    with fp.FP64:
        return not True

@fp.fpy
def _and():
    with fp.FP64:
        return True and False

@fp.fpy
def _or():
    with fp.FP64:
        return False or True

@fp.fpy
def _len():
    with fp.FP64:
        return len([1.0, 2.0])

@fp.fpy
def _range1():
    with fp.FP64:
        return range(3)

@fp.fpy
def _range2():
    with fp.FP64:
        return range(1, 4)

@fp.fpy
def _range3():
    with fp.FP64:
        return range(0, 6, 2)

@fp.fpy
def _amax():
    with fp.FP64:
        return max([1.0, 3.0, 2.0])

@fp.fpy
def _max():
    with fp.FP64:
        return max(1.0, 3.0, 2.0)

@fp.fpy
def _any():
    with fp.FP64:
        return any([False, True])

@fp.fpy
def _all():
    with fp.FP64:
        return all([True, False])

@fp.fpy
def _zip():
    with fp.FP64:
        return zip([1.0, 2.0], [3.0, 4.0])

@fp.fpy
def _ne():
    with fp.FP64:
        return 1.0 != 2.0

@fp.fpy
def _list_eq():
    with fp.FP64:
        return [1.0, 2.0] == [1.0, 2.0]

@fp.fpy
def _context():
    with fp.FP64:
        return fp.IEEEContext(8, 32, fp.RM.RTZ)

@fp.fpy
def _context_kwarg():
    with fp.FP64:
        return fp.MPFixedContext(-8, rm=fp.RM.RTZ)

@fp.fpy
def _slice():
    with fp.FP64:
        return [1.0, 2.0, 3.0, 4.0][1:3]

@fp.fpy
def _slice_start():
    with fp.FP64:
        return [1.0, 2.0, 3.0][1:]

@fp.fpy
def _slice_stop():
    with fp.FP64:
        return [1.0, 2.0, 3.0][:2]


_FOLDS = [
    _nullary, _unary, _neg, _cast, _sum, _enumerate, _binary, _size, _ternary,
    _not, _and, _or, _len, _range1, _range2, _range3, _amax, _max, _any, _all,
    _zip, _ne, _list_eq, _context, _context_kwarg, _slice, _slice_start,
    _slice_stop,
]


@pytest.mark.parametrize('f', _FOLDS, ids=lambda f: f.name)
def test_fold_agrees_with_interpreter(f):
    """Each kind of fold gives the value running the program does."""
    info = PartialEval.apply(f.ast)
    e = _return_expr(f.ast)
    assert e in info.by_expr
    assert info.by_expr[e] == to_value(f())


class TestShapes:
    """A fold compiles once per shape: its operation over parameters."""

    def test_second_fold_of_a_shape_compiles_nothing(self, monkeypatch):
        @fp.fpy
        def f():
            with fp.FP64:
                return 1.0 + 2.0

        @fp.fpy
        def g():
            with fp.FP64:
                return 5.0 + 7.0

        PartialEval.apply(f.ast)
        compiled = []
        compile_ = BytecodeCompiler.compile

        def counting(self):
            compiled.append(self)
            return compile_(self)

        monkeypatch.setattr(BytecodeCompiler, 'compile', counting)
        info = PartialEval.apply(g.ast)
        assert not compiled
        assert info.by_expr[_return_expr(g.ast)] == 12

    def test_compare_ops_do_not_share(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return (1.0 < 2.0, 1.0 > 2.0)

        info = PartialEval.apply(f.ast)
        assert info.by_expr[_return_expr(f.ast)] == (True, False)

    def test_keyword_names_do_not_share(self):
        @fp.fpy
        def f():
            with fp.FP64:
                return (
                    fp.MPFixedContext(-8, enable_nan=True),
                    fp.MPFixedContext(-8, enable_inf=True),
                )

        info = PartialEval.apply(f.ast)
        assert info.by_expr[_return_expr(f.ast)] == to_value(f())


class TestRobustness:
    """Interpreter exceptions must be swallowed: PE is best-effort."""

    def test_inexact_cast_does_not_crash(self):
        """``fp.cast(1e30)`` under FP32 raises inside the interpreter."""
        @fp.fpy
        def f():
            with fp.FP32:
                return fp.cast(1e30)

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_division_by_zero_does_not_crash(self):
        """``1.0 / 0.0`` raises under a context without infinities."""
        @fp.fpy
        def f():
            with fp.MPFixedContext(-8):
                return 1.0 / 0.0

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr

    def test_missing_attribute_does_not_crash(self):
        """An attribute the folded value lacks is skipped, not raised —
        e.g. a ``float``-subclass free var folds to ``Float``, losing
        its native attributes."""
        @fp.fpy
        def f():
            return _K.dtype

        info = PartialEval.apply(f.ast)
        assert _return_expr(f.ast) not in info.by_expr


_K = 2.0
