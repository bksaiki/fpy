"""Unit tests for the inspection queries, each on real programs."""

from typing import Any

import pytest

import fpy2 as fp
from fpy2.analysis import FormatAnalysis, FormatInfer
from fpy2.analysis.format_infer import SetFormat
from fpy2.ast import FuncDef
from fpy2.ast.accessors import BlockField, ExprField
from fpy2.function import Function
from fpy2.strategies import (
    Cursor,
    ExprCursor,
    FuncBody,
    PartialContext,
    StmtCursor,
    TransformReferenceError,
    ValueClass,
    context_at,
    foreach,
    format_at,
    monomorphize,
    predicate,
    sites,
    unfold_overflow,
    unfold_special,
    value_class_at,
)
from fpy2.types import RealType

SAT = fp.MPBFixedContext(-8, fp.RealFloat.from_int(100), overflow=fp.OverflowMode.SATURATE)
WITH_NAN = fp.MPBFloatContext(8, -10, fp.RealFloat.from_int(1000))
NO_NAN = fp.MPBFloatContext(8, -10, fp.RealFloat.from_int(1000), enable_nan=False)


@fp.fpy(ctx=fp.FP64)
def _scoped(x: fp.Real, y: fp.Real) -> fp.Real:
    with fp.FP32:
        a = x + y
        if x < y:
            with fp.FP16:
                a = x * y
    return a


@fp.fpy
def _fixed(x: fp.Real, n: fp.Real) -> fp.Real:
    with fp.MPFixedContext(n):  # type: ignore[arg-type]
        r = fp.round(x)
    return r


@fp.fpy
def _unpinned(x: fp.Real, ctx: fp.Context) -> fp.Real:
    with ctx:
        r = x * x
    return r + 1


@fp.fpy(ctx=fp.FP64)
def _guarded(x: fp.Real) -> fp.Real:
    if not fp.isnan(x):
        y = x * 2
    else:
        y = 0.0
    return y


@fp.fpy(ctx=fp.FP64)
def _counted() -> fp.Real:
    acc = 0.0
    for i in range(4):
        acc = acc + i
    return acc


@fp.fpy(ctx=fp.FP64)
def _two_rounds(x: fp.Real, y: fp.Real) -> fp.Real:
    with SAT:
        a = fp.round(x)
        b = fp.round(y)
    return a + b


@fp.fpy(ctx=fp.FP64)
def _two_specials(x: fp.Real, y: fp.Real) -> fp.Real:
    with WITH_NAN:
        a = fp.round(x)
    with NO_NAN:
        b = fp.round(y)
    return a + b


def _mono(f: Function, ctx: fp.Context, n: int) -> Function:
    return monomorphize(f, args=[RealType(ctx)] * n)


_STMT_EXPRS: tuple[ExprField, ...] = ('expr', 'cond', 'ctx')


def _at(f: Function, i: int, *steps: tuple[BlockField, int]) -> ExprCursor:
    """The expression of body statement `i`, or of the statement `steps`
    (block field, index) pairs below it."""
    stmt = FuncBody().stmt(i)
    for field, j in steps:
        stmt = stmt.block(field).stmt(j)
    for name in _STMT_EXPRS:
        try:
            return ExprCursor(f.ast, stmt.expr(name))
        except TransformReferenceError:
            continue
    raise AssertionError(f'no expression at body[{i}] {steps}')


def test_context_at_names_the_enclosing_scope() -> None:
    add = _at(_scoped, 0, ('body', 0))
    test = _at(_scoped, 0, ('body', 1))
    mul = _at(_scoped, 0, ('body', 1), ('body', 0), ('body', 0))
    ret = _at(_scoped, 1)
    assert context_at(_scoped, add) == fp.FP32
    assert context_at(_scoped, test) == fp.FP32  # a comparison consults none
    assert context_at(_scoped, mul) == fp.FP16
    assert context_at(_scoped, ret) == fp.FP64


def test_context_at_a_with_expression_is_real() -> None:
    ctor = _at(_fixed, 0)
    assert context_at(_fixed, ctor) == fp.REAL
    assert context_at(_fixed, ctor.children()[0]) == fp.REAL


def test_context_at_a_partial_context() -> None:
    rnd = _at(_fixed, 0, ('body', 0))
    ctx = context_at(_fixed, rnd)
    assert isinstance(ctx, PartialContext)
    assert ctx.cls is fp.MPFixedContext


def test_context_at_a_variable_context_is_none() -> None:
    assert context_at(_unpinned, _at(_unpinned, 0, ('body', 0))) is None
    assert context_at(_unpinned, _at(_unpinned, 1)) is None


def test_format_at_reads_operands() -> None:
    f = _mono(_scoped, fp.FP32, 2)
    add = _at(f, 0, ('body', 0))
    assert [format_at(f, c) for c in add.children()] == [fp.FP32.format()] * 2


def test_format_at_a_context_argument() -> None:
    f = _mono(_fixed, fp.FP64, 2)
    n = _at(f, 0).children()[0]
    assert format_at(f, n) == fp.FP64.format()


def test_format_at_a_small_range_is_a_set() -> None:
    i = _at(_counted, 1, ('body', 0)).children()[1]
    assert isinstance(format_at(_counted, i), SetFormat)


def test_format_at_forwards_digit_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    analyze = FormatInfer.analyze

    def spy(func: FuncDef, **kwargs: Any) -> FormatAnalysis:
        seen.append(kwargs['use_digit_bounds'])
        return analyze(func, **kwargs)

    monkeypatch.setattr(FormatInfer, 'analyze', spy)
    f = _mono(_two_rounds, fp.FP64, 2)
    ret = _at(f, 1)
    format_at(f, ret)
    format_at(f, ret, digit_bounds=True)
    assert seen == [False, True]


def test_value_class_at_is_refined_by_a_guard() -> None:
    tested = _at(_guarded, 0).children()[0].children()[0]
    guarded = _at(_guarded, 0, ('ift', 0)).children()[0]
    assert value_class_at(_guarded, tested) == ValueClass.TOP
    cls = value_class_at(_guarded, guarded)
    assert cls is not None and ValueClass.NAN not in cls


def test_queries_forward_the_cursor() -> None:
    f = _mono(_two_rounds, fp.FP64, 2)
    first, second = sites(unfold_overflow, f)
    g = unfold_overflow(f, where=first)
    assert context_at(g, second) == SAT
    with pytest.raises(TransformReferenceError):
        context_at(g, first)


def test_queries_check_their_arguments() -> None:
    ret = _at(_scoped, 1)
    with pytest.raises(TypeError):
        context_at(_scoped.ast, ret)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        format_at(_scoped, StmtCursor(_scoped.ast, FuncBody().stmt(1)))


def test_a_query_filters_sites() -> None:
    def has_nan(g: Function, where: int | Cursor | None = None) -> bool:
        assert isinstance(where, Cursor)
        ctx = context_at(g, where)
        return isinstance(ctx, fp.MPBFloatContext) and ctx.enable_nan

    f = _mono(_two_specials, fp.FP64, 2)
    out = foreach(predicate(unfold_special, has_nan))(f, sites(unfold_special, f))
    left = sites(unfold_special, out)
    assert len(left) == 1
    assert context_at(out, left[0]) == NO_NAN
