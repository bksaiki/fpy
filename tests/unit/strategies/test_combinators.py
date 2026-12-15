"""Unit tests for the strategy combinators, each over real strategies."""

import pytest

import fpy2 as fp
from fpy2.function import Function
from fpy2.number import Context
from fpy2.strategies import (
    Cursor,
    TransformDeclined,
    TransformReferenceError,
    attempt,
    first,
    foreach,
    monomorphize,
    predicate,
    repeat,
    seq,
    simplify,
    sites,
    split_round,
    to_anf,
    unfold_overflow,
)
from fpy2.types import RealType

RTZ16 = fp.IEEEContext(5, 16, fp.RM.RTZ)
RTO32 = fp.IEEEContext(8, 32, fp.RM.RTO)
RTO64 = fp.IEEEContext(11, 64, fp.RM.RTO)
SAT = fp.MPBFixedContext(-8, fp.RealFloat.from_int(100), overflow=fp.OverflowMode.SATURATE)


@fp.fpy(ctx=fp.FP16)
def _div(x: fp.Real, y: fp.Real) -> fp.Real:
    return x / y


@fp.fpy(ctx=RTZ16)
def _div_rtz(x: fp.Real, y: fp.Real) -> fp.Real:
    return x / y


@fp.fpy(ctx=RTZ16)
def _nested_rtz(x: fp.Real, y: fp.Real, z: fp.Real) -> fp.Real:
    return (x / y) / z


@fp.fpy(ctx=fp.FP64)
def _two_rounds(x: fp.Real, y: fp.Real) -> fp.Real:
    with SAT:
        a = fp.round(x)
        b = fp.round(y)
    return a + b


@fp.fpy(ctx=fp.FP64)
def _copy(x: fp.Real) -> fp.Real:
    t = x
    return t + 1


@fp.fpy
def _unpinned(x: fp.Real) -> fp.Real:
    return x + 1


def _mono(f: Function, ctx: Context, n: int) -> Function:
    return monomorphize(f, args=[RealType(ctx)] * n)


def _refused_site() -> tuple[Function, Cursor]:
    """An RTZ division and its site, which a round-to-nearest FP32
    intermediate refuses and a round-to-odd one accepts."""
    f = _mono(_div_rtz, RTZ16, 2)
    return f, sites(split_round, f, ctx=RTO32)[0]


def test_attempt_returns_the_function_on_decline() -> None:
    f, c = _refused_site()
    assert attempt(split_round)(f, fp.FP32, where=c) is f


def test_attempt_propagates_a_reference_error() -> None:
    f, _ = _refused_site()
    with pytest.raises(TransformReferenceError):
        attempt(split_round)(f, fp.FP32, where=0)


def test_repeat_stops_at_a_fixed_point() -> None:
    f = _mono(_div, fp.FP16, 2)
    once = split_round(f, fp.FP64)
    assert repeat(split_round)(f, fp.FP64).ast.is_equiv(once.ast)


def test_repeat_at_most_returns_quietly() -> None:
    f = _mono(_div, fp.FP16, 2)
    thrice = split_round(split_round(split_round(f, RTO64), RTO64), RTO64)
    assert repeat(split_round, at_most=3)(f, RTO64).ast.is_equiv(thrice.ast)


def test_repeat_of_a_whole_program_step() -> None:
    calls = 0

    def counted(g: Function) -> Function:
        nonlocal calls
        calls += 1
        return simplify(g)

    f = _mono(_copy, fp.FP64, 1)
    out = repeat(counted)(f)
    assert calls == 2
    assert out.ast.is_equiv(simplify(f).ast)


def test_repeat_keeps_a_metadata_change() -> None:
    """`monomorphize` of an unpinned function changes only its context."""
    assert repeat(monomorphize)(_unpinned, fp.FP32).ast.ctx == fp.FP32


def test_repeat_refuses_a_where() -> None:
    f, c = _refused_site()
    with pytest.raises(TypeError):
        repeat(split_round)(f, RTO32, where=c)


def test_predicate_gates_on_arguments() -> None:
    def to_odd(g: Function, ctx: Context, where: int | Cursor | None = None) -> bool:
        return ctx == RTO32

    f, c = _refused_site()
    assert predicate(split_round, to_odd)(f, fp.FP32, where=c) is f
    assert predicate(split_round, to_odd)(f, RTO32, where=c) is not f


def test_predicate_filters_sites_under_foreach() -> None:
    f = _mono(_two_rounds, fp.FP64, 2)
    cs = sites(unfold_overflow, f)

    def only_first(g: Function, where: int | Cursor | None = None) -> bool:
        return where is cs[0]

    out = foreach(predicate(unfold_overflow, only_first))(f, cs)
    assert len(sites(unfold_overflow, out)) == 1


def test_foreach_rewrites_every_site() -> None:
    f = _mono(_two_rounds, fp.FP64, 2)
    cs = sites(unfold_overflow, f)
    assert len(cs) == 2
    assert sites(unfold_overflow, foreach(unfold_overflow)(f, cs)) == []


def test_foreach_refuses_an_explicit_where() -> None:
    f = _mono(_two_rounds, fp.FP64, 2)
    with pytest.raises(TypeError):
        foreach(unfold_overflow)(f, [], where=0)


def test_foreach_needs_sites_in_separate_statements() -> None:
    f = _mono(_nested_rtz, RTZ16, 3)
    with pytest.raises(TransformReferenceError):
        foreach(split_round)(f, sites(split_round, f, ctx=RTO32), RTO32)
    g = to_anf(f)
    out = foreach(split_round)(g, sites(split_round, g, ctx=RTO32), RTO32)
    assert out.ast.format().count(repr(RTO32)) == 2


def test_first_falls_through_a_decline() -> None:
    f, c = _refused_site()
    out = first(
        lambda g: split_round(g, fp.FP32, where=c),
        lambda g: split_round(g, RTO32, where=c),
    )(f)
    assert out.ast.is_equiv(split_round(f, RTO32, where=c).ast)


def test_first_raises_when_every_step_declines() -> None:
    f, c = _refused_site()
    with pytest.raises(TransformDeclined) as info:
        first(lambda g: split_round(g, fp.FP32, where=c))(f)
    assert isinstance(info.value.__cause__, TransformDeclined)


def test_attempt_seq_rolls_back() -> None:
    f = to_anf(_mono(_nested_rtz, RTZ16, 3))
    inner, outer = sites(split_round, f, ctx=RTO32)
    a = lambda g: split_round(g, RTO32, where=inner)
    b = lambda g: split_round(g, fp.FP32, where=outer)
    assert not a(f).ast.is_equiv(f.ast)
    assert attempt(seq(a, b))(f) is f


def test_combinators_nest() -> None:
    f = _mono(_div, fp.FP16, 2)
    out = attempt(repeat(split_round, at_most=3))(f, RTO64)
    assert out.ast.is_equiv(repeat(split_round, at_most=3)(f, RTO64).ast)
