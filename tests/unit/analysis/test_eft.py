"""
:func:`eft_ok` against an oracle of mpfx's algorithm (:func:`eft_oracle.eft_round`).

- **Soundness**: wherever `eft_ok` admits the operands, the algorithm gives the
  round-to-odd result.  Each operand gets the tightest format holding it, where
  `eft_ok` is most permissive.
- **Boundaries**: each condition admits at its edge and declines one step past
  it, which pins `≤` against `<` and catches a check sound only by declining.
- **Known failures**: cases where the algorithm is wrong are declined.
"""

import random
from collections.abc import Callable, Sequence
from fractions import Fraction

import pytest

import fpy2 as fp
from fpy2 import ops
from fpy2.analysis.format_infer import AbstractableFormat, AbstractFormat, EftOp, eft_ok
from fpy2.number import RM, Float, MPBFloatContext, RealFloat

from .eft_oracle import eft_round


def _ctx(p: int, emin: int, maxval: Fraction) -> MPBFloatContext:
    return MPBFloatContext(p, emin, RealFloat.from_rational(maxval), RM.RTO)


def _ctx_emax(p: int, emax: int = 3, emin: int = -2) -> MPBFloatContext:
    """The round-to-odd format of `p` digits, exponents `[emin, emax]`, every value."""
    return _ctx(p, emin, Fraction((1 << p) - 1) * Fraction(2) ** (emax - p + 1))


def _values(ctx: MPBFloatContext) -> list[Float]:
    lo, hi = ctx.to_ordinal(ctx.maxval(True)), ctx.to_ordinal(ctx.maxval())
    return [ctx.from_ordinal(i) for i in range(lo, hi + 1)]


def _tight(x: Float) -> AbstractFormat:
    """The tightest format holding *x*: its digits, last digit and magnitude."""
    if x.is_zero():
        return AbstractFormat(1, 64, RealFloat())
    r = abs(x.as_real())
    tz = (r.c & -r.c).bit_length() - 1
    return AbstractFormat(r.c.bit_length() - tz, r.exp + tz, r)


def _same(a: Float, b: Float) -> bool:
    if a.isnan or b.isnan:
        return a.isnan and b.isnan
    return a == b and (not a.is_zero() or a.s == b.s)


def _add3(x: Float, y: Float, z: Float, ctx: fp.Context) -> Float:
    return ctx.round(x.as_rational() + y.as_rational() + z.as_rational())


_REF: dict[EftOp, Callable] = {
    EftOp.ADD: ops.add,
    EftOp.SUB: ops.sub,
    EftOp.MUL: ops.mul,
    EftOp.DIV: ops.div,
    EftOp.SQRT: ops.sqrt,
    EftOp.FMA: ops.fma,
    EftOp.ADD3: _add3,
}


def _check(op: EftOp, ctx: MPBFloatContext, cases: Sequence[Sequence[Float]]) -> None:
    """Soundness over *cases*; prints how often a declined case was right anyway."""
    admitted = declined = right_anyway = 0
    bad = []
    for xs in cases:
        want = _REF[op](*xs, ctx=ctx)
        got = eft_round(op, ctx, *xs)
        if eft_ok(op, ctx, *(_tight(x) for x in xs)):
            admitted += 1
            if not _same(got, want):
                bad.append((xs, got, want))
        else:
            declined += 1
            right_anyway += _same(got, want)
    print(f'{op.name} p={ctx.pmax}: {admitted} admitted, {declined} declined '
          f'({right_anyway} of them right anyway)')
    assert admitted > 0
    assert not bad, f'{len(bad)} admitted cases wrong; first: {bad[:3]}'


_BINARY = [EftOp.ADD, EftOp.SUB, EftOp.MUL, EftOp.DIV]


@pytest.mark.parametrize('p', [2, 3, 4])
@pytest.mark.parametrize('op', _BINARY, ids=lambda op: op.name)
def test_binary_sound_exhaustive(op: EftOp, p: int):
    ctx = _ctx_emax(p)
    vs = _values(ctx)
    _check(op, ctx, [(x, y) for x in vs for y in vs])


@pytest.mark.parametrize('op', _BINARY, ids=lambda op: op.name)
def test_binary_sound_sampled(op: EftOp):
    ctx = _ctx_emax(5)
    vs = _values(ctx)
    rng = random.Random(0)
    _check(op, ctx, [(rng.choice(vs), rng.choice(vs)) for _ in range(6000)])


@pytest.mark.parametrize('p', [2, 3, 4, 5])
def test_sqrt_sound_exhaustive(p: int):
    # a wide exponent range: the conditions keep `x` far above the subnormals
    ctx = _ctx_emax(p, emax=12)
    _check(EftOp.SQRT, ctx, [(x,) for x in _values(ctx)])


@pytest.mark.parametrize('p', [2, 3, 4, 5])
@pytest.mark.parametrize('op', [EftOp.FMA, EftOp.ADD3], ids=lambda op: op.name)
def test_ternary_sound_sampled(op: EftOp, p: int):
    ctx = _ctx_emax(p)
    vs = _values(ctx)
    rng = random.Random(p)
    _check(op, ctx, [tuple(rng.choice(vs) for _ in range(3)) for _ in range(3000)])


# Boundaries.  `F14`: `p = 3`, `emin = -4`, `M = 14`; `F448`: `p = 3`, `emin = -4`,
# `M = 448`.  `A(B, e)` holds `|x| ≤ B` on `2^e`, with `F`'s precision.

F14 = _ctx(3, -2, Fraction(14))
F448 = _ctx(3, -2, Fraction(448))
F7 = _ctx(3, -2, Fraction(7))
FLOW = _ctx(3, -20, Fraction(14))


def A(bound: Fraction | int, exp: int) -> AbstractFormat:
    return AbstractFormat(3, exp, RealFloat.from_rational(Fraction(bound)))


@pytest.mark.parametrize('op,ctx,fmts,ok', [
    # every operand a value of `F`: more digits, or a lower exponent, than `F` has
    (EftOp.ADD, F14, [AbstractFormat(5, -4, RealFloat.from_int(2)), A(2, -4)], False),
    (EftOp.ADD, F14, [A(2, -5), A(2, -4)], False),
    # `add_eq`, `sub_eq`: `B₁ + B₂ ≤ M`
    (EftOp.ADD, F14, [A(6, -4), A(8, -4)], True),
    (EftOp.ADD, F14, [A(6, -4), A(10, -4)], False),
    (EftOp.SUB, F14, [A(6, -4), A(8, -4)], True),
    (EftOp.SUB, F14, [A(6, -4), A(10, -4)], False),
    # `mul_eq`: `B₁·B₂ ≤ M`, `emin ≤ e₁ + e₂`
    (EftOp.MUL, F14, [A(2, -2), A(7, -2)], True),
    (EftOp.MUL, F14, [A(3, -2), A(5, -2)], False),
    (EftOp.MUL, F14, [A(1, -2), A(1, -3)], False),
    # `fma_eq`: `B₁·B₂ + B₃ ≤ M`, `emin ≤ e₁ + e₂`
    (EftOp.FMA, F14, [A(2, -2), A(4, -2), A(6, -4)], True),
    (EftOp.FMA, F14, [A(2, -2), A(4, -2), A(7, -4)], False),
    (EftOp.FMA, F14, [A(2, -2), A(4, -3), A(6, -4)], False),
    # `add3_eq`: `B₁ + B₂ + B₃ < M`
    (EftOp.ADD3, F14, [A(4, -4), A(4, -4), A(5, -4)], True),
    (EftOp.ADD3, F14, [A(4, -4), A(4, -4), A(6, -4)], False),
    # `sqrt_eq`, `F448`: `e₁ ≥ emin + 2p − 1 = 1`, `e₁ ≥ 2·emin + 4p = 4` (binds), `9 ≤ M`
    (EftOp.SQRT, F448, [A(448, 4)], True),
    (EftOp.SQRT, F448, [A(448, 3)], False),
    (EftOp.SQRT, F7, [A(0, 4)], False),
    # `sqrt_eq`, `FLOW` (`emin = −22`): `e₁ ≥ −17` binds, `e₁ ≥ −32` slack
    (EftOp.SQRT, FLOW, [A(14, -17)], True),
    (EftOp.SQRT, FLOW, [A(14, -18)], False),
    # `div_eq`, `F448`: `K = e₁ − ⌈log₂ B₂⌉ ≥ 1`, `K + e₂ ≥ −2`, `B₁ ≤ 2^e₂·M`;
    # each pair puts one condition at its edge, the others slack
    (EftOp.DIV, F448, [A(56, 3), A(4, 0)], True),        # K = 1
    (EftOp.DIV, F448, [A(56, 3), A(5, 0)], False),       # K = 0
    (EftOp.DIV, F448, [A(16, 4), A(4, -4)], True),       # K = 2, K + e₂ = −2
    (EftOp.DIV, F448, [A(24, 3), A(4, -4)], False),      # K = 1, K + e₂ = −3
    (EftOp.DIV, F448, [A(56, 3), A(2, -3)], True),       # B₁ = 56
    (EftOp.DIV, F448, [A(64, 3), A(2, -3)], False),      # B₁ = 64
])
def test_boundary(op: EftOp, ctx: MPBFloatContext, fmts: list[AbstractFormat], ok: bool):
    assert eft_ok(op, ctx, *fmts) is ok


_F32 = fp.IEEEContext(8, 32, RM.RTO)
_F64 = fp.IEEEContext(11, 64, RM.RTO)


def _fmt(ctx: fp.Context) -> AbstractFormat:
    fmt = ctx.format()
    assert isinstance(fmt, AbstractableFormat)
    return AbstractFormat.from_format(fmt)


@pytest.mark.parametrize('op', list(EftOp), ids=lambda op: op.name)
@pytest.mark.parametrize('src,target,ok', [
    # the operands `SplitRound` hands a native round-to-odd intermediate
    (fp.MX_E4M3, _F32, True),
    (fp.MX_E5M2, _F32, True),
    (fp.FP16, _F32, True),
    (fp.FP16, _F64, True),
    (fp.BF16, _F64, True),
    (fp.FP32, _F64, True),
    # BF16 shares FP32's range: sums overflow it, products underflow it
    (fp.BF16, _F32, False),
], ids=['e4m3-fp32', 'e5m2-fp32', 'fp16-fp32', 'fp16-fp64', 'bf16-fp64', 'fp32-fp64', 'bf16-fp32'])
def test_native(op: EftOp, src: fp.Context, target: fp.Context, ok: bool):
    n = {EftOp.SQRT: 1, EftOp.FMA: 3, EftOp.ADD3: 3}.get(op, 2)
    assert eft_ok(op, target, *[_fmt(src)] * n) is ok


def _q(v: Fraction | int) -> Float:
    return Float.from_rational(Fraction(v))


@pytest.mark.parametrize('op,ctx,xs', [
    # mpfx-lean TODO: `fma` with only `|xy| ≤ M` and `|xy + z| ≤ M` overflows
    (EftOp.FMA, _ctx(4, -2, Fraction(30)), (_q(-24), _q(Fraction(-9, 8)), _q(-30))),
    # mpfx-lean TODO: `add3` with `|x| + |y| + |z| = M` overflows
    (EftOp.ADD3, F14, (_q(-10), _q(-1), _q(-3))),
    # a product below `F`'s last digit: its error rounds to zero
    (EftOp.MUL, F14, (_q(Fraction(1, 8)), _q(Fraction(1, 8)))),
], ids=['fma-overflow', 'add3-at-M', 'mul-underflow'])
def test_known_failure(op: EftOp, ctx: MPBFloatContext, xs: tuple[Float, ...]):
    assert not _same(eft_round(op, ctx, *xs), _REF[op](*xs, ctx=ctx))
    assert not eft_ok(op, ctx, *(_tight(x) for x in xs))
