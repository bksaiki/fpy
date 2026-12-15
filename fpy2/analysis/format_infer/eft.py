"""
Round-to-odd by error-free transformation: whether an operation under a
round-to-odd context may be computed from nearest-even operations in the same
format.

mpfx computes it as the nearest-even result, an error-free transformation, and
a final step choosing between that result and its neighbor.  The conditions
are the hypotheses of `mpfx-lean <https://github.com/bksaiki/mpfx-lean>`_'s
``Mpfx/Eft.lean``, the source of truth, stated on the operands' formats; each
rule names its theorem.  In Lean's terms, the round-to-odd format ``F`` has
precision ``p``, minimum exponent ``emin`` (FPy's ``expmin``) and bound ``M``.

Sibling of :func:`.double_round_ok`, which decides when two roundings compose.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from math import isinf

from ...number import RM, Context
from .format import AbstractableFormat, AbstractFormat

__all__ = ['EftOp', 'eft_ok']


class EftOp(Enum):
    """An operation with a proved round-to-odd lowering."""

    ADD = 'add'
    SUB = 'sub'
    MUL = 'mul'
    DIV = 'div'
    SQRT = 'sqrt'
    FMA = 'fma'
    ADD3 = 'add3'
    """``x + y + z``, rounded once."""


@dataclass(frozen=True)
class _Target:
    """The round-to-odd format ``F``."""

    p: int
    emin: int
    m: Fraction | None
    """the bound ``M``, `None` where unbounded"""
    fmt: AbstractFormat


def _bound(f: AbstractFormat) -> Fraction | None:
    """*f*'s magnitude bound, or `None` where unbounded."""
    b = f.bound
    if isinstance(b, float):
        return None if isinf(b) else Fraction(b)
    return b.as_rational()


def _exp(f: AbstractFormat) -> int | None:
    """*f*'s minimum exponent, or `None` where unbounded."""
    return None if isinstance(f.exp, float) else int(f.exp)


def _le(x: Fraction | None, m: Fraction | None) -> bool:
    """``x ≤ m`` on bounds, `None` being unbounded."""
    return m is None or (x is not None and x <= m)


def _floor_log2(q: Fraction) -> int:
    """``⌊log₂ q⌋`` for positive *q*."""
    n, d = q.numerator, q.denominator
    k = n.bit_length() - d.bit_length()
    if (n < d << k) if k >= 0 else (n << -k < d):
        k -= 1
    return k


def _target(ctx: Context) -> _Target | None:
    """*ctx*'s format, or `None` where no rule applies."""
    if ctx.rounding_mode() is not RM.RTO or ctx.is_stochastic():
        return None
    fmt = ctx.format()
    if not isinstance(fmt, AbstractableFormat):
        return None
    f = AbstractFormat.from_format(fmt)
    if isinstance(f.prec, float) or isinstance(f.exp, float):
        return None
    # the theorems bound `|x|` by a single `M`
    if f.pos_bound != -f.neg_bound:
        return None
    return _Target(int(f.prec), int(f.exp), _bound(f), f)


def _add(t: _Target, f1: AbstractFormat, f2: AbstractFormat) -> bool:
    """`add_eq`, `sub_eq`: ``B₁ + B₂ ≤ M``."""
    b1, b2 = _bound(f1), _bound(f2)
    return _le(None if b1 is None or b2 is None else b1 + b2, t.m)


def _mul(t: _Target, f1: AbstractFormat, f2: AbstractFormat) -> bool:
    """`mul_eq`: ``B₁·B₂ ≤ M`` and ``emin ≤ e₁ + e₂``."""
    b1, b2 = _bound(f1), _bound(f2)
    e1, e2 = _exp(f1), _exp(f2)
    return (
        _le(None if b1 is None or b2 is None else b1 * b2, t.m)
        and e1 is not None and e2 is not None and t.emin <= e1 + e2
    )


def _div(t: _Target, f1: AbstractFormat, f2: AbstractFormat) -> bool:
    """`div_eq`: some ``K`` with ``B₂·2^K ≤ 2^e₁``, ``K ≥ emin + 2p − 1`` and
    ``K + e₂ ≥ emin + p − 1``, and ``B₁ ≤ 2^e₂·M``."""
    b1, b2 = _bound(f1), _bound(f2)
    e1, e2 = _exp(f1), _exp(f2)
    if b1 is None or b2 is None or e1 is None or e2 is None:
        return False
    if t.m is not None and b1 > Fraction(2) ** e2 * t.m:
        return False
    if b2 == 0:
        # every divisor is zero, which the lowering sends to the nearest-even
        # operation
        return True
    # the largest `K`, which suits both lower bounds best
    k = _floor_log2(Fraction(2) ** e1 / b2)
    return k >= t.emin + 2 * t.p - 1 and k + e2 >= t.emin + t.p - 1


def _sqrt(t: _Target, f1: AbstractFormat) -> bool:
    """`sqrt_eq`: ``p ≥ 2``, ``9 ≤ M``, ``e₁ ≥ emin + 2p − 1`` and
    ``e₁ ≥ 2·emin + 4p``."""
    e1 = _exp(f1)
    return (
        t.p >= 2 and _le(Fraction(9), t.m) and e1 is not None
        and e1 >= t.emin + 2 * t.p - 1 and e1 >= 2 * t.emin + 4 * t.p
    )


def _fma(t: _Target, f1: AbstractFormat, f2: AbstractFormat, f3: AbstractFormat) -> bool:
    """`fma_eq`: ``B₁·B₂ + B₃ ≤ M`` and ``emin ≤ e₁ + e₂``."""
    b1, b2, b3 = _bound(f1), _bound(f2), _bound(f3)
    e1, e2 = _exp(f1), _exp(f2)
    return (
        b1 is not None and b2 is not None and b3 is not None
        and _le(b1 * b2 + b3, t.m)
        and e1 is not None and e2 is not None and t.emin <= e1 + e2
    )


def _add3(t: _Target, f1: AbstractFormat, f2: AbstractFormat, f3: AbstractFormat) -> bool:
    """`add3_eq`: ``p ≥ 2`` and ``B₁ + B₂ + B₃ < M``."""
    b1, b2, b3 = _bound(f1), _bound(f2), _bound(f3)
    return (
        t.p >= 2 and b1 is not None and b2 is not None and b3 is not None
        and (t.m is None or b1 + b2 + b3 < t.m)
    )


_RULES: dict[EftOp, Callable[..., bool]] = {
    EftOp.ADD: _add,
    EftOp.SUB: _add,
    EftOp.MUL: _mul,
    EftOp.DIV: _div,
    EftOp.SQRT: _sqrt,
    EftOp.FMA: _fma,
    EftOp.ADD3: _add3,
}


def eft_ok(op: EftOp, ctx: Context, *formats: AbstractFormat) -> bool:
    """
    Whether *op* under the round-to-odd *ctx* may be computed by its
    error-free transformation, for operands of *formats*.

    Every operand must be a value of *ctx*'s format.  The conditions cover
    finite operands; the lowering sends the rest (non-finite operands, a zero
    divisor, a non-positive square root) to the nearest-even operation, whose
    result the rounding mode does not change.
    """
    t = _target(ctx)
    if t is None or not all(f.contained_in(t.fmt) for f in formats):
        return False
    return _RULES[op](t, *formats)
