"""
mpfx's round-to-odd by error-free transformation, over FPy's number library.

:func:`eft_round` runs mpfx's ``engine_eft.hpp`` step for step, each hardware
operation a nearest-even operation of FPy in the round-to-odd context's format.
The final step is mpfx-lean's (``Mpfx/Eft.lean``): ``h`` if ``l = 0`` or ``h`` is
odd, else ``h``'s neighbor toward ``l`` -- not mpfx's bit manipulation, so
comparing the C++ with this tests that too.

An oracle for :func:`fpy2.analysis.format_infer.eft_ok`, not library code.
"""

from fractions import Fraction

import fpy2 as fp
from fpy2 import ops
from fpy2.analysis.format_infer import AbstractFormat, EftOp
from fpy2.number import RM, Float, OrdinalContext, RealFloat

__all__ = ['eft_round', 'tight_format']


def tight_format(x: Float) -> AbstractFormat:
    """The tightest format holding *x*: its digits, last digit and magnitude,
    where `eft_ok` is most permissive."""
    if x.is_zero():
        return AbstractFormat(1, 64, RealFloat())
    r = abs(x.as_real())
    tz = (r.c & -r.c).bit_length() - 1
    return AbstractFormat(r.c.bit_length() - tz, r.exp + tz, r)


def _float(v: Float | Fraction) -> Float:
    assert isinstance(v, Float), v
    return v


class _Machine:
    """Nearest-even arithmetic in *ctx*'s format: the hardware being modeled."""

    def __init__(self, ctx: OrdinalContext) -> None:
        self.ctx = ctx
        self.rn = ctx.with_params(rm=RM.RNE)

    def add(self, x: Float, y: Float) -> Float:
        return _float(ops.add(x, y, ctx=self.rn))

    def sub(self, x: Float, y: Float) -> Float:
        return _float(ops.sub(x, y, ctx=self.rn))

    def mul(self, x: Float, y: Float) -> Float:
        return _float(ops.mul(x, y, ctx=self.rn))

    def div(self, x: Float, y: Float) -> Float:
        return _float(ops.div(x, y, ctx=self.rn))

    def sqrt(self, x: Float) -> Float:
        return _float(ops.sqrt(x, ctx=self.rn))

    def fma(self, x: Float, y: Float, z: Float) -> Float:
        return _float(ops.fma(x, y, z, ctx=self.rn))

    def fast_two_sum(self, x: Float, y: Float) -> tuple[Float, Float]:
        s = self.add(x, y)
        return s, self.sub(y, self.sub(s, x))

    def two_sum(self, x: Float, y: Float) -> tuple[Float, Float]:
        if abs(x) < abs(y):
            x, y = y, x
        return self.fast_two_sum(x, y)

    def two_prod(self, x: Float, y: Float) -> tuple[Float, Float]:
        p = self.mul(x, y)
        return p, self.fma(x, y, -p)

    def two_div(self, x: Float, y: Float) -> tuple[Float, Float]:
        q = self.div(x, y)
        return q, self.div(-self.fma(q, y, -x), y)

    def two_sqrt(self, x: Float) -> tuple[Float, Float]:
        r1 = self.sqrt(x)
        n = self.fma(-r1, r1, x)
        return r1, self.div(n, self.mul(Float.from_int(2), r1))

    def eft_fma(self, x: Float, y: Float, z: Float) -> tuple[Float, Float]:
        r1 = self.fma(x, y, z)
        u1, u2 = self.two_prod(x, y)
        a1, a2 = self.two_sum(z, u2)
        b1, b2 = self.two_sum(u1, a1)
        g = self.add(self.sub(b1, r1), b2)
        return r1, self.add(g, a2)

    def distill3(self, ordered: bool, a: tuple[Float, Float, Float]) -> tuple[Float, Float, Float]:
        s0, e0 = (self.fast_two_sum if ordered else self.two_sum)(a[0], a[1])
        s1, e1 = self.two_sum(s0, a[2])
        b1, b2 = self.two_sum(e0, e1)
        return (b1, s1, b2) if abs(s1) < abs(b1) else (s1, b1, b2)

    def finalize(self, h: Float, low: Float) -> Float:
        """``round_finalize``: *h* if *low* is zero or *h* odd, else *h*'s
        neighbor toward *low*."""
        if low.is_zero():
            return h
        if not (h.is_finite() and low.is_finite()):
            # outside the C++'s domain, where only a debug assertion stands:
            # NaN, so it never passes for a finite result
            return Float(isnan=True)
        # neighbors alternate in parity and zero is even, so for `p >= 2` this
        # is the parity of the last digit
        if self.ctx.to_ordinal(h) % 2 == 1:
            return h
        return self.ctx.next_up(h) if low > 0 else self.ctx.next_down(h)


def eft_round(op: EftOp, ctx: OrdinalContext, *xs: Float) -> Float:
    """*op* of *xs* under the round-to-odd *ctx*, as mpfx computes it."""
    m = _Machine(ctx)
    special = not all(x.is_finite() for x in xs)
    match op:
        case EftOp.ADD:
            x, y = xs
            r = m.add(x, y) if special else m.finalize(*m.two_sum(x, y))
        case EftOp.SUB:
            x, y = xs
            r = m.sub(x, y) if special else m.finalize(*m.two_sum(x, -y))
        case EftOp.MUL:
            x, y = xs
            r = m.mul(x, y) if special else m.finalize(*m.two_prod(x, y))
        case EftOp.DIV:
            x, y = xs
            r = m.div(x, y) if special or y.is_zero() else m.finalize(*m.two_div(x, y))
        case EftOp.SQRT:
            (x,) = xs
            r = m.sqrt(x) if special or x <= 0 else m.finalize(*m.two_sqrt(x))
        case EftOp.FMA:
            x, y, z = xs
            r = m.fma(x, y, z) if special else m.finalize(*m.eft_fma(x, y, z))
        case EftOp.ADD3:
            x, y, z = xs
            if special:
                r = m.add(m.add(x, y), z)
            else:
                a = m.distill3(True, m.distill3(False, (x, y, z)))
                r = m.finalize(a[0], a[1])
        case _:
            raise RuntimeError(f'unreachable: {op}')
    return fp.Float(x=r, ctx=ctx)
