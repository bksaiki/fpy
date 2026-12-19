"""
What each exact operation's result is, given its operands.

Every rule states a relation between operands and result that is *total* --
whatever the operands, some result satisfies it -- and states it outright.
Positions are only ever constrained, and only ever read, where the number
they belong to has digits.
"""

from collections.abc import Callable, Hashable
from enum import Enum, auto
from fractions import Fraction
from typing import cast

from ...ast.fpyast import CompareOp
from .solver import Formula
from .system import IntTerm, Num, System

__all__ = ['Arith', 'Remainder']


def _print(x: Num) -> Hashable:
    """What tells one value from another: two numbers with the same print are
    the same value in every run.  A constant is its value, an integer its
    term.  Otherwise the positions and kinds do not say it (`x` and `-x`
    share them): the sign does where it is known, and where it is not, only
    the number itself is itself."""
    if x.q is not None:
        return ('q', x.q)
    if x.val is not None:
        assert x.lim is not None
        return ('i', x.val, *x.lim)
    return ('d', x.msb, x.lsb, x.z, x.fin, x.nan, ('self', id(x)) if x.neg is None else x.neg)


class Remainder(Enum):
    """Which whole multiples a remainder takes off."""

    FMOD = auto()
    """toward zero"""
    MOD = auto()
    """downward"""
    NEAREST = auto()
    """to nearest (`remainder`)"""


def _compares(op: CompareOp, x: Fraction, y: Fraction) -> bool:
    match op:
        case CompareOp.LT:
            return x < y
        case CompareOp.LE:
            return x <= y
        case CompareOp.GT:
            return x > y
        case CompareOp.GE:
            return x >= y
        case CompareOp.EQ:
            return x == y
        case CompareOp.NE:
            return x != y
        case _:
            raise RuntimeError(f'unreachable: {op}')


class Arith:
    """The exact rules over a :class:`System`."""

    sys: System
    _numbered: dict[Hashable, tuple[object, tuple[Num, ...]]]
    """(rule, operands' prints) -> (result, operands): the same operation on
    the same values is the same value.  The operands are kept, so the ids a
    print names stay theirs."""
    _count: int

    def __init__(self, sys: System) -> None:
        self.sys = sys
        self._numbered = {}
        self._count = 0

    def once[R](self, name: Hashable, args: tuple[Num, ...], make: Callable[[], R]) -> R:
        """*make*() the first time this rule meets these operands; that same
        result after."""
        key = (name, *map(_print, args))
        hit = self._numbered.get(key)
        if hit is None:
            r = make()
            if isinstance(r, Num):
                self.sys.named(r)
            elif isinstance(r, tuple) and isinstance(r[0], Num):
                self.sys.named(r[0])
            hit = self._numbered[key] = (r, args)
        out, _ = hit
        # one key, one rule: what it made the first time
        return cast(R, out)

    def unique(self) -> Hashable:
        """A key no other result has."""
        self._count += 1
        return ('unique', self._count)

    # -- arithmetic --------------------------------------------------------

    def plus(self, a: Num, b: Num, sub: bool = False) -> Num:
        """`a + b` (or `a - b`).  Finite where both are; with digits no higher
        than a carry over the wider operand and no finer than the finer."""
        sys, tm = self.sys, self.sys.tm
        if a.q is not None and b.q is not None:
            return sys.const(a.q - b.q if sub else a.q + b.q)
        if a.val is not None and b.val is not None:
            assert a.lim is not None and b.lim is not None
            (ha, la), (hb, lb) = a.lim, b.lim
            if sub:
                return sys.integer(a.val - b.val, tm.and_(ha, lb), tm.and_(la, hb))
            return sys.integer(a.val + b.val, tm.and_(ha, hb), tm.and_(la, lb))
        a, b = sys.digits(a), sys.digits(b)
        return self.once('sub' if sub else 'add', (a, b), lambda: self._add(a, b))

    def _add(self, a: Num, b: Num) -> Num:
        sys, tm = self.sys, self.sys.tm
        fin = tm.and_(a.fin, b.fin)
        nan = tm.or_(a.nan, b.nan, tm.and_(sys.is_inf(a), sys.is_inf(b), sys.flag()))
        da, db = sys.has_digits(a), sys.has_digits(b)
        both = tm.and_(da, db)
        assert a.z is not None and b.z is not None
        z = tm.and_(fin, tm.or_(tm.and_(a.z, b.z), tm.and_(both, sys.flag())))
        m, l = sys.pair('add')
        r = Num(m, l, z, fin, nan)
        am, al, bm, bl = _positions(a, b)
        sys.state(tm.implies(tm.and_(both, z), tm.and_(tm.eq(am, bm), tm.eq(al, bl))))
        sys.state(tm.implies(tm.and_(a.z, db), tm.and_(tm.eq(m, bm), tm.eq(l, bl))))
        sys.state(tm.implies(tm.and_(b.z, da), tm.and_(tm.eq(m, am), tm.eq(l, al))))
        sys.state(tm.implies(tm.and_(both, sys.has_digits(r)), tm.and_(
            tm.or_(tm.le(m, am + 1), tm.le(m, bm + 1)),
            tm.or_(tm.ge(l, al), tm.ge(l, bl)),
            # the wider operand keeps its top digit unless the other reaches it
            tm.implies(tm.gt(am, bm + 1), tm.ge(m, am - 1)), tm.implies(tm.gt(bm, am + 1), tm.ge(m, bm - 1)),
            # and the finer keeps its last
            tm.implies(tm.lt(al, bl), tm.eq(l, al)), tm.implies(tm.lt(bl, al), tm.eq(l, bl)))))
        return r

    def mul(self, a: Num, b: Num) -> Num:
        """`a * b`.  Its last digit is exactly the operands' added; its top
        digit theirs added, or one more."""
        sys, tm = self.sys, self.sys.tm
        if a.q is not None and b.q is not None:
            return sys.const(a.q * b.q)
        for k, x in ((a, b), (b, a)):
            if isinstance(k.val, int) and k.lim == (True, True) and x.val is not None:
                assert x.lim is not None
                lo, hi = x.lim
                if k.val == 0:
                    # 0 * inf is a NaN
                    return sys.integer(0, tm.and_(lo, hi), tm.and_(lo, hi))
                return sys.integer(x.val * k.val, *((lo, hi) if k.val > 0 else (hi, lo)))
        a, b = sys.digits(a), sys.digits(b)
        return self.once('mul', (a, b), lambda: self._mul(a, b))

    def _mul(self, a: Num, b: Num) -> Num:
        sys, tm = self.sys, self.sys.tm
        assert a.z is not None and b.z is not None
        fin = tm.and_(a.fin, b.fin)
        nan = tm.or_(a.nan, b.nan, tm.and_(sys.is_inf(a), b.z), tm.and_(a.z, sys.is_inf(b)))
        neg = None if a.neg is None or b.neg is None else tm.not_(tm.iff(a.neg, b.neg))
        m, l = sys.pair('mul')
        r = Num(m, l, tm.and_(fin, tm.or_(a.z, b.z)), fin, nan, neg)
        am, al, bm, bl = _positions(a, b)
        # two numbers in [1, 2) multiply below 4: a carry, unless one is a single digit
        single = tm.or_(tm.ge(al, am), tm.ge(bl, bm))
        sys.state(tm.implies(sys.has_digits(r), tm.and_(
            tm.eq(l, al + bl), tm.ge(m, am + bm), tm.le(m, am + bm + sys.ite(single, 0, 1)))))
        return r

    def neg(self, a: Num) -> Num:
        sys = self.sys
        if a.q is not None:
            return sys.const(-a.q)
        if a.val is not None:
            assert a.lim is not None
            return sys.integer(-a.val, a.lim[1], a.lim[0])
        return Num(a.msb, a.lsb, a.z, a.fin, a.nan, None if a.neg is None else sys.tm.not_(a.neg))

    def abs(self, a: Num) -> Num:
        sys, tm = self.sys, self.sys.tm
        if a.q is not None:
            return sys.const(abs(a.q))
        if a.val is not None:
            assert a.lim is not None
            lo, hi = a.lim
            v = a.val
            mag = v if isinstance(v, int) and v >= 0 else sys.ite(tm.lt(v, 0), -v, v)
            return sys.integer(mag, tm.and_(lo, hi), tm.or_(lo, hi))
        return Num(a.msb, a.lsb, a.z, a.fin, a.nan, False)

    def fma(self, a: Num, b: Num, c: Num) -> Num:
        return self.plus(self.mul(a, b), c)

    def hypot(self, a: Num, b: Num) -> Num:
        """`sqrt(a*a + b*b)`: between the larger magnitude and the two added;
        an infinity if either is one, whatever the other."""
        sys, tm = self.sys, self.sys.tm
        a, b = sys.digits(a), sys.digits(b)
        assert a.z is not None and b.z is not None
        inf = tm.or_(sys.is_inf(a), sys.is_inf(b))
        m, l = sys.pair('hyp')
        r = Num(m, l, tm.and_(a.z, b.z), tm.and_(a.fin, b.fin), tm.and_(tm.not_(inf), tm.or_(a.nan, b.nan)), False)
        am, _, bm, _ = _positions(a, b)
        da, db = sys.has_digits(a), sys.has_digits(b)
        sys.state(tm.implies(sys.has_digits(r), tm.and_(
            tm.or_(tm.and_(da, tm.le(m, am + 1)), tm.and_(db, tm.le(m, bm + 1))),
            tm.implies(da, tm.ge(m, am)), tm.implies(db, tm.ge(m, bm)))))
        return r

    def logb(self, x: Num) -> Num:
        """The exponent of *x*: `-inf` of a zero, `+inf` of an infinity, a NaN
        of a NaN."""
        sys, tm = self.sys, self.sys.tm
        if x.q is not None and x.q != 0:
            msb = sys.const(x.q).msb
            assert isinstance(msb, int)
            return sys.const(msb)
        x = sys.digits(x)
        assert x.msb is not None and x.z is not None
        return sys.integer(x.msb, x.fin, tm.and_(tm.not_(x.z), tm.not_(x.nan)))

    def exp2(self, k: Num) -> Num | None:
        """`2 ** k` for an integer *k*: 0 at `-inf`, an infinity at `+inf`;
        `None` where *k* is not an integer followed exactly."""
        sys, tm = self.sys, self.sys.tm
        if k.val is None:
            return None
        assert k.lim is not None
        if isinstance(k.val, int) and k.lim == (True, True):
            return sys.const(Fraction(2) ** k.val)
        lo, hi = k.lim
        return Num(k.val, k.val, tm.and_(lo, tm.not_(hi)), lo, tm.and_(tm.not_(lo), tm.not_(hi)), False)

    def extremum(self, xs: list[Num], greatest: bool) -> Num:
        """`max` (or `min`) of *xs*: one of them, and a NaN if any is."""
        sys, tm = self.sys, self.sys.tm
        qs = [x.q for x in xs]
        if all(q is not None for q in qs):
            return sys.const((max if greatest else min)(q for q in qs if q is not None))
        if all(x.val is not None for x in xs):
            lims = [x.lim for x in xs]
            vals = [x.val for x in xs]
            assert all(lim is not None for lim in lims)
            m = sys.fresh('max')
            sys.state(tm.and_(*(tm.implies(tm.and_(*lim), tm.ge(m, v) if greatest else tm.le(m, v))
                                for lim, v in zip(lims, vals, strict=True) if lim is not None and v is not None)))
            any_nan = tm.or_(*(tm.and_(tm.not_(lim[0]), tm.not_(lim[1])) for lim in lims if lim is not None))
            if greatest:
                below = tm.and_(*(lim[0] for lim in lims if lim is not None))
                above = tm.or_(*(lim[1] for lim in lims if lim is not None))
            else:
                below = tm.or_(*(lim[0] for lim in lims if lim is not None))
                above = tm.and_(*(lim[1] for lim in lims if lim is not None))
            below, above = tm.and_(below, tm.not_(any_nan)), tm.and_(above, tm.not_(any_nan))
            # where finite, it is one of the finite ones
            sys.state(tm.implies(tm.and_(below, above), tm.or_(*(
                tm.and_(*lim, tm.eq(m, v)) for lim, v in zip(lims, vals, strict=True)
                if lim is not None and v is not None))))
            return sys.integer(m, below, above)
        r = sys.digits(xs[0])
        for x in xs[1:]:
            r = sys.merge_nums(sys.flag(), sys.digits(x), r)
        return r

    # -- truth values ------------------------------------------------------

    def compare(self, op: CompareOp, a: Num, b: Num) -> Formula:
        """`a op b`.  Decided by the values where both are finite integers;
        `|a| >= b` for a positive constant says where `a`'s top digit is."""
        sys, tm = self.sys, self.sys.tm
        if a.q is not None and b.q is not None:
            return _compares(op, a.q, b.q)
        if a.val is not None and b.val is not None:
            assert a.lim is not None and b.lim is not None
            c = sys.flag()
            sys.state(tm.implies(tm.and_(*a.lim, *b.lim), tm.iff(c, self._int_compare(op, a.val, b.val))))
            return c
        if b.q is None and a.q is not None:
            return self.compare(op.invert(), b, a)
        a = sys.digits(a)
        assert a.z is not None and a.msb is not None
        if b.q == 0 and op in (CompareOp.EQ, CompareOp.NE):
            return a.z if op is CompareOp.EQ else tm.not_(a.z)
        c = sys.flag()
        if b.q is not None and b.q > 0 and op in (CompareOp.GE, CompareOp.GT, CompareOp.LT, CompareOp.LE):
            k = sys.const(b.q)
            assert isinstance(k.msb, int) and isinstance(k.lsb, int)
            at_least = op in (CompareOp.GE, CompareOp.GT)
            # "a is at least (or above) b"
            big = c if at_least else sys.flag()
            if not at_least:
                sys.state(tm.iff(c, tm.and_(tm.not_(big), tm.not_(a.nan))))
            sys.state(tm.implies(tm.or_(a.nan, a.z), tm.not_(big)))
            sys.state(tm.implies(tm.and_(big, sys.has_digits(a)), tm.ge(a.msb, k.msb)))
            if a.neg is False:
                # a magnitude: `big` is `a > b` where strict
                strict = op in (CompareOp.GT, CompareOp.LE)
                sys.state(tm.implies(sys.is_inf(a), big))
                top = k.msb - 1 if (k.msb == k.lsb and not strict) else k.msb
                sys.state(tm.implies(tm.and_(tm.not_(big), sys.has_digits(a)), tm.le(a.msb, top)))
        return c

    def _int_compare(self, op: CompareOp, x: IntTerm, y: IntTerm) -> Formula:
        tm = self.sys.tm
        match op:
            case CompareOp.LT:
                return tm.lt(x, y)
            case CompareOp.LE:
                return tm.le(x, y)
            case CompareOp.GT:
                return tm.gt(x, y)
            case CompareOp.GE:
                return tm.ge(x, y)
            case CompareOp.EQ:
                return tm.eq(x, y)
            case CompareOp.NE:
                return tm.not_(tm.eq(x, y))
            case _:
                raise RuntimeError(f'unreachable: {op}')

    def is_finite(self, x: Num) -> Formula:
        return self.sys.digits(x).fin

    def is_nan(self, x: Num) -> Formula:
        return self.sys.digits(x).nan

    def is_inf(self, x: Num) -> Formula:
        return self.sys.is_inf(self.sys.digits(x))

    def sign_bit(self, x: Num) -> Formula:
        """`neg` is the sign bit, except of a zero or a NaN."""
        sys, tm = self.sys, self.sys.tm
        x = sys.digits(x)
        assert x.z is not None
        b = sys.flag()
        if x.neg is None:
            x.neg = sys.flag()
        sys.state(tm.implies(tm.and_(tm.not_(x.z), tm.not_(x.nan)), tm.iff(b, x.neg)))
        return b

    def some_truth(self, x: Num) -> Formula:
        """A test there is no rule for (`isnormal`): some truth value."""
        self.sys.digits(x)
        return self.sys.flag()

    # -- operations whose exact result the context then rounds -------------

    def copysign(self, a: Num, b: Num) -> Num:
        """*a*'s magnitude under *b*'s sign."""
        sys, tm = self.sys, self.sys.tm
        a, b = sys.digits(a), sys.digits(b)
        assert b.z is not None
        signed = tm.and_(tm.not_(b.nan), tm.not_(b.z))       # where `neg` is the sign bit
        if b.neg is None:
            neg = None
        elif signed is True:
            neg = b.neg
        else:
            neg = tm.select(signed, b.neg, sys.flag())
        return Num(a.msb, a.lsb, a.z, a.fin, a.nan, neg)

    def div(self, a: Num, b: Num) -> Num:
        """`a / b`: its top digit is the operands' apart, or one lower; its
        last is known only where *b* is a single digit."""
        sys = self.sys
        if a.q is not None and b.q is not None and b.q != 0:
            return sys.const(a.q / b.q)
        a, b = sys.digits(a), sys.digits(b)
        return self.once('div', (a, b), lambda: self._div(a, b))

    def _div(self, a: Num, b: Num) -> Num:
        sys, tm = self.sys, self.sys.tm
        assert a.z is not None and b.z is not None
        nan = tm.or_(a.nan, b.nan, tm.and_(sys.is_inf(a), sys.is_inf(b)), tm.and_(a.z, b.z))
        fin = tm.and_(tm.not_(nan), a.fin, tm.not_(b.z))
        m, l = sys.pair('div')
        r = Num(m, l, tm.and_(fin, tm.or_(a.z, sys.is_inf(b))), fin, nan)
        am, al, bm, bl = _positions(a, b)
        sys.state(tm.implies(sys.has_digits(r), tm.and_(
            tm.le(m, am - bm), tm.ge(m, am - bm - 1),
            tm.implies(tm.ge(bl, bm), tm.and_(tm.eq(m, am - bm), tm.eq(l, al - bm))))))
        return r

    def fdim(self, a: Num, b: Num) -> Num:
        """`a - b` where that is above zero, else zero."""
        sys, tm = self.sys, self.sys.tm
        d = self.plus(a, b, sub=True)
        a, b, d = sys.digits(a), sys.digits(b), sys.digits(d)
        assert d.z is not None
        nan = tm.or_(a.nan, b.nan)
        keep = tm.and_(sys.flag(), tm.not_(d.nan))
        z = tm.or_(tm.not_(keep), d.z)
        fin = tm.or_(tm.not_(keep), d.fin)
        if nan is not False:
            z, fin = tm.and_(tm.not_(nan), z), tm.and_(tm.not_(nan), fin)
        return Num(d.msb, d.lsb, z, fin, nan, False)

    def rem(self, a: Num, b: Num, kind: Remainder) -> Num:
        """What is left of *a* after whole multiples of *b* (`Remainder`): a
        multiple of the finer grid, below *b*; no larger than *a* except for
        `mod`."""
        sys = self.sys
        a, b = sys.digits(a), sys.digits(b)
        return self.once(kind, (a, b), lambda: self._rem(a, b, kind))

    def _rem(self, a: Num, b: Num, kind: Remainder) -> Num:
        sys, tm = self.sys, self.sys.tm
        assert a.z is not None and b.z is not None
        nan = tm.or_(a.nan, b.nan, sys.is_inf(a), b.z)
        # nothing taken off: `a` itself, or for `mod` it may be `b`
        left = tm.and_(tm.not_(nan), a.fin, sys.is_inf(b))
        m, l = sys.pair('rem')
        r = Num(m, l, sys.flag(), sys.flag(), nan)
        assert r.z is not None
        am, al, bm, bl = _positions(a, b)
        sys.state(tm.and_(tm.implies(r.z, r.fin), tm.implies(nan, tm.not_(r.fin))))
        sys.state(tm.implies(tm.and_(tm.not_(nan), a.fin, b.fin), r.fin))
        if kind != Remainder.MOD:
            sys.state(tm.implies(left, tm.and_(
                r.fin, tm.iff(r.z, a.z), tm.implies(sys.has_digits(a), tm.and_(tm.eq(m, am), tm.eq(l, al))))))
        sys.state(tm.implies(a.z, tm.or_(r.z, nan)))
        both = tm.and_(sys.has_digits(a), sys.has_digits(b), sys.has_digits(r))
        sys.state(tm.implies(both, tm.and_(
            tm.le(m, bm - (1 if kind == Remainder.NEAREST else 0)),
            tm.or_(tm.ge(l, al), tm.ge(l, bl)))))
        if kind != Remainder.MOD:
            sys.state(tm.implies(both, tm.le(m, am)))
        return r


def _positions(a: Num, b: Num) -> tuple[IntTerm, IntTerm, IntTerm, IntTerm]:
    """The digit positions of *a* and *b*, both with their digits filled in."""
    assert a.msb is not None and a.lsb is not None and b.msb is not None and b.lsb is not None
    return a.msb, a.lsb, b.msb, b.lsb
