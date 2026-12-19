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


def _of(r: Num, *operands: Num) -> Num:
    """*r*, a rule's result from *operands*: as many arms as the most of
    theirs."""
    r.arms = max(x.arms for x in operands)
    return r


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
            made = r[0] if isinstance(r, tuple) else r
            if isinstance(made, Num):
                self.sys.named(made)
                if all(made is not x for x in args):
                    _of(made, *args)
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
        if a.q is not None and b.q is not None:
            return self.sys.const(a.q - b.q if sub else a.q + b.q)
        if a.val is not None and b.val is not None:
            assert a.lim is not None and b.lim is not None
            (ha, la), (hb, lb) = a.lim, b.lim
            if sub:
                return self.sys.integer(a.val - b.val, self.sys.terms.and_(ha, lb), self.sys.terms.and_(la, hb))
            return self.sys.integer(a.val + b.val, self.sys.terms.and_(ha, hb), self.sys.terms.and_(la, lb))
        a, b = self.sys.digits(a), self.sys.digits(b)
        return self.once('sub' if sub else 'add', (a, b), lambda: self._add(a, b))

    def _add(self, a: Num, b: Num) -> Num:
        fin = self.sys.terms.and_(a.fin, b.fin)
        nan = self.sys.terms.or_(a.nan, b.nan, self.sys.terms.and_(self.sys.is_inf(a), self.sys.is_inf(b), self.sys.flag()))
        da, db = self.sys.has_digits(a), self.sys.has_digits(b)
        both = self.sys.terms.and_(da, db)
        assert a.z is not None and b.z is not None
        z = self.sys.terms.and_(fin, self.sys.terms.or_(self.sys.terms.and_(a.z, b.z), self.sys.terms.and_(both, self.sys.flag())))
        m, l = self.sys.pair('add')
        r = Num(m, l, z, fin, nan)
        am, al, bm, bl = _positions(a, b)
        self.sys.state(self.sys.terms.implies(self.sys.terms.and_(both, z), self.sys.terms.and_(self.sys.terms.eq(am, bm), self.sys.terms.eq(al, bl))))
        self.sys.state(self.sys.terms.implies(self.sys.terms.and_(a.z, db), self.sys.terms.and_(self.sys.terms.eq(m, bm), self.sys.terms.eq(l, bl))))
        self.sys.state(self.sys.terms.implies(self.sys.terms.and_(b.z, da), self.sys.terms.and_(self.sys.terms.eq(m, am), self.sys.terms.eq(l, al))))
        self.sys.state(self.sys.terms.implies(self.sys.terms.and_(both, self.sys.has_digits(r)), self.sys.terms.and_(
            self.sys.terms.or_(self.sys.terms.le(m, am + 1), self.sys.terms.le(m, bm + 1)),
            self.sys.terms.or_(self.sys.terms.ge(l, al), self.sys.terms.ge(l, bl)),
            # the wider operand keeps its top digit unless the other reaches it
            self.sys.terms.implies(self.sys.terms.gt(am, bm + 1), self.sys.terms.ge(m, am - 1)), self.sys.terms.implies(self.sys.terms.gt(bm, am + 1), self.sys.terms.ge(m, bm - 1)),
            # and the finer keeps its last
            self.sys.terms.implies(self.sys.terms.lt(al, bl), self.sys.terms.eq(l, al)), self.sys.terms.implies(self.sys.terms.lt(bl, al), self.sys.terms.eq(l, bl)))))
        return r

    def mul(self, a: Num, b: Num) -> Num:
        """`a * b`.  Its last digit is exactly the operands' added; its top
        digit theirs added, or one more."""
        if a.q is not None and b.q is not None:
            return self.sys.const(a.q * b.q)
        for k, x in ((a, b), (b, a)):
            if isinstance(k.val, int) and k.lim == (True, True) and x.val is not None:
                assert x.lim is not None
                lo, hi = x.lim
                if k.val == 0:
                    # 0 * inf is a NaN
                    return self.sys.integer(0, self.sys.terms.and_(lo, hi), self.sys.terms.and_(lo, hi))
                return self.sys.integer(x.val * k.val, *((lo, hi) if k.val > 0 else (hi, lo)))
        a, b = self.sys.digits(a), self.sys.digits(b)
        return self.once('mul', (a, b), lambda: self._mul(a, b))

    def _mul(self, a: Num, b: Num) -> Num:
        assert a.z is not None and b.z is not None
        fin = self.sys.terms.and_(a.fin, b.fin)
        nan = self.sys.terms.or_(a.nan, b.nan, self.sys.terms.and_(self.sys.is_inf(a), b.z), self.sys.terms.and_(a.z, self.sys.is_inf(b)))
        neg = None if a.neg is None or b.neg is None else self.sys.terms.not_(self.sys.terms.iff(a.neg, b.neg))
        m, l = self.sys.pair('mul')
        r = Num(m, l, self.sys.terms.and_(fin, self.sys.terms.or_(a.z, b.z)), fin, nan, neg)
        am, al, bm, bl = _positions(a, b)
        # two numbers in [1, 2) multiply below 4: a carry, unless one is a single digit
        single = self.sys.terms.or_(self.sys.terms.ge(al, am), self.sys.terms.ge(bl, bm))
        self.sys.state(self.sys.terms.implies(self.sys.has_digits(r), self.sys.terms.and_(
            self.sys.terms.eq(l, al + bl), self.sys.terms.ge(m, am + bm), self.sys.terms.le(m, am + bm + self.sys.ite(single, 0, 1)))))
        return r

    def neg(self, a: Num) -> Num:
        if a.q is not None:
            return self.sys.const(-a.q)
        if a.val is not None:
            assert a.lim is not None
            return _of(self.sys.integer(-a.val, a.lim[1], a.lim[0]), a)
        return _of(Num(a.msb, a.lsb, a.z, a.fin, a.nan, None if a.neg is None else self.sys.terms.not_(a.neg)), a)

    def abs(self, a: Num) -> Num:
        if a.q is not None:
            return self.sys.const(abs(a.q))
        if a.val is not None:
            assert a.lim is not None
            lo, hi = a.lim
            v = a.val
            mag = v if isinstance(v, int) and v >= 0 else self.sys.ite(self.sys.terms.lt(v, 0), -v, v)
            return _of(self.sys.integer(mag, self.sys.terms.and_(lo, hi), self.sys.terms.or_(lo, hi)), a)
        return _of(Num(a.msb, a.lsb, a.z, a.fin, a.nan, False), a)

    def fma(self, a: Num, b: Num, c: Num) -> Num:
        return self.plus(self.mul(a, b), c)

    def hypot(self, a: Num, b: Num) -> Num:
        """`sqrt(a*a + b*b)`: between the larger magnitude and the two added;
        an infinity if either is one, whatever the other."""
        a, b = self.sys.digits(a), self.sys.digits(b)
        assert a.z is not None and b.z is not None
        inf = self.sys.terms.or_(self.sys.is_inf(a), self.sys.is_inf(b))
        m, l = self.sys.pair('hyp')
        r = Num(m, l, self.sys.terms.and_(a.z, b.z), self.sys.terms.and_(a.fin, b.fin), self.sys.terms.and_(self.sys.terms.not_(inf), self.sys.terms.or_(a.nan, b.nan)), False)
        am, _, bm, _ = _positions(a, b)
        da, db = self.sys.has_digits(a), self.sys.has_digits(b)
        self.sys.state(self.sys.terms.implies(self.sys.has_digits(r), self.sys.terms.and_(
            self.sys.terms.or_(self.sys.terms.and_(da, self.sys.terms.le(m, am + 1)), self.sys.terms.and_(db, self.sys.terms.le(m, bm + 1))),
            self.sys.terms.implies(da, self.sys.terms.ge(m, am)), self.sys.terms.implies(db, self.sys.terms.ge(m, bm)))))
        return _of(r, a, b)

    def logb(self, x: Num) -> Num:
        """The exponent of *x*: `-inf` of a zero, `+inf` of an infinity, a NaN
        of a NaN."""
        if x.q is not None and x.q != 0:
            msb = self.sys.const(x.q).msb
            assert isinstance(msb, int)
            return self.sys.const(msb)
        x = self.sys.digits(x)
        assert x.msb is not None and x.z is not None
        return _of(self.sys.integer(x.msb, x.fin, self.sys.terms.and_(self.sys.terms.not_(x.z), self.sys.terms.not_(x.nan))), x)

    def exp2(self, k: Num) -> Num | None:
        """`2 ** k` for an integer *k*: 0 at `-inf`, an infinity at `+inf`;
        `None` where *k* is not an integer followed exactly."""
        if k.val is None:
            return None
        assert k.lim is not None
        if isinstance(k.val, int) and k.lim == (True, True):
            return self.sys.const(Fraction(2) ** k.val)
        lo, hi = k.lim
        return _of(Num(k.val, k.val, self.sys.terms.and_(lo, self.sys.terms.not_(hi)), lo, self.sys.terms.and_(self.sys.terms.not_(lo), self.sys.terms.not_(hi)), False), k)

    def extremum(self, xs: list[Num], greatest: bool) -> Num:
        """`max` (or `min`) of *xs*: one of them, and a NaN if any is."""
        qs = [x.q for x in xs]
        if all(q is not None for q in qs):
            return self.sys.const((max if greatest else min)(q for q in qs if q is not None))
        if all(x.val is not None for x in xs):
            lims = [x.lim for x in xs]
            vals = [x.val for x in xs]
            assert all(lim is not None for lim in lims)
            m = self.sys.fresh('max')
            self.sys.state(self.sys.terms.and_(*(self.sys.terms.implies(self.sys.terms.and_(*lim), self.sys.terms.ge(m, v) if greatest else self.sys.terms.le(m, v))
                                for lim, v in zip(lims, vals, strict=True) if lim is not None and v is not None)))
            any_nan = self.sys.terms.or_(*(self.sys.terms.and_(self.sys.terms.not_(lim[0]), self.sys.terms.not_(lim[1])) for lim in lims if lim is not None))
            if greatest:
                below = self.sys.terms.and_(*(lim[0] for lim in lims if lim is not None))
                above = self.sys.terms.or_(*(lim[1] for lim in lims if lim is not None))
            else:
                below = self.sys.terms.or_(*(lim[0] for lim in lims if lim is not None))
                above = self.sys.terms.and_(*(lim[1] for lim in lims if lim is not None))
            below, above = self.sys.terms.and_(below, self.sys.terms.not_(any_nan)), self.sys.terms.and_(above, self.sys.terms.not_(any_nan))
            # where finite, it is one of the finite ones
            self.sys.state(self.sys.terms.implies(self.sys.terms.and_(below, above), self.sys.terms.or_(*(
                self.sys.terms.and_(*lim, self.sys.terms.eq(m, v)) for lim, v in zip(lims, vals, strict=True)
                if lim is not None and v is not None))))
            return _of(self.sys.integer(m, below, above), *xs)
        r = self.sys.digits(xs[0])
        for x in xs[1:]:
            r = self.sys.merge_nums(self.sys.flag(), self.sys.digits(x), r)
        return r if len(xs) == 1 else _of(r, *xs)

    # -- truth values ------------------------------------------------------

    def compare(self, op: CompareOp, a: Num, b: Num) -> Formula:
        """`a op b`.  Decided by the values where both are finite integers;
        `|a| >= b` for a positive constant says where `a`'s top digit is."""
        if a.q is not None and b.q is not None:
            return _compares(op, a.q, b.q)
        if a.val is not None and b.val is not None:
            assert a.lim is not None and b.lim is not None
            c = self.sys.flag()
            self.sys.state(self.sys.terms.implies(self.sys.terms.and_(*a.lim, *b.lim), self.sys.terms.iff(c, self._int_compare(op, a.val, b.val))))
            return c
        if b.q is None and a.q is not None:
            return self.compare(op.invert(), b, a)
        a = self.sys.digits(a)
        assert a.z is not None and a.msb is not None
        if b.q == 0 and op in (CompareOp.EQ, CompareOp.NE):
            return a.z if op is CompareOp.EQ else self.sys.terms.not_(a.z)
        c = self.sys.flag()
        if b.q is not None and b.q > 0 and op in (CompareOp.GE, CompareOp.GT, CompareOp.LT, CompareOp.LE):
            k = self.sys.const(b.q)
            assert isinstance(k.msb, int) and isinstance(k.lsb, int)
            at_least = op in (CompareOp.GE, CompareOp.GT)
            # "a is at least (or above) b"
            big = c if at_least else self.sys.flag()
            if not at_least:
                self.sys.state(self.sys.terms.iff(c, self.sys.terms.and_(self.sys.terms.not_(big), self.sys.terms.not_(a.nan))))
            self.sys.state(self.sys.terms.implies(self.sys.terms.or_(a.nan, a.z), self.sys.terms.not_(big)))
            self.sys.state(self.sys.terms.implies(self.sys.terms.and_(big, self.sys.has_digits(a)), self.sys.terms.ge(a.msb, k.msb)))
            if a.neg is False:
                # a magnitude: `big` is `a > b` where strict
                strict = op in (CompareOp.GT, CompareOp.LE)
                self.sys.state(self.sys.terms.implies(self.sys.is_inf(a), big))
                top = k.msb - 1 if (k.msb == k.lsb and not strict) else k.msb
                self.sys.state(self.sys.terms.implies(self.sys.terms.and_(self.sys.terms.not_(big), self.sys.has_digits(a)), self.sys.terms.le(a.msb, top)))
        return c

    def _int_compare(self, op: CompareOp, x: IntTerm, y: IntTerm) -> Formula:
        match op:
            case CompareOp.LT:
                return self.sys.terms.lt(x, y)
            case CompareOp.LE:
                return self.sys.terms.le(x, y)
            case CompareOp.GT:
                return self.sys.terms.gt(x, y)
            case CompareOp.GE:
                return self.sys.terms.ge(x, y)
            case CompareOp.EQ:
                return self.sys.terms.eq(x, y)
            case CompareOp.NE:
                return self.sys.terms.not_(self.sys.terms.eq(x, y))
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
        x = self.sys.digits(x)
        assert x.z is not None
        b = self.sys.flag()
        if x.neg is None:
            x.neg = self.sys.flag()
        self.sys.state(self.sys.terms.implies(self.sys.terms.and_(self.sys.terms.not_(x.z), self.sys.terms.not_(x.nan)), self.sys.terms.iff(b, x.neg)))
        return b

    def some_truth(self, x: Num) -> Formula:
        """A test there is no rule for (`isnormal`): some truth value."""
        self.sys.digits(x)
        return self.sys.flag()

    # -- operations whose exact result the context then rounds -------------

    def copysign(self, a: Num, b: Num) -> Num:
        """*a*'s magnitude under *b*'s sign."""
        a, b = self.sys.digits(a), self.sys.digits(b)
        assert b.z is not None
        signed = self.sys.terms.and_(self.sys.terms.not_(b.nan), self.sys.terms.not_(b.z))       # where `neg` is the sign bit
        if b.neg is None:
            neg = None
        elif signed is True:
            neg = b.neg
        else:
            neg = self.sys.terms.select(signed, b.neg, self.sys.flag())
        return _of(Num(a.msb, a.lsb, a.z, a.fin, a.nan, neg), a, b)

    def div(self, a: Num, b: Num) -> Num:
        """`a / b`: its top digit is the operands' apart, or one lower; its
        last is known only where *b* is a single digit."""
        if a.q is not None and b.q is not None and b.q != 0:
            return self.sys.const(a.q / b.q)
        a, b = self.sys.digits(a), self.sys.digits(b)
        return self.once('div', (a, b), lambda: self._div(a, b))

    def _div(self, a: Num, b: Num) -> Num:
        assert a.z is not None and b.z is not None
        nan = self.sys.terms.or_(a.nan, b.nan, self.sys.terms.and_(self.sys.is_inf(a), self.sys.is_inf(b)), self.sys.terms.and_(a.z, b.z))
        fin = self.sys.terms.and_(self.sys.terms.not_(nan), a.fin, self.sys.terms.not_(b.z))
        m, l = self.sys.pair('div')
        r = Num(m, l, self.sys.terms.and_(fin, self.sys.terms.or_(a.z, self.sys.is_inf(b))), fin, nan)
        am, al, bm, bl = _positions(a, b)
        self.sys.state(self.sys.terms.implies(self.sys.has_digits(r), self.sys.terms.and_(
            self.sys.terms.le(m, am - bm), self.sys.terms.ge(m, am - bm - 1),
            self.sys.terms.implies(self.sys.terms.ge(bl, bm), self.sys.terms.and_(self.sys.terms.eq(m, am - bm), self.sys.terms.eq(l, al - bm))))))
        return r

    def fdim(self, a: Num, b: Num) -> Num:
        """`a - b` where that is above zero, else zero."""
        d = self.plus(a, b, sub=True)
        a, b, d = self.sys.digits(a), self.sys.digits(b), self.sys.digits(d)
        assert d.z is not None
        nan = self.sys.terms.or_(a.nan, b.nan)
        keep = self.sys.terms.and_(self.sys.flag(), self.sys.terms.not_(d.nan))
        z = self.sys.terms.or_(self.sys.terms.not_(keep), d.z)
        fin = self.sys.terms.or_(self.sys.terms.not_(keep), d.fin)
        if nan is not False:
            z, fin = self.sys.terms.and_(self.sys.terms.not_(nan), z), self.sys.terms.and_(self.sys.terms.not_(nan), fin)
        return _of(Num(d.msb, d.lsb, z, fin, nan, False), d)

    def rem(self, a: Num, b: Num, kind: Remainder) -> Num:
        """What is left of *a* after whole multiples of *b* (`Remainder`): a
        multiple of the finer grid, below *b*; no larger than *a* except for
        `mod`."""
        a, b = self.sys.digits(a), self.sys.digits(b)
        return self.once(kind, (a, b), lambda: self._rem(a, b, kind))

    def _rem(self, a: Num, b: Num, kind: Remainder) -> Num:
        assert a.z is not None and b.z is not None
        nan = self.sys.terms.or_(a.nan, b.nan, self.sys.is_inf(a), b.z)
        # nothing taken off: `a` itself, or for `mod` it may be `b`
        left = self.sys.terms.and_(self.sys.terms.not_(nan), a.fin, self.sys.is_inf(b))
        m, l = self.sys.pair('rem')
        r = Num(m, l, self.sys.flag(), self.sys.flag(), nan)
        assert r.z is not None
        am, al, bm, bl = _positions(a, b)
        self.sys.state(self.sys.terms.and_(self.sys.terms.implies(r.z, r.fin), self.sys.terms.implies(nan, self.sys.terms.not_(r.fin))))
        self.sys.state(self.sys.terms.implies(self.sys.terms.and_(self.sys.terms.not_(nan), a.fin, b.fin), r.fin))
        if kind != Remainder.MOD:
            self.sys.state(self.sys.terms.implies(left, self.sys.terms.and_(
                r.fin, self.sys.terms.iff(r.z, a.z), self.sys.terms.implies(self.sys.has_digits(a), self.sys.terms.and_(self.sys.terms.eq(m, am), self.sys.terms.eq(l, al))))))
        self.sys.state(self.sys.terms.implies(a.z, self.sys.terms.or_(r.z, nan)))
        both = self.sys.terms.and_(self.sys.has_digits(a), self.sys.has_digits(b), self.sys.has_digits(r))
        self.sys.state(self.sys.terms.implies(both, self.sys.terms.and_(
            self.sys.terms.le(m, bm - (1 if kind == Remainder.NEAREST else 0)),
            self.sys.terms.or_(self.sys.terms.ge(l, al), self.sys.terms.ge(l, bl)))))
        if kind != Remainder.MOD:
            self.sys.state(self.sys.terms.implies(both, self.sys.terms.le(m, am)))
        return r


def _positions(a: Num, b: Num) -> tuple[IntTerm, IntTerm, IntTerm, IntTerm]:
    """The digit positions of *a* and *b*, both with their digits filled in."""
    assert a.msb is not None and a.lsb is not None and b.msb is not None and b.lsb is not None
    return a.msb, a.lsb, b.msb, b.lsb
