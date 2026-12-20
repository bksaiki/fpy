"""
Rounding: one rule, read off the context.

What a context keeps of a value is its *format*: how many digits, the lowest
position, the largest values.  What it does with an operand it cannot round
the usual way -- a NaN, an infinity, a value past the largest, one below the
smallest -- is *asked of the context*: it rounds one such operand, and the
answer is taken as what it does with all of them.  No context class is named.
"""

from collections.abc import Hashable
from dataclasses import dataclass, replace
from enum import Enum, auto
from fractions import Fraction
from typing import Literal

from ...number import Context, Float, RealFloat, RoundingMode
from ...number.context.real import RealContext
from ..format_infer.analysis import to_abstract
from .arith import Arith
from .solver import Formula, TermManager
from .system import IntTerm, Num, System, Unsupported

__all__ = ['Case', 'Fmt', 'Outcome', 'Rounder', 'ToInteger']


class Outcome(Enum):
    USUAL = auto()
    """Rounded the usual way: a zero stays one, the tiny go to zero or the
    smallest value."""
    RAISE = auto()
    FREE = auto()
    """Not known."""
    WRAP = auto()
    """Some value of the format."""


class Case(Enum):
    """What an operand is, of those a context may treat apart."""

    NAN = auto()
    POS_INF = auto()
    NEG_INF = auto()
    ZERO = auto()
    POS = auto()
    """Positive, in a format without positive values."""
    NEG = auto()
    """Negative, in a format without negative values."""
    POS_TINY = auto()
    """Positive, below the smallest value."""
    NEG_TINY = auto()
    POS_HUGE = auto()
    """Positive, past the largest value."""
    NEG_HUGE = auto()


type Top = int | None | Literal[False]
"""The exponent of a format's largest value of one sign: `None` where it has
none, `False` where it has no value of that sign."""


class ToInteger(Enum):
    """How `ceil`, `floor`, `trunc`, `roundint` and `nearbyint` round."""

    NO_CARRY = auto()
    """Never carries (`trunc`)."""
    CARRY = auto()
    """May carry (`ceil`, `floor`, `nearbyint`)."""
    NEAREST = auto()
    """To nearest (`roundint`): may carry."""


@dataclass(frozen=True, eq=False)
class Fmt:
    """A context as the rounding rule reads it."""

    key: Hashable
    prec: int | None
    """The digits a value keeps; `None`, any number."""
    least: IntTerm | None
    """The lowest digit position; `None`, none."""
    top: tuple[Top, Top]
    """The exponents of the largest positive and largest negative values."""
    carry: bool
    """Whether rounding can carry into the next position."""
    nearest: bool
    """Whether it rounds to nearest, deterministically."""
    case: dict[Case, Outcome | Float]
    """What becomes of an operand of each case: an outcome, or the value it
    becomes."""
    below: tuple[bool, bool]
    """Whether every positive (negative) value short of the smallest goes to
    zero."""
    ctx: Context | None = None
    """The context, where it rounds the same way each time: constants are
    rounded by it."""
    repeatable: bool = False
    """Whether it rounds the same way each time."""


def _ask(ctx: Context, x: Fraction | Float) -> Float | Outcome:
    try:
        return ctx.round(x)
    except Exception:  # noqa: BLE001 -- whatever the context raises, the interpreter raises too
        return Outcome.RAISE


def _top(bound: RealFloat | float) -> Top:
    if isinstance(bound, float):
        return None if bound in (float('inf'), float('-inf')) else False
    return False if bound.is_zero() else bound.e


def read_format(ctx: Context) -> tuple[int | None, int | None, tuple[Top, Top]]:
    """`(prec, least, top)` of *ctx*."""
    a = to_abstract(ctx.format())
    if a is None:
        raise Unsupported(f'a context whose format is not known: {ctx}')
    prec = None if a.prec == float('inf') else int(a.prec)
    least = None if a.exp == float('-inf') else int(a.exp)
    return prec, least, (_top(a.pos_bound), _top(a.neg_bound))


def probe(
    ctx: Context, least: int | None, top: tuple[Top, Top],
) -> tuple[dict[Case, Outcome | Float], tuple[bool, bool]]:
    """What *ctx* does with an operand of each case, and whether each sign's
    values short of the smallest go to zero."""
    case: dict[Case, Outcome | Float] = {
        Case.NAN: _ask(ctx, Float.nan()), Case.POS_INF: _ask(ctx, Float.inf(False)),
        Case.NEG_INF: _ask(ctx, Float.inf(True)),
    }
    zero = _ask(ctx, Fraction(0))
    case[Case.ZERO] = Outcome.USUAL if isinstance(zero, Float) and zero.is_zero() else zero
    below = [False, False]
    pos_top, neg_top = top
    sides = ((1, Case.POS_TINY, Case.POS_HUGE, pos_top), (-1, Case.NEG_TINY, Case.NEG_HUGE, neg_top))
    for i, (sign, tiny, huge, t) in enumerate(sides):
        if t is False:
            continue
        if least is not None:
            r = _ask(ctx, sign * Fraction(2) ** (least - 3))
            smallest = sign * Fraction(2) ** least
            usual = isinstance(r, Float) and (r.is_zero() or (r.is_finite() and r.as_rational() == smallest))
            case[tiny] = Outcome.USUAL if usual else r
            # does everything short of the smallest go to zero?  Rounding is
            # monotone: ask of the largest such
            r = _ask(ctx, sign * Fraction(7, 8) * Fraction(2) ** least)
            below[i] = isinstance(r, Float) and r.is_zero() and not ctx.is_stochastic()
        if t is not None:
            if ctx.is_stochastic():
                case[huge] = Outcome.FREE
            else:
                # two values past the largest, `2 ** t` apart: closer than any
                # wrap's modulus, so a context that wraps sends them apart
                a = _ask(ctx, sign * Fraction(2) ** (t + 2))
                b = _ask(ctx, sign * 5 * Fraction(2) ** t)
                case[huge] = Outcome.WRAP if _differ(a, b) else a
    for side, (sign, kind) in enumerate(((1, Case.POS), (-1, Case.NEG))):
        if top[side] is False:
            # no values of this sign: ask about a few
            other = top[1 - side]
            at = _int_top(other)
            if at is None:
                at = least if least is not None else 0
            low = (least if least is not None else at) - 3
            got = [_ask(ctx, sign * Fraction(2) ** k) for k in {at - 1, at + 2, low}]
            if all(isinstance(r, Float) and r.isnan for r in got):
                case[kind] = got[0]
            else:
                case[kind] = Outcome.RAISE if all(r is Outcome.RAISE for r in got) else Outcome.FREE
    return case, (below[0], below[1])


def _differ(a: Float | Outcome, b: Float | Outcome) -> bool:
    if isinstance(a, Float) and isinstance(b, Float):
        if a.isnan or b.isnan:
            return a.isnan != b.isnan
        return a.isinf != b.isinf or bool(a.s) != bool(b.s) or (a.is_finite() and a.as_rational() != b.as_rational())
    return a is not b


def plain_specials(f: Fmt) -> bool:
    """Does *f* leave a NaN and each infinity as it is, or raise?  A context
    can be told to put a value in their place."""
    def kept(c: Outcome | Float, nan: bool, inf: bool, neg: bool) -> bool:
        if c is Outcome.RAISE:
            return True
        if not isinstance(c, Float):
            return False
        return c.isnan if nan else c.isinf and bool(c.s) == neg and inf
    return (kept(f.case[Case.NAN], True, False, False) and kept(f.case[Case.POS_INF], False, True, False)
            and kept(f.case[Case.NEG_INF], False, True, True))


def _int_top(t: Top) -> int | None:
    return t if isinstance(t, int) and not isinstance(t, bool) else None


class Rounder:
    """The rounding rule over a :class:`System`."""

    sys: System
    terms: TermManager
    arith: Arith
    _fmts: dict[Hashable, Fmt]

    def __init__(self, arith: Arith) -> None:
        self.sys = arith.sys
        self.terms = arith.sys.terms
        self.arith = arith
        self._fmts = {}

    def fmt(self, ctx: Context | None) -> Fmt | None:
        """*ctx* as the rounding rule reads it; `None` where it leaves every
        value as it is."""
        if ctx is None or isinstance(ctx, RealContext):
            return None
        f = self._fmts.get(ctx)
        if f is None:
            prec, least, top = read_format(ctx)
            pos_top, neg_top = top
            if ((_int_top(pos_top) is not None and neg_top is None)
                    or (_int_top(neg_top) is not None and pos_top is None)):
                raise Unsupported('a format bounded on one side only')
            rm = ctx.rounding_mode()
            exact = not ctx.is_stochastic()
            case, below = probe(ctx, least, top)
            f = self._fmts[ctx] = Fmt(
                ('ctx', len(self._fmts)), prec, least, top,
                carry=not (exact and rm is RoundingMode.RTZ),
                nearest=exact and rm in (RoundingMode.RNE, RoundingMode.RNA),
                case=case, below=below, ctx=ctx if exact else None, repeatable=exact,
            )
        return f

    def fmt_at(self, ctx: Context, least: IntTerm) -> Fmt:
        """*ctx*'s rule with the lowest position *least*: a context built at
        run time, read as one built at a position the analysis chose."""
        key = ('at', ctx, least)
        f = self._fmts.get(key)
        if f is None:
            base = self.fmt(ctx)
            assert base is not None
            f = self._fmts[key] = replace(base, key=('ctx', len(self._fmts)), least=least, ctx=None)
        return f

    def to_integer(self, mode: ToInteger) -> Fmt:
        """The rule of rounding to an integer: to the integers, the kinds kept."""
        key = ('int', mode)
        f = self._fmts.get(key)
        if f is None:
            case: dict[Case, Outcome | Float] = {
                Case.NAN: Float.nan(), Case.POS_INF: Float.inf(False), Case.NEG_INF: Float.inf(True),
                Case.ZERO: Outcome.USUAL, Case.POS_TINY: Outcome.USUAL, Case.NEG_TINY: Outcome.USUAL,
            }
            truncates = mode is ToInteger.NO_CARRY
            f = self._fmts[key] = Fmt(key, prec=None, least=0, top=(None, None), carry=not truncates,
                                      nearest=mode is ToInteger.NEAREST, case=case, below=(truncates, truncates),
                                      repeatable=True)
        return f

    def of_float(self, f: Float) -> Num:
        """The constant the interpreter's value *f* is."""
        if f.isnan:
            return self.sys.special(nan=True)
        if f.isinf:
            return self.sys.special(neg=bool(f.s))
        return self.sys.const(f.as_rational())

    def rounded(self, x: Num, fmt: Fmt | None, what: Hashable = None) -> Num:
        """*x* rounded under *fmt*.  One value rounded twice by the same
        operation, under a context that rounds the same way each time, is one
        result."""
        if fmt is None:
            return x
        if x.q is not None and fmt.ctx is not None:
            c = _ask(fmt.ctx, x.q)
            if isinstance(c, Outcome):
                self.sys.assume(False)
                return self.sys.num('dead')
            return self.of_float(c)
        x = self.sys.digits(x)
        key = ('round', fmt.key, what if fmt.repeatable else self.arith.unique())
        r, ok = self.arith.once(key, (x,), lambda: self._round(x, fmt))
        self.sys.assume(ok)
        return r

    def _round(self, x: Num, f: Fmt) -> tuple[Num, Formula]:
        """*x* rounded under *f*, and where the program goes on (not where the
        context raises)."""
        if x.neg is None:
            x.neg = self.sys.flag()
        assert x.msb is not None and x.lsb is not None and x.z is not None
        s, d = x.neg, self.sys.has_digits(x)
        m, l = self.sys.pair('rnd')
        pos, neg = f.top
        top: IntTerm | None
        if pos is None or neg is None:
            top = None
        elif neg is False:
            top = pos if pos is not False else None
        elif pos is False:
            top = neg
        else:
            top = self.sys.ite(s, neg, pos)

        # every operand is of exactly one case
        cases: list[tuple[Formula, Outcome | Float]] = [
            (x.nan, f.case[Case.NAN]), (self.terms.and_(self.sys.is_inf(x), self.terms.not_(s)), f.case[Case.POS_INF]),
            (self.terms.and_(self.sys.is_inf(x), s), f.case[Case.NEG_INF]), (x.z, f.case[Case.ZERO]),
        ]
        rest = d
        if neg is False:
            # a format of one sign only: the other is a case of its own
            cases.append((self.terms.and_(d, s), f.case[Case.NEG]))
            rest = self.terms.and_(d, self.terms.not_(s))
        elif pos is False:
            cases.append((self.terms.and_(d, self.terms.not_(s)), f.case[Case.POS]))
            rest = self.terms.and_(d, s)
        pos_tiny = f.case.get(Case.POS_TINY, Outcome.USUAL)
        neg_tiny = f.case.get(Case.NEG_TINY, Outcome.USUAL)
        if f.least is not None and not (pos_tiny is Outcome.USUAL and neg_tiny is Outcome.USUAL):
            under = self.sys.flag()
            self.sys.state(self.terms.and_(self.terms.implies(self.terms.lt(x.msb, f.least - 1), under),
                              self.terms.implies(self.terms.ge(x.msb, f.least), self.terms.not_(under))))
            cases += [(self.terms.and_(rest, under, self.terms.not_(s)), pos_tiny),
                      (self.terms.and_(rest, under, s), neg_tiny)]
            rest = self.terms.and_(rest, self.terms.not_(under))
        if top is not None:
            over = self.sys.flag()
            self.sys.state(self.terms.and_(self.terms.implies(self.terms.gt(x.msb, top), over),
                                           self.terms.implies(self.terms.lt(x.msb, top), self.terms.not_(over))))
            cases += [(self.terms.and_(rest, over, self.terms.not_(s)), f.case.get(Case.POS_HUGE, Outcome.FREE)),
                      (self.terms.and_(rest, over, s), f.case.get(Case.NEG_HUGE, Outcome.FREE))]
            rest = self.terms.and_(rest, self.terms.not_(over))
        cases.append((rest, Outcome.USUAL))

        # the result, field by field: what its case makes it
        fields: list[tuple[Formula, tuple[Formula, Formula, Formula, Formula]]] = []
        ok: Formula = True
        free: tuple[Formula, Formula, Formula, Formula] | None = None
        for cond, out in cases:
            if cond is False:
                continue
            if out is Outcome.RAISE:
                # no run goes on from here: anything
                ok = self.terms.and_(ok, self.terms.not_(cond))
                out = Outcome.FREE
            if out is Outcome.USUAL and cond is rest:
                # an operand with digits, rounded
                zero: Formula = False
                if f.least is not None:
                    zero = self.sys.flag()
                    self.sys.state(self.terms.implies(zero, self.terms.lt(x.msb, f.least)))
                    if f.nearest and pos_tiny is Outcome.USUAL and neg_tiny is Outcome.USUAL:
                        self.sys.state(self.terms.implies(self.terms.lt(x.msb, f.least - 1), zero))
                    for goes, sign in ((f.below[0], self.terms.not_(s)), (f.below[1], s)):
                        if goes:
                            tiny = self.terms.and_(cond, sign, self.terms.lt(x.msb, f.least))
                            self.sys.state(self.terms.implies(tiny, zero))
                self.sys.state(self.terms.implies(self.terms.and_(cond, self.terms.not_(zero)),
                                                  self._kept(x, m, l, f, top)))
                fields.append((cond, (zero, True, False, s)))
            elif out is Outcome.USUAL:
                # a zero
                fields.append((cond, (True, True, False, s)))
            elif out is Outcome.FREE:
                if free is None:
                    free = self._free()
                fields.append((cond, free))
            elif out is Outcome.WRAP:
                # some value of the format, on either side of zero: within the larger top
                tops = [_int_top(t) for t in f.top]
                ints = [t for t in tops if t is not None]
                if top is not None and ints:
                    self.sys.state(self.terms.implies(cond, self.terms.le(m, max(ints))))
                if f.least is not None:
                    self.sys.state(self.terms.implies(cond, self.terms.ge(l, f.least)))
                fields.append((cond, (self.sys.flag(), True, False, self.sys.flag())))
            else:
                assert isinstance(out, Float)
                c = self.of_float(out)
                assert c.z is not None
                if self.sys.has_digits(c) is True:
                    assert c.msb is not None and c.lsb is not None
                    self.sys.state(self.terms.implies(
                        cond, self.terms.and_(self.terms.eq(m, c.msb), self.terms.eq(l, c.lsb))))
                fields.append((cond, (c.z, c.fin, c.nan, bool(out.s))))
        _, (z, fin, nan, sign) = fields[-1]
        for cond, (cz, cf, cn, cs) in reversed(fields[:-1]):
            z, fin, nan, sign = (self.terms.select(cond, cz, z), self.terms.select(cond, cf, fin),
                                 self.terms.select(cond, cn, nan), self.terms.select(cond, cs, sign))
        return Num(m, l, z, fin, nan, sign), ok

    def _free(self) -> tuple[Formula, Formula, Formula, Formula]:
        z, fin, nan = self.sys.flag(), self.sys.flag(), self.sys.flag()
        self.sys.state(self.terms.and_(self.terms.implies(nan, self.terms.not_(fin)), self.terms.implies(z, fin)))
        return z, fin, nan, self.sys.flag()

    def _kept(self, x: Num, m: IntTerm, l: IntTerm, f: Fmt, top: IntTerm | None) -> Formula:
        """What rounding keeps of *x*'s digits, where it lands on a value with
        digits: never finer, never lower, at most a carry higher (or the
        smallest value), and *x* itself where that is in the format."""
        assert x.msb is not None and x.lsb is not None
        facts = [self.terms.ge(l, x.lsb), self.terms.ge(m, x.msb)]
        reach = self.terms.le(m, x.msb + (1 if f.carry else 0))
        fits: Formula = True if f.prec is None else self.terms.lt(x.msb - x.lsb, f.prec)
        if f.least is not None:
            facts += [self.terms.ge(l, f.least), self.terms.or_(reach, self.terms.le(m, f.least))]
            fits = self.terms.and_(fits, self.terms.ge(x.lsb, f.least))
        else:
            facts.append(reach)
        if f.prec is not None:
            facts.append(self.terms.ge(l, m - f.prec + 1))
        if top is not None:
            facts.append(self.terms.le(m, top))
        facts.append(self.terms.implies(fits, self.terms.and_(self.terms.eq(m, x.msb), self.terms.eq(l, x.lsb))))
        return self.terms.and_(*facts)
