"""
The digit-bound rules against the interpreter's own operations.

For each operation, and each operand out of a small set -- values of a tiny
format, zeros, infinities, a NaN, the very small and the very large -- the
interpreter computes the result, and the rule must allow some result (it is
total) and allow that one.  A rule is entered each way it can be: operands
unknown, of known sign, integers followed exactly, constants.

`DIGIT_BOUND_RULES=full` checks every operand and context; by default, a
sample of each.
"""

import itertools
import os
from collections.abc import Callable, Sequence
from enum import Enum, auto
from fractions import Fraction
from typing import NamedTuple

import pytest

import fpy2 as fp
from fpy2 import ops
from fpy2.analysis.digit_bound import Z3Solver
from fpy2.analysis.digit_bound.arith import Arith, Remainder
from fpy2.analysis.digit_bound.rounding import Rounder, ToInteger
from fpy2.analysis.digit_bound.solver import Fact, Formula, TermManager
from fpy2.analysis.digit_bound.system import Num, System
from fpy2.ast.fpyast import CompareOp
from fpy2.number import (
    Context,
    ExpContext,
    FixedContext,
    Float,
    MPBFixedContext,
    MPBFloatContext,
    MPFixedContext,
    MPFloatContext,
    MPSFloatContext,
    OverflowMode,
    RealFloat,
    RoundingMode,
)

FULL = os.environ.get('DIGIT_BOUND_RULES') == 'full'

WIDE = MPFloatContext(2000)
"""Exact for every operand here, and it has the special values."""


def _f(q: Fraction | int) -> Float:
    return Float.from_rational(Fraction(q))


_FINITE = [s * c * Fraction(2) ** e for c in (1, 3, 5, 7) for e in range(-3, 3) for s in (1, -1)]
_EDGE = [s * c * Fraction(2) ** e for c in (1, 3) for e in (-200, 200) for s in (1, -1)]
SPECIAL = [Float.zero(False), Float.zero(True), Float.inf(False), Float.inf(True), Float.nan()]
VALUES = [_f(q) for q in _FINITE + _EDGE] + SPECIAL
SMALL = [_f(q) for q in _FINITE if abs(q) in (Fraction(1, 4), 1, 3, 5, 6, 10, 28)] + [_f(q) for q in _EDGE[:4]] + SPECIAL
SIGNED = VALUES + [_f(q) for q in (Fraction(15, 2), 8, -8, Fraction(-17, 2), 9, -9, 24, -24, 31, -31, 33, -33, 16, -16,
                                   Fraction(1, 2), Fraction(-1, 2), Fraction(1, 8), Fraction(-1, 8), Fraction(3, 8),
                                   Fraction(-3, 8))]
if not FULL:
    VALUES = [v for i, v in enumerate(VALUES[:-5]) if i % 5 == 0] + SPECIAL
    SMALL = [_f(q) for q in (Fraction(1, 4), -1, 3, -28)] + [_f(_EDGE[0])] + SPECIAL
    SIGNED = VALUES + [_f(q) for q in (Fraction(15, 2), -8, 9, -24, 31, Fraction(-1, 2), Fraction(3, 8))]


# -- what a value is, as the analysis describes one ----------------------

class Kind(Enum):
    NAN = auto()
    INF = auto()
    ZERO = auto()
    DIGITS = auto()


class Shape(NamedTuple):
    kind: Kind
    msb: int | None
    lsb: int | None
    neg: bool | None


def shape(v: Float) -> Shape:
    if v.isnan:
        return Shape(Kind.NAN, None, None, None)
    if v.isinf:
        return Shape(Kind.INF, None, None, bool(v.s))
    if v.is_zero():
        return Shape(Kind.ZERO, None, None, None)
    return Shape(Kind.DIGITS, v.e, v.exp + ((v.c & -v.c).bit_length() - 1), bool(v.s))


class Kit:
    """A system with its rules, and satisfiability through the solver's own
    refutations."""

    sys: System
    arith: Arith
    rounder: Rounder

    def __init__(self) -> None:
        self.sys = System(Z3Solver())
        self.arith = Arith(self.sys)
        self.rounder = Rounder(self.arith)

    def held(self) -> Formula:
        """What the rule assumed: the program goes on only there."""
        return self.sys.terms.and_(*self.sys.guard)

    def sat(self, *fs: Formula) -> bool:
        """Is what was stated satisfiable together with *fs*?  Each check
        states them under a literal of its own, so checks do not meet."""
        f = self.sys.terms.and_(*fs)
        if f is False:
            return False
        g, v = self.sys.terms.literal(), self.sys.terms.var('witness')
        self.sys.solver.assume(Fact(self.sys.terms.and_(f, self.sys.terms.eq(v, 0)), guard=(g,)))
        return self.sys.solver.reaches(v, 0, frozenset({g}))

    def pin(self, x: Num, v: Float) -> Formula:
        """The abstract number *x* describes the value *v*."""
        s = shape(v)
        if x.msb is None:
            # an integer followed exactly
            assert x.lim is not None and x.val is not None
            below, above = x.lim
            if s.kind is Kind.NAN:
                want = (False, False)
            elif s.kind is Kind.INF:
                want = (bool(s.neg), not s.neg)
            else:
                want = (True, True)
            out = [_is(self.sys.terms, below, want[0]), _is(self.sys.terms, above, want[1])]
            if want == (True, True):
                q = Fraction(v.as_rational())
                if q.denominator != 1:
                    return False
                out.append(self.sys.terms.eq(x.val, int(q)))
            return self.sys.terms.and_(*out)
        assert x.z is not None
        out = [_is(self.sys.terms, x.fin, s.kind in (Kind.ZERO, Kind.DIGITS)), _is(self.sys.terms, x.nan, s.kind is Kind.NAN),
               _is(self.sys.terms, x.z, s.kind is Kind.ZERO)]
        if s.kind is Kind.DIGITS:
            assert x.lsb is not None and s.msb is not None and s.lsb is not None
            out += [self.sys.terms.eq(x.msb, s.msb), self.sys.terms.eq(x.lsb, s.lsb)]
        if s.neg is not None and x.neg is not None:
            out.append(_is(self.sys.terms, x.neg, s.neg))
        return self.sys.terms.and_(*out)


def _is(terms: TermManager, f: Formula, value: bool) -> Formula:
    return f if value else terms.not_(f)


# -- how an operand enters a rule ----------------------------------------

class Entry(Enum):
    UNKNOWN = auto()
    POS = auto()
    """Known not negative."""
    NEG = auto()
    """Known negative."""
    INTEGER = auto()
    """An integer followed exactly."""
    CONSTANT = auto()


def fits(entry: Entry, v: Float) -> bool:
    """Can *v* enter a rule this way?"""
    s = shape(v)
    match entry:
        case Entry.POS:
            return s.neg is False or s.kind is Kind.ZERO
        case Entry.NEG:
            return s.neg is True or s.kind is Kind.ZERO
        case Entry.INTEGER:
            return not (s.kind is Kind.DIGITS and s.lsb is not None and s.msb is not None
                        and (s.lsb < 0 or s.msb > 60))
        case Entry.UNKNOWN | Entry.CONSTANT:
            return True
        case _:
            raise RuntimeError(f'unreachable: {entry}')


def enter(kit: Kit, entry: Entry, v: Float) -> Num:
    match entry:
        case Entry.UNKNOWN:
            return kit.sys.num('x')
        case Entry.POS:
            return kit.sys.num('x', neg=False)
        case Entry.NEG:
            return kit.sys.num('x', neg=True)
        case Entry.INTEGER:
            return kit.sys.integer(kit.sys.fresh('v'), kit.sys.flag(), kit.sys.flag())
        case Entry.CONSTANT:
            if v.isnan:
                return kit.sys.special(nan=True)
            if v.isinf:
                return kit.sys.special(neg=bool(v.s))
            return kit.sys.const(v.as_rational())
        case _:
            raise RuntimeError(f'unreachable: {entry}')


EXACT_ENTRIES = (Entry.UNKNOWN, Entry.POS, Entry.INTEGER, Entry.CONSTANT)

type Rule = Callable[..., Num | Formula | None]
"""The kit and abstract operands to the result."""


def violations(
    rule: Rule, interp: Callable[..., Float | Fraction | bool], arity: int, values: Sequence[Float],
    entries: Sequence[Entry] = EXACT_ENTRIES, boolean: bool = False,
) -> list[str]:
    """Each way *rule* fails *interp* on a tuple of *values*, entered each
    way of *entries*."""
    bad: list[str] = []
    for combo in itertools.product(entries, repeat=arity):
        if arity > 1 and len(set(combo)) > 1 and not ({Entry.CONSTANT, Entry.INTEGER} & set(combo)):
            continue        # mixing the symbolic entries adds nothing
        shared = None
        if Entry.CONSTANT not in combo:
            kit = Kit()
            xs = [enter(kit, k, _f(1)) for k in combo]
            shared = (kit, xs, rule(kit, *xs))
            if shared[2] is None:
                continue
        for vs in itertools.product(values, repeat=arity):
            if not all(fits(k, v) for k, v in zip(combo, vs, strict=True)):
                continue
            try:
                want: Float | Fraction | bool | None = interp(*vs)
            except Exception:  # noqa: BLE001 -- the interpreter raises: the rule only has to be total
                want = None
            if shared is None:
                kit = Kit()
                xs = [enter(kit, k, v) for k, v in zip(combo, vs, strict=True)]
                r = rule(kit, *xs)
                if r is None:
                    continue
            else:
                kit, xs, r = shared
            pins = kit.sys.terms.and_(*(kit.pin(x, v) for x, v in zip(xs, vs, strict=True)))
            if pins is False:
                continue
            why = '/'.join(k.name for k in combo)
            if not kit.sat(pins):
                bad.append(f'not total ({why}): {[str(v) for v in vs]}')
            elif want is not None:
                if boolean:
                    assert not isinstance(r, Num) and r is not None
                    goal = _is(kit.sys.terms, r, bool(want))
                else:
                    assert isinstance(r, Num) and isinstance(want, Float)
                    goal = kit.pin(r, want)
                if not kit.sat(pins, goal, kit.held()):
                    bad.append(f'result not allowed ({why}): {[str(v) for v in vs]} -> {want}')
    return bad


# -- the exact rules -----------------------------------------------------

def _extremum(x: Float, y: Float, greatest: bool) -> Float:
    """`max`/`min` as the interpreter evaluates them."""
    if x.isnan or y.isnan:
        return Float.nan()
    return max(x, y) if greatest else min(x, y)


def _compares(op: CompareOp) -> Callable[[Float, Float], bool]:
    match op:
        case CompareOp.LT:
            return lambda x, y: x < y
        case CompareOp.LE:
            return lambda x, y: x <= y
        case CompareOp.GT:
            return lambda x, y: x > y
        case CompareOp.GE:
            return lambda x, y: x >= y
        case CompareOp.EQ:
            return lambda x, y: x == y
        case CompareOp.NE:
            return lambda x, y: x != y
        case _:
            raise RuntimeError(f'unreachable: {op}')


class Case(NamedTuple):
    rule: Rule
    interp: Callable[..., Float | Fraction | bool]
    arity: int
    values: Sequence[Float] = ()
    entries: Sequence[Entry] = EXACT_ENTRIES
    boolean: bool = False


def _rem(kind: Remainder) -> Rule:
    return lambda k, x, y: k.arith.rem(x, y, kind)


EXACT: dict[str, Case] = {
    'add': Case(lambda k, x, y: k.arith.plus(x, y), lambda x, y: ops.add(x, y, ctx=WIDE), 2),
    'sub': Case(lambda k, x, y: k.arith.plus(x, y, sub=True), lambda x, y: ops.sub(x, y, ctx=WIDE), 2),
    'mul': Case(lambda k, x, y: k.arith.mul(x, y), lambda x, y: ops.mul(x, y, ctx=WIDE), 2),
    'neg': Case(lambda k, x: k.arith.neg(x), lambda x: ops.neg(x, ctx=WIDE), 1),
    'abs': Case(lambda k, x: k.arith.abs(x), lambda x: ops.fabs(x, ctx=WIDE), 1),
    'logb': Case(lambda k, x: k.arith.logb(x), lambda x: ops.logb(x, ctx=WIDE), 1),
    'exp2': Case(lambda k, x: k.arith.exp2(x), lambda x: ops.exp2(x, ctx=WIDE), 1,
                 [_f(k) for k in range(-5, 6)] + SPECIAL, (Entry.INTEGER, Entry.CONSTANT)),
    'copysign': Case(lambda k, x, y: k.arith.copysign(x, y), lambda x, y: ops.copysign(x, y, ctx=WIDE), 2),
    'fdim': Case(lambda k, x, y: k.arith.fdim(x, y), lambda x, y: ops.fdim(x, y, ctx=WIDE), 2),
    'fmod': Case(_rem(Remainder.FMOD), lambda x, y: ops.fmod(x, y, ctx=WIDE), 2),
    'mod': Case(_rem(Remainder.MOD), lambda x, y: ops.mod(x, y, ctx=WIDE), 2),
    'remainder': Case(_rem(Remainder.NEAREST), lambda x, y: ops.remainder(x, y, ctx=WIDE), 2),
    'max': Case(lambda k, x, y: k.arith.extremum([x, y], True), lambda x, y: _extremum(x, y, True), 2),
    'min': Case(lambda k, x, y: k.arith.extremum([x, y], False), lambda x, y: _extremum(x, y, False), 2),
    **{f'compare-{op.name}': Case(lambda k, x, y, op=op: k.arith.compare(op, x, y), _compares(op), 2, boolean=True)
       for op in CompareOp},
    'isfinite': Case(lambda k, x: k.arith.is_finite(x), lambda x: ops.isfinite(x, ctx=WIDE), 1, boolean=True),
    'isnan': Case(lambda k, x: k.arith.is_nan(x), lambda x: ops.isnan(x, ctx=WIDE), 1, boolean=True),
    'isinf': Case(lambda k, x: k.arith.is_inf(x), lambda x: ops.isinf(x, ctx=WIDE), 1, boolean=True),
    'signbit': Case(lambda k, x: k.arith.sign_bit(x), lambda x: ops.signbit(x, ctx=WIDE), 1, boolean=True),
    'fma': Case(lambda k, x, y, z: k.arith.fma(x, y, z), lambda x, y, z: ops.fma(x, y, z, ctx=WIDE), 3,
                [_f(q) for q in (1, -3, Fraction(5, 4), 6)] + (SPECIAL if FULL else SPECIAL[1:]),
                (Entry.UNKNOWN, Entry.CONSTANT)),
}


@pytest.mark.parametrize('name', list(EXACT))
def test_an_exact_rule_allows_the_interpreters_result(name: str) -> None:
    c = EXACT[name]
    values = c.values or (VALUES if c.arity == 1 else SMALL)
    assert violations(c.rule, c.interp, c.arity, values, c.entries, c.boolean) == []


# -- rounding ------------------------------------------------------------

def _contexts() -> list[Context]:
    out: list[Context] = []
    for rm in RoundingMode:
        out += [fp.IEEEContext(3, 8, rm), MPFloatContext(3, rm), MPSFloatContext(3, -4, rm), MPFixedContext(-2, rm),
                MPFixedContext(1, rm), MPFixedContext(-2, rm, enable_nan=True, enable_inf=True), ExpContext(4, 0, rm)]
        for ov in OverflowMode:
            if ov is not OverflowMode.WRAP:
                out.append(MPBFloatContext(3, -4, RealFloat.from_int(6), rm, ov))
                out.append(MPBFloatContext(3, -4, RealFloat.from_int(6), rm, ov, enable_nan=False, enable_inf=False,
                                           nan_value=_f(5), inf_value=_f(-3)))
            out.append(MPBFixedContext(-1, RealFloat.from_int(5), rm, ov))
            out.append(MPBFixedContext(-2, RealFloat.from_int(7), rm, ov, neg_maxval=RealFloat.from_int(-8)))
            out.append(MPBFixedContext(-1, RealFloat.from_int(5), rm, ov, enable_nan=True, enable_inf=True))
            out.append(MPBFixedContext(-1, RealFloat.from_int(5), rm, ov, nan_value=_f(2), inf_value=_f(-4)))
    for ov in OverflowMode:
        for kw in ({'inf_value': _f(8)}, {}):
            try:
                out.append(ExpContext(3, 1, RoundingMode.RTZ, ov, **kw))
            except ValueError:
                pass
    out += [fp.FP32, fp.MX_E4M3]
    for rm in (RoundingMode.RTZ, RoundingMode.RNE, RoundingMode.RTP):
        # rounding at random
        out += [MPFloatContext(2, rm, 3), MPFixedContext(-2, rm, 3), fp.IEEEContext(3, 8, rm, num_randbits=3),
                MPBFixedContext(-1, RealFloat.from_int(5), rm, OverflowMode.SATURATE, 3)]
    return out if FULL else out[::7]


def _signed_contexts() -> list[Context]:
    """One-sided and asymmetric formats, for operands of known sign."""
    r = RealFloat.from_int
    out: list[Context] = []
    for rm in RoundingMode:
        for ov in OverflowMode:
            for mx, nmx in ((r(7), r(-8)), (r(5), r(-24)), (r(24), r(-3)), (r(7), r(0)), (r(0), r(-8)),
                            (r(6), r(-1)), (r(1), r(-31))):
                specials = _f(mx.as_rational() if not mx.is_zero() else nmx.as_rational())
                for kw in ({}, {'enable_nan': True, 'enable_inf': True}, {'nan_value': _f(1), 'inf_value': specials}):
                    try:
                        out.append(MPBFixedContext(-2, mx, rm, ov, neg_maxval=nmx, **kw))
                    except ValueError:
                        pass
            if ov is not OverflowMode.WRAP:
                for mx, nmx in ((r(6), r(-24)), (r(24), r(-6)), (r(6), r(0)), (r(0), r(-6))):
                    try:
                        out.append(MPBFloatContext(3, -4, mx, rm, ov, neg_maxval=nmx))
                    except ValueError:
                        pass
    for rm in (RoundingMode.RNE, RoundingMode.RTZ, RoundingMode.RTP, RoundingMode.RTN):
        out += [FixedContext(signed, -1, 5, rm, ov) for signed in (True, False) for ov in OverflowMode]
    return out if FULL else out[::11]


CONTEXTS = _contexts()
SIGNED_CONTEXTS = _signed_contexts()


def _rounds(c: Context) -> Rule:
    return lambda k, x: k.rounder.rounded(x, k.rounder.fmt(c))


@pytest.mark.parametrize('c', CONTEXTS, ids=str)
def test_rounding_allows_the_contexts_result(c: Context) -> None:
    for _ in range(12 if c.is_stochastic() else 1):
        # a context that rounds at random: every way it does
        assert violations(_rounds(c), c.round, 1, VALUES) == []


@pytest.mark.parametrize('c', SIGNED_CONTEXTS, ids=str)
def test_rounding_an_operand_of_known_sign(c: Context) -> None:
    entries = (Entry.UNKNOWN, Entry.POS, Entry.NEG, Entry.CONSTANT)
    assert violations(_rounds(c), c.round, 1, SIGNED, entries) == []


@pytest.mark.parametrize('pos', (-2, 1))
@pytest.mark.parametrize('rm', (RoundingMode.RNE, RoundingMode.RTZ, RoundingMode.RTP))
def test_rounding_at_a_position_built_at_run_time(pos: int, rm: RoundingMode) -> None:
    def rule(k: Kit, x: Num) -> Num:
        # the position as a term, not a number the rule could read
        least = k.sys.fresh('pos')
        k.sys.state(k.sys.terms.eq(least, pos + 1))
        return k.rounder.rounded(x, k.rounder.fmt_at(MPFixedContext(0, rm), least))
    entries = (Entry.UNKNOWN, Entry.POS)
    assert violations(rule, MPFixedContext(pos, rm).round, 1, VALUES, entries) == []


# -- operations that round -----------------------------------------------

_OP_CONTEXTS = [
    fp.IEEEContext(3, 8, RoundingMode.RNE),
    MPFixedContext(-2, RoundingMode.RTZ, enable_nan=True, enable_inf=True),
    MPBFixedContext(-1, RealFloat.from_int(5), RoundingMode.RTP, OverflowMode.SATURATE, enable_nan=True, enable_inf=True),
    MPFloatContext(3, RoundingMode.RTN),
]

_TO_INTEGER = {
    'ceil': (ToInteger.UP, ops.ceil), 'floor': (ToInteger.UP, ops.floor), 'trunc': (ToInteger.DOWN, ops.trunc),
    'roundint': (ToInteger.NEAREST, ops.roundint), 'nearbyint': (ToInteger.UP, ops.nearbyint),
}


@pytest.mark.parametrize('c', _OP_CONTEXTS, ids=str)
def test_an_operation_then_its_rounding(c: Context) -> None:
    def rounded(rule: Rule) -> Rule:
        return lambda k, *xs: k.rounder.rounded(rule(k, *xs), k.rounder.fmt(c))
    bad = violations(rounded(lambda k, x, y: k.arith.div(x, y)), lambda x, y: ops.div(x, y, ctx=c), 2, SMALL)
    # 7 and 31/8: a carry past the larger operand, the smaller a binade below it
    bad += violations(rounded(lambda k, x, y: k.arith.hypot(x, y)), lambda x, y: ops.hypot(x, y, ctx=c), 2,
                      SMALL + [_f(7), _f(Fraction(31, 8))], (Entry.UNKNOWN, Entry.POS))
    for mode, f in _TO_INTEGER.values():
        to_int = rounded(lambda k, x, mode=mode: k.rounder.rounded(x, k.rounder.to_integer(mode)))
        bad += violations(to_int, lambda x, f=f: f(x, ctx=c), 1, VALUES)
    for rule, op in ((lambda k, x, y: k.arith.plus(x, y), ops.add), (lambda k, x, y: k.arith.mul(x, y), ops.mul),
                     (lambda k, x, y: k.arith.rem(x, y, Remainder.FMOD), ops.fmod)):
        bad += violations(rounded(rule), lambda x, y, op=op: op(x, y, ctx=c), 2, SMALL, (Entry.UNKNOWN,))
    assert bad == []
