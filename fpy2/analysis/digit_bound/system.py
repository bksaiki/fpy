"""
The constraint system digit-bound inference builds, and the numbers it
computes with.

What is known outright stays a Python value (an `int`, a `bool`, a
`Fraction`), so only what depends on the run reaches the solver.
"""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from fractions import Fraction

from .backends import default_solver
from .solver import Formula, Lit, Not, Solver, Term, TermManager

__all__ = ['ANY', 'UNSET', 'IntTerm', 'Num', 'System', 'Unknown', 'Unsupported']


class Unsupported(Exception):
    """There is no rule for something.  The statement it came up in is then
    taken to have unknown effects; it is never guessed at."""


class Unknown(Enum):
    ANY = auto()
    """A value nothing is known of.  Made into a value of the right type where it is first read, from what
    format inference has there.  Indexing it gives it again; storing through
    it forgets every list."""
    UNSET = auto()
    """An element never stored into.  The interpreter stops at any use of one, so where a value is this on
    some paths, it is as good as what it is on the others."""


ANY = Unknown.ANY
UNSET = Unknown.UNSET

type IntTerm = Term | int
"""An integer: a term, or an `int` where known outright."""


def value(t: IntTerm) -> IntTerm:
    """*t*, as an `int` where it is a constant."""
    return t.const if isinstance(t, Term) and not t.coeffs else t


@dataclass(slots=True)
class Num:
    """A number, as the analysis sees it.

    `fin` and `nan`: it is finite; it is a NaN; neither, an infinity.  `z`: it
    is a zero.  A finite number that is not a zero *has digits*, from position
    `msb` (its exponent) down to `lsb` (its last non-zero digit); the
    positions of one without digits are left unconstrained.

    An integer the analysis follows exactly (an index, a length, a `logb`)
    has its value `val`, and `lim`: it is short of `+inf`, it is above `-inf`
    (a NaN where neither).  Its digit fields are filled in when first asked
    for (:meth:`System.digits`).  `q` is the value of a constant; `neg`, the
    sign, where it is followed.
    """

    msb: IntTerm | None = None
    lsb: IntTerm | None = None
    z: Formula | None = None
    fin: Formula = True
    nan: Formula = False
    neg: Formula | None = None
    val: IntTerm | None = None
    lim: tuple[Formula, Formula] | None = None
    q: Fraction | None = None
    arms: int = 1
    """How many arms its merges of branches add up to: a merge, its arms'
    together; a rule's result, its largest operand's.  A value merged again
    and again doubles each time, and a refutation walks every arm
    (:attr:`Lists.ARMS`)."""


class System:
    """The constraint system being built, and the conditions in force.

    The *guard* is the condition under which what is being evaluated runs:
    the tests of the branches around it, and what the program must have
    satisfied to get this far (:meth:`assume`).  Two ways to say something:

    - :meth:`state`: it holds outright.  Every rule's relation is total (some
      result satisfies it, whatever the operands), so stating one outright
      rules out no run.
    - :meth:`hold`: it holds where the guard does: a fact about a point the
      program reaches.
    """

    RUNGS = (*range(1, 13), 16, 24, 32, 53, 64, 128, 256, 512, 1024, 2048)
    """The positions an integer's top digit is placed between: the value is
    not a linear function of it."""

    terms: TermManager
    solver: Solver
    stated: int
    """How many facts were stated: what the budgets count."""
    guard: list[Formula]
    assumed: list[bool]
    """For each condition of the guard: assumed, rather than a branch's test."""
    settled: set[Formula]
    """Conditions stated outright to hold."""
    _in_force: dict[Formula, int]
    """How many times each condition is in the guard."""
    _reach: Formula | None
    _reaches: dict[tuple[Formula, ...], Formula]
    _int_digits: dict[IntTerm, tuple[Term, Term]]

    def __init__(self, solver: Solver | None = None) -> None:
        self.terms = TermManager()
        self.solver = default_solver() if solver is None else solver
        self.stated = 0
        self.guard = []
        self.assumed = []
        self.settled = set()
        self._in_force = {}
        self._reach = None
        self._reaches = {}
        self._int_digits = {}

    # -- terms -------------------------------------------------------------

    def fresh(self, name: str) -> Term:
        return self.terms.var(name)

    def flag(self) -> Lit:
        """A new truth value."""
        return self.terms.lit(self.terms.literal())

    def pair(self, name: str) -> tuple[Term, Term]:
        """Two new digit positions, the first no lower than the second."""
        m, l = self.fresh('m' + name), self.fresh('l' + name)
        self.state(self.terms.le(l, m))
        return m, l

    def ite(self, c: Formula, a: IntTerm, b: IntTerm) -> IntTerm:
        return value(self.terms.ite(c, a, b))

    # -- what is said, and where -------------------------------------------

    def state(self, c: Formula) -> None:
        if c is not True:
            self.solver.assume(c)
            self.stated += 1

    def reach(self) -> Formula:
        """The guard, as one condition."""
        if self._reach is None:
            key = tuple(self.guard)
            r = self._reaches.get(key)
            if r is None:
                r = self._reaches[key] = self.terms.and_(*self.guard)
            self._reach = r
        return self._reach

    def hold(self, c: Formula) -> None:
        """*c* holds where the guard does."""
        if c is not True:
            self.state(self.terms.implies(self.reach(), c))

    def assume(self, c: Formula) -> None:
        """The program gets past this point only where *c*: what runs later
        in this scope runs under it."""
        if c is not True:
            self.enter(c, True)

    def enter(self, c: Formula, assumed: bool = False) -> None:
        self.guard.append(c)
        self.assumed.append(assumed)
        self._in_force[c] = self._in_force.get(c, 0) + 1
        self._reach = None

    def cut(self, depth: int) -> list[Formula]:
        """Leave what was entered at guard depth *depth*; what was in force
        since."""
        out = self.guard[depth:]
        for c in out:
            self._in_force[c] -= 1
            if not self._in_force[c]:
                del self._in_force[c]
        del self.guard[depth:]
        del self.assumed[depth:]
        self._reach = None
        return out

    @contextmanager
    def under(self, cond: Formula) -> Generator[None]:
        """Evaluate under *cond*.  What is assumed inside is, after, assumed
        where *cond*."""
        if cond is True:
            yield
            return
        depth = len(self.guard)
        self.enter(cond)
        done = False
        try:
            yield
            done = True
        finally:
            held = self.cut(depth)[1:]
            if done and held:
                self.assume(self.terms.implies(cond, self.terms.and_(*held)))

    @contextmanager
    def guarded(self, conds: Sequence[Formula], assumed: Sequence[bool] = ()) -> Generator[None]:
        """Evaluate with exactly *conds* as the guard: something evaluated
        when first needed runs where it was written, not where it is asked
        for.  What is assumed inside does not outlive it."""
        saved = self.guard, self.assumed, self._in_force
        self.guard, self.assumed, self._in_force, self._reach = [], [], {}, None
        for i, c in enumerate(conds):
            self.enter(c, i < len(assumed) and assumed[i])
        try:
            yield
        finally:
            self.guard, self.assumed, self._in_force = saved
            self._reach = None

    def truth(self, c: Formula) -> bool | None:
        """Whether *c* holds, where that is known here: outright, or because
        it (or its opposite) is in force."""
        if isinstance(c, bool):
            return c
        if c in self._in_force or c in self.settled:
            return True
        if self.terms.not_(c) in self._in_force:
            return False
        return None

    # -- numbers -----------------------------------------------------------

    def has_digits(self, x: Num) -> Formula:
        """*x* is finite and not a zero."""
        assert x.z is not None, 'an integer whose digits were not asked for'
        return self.terms.and_(x.fin, self.terms.not_(x.z))

    def is_inf(self, x: Num) -> Formula:
        return self.terms.and_(self.terms.not_(x.fin), self.terms.not_(x.nan))

    def num(self, name: str, fin: Formula | None = None, nan: Formula | None = None,
            z: Formula | None = None, neg: Formula | None = None) -> Num:
        """A number whose digit positions are new variables; of the kind
        given, or of a kind that is a new variable too."""
        f = self.flag() if fin is None else fin
        n = self.flag() if nan is None else nan
        zero = self.flag() if z is None else z
        if fin is None or nan is None or z is None:
            self.state(self.terms.and_(self.terms.implies(n, self.terms.not_(f)), self.terms.implies(zero, f)))
        m, l = self.pair(name)
        return Num(m, l, zero, f, n, neg)

    def named(self, x: Num) -> Num:
        """*x* with each kind a truth value of its own: a kind that is a large
        condition on the operands is stated once, not wherever it is used."""
        x.z = None if x.z is None else self._name(x.z)
        x.fin = self._name(x.fin)
        x.nan = self._name(x.nan)
        return x

    def _name(self, c: Formula) -> Formula:
        if isinstance(c, (bool, Lit)) or (isinstance(c, Not) and isinstance(c.arg, Lit)):
            return c
        b = self.flag()
        self.state(self.terms.iff(b, c))
        return b

    def const(self, q: Fraction | int) -> Num:
        """The constant *q*."""
        q = Fraction(q)
        if q == 0:
            return Num(self.fresh('m0'), self.fresh('l0'), True, True, False, False, 0, (True, True), q)
        num, den = abs(q.numerator), q.denominator
        e = num.bit_length() - den.bit_length()
        if Fraction(2) ** e > abs(q):
            e -= 1
        if den & (den - 1):
            # not dyadic: its digits never end
            return Num(e, self.fresh('lc'), False, True, False, q < 0, q=q)
        g = ((num & -num).bit_length() - 1) - (den.bit_length() - 1)
        whole = den == 1
        return Num(e, g, False, True, False, q < 0, int(q) if whole else None,
                   (True, True) if whole else None, q)

    def special(self, nan: bool = False, neg: bool | None = None) -> Num:
        """A NaN, or an infinity."""
        return Num(self.fresh('m0'), self.fresh('l0'), False, False, nan, neg)

    def integer(self, val: IntTerm, below: Formula = True, above: Formula = True) -> Num:
        """The integer *val*: short of `+inf` where *below*, above `-inf`
        where *above*, a NaN where neither."""
        val = value(val)
        if isinstance(val, int) and below is True and above is True:
            return self.const(val)
        return Num(fin=self.terms.and_(below, above), nan=self.terms.and_(self.terms.not_(below), self.terms.not_(above)),
                   val=val, lim=(below, above))

    def digits(self, x: Num) -> Num:
        """*x* with its digit fields filled in."""
        if x.msb is not None:
            return x
        v, lim = x.val, x.lim
        assert v is not None and lim is not None
        if isinstance(v, int):
            # a constant that may yet be infinite
            c = self.const(v)
            x.msb, x.lsb, x.z = c.msb, c.lsb, self.terms.and_(x.fin, v == 0)
            x.neg = self.terms.select(x.fin, v < 0, lim[0])
            return x
        dg = self._int_digits.get(v)
        if dg is None:
            m, l = self.fresh('mi'), self.fresh('li')
            dg = self._int_digits[v] = (m, l)
            for r in self.RUNGS:
                inside = self.terms.and_(self.terms.lt(v, 2 ** r), self.terms.gt(v, -2 ** r))
                self.state(self.terms.and_(self.terms.implies(inside, self.terms.lt(m, r)),
                                           self.terms.implies(self.terms.not_(inside), self.terms.ge(m, r))))
            self.state(self.terms.implies(self.terms.not_(self.terms.eq(v, 0)),
                                          self.terms.and_(self.terms.ge(m, 0), self.terms.ge(l, 0), self.terms.le(l, m))))
        x.msb, x.lsb = dg
        x.z = self.terms.and_(x.fin, self.terms.eq(v, 0))
        if x.neg is None:
            # an infinity short of +inf is -inf
            x.neg = self.terms.select(x.fin, self.terms.lt(v, 0), lim[0])
        return x

    def merge_nums(self, c: Formula, a: Num, b: Num) -> Num:
        """`a if c else b`."""
        if a.q is not None and a.q == b.q:
            return a
        if a.val is not None and b.val is not None:
            assert a.lim is not None and b.lim is not None
            (ha, la), (hb, lb) = a.lim, b.lim
            return self.integer(self.ite(c, a.val, b.val), self.terms.select(c, ha, hb), self.terms.select(c, la, lb))
        a, b = self.digits(a), self.digits(b)
        assert a.msb is not None and a.lsb is not None and b.msb is not None and b.lsb is not None
        assert a.z is not None and b.z is not None
        neg = None if a.neg is None or b.neg is None else self.terms.select(c, a.neg, b.neg)
        return self.named(Num(self.ite(c, a.msb, b.msb), self.ite(c, a.lsb, b.lsb), self.terms.select(c, a.z, b.z),
                              self.terms.select(c, a.fin, b.fin), self.terms.select(c, a.nan, b.nan), neg))
