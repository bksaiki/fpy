"""
Facts about every element of a list, and where to state them.

A fact about every element is kept as such (:meth:`Elements.every`) and stated
at the index terms where it can matter (:meth:`Elements.saturate`): those at
which the system reads an element it is built from -- the instantiation set
of the array property fragment.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

from .lists import Contents, Lists
from .solver import Formula, IntVar, Term, TermManager
from .system import IntTerm, System, Unsupported, value

__all__ = ['Elements']


@dataclass(eq=False)
class _Fact:
    """`fact(element)` holds of every element of `fn` from `lo` to `hi`, where
    `guard` holds."""

    fn: Contents
    lo: IntTerm
    hi: IntTerm
    guard: list[Formula]
    fact: Callable[[object], Formula]


class Elements:
    """The facts about every element of the lists of one :class:`Lists`."""

    GENERATIONS = 2
    """Generations of index terms a fact about every element is stated at."""

    lists: Lists
    sys: System
    terms: TermManager
    facts: list[_Fact]
    _done: set[tuple[_Fact, IntTerm]]
    """Each fact and index term it was stated at."""
    _saturated: int
    """:attr:`Lists.news` when last saturated."""

    def __init__(self, lists: Lists) -> None:
        self.lists = lists
        self.sys = lists.sys
        self.terms = lists.sys.terms
        self.facts = []
        self._done = set()
        self._saturated = -1

    def witness(self, fn: Contents) -> object:
        """Some element of *fn*, at an index of its own; of a list of one, the
        one there is."""
        w: IntTerm
        if isinstance(fn.n, int) and fn.n == 1:
            w = 0
        elif isinstance(fn.n, int):
            w = self.lists.symbol('w', 0, fn.n)
            self.sys.state(self.terms.and_(self.terms.ge(w, 0), self.terms.lt(w, fn.n)))
        else:
            w = self.lists.symbol('w', 0, math.inf)
            self.sys.state(self.terms.implies(self.terms.gt(fn.n, 0),
                                              self.terms.and_(self.terms.ge(w, 0), self.terms.lt(w, fn.n))))
        with self.lists.covers(False):
            return self.lists.at(fn, w)

    def mark(self) -> int:
        """A point :meth:`undo` takes the facts back to."""
        return len(self.facts)

    def undo(self, mark: int) -> None:
        """Take back the facts about every element kept since *mark*."""
        del self.facts[mark:]

    def every(self, fn: Contents, fact: Callable[[object], Formula]) -> None:
        """`fact(element)` holds of every element of *fn*: of the list by its
        own indices and, where it is a window, of the list it is a window of."""
        spans: list[tuple[Contents, IntTerm, IntTerm]] = [(fn, 0, fn.n)]
        if fn.window is not None:
            spans.append(fn.span())
        for of, lo, hi in spans:
            self.lists.news += 1
            self.facts.append(_Fact(of, lo, hi, list(self.sys.guard), fact))

    def candidates(self, fn: Contents) -> dict[IntTerm, None]:
        """The index terms at which a fact about every element of *fn* can
        matter: those `j` for which `fn[j]` is built from a list element the
        system already mentions.

        One element of *fn*, at a bare symbol `s`, says how: it reads `ys[a*s
        + r]`.  Wherever `ys` is read at some `u`, `j = (u - r) / a` is such
        an index -- the instantiation set of the array property fragment.  In
        order, as an ordered set."""
        mine = self.lists.read_at.get(fn, {})
        out = dict(mine)
        ref = next((t for t in mine if isinstance(t, Term) and _bare(t) and (fn, t) in self.lists.reads), None)
        if ref is None:
            return out
        ((s, _),) = ref.coeffs
        for other, u in self.lists.reads[fn, ref]:
            if u not in self.lists.universe:
                continue
            u_coeffs, u_const = self.lists.affine(u)
            a = u_coeffs.get(s)
            if not a:
                continue
            for v in self.lists.read_at.get(other, {}):
                # `a*j = v - (u - a*s)`, on coefficients
                cs, c = self.lists.affine(v)
                for x, k in u_coeffs.items():
                    if x != s:
                        cs[x] = cs.get(x, 0) - k
                cs = {x: k for x, k in cs.items() if k}
                c -= u_const
                if c % a or any(x % a for x in cs.values()):
                    continue
                t = value(Term.from_coeffs({x: k // a for x, k in cs.items()}, c // a))
                if t in out or (len(cs) > 1 and t not in self.lists.universe):
                    # known, or a mix of unrelated indices
                    continue
                out[t] = None
        return out

    def saturate(self) -> None:
        """State each "for every index" fact at each index where it can matter,
        to a fixed point.  Each instance is guarded by the index's range, so
        any choice of indices is sound.  A term `GENERATIONS` instantiations away
        gets none, which keeps this finite."""
        progress = self._saturated != self.lists.news
        while progress:
            progress = False
            where: dict[Contents, dict[IntTerm, None]] = {}
            for fact in list(self.facts):
                if fact.fn not in where:
                    where[fact.fn] = self.candidates(fact.fn)
                for t in where[fact.fn]:
                    if (fact, t) in self._done:
                        continue
                    generation = self.lists.born_at.get(t, self.lists.generation + 1)
                    inside = self.lists.within(t, fact.lo, fact.hi)
                    if generation >= self.GENERATIONS or inside is False:
                        # too far removed, or never an index of this list
                        continue
                    self._done.add((fact, t))
                    progress = True
                    bounds = [] if inside else [
                        self.terms.and_(self.terms.ge(t, fact.lo), self.terms.lt(t, fact.hi))]
                    try:
                        with self.lists.covers(False), self.lists.at_generation(generation + 1), \
                                self.sys.guarded(fact.guard + bounds):
                            self.sys.hold(fact.fact(self.lists.at(fact.fn, t)))
                    except Unsupported:
                        # an element there is no rule for: nothing is said of it
                        pass
        self._saturated = self.lists.news


def _bare(t: Term) -> bool:
    """Is *t* one symbol, alone?"""
    if t.const != 0 or len(t.coeffs) != 1:
        return False
    ((atom, c),) = t.coeffs
    return c == 1 and isinstance(atom, IntVar)
