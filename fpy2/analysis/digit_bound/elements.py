"""
Facts about every element of a list, and where to state them.

A fact about every element is kept as such (:meth:`Elements.every`) and stated
at the index terms where it can matter (:meth:`Elements.saturate`): those at
which the system reads an element it is built from -- the instantiation set
of the array property fragment.
"""

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from .lists import Contents, Lists
from .solver import Formula, Term, TermManager, _Var
from .system import IntTerm, System, Unsupported, value

__all__ = ['Elements']


@dataclass
class _Fact:
    """`fact(element)` holds of every element of `fn` from `lo` to `hi`, where
    `guard` holds."""

    index: int
    fn: Contents
    lo: IntTerm
    hi: IntTerm
    guard: list[Formula]
    fact: Callable[[object], Formula]


class Elements:
    """The facts about every element of the lists of one :class:`Lists`."""

    DEPTH = 2
    """Generations of index terms a fact about every element is stated at."""

    lists: Lists
    sys: System
    terms: TermManager
    facts: list[_Fact]
    _done: set[tuple[int, Hashable]]
    """Each fact (by its index) and index term it was stated at."""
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
        saved, self.lists.covering = self.lists.covering, False
        try:
            return self.lists.at(fn, w)
        finally:
            self.lists.covering = saved

    def every(self, fn: Contents, fact: Callable[[object], Formula]) -> None:
        """`fact(element)` holds of every element of *fn*: of the list by its
        own indices and, where it is a window, of the list it is a window of."""
        spans: list[tuple[Contents, IntTerm, IntTerm]] = [(fn, 0, fn.n)]
        if fn.view is not None:
            spans.append(fn.span())
        for of, lo, hi in spans:
            self.lists.news += 1
            self.facts.append(_Fact(len(self.facts), of, lo, hi, list(self.sys.guard), fact))

    def candidates(self, fn: Contents) -> dict[Hashable, IntTerm]:
        """The index terms at which a fact about every element of *fn* can
        matter: those `j` for which `fn[j]` is built from a list element the
        system already mentions.

        One element of *fn*, at a bare symbol `s`, says how: it reads `ys[a*s
        + r]`.  Wherever `ys` is read at some `u`, `j = (u - r) / a` is such
        an index -- the instantiation set of the array property fragment."""
        mine = self.lists.read_at.get(id(fn), {})
        out = dict(mine)
        ref = next(((key, t) for key, t in mine.items()
                    if isinstance(t, Term) and _bare(t) and (id(fn), key) in self.lists.reads), None)
        if ref is None:
            return out
        ref_key, ref_t = ref
        ((s, _),) = ref_t.coeffs
        for other, key in self.lists.reads[id(fn), ref_key]:
            if key not in self.lists.universe:
                continue
            u_coeffs, u_const = self.lists.affine(self.lists.universe[key])
            a = u_coeffs.get(s)
            if not a:
                continue
            for v in self.lists.read_at.get(other, {}).values():
                w_coeffs, w_const = self.lists.affine(v)
                cs = {x: w_coeffs.get(x, 0) - c for x, c in u_coeffs.items() if x != s}
                cs.update({x: c for x, c in w_coeffs.items() if x not in u_coeffs or x == s})
                cs = {x: c for x, c in cs.items() if c}
                c = w_const - u_const
                if c % a or any(x % a for x in cs.values()):
                    continue
                t: IntTerm = c // a
                for x, k in cs.items():
                    t = Term(((x, 1),), 0) * (k // a) + t
                t = value(t)
                if t in out or (len(cs) > 1 and t not in self.lists.universe):
                    # known, or a mix of unrelated indices
                    continue
                out[t] = t
        return out

    def saturate(self) -> None:
        """State each "for every index" fact at each index where it can matter,
        to a fixed point.  Each is stated where the index is one of the
        list's, so where it is stated costs precision only.  A term reached
        only through `DEPTH` instantiations gets none of its own, which keeps
        this finite."""
        progress = self._saturated != self.lists.news
        while progress:
            progress = False
            where: dict[int, dict[Hashable, IntTerm]] = {}
            for fact in list(self.facts):
                if id(fact.fn) not in where:
                    where[id(fact.fn)] = self.candidates(fact.fn)
                for key, t in where[id(fact.fn)].items():
                    if (fact.index, key) in self._done:
                        continue
                    depth = self.lists.born_at.get(key, self.lists.generation + 1)
                    inside = self.lists.within(t, fact.lo, fact.hi)
                    if depth >= self.DEPTH or inside is False:
                        # too far removed, or never an index of this list
                        continue
                    self._done.add((fact.index, key))
                    progress = True
                    saved = self.lists.covering, self.lists.generation
                    self.lists.covering, self.lists.generation = False, depth + 1
                    try:
                        bounds = [] if inside else [
                            self.terms.and_(self.terms.ge(t, fact.lo), self.terms.lt(t, fact.hi))]
                        with self.sys.guarded(fact.guard + bounds):
                            self.sys.hold(fact.fact(self.lists.at(fact.fn, t)))
                    except Unsupported:
                        # an element there is no rule for: nothing is said of it
                        pass
                    finally:
                        self.lists.covering, self.lists.generation = saved
        self._saturated = self.lists.news


def _bare(t: Term) -> bool:
    """Is *t* one symbol, alone?"""
    return t.const == 0 and len(t.coeffs) == 1 and t.coeffs[0][1] == 1 and isinstance(t.coeffs[0][0], _Var)
