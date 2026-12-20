"""
The rules for a list as a whole: `sum`, `max` and `min`, `any` and `all`.
"""

import math

from .arith import Arith
from .elements import Elements
from .lists import Contents, Lists, as_formula, is_formula
from .rounding import Fmt, Rounder, plain_specials
from .solver import Formula, TermManager
from .system import ANY, Num, System

__all__ = ['Reductions']


class Reductions:
    """The rules for a list as a whole, over :class:`Lists`."""

    SUM_UNROLL = 1024
    """A sum whose every partial sum is rounded is followed up to this many
    elements."""

    lists: Lists
    elements: Elements
    arith: Arith
    rounder: Rounder
    sys: System
    terms: TermManager

    def __init__(self, lists: Lists, elements: Elements, rounder: Rounder) -> None:
        self.lists = lists
        self.elements = elements
        self.arith = rounder.arith
        self.rounder = rounder
        self.sys = lists.sys
        self.terms = lists.sys.terms

    def total(self, fn: Contents, fmt: Fmt | None) -> object:
        """`sum(fn)` under *fmt*: the first element, then each partial sum
        rounded."""
        n = fn.n
        if isinstance(n, int) and n <= 1:
            # nothing is added: nothing is rounded
            return self.lists.as_num(self.lists.at(fn, 0)) if n else self.sys.const(0)
        # onto a grid with no top (a value put in place of an infinity is not
        # among the elements)
        grid = (fmt is not None and fmt.prec is None and fmt.top == (None, None) and fmt.least is not None
                and plain_specials(fmt))
        if fmt is not None and not grid:
            if not isinstance(n, int) or n > self.SUM_UNROLL:
                return ANY
            r = self.lists.as_num(self.lists.at(fn, 0))
            for k in range(1, n):
                r = self.rounder.rounded(self.arith.plus(r, self.lists.as_num(self.lists.at(fn, k))), fmt)
            return r
        # as wide as the widest element and the carries; with digits only
        # where some element has, and then no finer than the finest
        hi = self.sys.digits(self.lists.as_num(self.elements.witness(fn)))
        lo = self.sys.digits(self.lists.as_num(self.elements.witness(fn)))
        r = self.sys.num('sum')
        assert hi.msb is not None and lo.lsb is not None and r.msb is not None and r.lsb is not None
        many: Formula = True if isinstance(n, int) else self.terms.ge(n, 2)
        facts = [self.sys.has_digits(hi), self.sys.has_digits(lo), self.terms.ge(r.lsb, lo.lsb)]
        if isinstance(n, int):
            carries = math.ceil(math.log2(n))
            if grid and fmt is not None and fmt.carry:
                # each rounding moves a partial sum by less than a grid step
                assert fmt.least is not None
                facts.append(self.terms.or_(self.terms.le(r.msb, hi.msb + 1 + carries),
                                            self.terms.le(r.msb, fmt.least + carries)))
            else:
                facts.append(self.terms.le(r.msb, hi.msb + carries))
        if grid and fmt is not None:
            assert fmt.least is not None
            facts.append(self.terms.implies(many, self.terms.ge(r.lsb, fmt.least)))
        self.sys.hold(self.terms.and_(self.terms.implies(r.fin, hi.fin),
                                      self.terms.implies(self.sys.has_digits(r), self.terms.and_(*facts))))
        return r if isinstance(n, int) else self.lists.merge(self.terms.gt(n, 0), r, self.sys.const(0))

    def extreme(self, fn: Contents, greatest: bool) -> object:
        """`max(fn)` (or `min`): one of the elements; of integers, no less than
        any."""
        if isinstance(fn.n, int) and fn.n == 0:
            # of no elements it is an error
            self.sys.assume(False)
            return ANY
        self.sys.assume(True if isinstance(fn.n, int) else self.terms.gt(fn.n, 0))
        w = self.elements.witness(fn)
        if not isinstance(w, Num) or w.val is None:
            return w
        assert w.lim is not None
        m = self.sys.fresh('max')
        below, above = w.lim

        def over(v: object) -> Formula:
            """The element *v* is no greater than it (no less, for `min`),
            infinities included."""
            if not isinstance(v, Num) or v.val is None or v.lim is None:
                return True
            lo, hi = v.lim
            bound = self.terms.ge(m, v.val) if greatest else self.terms.le(m, v.val)
            return self.terms.and_(
                self.terms.implies(self.terms.and_(lo, hi, below, above), bound),
                self.terms.implies(hi, above) if greatest else self.terms.implies(lo, below),
                self.terms.implies(below, lo) if greatest else self.terms.implies(above, hi),
                # a NaN makes it one
                self.terms.implies(self.terms.and_(self.terms.not_(lo), self.terms.not_(hi)),
                              self.terms.and_(self.terms.not_(below), self.terms.not_(above))),
            )

        self.elements.every(fn, over)
        self.sys.hold(self.terms.implies(self.terms.and_(below, above), self.terms.eq(m, w.val)))
        return self.sys.integer(m, below, above)

    def any_all(self, fn: Contents, any_: bool) -> Formula:
        """`any(fn)`: true only where its witness is, and wherever an element
        is; `all(fn)` the other way around."""
        if isinstance(fn.n, int) and fn.n == 0:
            return not any_
        w = self.elements.witness(fn)
        b = self.sys.flag()
        if not is_formula(w):
            return b
        wf = as_formula(w)
        some: Formula = True if isinstance(fn.n, int) else self.terms.gt(fn.n, 0)
        if any_:
            self.sys.hold(self.terms.implies(b, self.terms.and_(some, wf)))
            self.elements.every(fn, lambda v: self.terms.implies(as_formula(v), b) if is_formula(v) else True)
        else:
            self.sys.hold(self.terms.implies(self.terms.not_(b), self.terms.and_(some, self.terms.not_(wf))))
            self.elements.every(fn, lambda v: self.terms.implies(b, as_formula(v)) if is_formula(v) else True)
        return b
