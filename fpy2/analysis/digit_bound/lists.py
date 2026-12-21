"""
Lists, and values that may hold them.

A list *object* (`ListObject`) is what names, elements and arguments refer to;
what it holds is `heap[obj]`, its `Contents`: a function from an index to an
element.  A store replaces what the object holds, so every name for it reads
the new element.  Elements are made when first read, at whatever index term,
and named by uninterpreted functions of the index, so two index terms equal
at run time name equal values.  Facts about every element of a list are
:mod:`elements`'s; the rules for a list as a whole, :mod:`reductions`'.
"""

import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, auto

from .solver import (
    And,
    Atom,
    Cmp,
    Fn,
    Formula,
    Iff,
    Implies,
    IntVar,
    Lit,
    Not,
    Or,
    Pred,
    Select,
    Term,
    TermManager,
)
from .system import ANY, UNSET, IntTerm, Num, System, Unknown, Unsupported, value

__all__ = ['POISON', 'Contents', 'Effects', 'Either', 'Lazy', 'ListObject', 'Lists', 'NotMap', 'Read']


class _Poison(Enum):
    POISON = auto()
    """In a map loop's body: what an earlier iteration left, which the body
    may not read."""


POISON = _Poison.POISON


class NotMap(Exception):
    """A map loop's body read what an earlier iteration left: the loop has to
    be evaluated some other way."""


class ListObject:
    """A list object.  `born` orders objects by when they came to be in the
    program -- one made when a deferred name is worked out, where the name
    was bound; `first` is what it held then: what it holds wherever nothing
    was stored into it since."""

    born: int
    first: 'Contents'

    def __init__(self, born: int, first: 'Contents') -> None:
        self.born = born
        self.first = first


class Either:
    """A list value that is the list *a* where *c* holds, else *b*."""

    c: Formula
    a: object
    b: object
    guard: list[Formula]
    seen: tuple['Contents', 'Contents', 'Contents'] | None
    """The merged contents, cached with the arms' contents they merge."""

    def __init__(self, c: Formula, a: object, b: object, guard: list[Formula]) -> None:
        self.c = c
        self.a = a
        self.b = b
        self.guard = guard
        self.seen = None


class ElementKind(Enum):
    NUM = auto()
    INT = auto()
    BOOL = auto()


@dataclass(eq=False)
class Patch:
    """The list *old* after a change: element `j` is `new(j)` where every
    condition of `when(j)` holds."""

    when: Callable[[IntTerm], list[Formula]]
    new: Callable[[IntTerm], object]
    old: 'Contents'


@dataclass(eq=False)
class Contents:
    """What a list holds: `n` elements, element `j` being `f(j)`, made under
    `guard` (where the list was made)."""

    n: IntTerm
    f: Callable[[IntTerm], object]
    guard: list[Formula]
    window: 'tuple[Contents, IntTerm] | None' = None
    """`(fn, offset)` where this is a window of another list."""
    patch: Patch | None = None
    past: Formula | None = None
    """Where its elements are made by running program text: that the program
    got past making all of them."""
    named: bool = True
    """Whether its elements are named by functions of the index; a range's
    or a window's already are."""
    memo: dict[IntTerm, object] = field(default_factory=dict)
    kind: ElementKind | None = None
    funcs: tuple[Fn, ...] | None = None
    """The element kind, and the uninterpreted functions naming elements
    (`reify`)."""

    def span(self) -> 'tuple[Contents, IntTerm, IntTerm]':
        """The list this is a window of, and the window."""
        fn: Contents = self
        lo: IntTerm = 0
        while fn.window is not None:
            fn, off = fn.window
            lo = value(lo + off)
        return fn, lo, value(lo + self.n)


@dataclass
class Effects:
    """Lists that may have changed: *lists* outright; *rows*, lists of lists
    whose rows changed but which hold the same rows."""

    lists: set[ListObject] = field(default_factory=set)
    rows: set[ListObject] = field(default_factory=set)


class Lazy:
    """A value computed when first read."""

    compute: Callable[[], object]
    done: bool
    result: object

    def __init__(self, compute: Callable[[], object]) -> None:
        self.compute = compute
        self.done = False
        self.result = None

    def get(self) -> object:
        if not self.done:
            v = self.compute()
            while isinstance(v, Lazy):
                v = v.get()
            self.result = v
            self.done = True
        return self.result


type Read = tuple[Contents, IntTerm]
"""A list's contents, and the index read."""


class Lists:
    """Lists, and the values that may hold them, over a :class:`System`."""

    ARMS = 16
    """A merge of branches with more arms than this (:attr:`Num.arms`) is
    joined: a value of which only what format inference has is known."""

    sys: System
    terms: TermManager
    heap: dict[ListObject, Contents]
    births: int
    deferred_at: int | None
    """While a deferred name is worked out: when it was bound."""
    frozen: set[ListObject]
    """Rows of a list of unknown length: not to be stored into."""
    rows: dict[ListObject, set[ListObject]]
    """Each parameter that is a list of lists, to the lists it may hold: its
    rows so far, and what was stored into it."""
    holds_any: set[ListObject]
    """Lists of lists into which a list nothing is known of was stored."""
    strangers: set[ListObject]
    """Lists that may be any list the program had."""
    hosts: set[ListObject]
    """Lists of the host program: constants."""
    objects: list[ListObject]
    stored: dict[ListObject, list[tuple[IntTerm, object]]] | None
    """In a map loop's body: where it stored into each list."""
    forgot: Effects | None
    """In a map loop's body: what it forgot."""
    covering: bool
    """Whether what is being evaluated stands for every run of its expressions."""
    depth: int
    """Nesting of map loops' bodies."""
    ranges: dict[int, tuple[int | float, int | float]]
    """Where an index symbol (by its variable's index) lies, the top excluded."""
    _generics: dict[tuple[IntTerm, int], Term]
    _loose: set[IntTerm]
    reads: dict[Read, set[Read]]
    """Which elements each element is built from."""
    stack: list[set[Read]]
    """The reads of each element being made, innermost last."""
    read_at: dict[Contents, dict[IntTerm, None]]
    """Where each list's contents are read, in order (an ordered set)."""
    universe: set[IntTerm]
    """Every index term read at."""
    born_at: dict[IntTerm, int]
    """The generation each index term was first read in: the original
    program's are 0, those a fact about every element was stated at one more
    than the term it was instantiated from."""
    generation: int
    """The generation of what is being read."""
    news: int
    """Reads and facts about every element so far: what saturation waits on."""

    def __init__(self, sys: System) -> None:
        self.sys = sys
        self.terms = self.sys.terms
        self.heap = {}
        self.births = 0
        self.deferred_at = None
        self.frozen = set()
        self.rows = {}
        self.holds_any = set()
        self.strangers = set()
        self.hosts = set()
        self.objects = []
        self.stored = None
        self.forgot = None
        self.covering = True
        self.depth = 0
        self.ranges = {}
        self._generics = {}
        self._loose = set()
        self.reads = {}
        self.stack = []
        self.read_at = {}
        self.universe = set()
        self.born_at = {}
        self.generation = 0
        self.news = 0

    # -- index terms -------------------------------------------------------

    def interval(self, t: IntTerm) -> tuple[int | float, int | float]:
        """Where the index term *t* can lie, the top excluded."""
        if isinstance(t, int):
            return t, t + 1
        lo: int | float = t.const
        hi: int | float = t.const
        for a, c in t.coeffs:
            a_lo, a_hi = (-math.inf, math.inf)
            if isinstance(a, IntVar):
                a_lo, a_hi = self.ranges.get(a.index, (-math.inf, math.inf))
            low, high = (c * a_lo, c * (a_hi - 1)) if c > 0 else (c * (a_hi - 1), c * a_lo)
            lo, hi = lo + low, hi + high
        return lo, hi + 1

    def within(self, t: IntTerm, lo: IntTerm, hi: IntTerm) -> bool | None:
        """Is `lo <= t < hi`?  `None` where the terms do not say."""
        (a, b), (lo0, lo1), (hi0, hi1) = self.interval(t), self.interval(lo), self.interval(hi)
        if a >= lo1 - 1 and b <= hi0:
            return True
        if b <= lo0 or a >= hi1 - 1:
            return False
        return None

    @staticmethod
    def affine(t: IntTerm) -> tuple[dict[Atom, int], int]:
        """*t* as a new `({atom: coefficient}, constant)`."""
        if isinstance(t, int):
            return {}, t
        return dict(t.coeffs), t.const

    def generic(self, n: IntTerm) -> Term:
        """The index of a body evaluated once for all *n* of its iterations:
        one symbol for every such body of that length at this nesting depth,
        so their elements line up."""
        key = (n, self.depth)
        g = self._generics.get(key)
        if g is None:
            g = self._generics[key] = self.sys.fresh('g')
            ((atom, _),) = g.coeffs
            if isinstance(n, int):
                # there is such an iteration: `n` is not 0
                self.sys.state(self.terms.and_(self.terms.ge(g, 0), self.terms.lt(g, n)))
                self.ranges[atom.index] = (0, n)
            else:
                self.ranges[atom.index] = (0, math.inf)
        return g

    def symbol(self, name: str, lo: float, hi: float) -> Term:
        """A new index symbol, known to lie in `[lo, hi)`."""
        t = self.sys.fresh(name)
        ((atom, _),) = t.coeffs
        self.ranges[atom.index] = (lo, hi)
        return t

    # -- objects -----------------------------------------------------------

    def new(self, fn: Contents) -> ListObject:
        self.births += 1
        obj = ListObject(self.births, fn)
        self.heap[obj] = fn
        self.objects.append(obj)
        return obj

    def holds(self, obj: ListObject) -> Contents:
        """What *obj* holds now.  An object made under another heap
        (`at_heap`) is absent here and still holds `first`."""
        fn = self.heap.get(obj)
        return obj.first if fn is None else fn

    def content(self, v: object) -> Contents:
        """What the list value *v* holds now."""
        if isinstance(v, Contents):
            return v
        if isinstance(v, Lazy):
            v = v.get()
        if isinstance(v, Unknown):
            # a list nothing is known of: not even its length
            n = self.symbol('len', 0, math.inf)
            self.sys.state(self.terms.ge(n, 0))
            return Contents(n, lambda j: ANY, [])
        if isinstance(v, ListObject):
            return self.holds(v)
        if not isinstance(v, Either):
            raise Unsupported(f'not a list: {type(v).__name__}')
        x, y = self.content(v.a), self.content(v.b)
        if v.seen is None or v.seen[0] is not x or v.seen[1] is not y:
            count = x.n if isinstance(x.n, int) and x.n == y.n else self.sys.ite(v.c, x.n, y.n)
            c = v.c
            v.seen = (x, y, Contents(count, lambda j: self.merge(c, self.at(x, j), self.at(y, j)), v.guard))
        return v.seen[2]

    def held(self, v: object) -> set[ListObject] | None:
        """The list objects *v* holds; `None` where it may hold any."""
        if isinstance(v, Lazy):
            v = v.get()
        if isinstance(v, Unknown):
            return None
        if isinstance(v, ListObject):
            return {v}
        parts: list[object] = []
        if isinstance(v, Either):
            parts = [v.a, v.b]
        elif isinstance(v, tuple):
            parts = list(v)
        out: set[ListObject] = set()
        for x in parts:
            held = self.held(x)
            if held is None:
                return None
            out |= held
        return out

    def made_since(self, v: object, born: int) -> bool:
        """Does *v* hold a list object made after *born*?"""
        if isinstance(v, ListObject):
            return v.born > born and v not in self.frozen
        if isinstance(v, Either):
            return self.made_since(v.a, born) or self.made_since(v.b, born)
        return isinstance(v, tuple) and any(self.made_since(x, born) for x in v)

    # -- values ------------------------------------------------------------

    def loosen[V](self, v: V) -> V:
        """*v* was made from nothing: format inference's facts go on it where
        it is read."""
        if isinstance(v, Num):
            t = v.val if v.msb is None else v.msb
            assert t is not None
            self._loose.add(t)
        return v

    def is_loose(self, v: object) -> bool:
        if not isinstance(v, Num):
            return False
        t = v.val if v.msb is None else v.msb
        return t is not None and t in self._loose

    def merge(self, c: Formula, a: object, b: object) -> object:
        """`a if c else b`."""
        known = self.sys.truth(c)
        if known is not None:
            return a if known else b
        if isinstance(a, Lazy):
            a = a.get()
        if isinstance(b, Lazy):
            b = b.get()
        if a is b or b is None:
            return a
        if a is None:
            return b
        if a is POISON or b is POISON:
            return POISON
        if a is UNSET or b is UNSET:
            # no run uses it where it was never stored: the other
            return b if a is UNSET else a
        if a is ANY or b is ANY:
            other = b if a is ANY else a
            if not (isinstance(other, Num) or is_formula(other)):
                return ANY
            # a value nothing is known of there, the known one elsewhere
            some = self.loosen(self.sys.num('any')) if isinstance(other, Num) else self.sys.flag()
            return self.loosen(self.merge(c, some if a is ANY else a, some if b is ANY else b))
        if isinstance(a, Num) and isinstance(b, Num):
            arms = a.arms + b.arms
            if arms > self.ARMS:
                # too many arms: join to ANY
                return ANY
            r = self.sys.merge_nums(c, a, b)
            if r is not a:
                r.arms = arms
            return r
        if is_formula(a) and is_formula(b):
            return self.terms.select(c, as_formula(a), as_formula(b))
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return tuple(self.merge(c, x, y) for x, y in zip(a, b, strict=True))
        if isinstance(a, (ListObject, Either)) and isinstance(b, (ListObject, Either)):
            return Either(c, a, b, list(self.sys.guard))
        raise Unsupported(f'one of a {type(a).__name__} and a {type(b).__name__}')

    def unknown_number(self) -> Num:
        """A number nothing is known of: format inference's facts go on it
        where it is read."""
        return self.loosen(self.sys.num('unk'))

    def as_num(self, v: object) -> Num:
        """*v* as a number: one made from nothing where nothing is known of it."""
        if isinstance(v, Num):
            return v
        if isinstance(v, Unknown):
            return self.unknown_number()
        raise Unsupported(f'not a number: {type(v).__name__}')

    # -- reading and storing -----------------------------------------------

    def at(self, lst: object, t: IntTerm, generic: bool = False) -> object:
        """Element *t* of the list *lst*."""
        if isinstance(lst, Unknown):
            return ANY
        fn = self.content(lst)
        if self.within(t, 0, fn.n) is False:
            # no run reads it and goes on
            return ANY
        me = (fn, t)
        self.read_at.setdefault(fn, {})[t] = None
        if t in fn.memo:
            self.note_reads(self.reads[me])
            return fn.memo[t]
        self.universe.add(t)
        self.born_at[t] = min(self.born_at.get(t, self.generation), self.generation)
        self.news += 1
        if fn.patch is not None:
            # read the patched arm directly where `when` is decided
            hit = self.all_true(fn.patch.when(t))
            if hit is not None:
                mine = self.reads[me] = {me}
                self.stack.append(mine)
                try:
                    v = fn.patch.new(t) if hit else self.at(fn.patch.old, t)
                finally:
                    self.stack.pop()
                self.note_reads(mine)
                return v
        inside = [] if self.within(t, 0, fn.n) else [self.terms.and_(self.terms.ge(t, 0), self.terms.lt(t, fn.n))]
        mine = self.reads[me] = {me}
        self.stack.append(mine)
        born = self.births
        try:
            # evaluate under the list's guard, not the reader's
            with self.covers(generic), self.sys.guarded(fn.guard + inside):
                v = fn.f(t)
                if not isinstance(t, int) and self.made_since(v, born):
                    raise Unsupported('a list made for each element, at an index that is not known')
                v = fn.memo[t] = self.reify(fn, t, v)
                needed = self.assumptions(len(fn.guard) + len(inside))
        finally:
            self.stack.pop()
        self.once_past(fn.past, fn.guard + inside, needed)
        self.note_reads(mine)
        return v

    def assumptions(self, depth: int) -> list[Formula]:
        """What was assumed since the guard was *depth* long."""
        return [c for c, assumed in zip(self.sys.guard[depth:], self.sys.assumed[depth:], strict=True) if assumed]

    def once_past(self, past: Formula | None, guard: list[Formula], needed: list[Formula]) -> None:
        """Making one element (or one iteration) needed *needed* to go on:
        they hold once the program is *past* making them all."""
        if past is not None and needed:
            self.sys.state(self.terms.implies(self.terms.and_(*guard, past), self.terms.and_(*needed)))

    def note_reads(self, reads: set[Read]) -> None:
        """Whatever is being evaluated is built from *reads* too."""
        if self.stack:
            self.stack[-1].update(reads)

    def reify(self, fn: Contents, t: IntTerm, v: object) -> object:
        """Name the element by the list's own functions of the index, so two
        index terms equal at run time name equal values."""
        if isinstance(v, Lazy):
            v = v.get()
        if not fn.named:
            return v
        if is_formula(v):
            kind = ElementKind.BOOL
        elif isinstance(v, Num):
            kind = ElementKind.INT if v.val is not None else ElementKind.NUM
        else:
            return v
        if fn.kind is ElementKind.NUM and kind is ElementKind.INT:
            assert isinstance(v, Num)
            v, kind = self.sys.digits(v), ElementKind.NUM
        if fn.kind is not None and fn.kind is not kind:
            return v
        if fn.funcs is None:
            # an integer function for each position or value, a predicate for each kind
            booleans = {ElementKind.NUM: (False, False, True, True, True), ElementKind.INT: (False, True, True),
                        ElementKind.BOOL: (True,)}[kind]
            fn.kind = kind
            fn.funcs = tuple(self.terms.function(f'element{i}', 1, b) for i, b in enumerate(booleans))
        # only names, so stated outright: nothing else speaks of them
        if kind is ElementKind.BOOL:
            b = as_formula(v)
            (truth,) = fn.funcs
            named = self.terms.pred(truth, t)
            self.sys.state(self.terms.iff(named, b))
            return b if isinstance(b, bool) else named
        assert isinstance(v, Num)
        if kind is ElementKind.INT:
            assert v.val is not None and v.lim is not None
            val_f, below_f, above_f = fn.funcs
            val = self.terms.app(val_f, t)
            below, above = self.terms.pred(below_f, t), self.terms.pred(above_f, t)
            self.sys.state(self.terms.eq(val, v.val))
            self.sys.state(self.terms.iff(below, v.lim[0]))
            self.sys.state(self.terms.iff(above, v.lim[1]))
            if isinstance(v.val, int) and v.lim == (True, True):
                r = v
            else:
                r = self.sys.integer(_keep_int(v.val, val), _keep(v.lim[0], below), _keep(v.lim[1], above))
        else:
            assert v.msb is not None and v.lsb is not None and v.z is not None
            msb_f, lsb_f, z_f, fin_f, nan_f = fn.funcs
            msb, lsb = self.terms.app(msb_f, t), self.terms.app(lsb_f, t)
            z, fin, nan = self.terms.pred(z_f, t), self.terms.pred(fin_f, t), self.terms.pred(nan_f, t)
            self.sys.state(self.terms.eq(msb, v.msb))
            self.sys.state(self.terms.eq(lsb, v.lsb))
            self.sys.state(self.terms.iff(z, v.z))
            self.sys.state(self.terms.iff(fin, v.fin))
            self.sys.state(self.terms.iff(nan, v.nan))
            r = Num(_keep_int(v.msb, msb), _keep_int(v.lsb, lsb), _keep(v.z, z), _keep(v.fin, fin),
                    _keep(v.nan, nan), v.neg, q=v.q)
        r.arms = v.arms
        if self.is_loose(v):
            self.loosen(r)
        return r

    def store(self, lst: object, k: IntTerm, v: object, cond: Formula = True) -> None:
        """`lst[k] = v` where *cond* and the conditions in force hold.  The
        object changes, so every name for it reads the new element."""
        if isinstance(lst, Lazy):
            lst = lst.get()
        if isinstance(lst, Either):
            self.store(lst.a, k, v, self.terms.and_(cond, lst.c))
            self.store(lst.b, k, v, self.terms.and_(cond, self.terms.not_(lst.c)))
            return
        if not isinstance(lst, ListObject):
            raise Unsupported('a store into a list nothing is known of')
        if lst in self.frozen:
            raise Unsupported('a store into a row of a list of unknown length')
        if lst in self.strangers:
            raise Unsupported('a store into a list that may be another')
        if lst in self.hosts:
            raise Unsupported('a store into a list of the host program')
        old = self.holds(lst)
        there = set(old.guard)
        # where the store happens: the tests around it (what was assumed holds
        # wherever the program goes on)
        conds = [c for c, assumed in zip(self.sys.guard, self.sys.assumed, strict=True)
                 if not assumed and c not in there]
        self.heap[lst] = self.patched(old, lambda j: [cond, *conds, self.terms.eq(j, k)], lambda j: v)
        if lst in self.rows:
            held = self.held(v)
            if held is None:
                self.holds_any.add(lst)
            else:
                self.rows[lst] |= held
        if self.stored is not None:
            self.stored.setdefault(lst, []).append((k, v))

    def patched(self, old: Contents, when: Callable[[IntTerm], list[Formula]],
                new: Callable[[IntTerm], object]) -> Contents:
        """*old* after a change: element `j` is `new(j)` where `when(j)` holds."""
        return Contents(old.n, lambda j: self.merge(self.terms.and_(*when(j)), new(j), self.at(old, j)), old.guard,
                        patch=Patch(when, new, old))

    def all_true(self, conds: list[Formula]) -> bool | None:
        """Do all of *conds* hold here?  `None` where that is not known."""
        out: bool | None = True
        for c in conds:
            known = self.sys.truth(c)
            if known is False:
                return False
            if known is None:
                out = None
        return out

    def from_items(self, items: list[object]) -> Contents:
        def f(j: IntTerm) -> object:
            if isinstance(j, int):
                return items[j]
            v = items[-1]
            for k in range(len(items) - 2, -1, -1):
                v = self.merge(self.terms.eq(j, k), items[k], v)
            return v
        return Contents(len(items), f, list(self.sys.guard))

    @contextmanager
    def covers(self, covering: bool) -> Generator[None]:
        """Evaluate standing for every run only where *covering* and what is
        being evaluated already does."""
        saved = self.covering
        self.covering = saved and covering
        try:
            yield
        finally:
            self.covering = saved

    @contextmanager
    def at_generation(self, generation: int) -> Generator[None]:
        """Read as generation *generation* (:attr:`born_at`)."""
        saved = self.generation
        self.generation = generation
        try:
            yield
        finally:
            self.generation = saved

    @contextmanager
    def nested(self) -> Generator[None]:
        """Evaluate inside one more map loop's body."""
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    @contextmanager
    def map_body(self, covering: bool, deferred_at: int | None) -> Generator[None]:
        """Evaluate a map loop's body: recording where it stores and what it
        forgets, standing for every run only where *covering*."""
        saved = self.stored, self.forgot, self.deferred_at
        self.stored, self.forgot, self.deferred_at = {}, Effects(), deferred_at
        try:
            with self.covers(covering):
                yield
        finally:
            self.stored, self.forgot, self.deferred_at = saved

    @contextmanager
    def at_heap(self, heap: dict[ListObject, Contents]) -> Generator[None]:
        """Evaluate against the lists as *heap* had them -- what something
        evaluated later saw when it ran -- keeping the lists it makes."""
        saved, self.heap = self.heap, dict(heap)
        try:
            yield
        finally:
            made = {o: fn for o, fn in self.heap.items() if o not in heap}
            self.heap = saved
            self.heap.update(made)


def is_formula(x: object) -> bool:
    return isinstance(x, (bool, Pred, Lit, Cmp, And, Or, Not, Implies, Iff, Select))


def as_formula(x: object) -> Formula:
    assert is_formula(x), f'not a truth value: {x}'
    return x  # type: ignore[return-value]


def _keep_int(x: IntTerm, name: Term) -> IntTerm:
    """What is known outright stays so; otherwise the element's name."""
    return x if isinstance(x, int) else name


def _keep(x: Formula, name: Formula) -> Formula:
    return x if isinstance(x, bool) else name

