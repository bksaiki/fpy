"""
Digit-bound inference by symbolic execution: what format inference reads.

A bound of an expression is the maximum, over every evaluation that stands for
runs of it, of the position asked about, under that evaluation's guard.  Only
the solver's refutations are relied on.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from ...ast.fpyast import Call, Expr, FuncDef
from .interpret import Guard, Heap, Interpreter, Site, View
from .solver import Fact, Formula, Term
from .system import IntTerm, Unsupported

__all__ = ['Bounds', 'DigitBoundAnalysis', 'DigitBoundInfer', 'DigitBoundParams', 'DigitBounds']

_BIG = 1 << 20
"""Past any digit position a format reaches: the top a search without a cap
closes in from."""


@dataclass(frozen=True)
class Bounds:
    """What digit-bound inference says of a value.  Turning these into a
    :class:`Format` is the format domain's business."""

    prec: int | float
    """significant digits, never more than *exp* and *mag* leave room for"""

    exp: int | float
    """position of the least significant digit"""

    mag: int | float
    """the value is below ``2 ** (mag + 1)``"""


type Run = tuple[list[object], Guard, Heap]
"""One run of a call: its arguments, guard and lists."""


@dataclass(frozen=True)
class DigitBoundParams:
    """A callee's parameters as a caller bound them: the caller's interpreter,
    and each run of the call in it, so a specialised copy of the callee
    continues the caller's system."""

    store: Interpreter
    runs: tuple[Run, ...] = field(compare=False)
    assume: frozenset[int] = frozenset()
    """What holds wherever the call runs (:meth:`DigitBoundAnalysis.assume_at`)."""

    @property
    def args(self) -> tuple[int, ...]:
        """What tells two calls' bindings apart."""
        return tuple(id(v) for args, _, _ in self.runs for v in args)


class _Queries:
    """The bounds an interpreter's system gives."""

    interpreter: Interpreter
    _cache: dict[Site, tuple[int, tuple[int | float, int | float, int | float]]]
    _named: dict[Formula, int]
    """A condition -> the literal stated equal to it."""
    _witness: dict[int, Term]

    def __init__(self, interpreter: Interpreter) -> None:
        self.interpreter = interpreter
        self._cache = {}
        self._named = {}
        self._witness = {}

    def _assuming(self, c: Formula) -> frozenset[int]:
        """The literals a query assumes to assume *c*."""
        if c is True:
            return frozenset()
        g = self._named.get(c)
        if g is None:
            g = self._named[c] = self.interpreter.sys.terms.literal()
            self.interpreter.sys.state(self.interpreter.sys.terms.iff(self.interpreter.sys.terms.lit(g), c))
        return frozenset({g})

    def _satisfiable(self, assuming: frozenset[int]) -> bool:
        key = min(assuming, default=0)
        w = self._witness.get(key)
        if w is None:
            w = self._witness[key] = self.interpreter.sys.fresh('witness')
            self.interpreter.sys.solver.assume(Fact(self.interpreter.sys.terms.eq(w, 0), guard=tuple(assuming)))
        return self.interpreter.sys.solver.reaches(w, 0, assuming)

    def maximum(self, obj: IntTerm, where: Formula, floor: float, ceil: float) -> int | float:
        """The greater of *floor* and the greatest value of *obj* where
        *where* holds, given that *obj* stays within *ceil* there: `-inf`
        where *where* cannot hold, `inf` where unbounded.

        First the cap: reached, that is the answer; refuted, the search has a
        top to close in from.  Then a value past *floor*; without a cap, a
        nearer top in growing steps, each answer's value moving the bottom
        up; then halving."""
        if floor >= ceil or where is False:
            return floor
        # the facts about every element, at the indices asked about by now
        self.interpreter.lists.saturate()
        assuming = self._assuming(where)
        if isinstance(obj, int):
            return floor if obj <= floor or not self._satisfiable(assuming) else obj
        solver = self.interpreter.sys.solver
        top = int(ceil) if not math.isinf(ceil) else _BIG
        if solver.reaches(obj, top, assuming):
            return ceil
        found = solver.find(obj, None if math.isinf(floor) else int(floor) + 1, assuming)
        if found is None:
            return floor
        if found >= top:
            return ceil
        lo = int(found)
        step, hi = 1, top
        while math.isinf(ceil) and lo + step < hi:
            found = solver.find(obj, lo + step, assuming)
            if found is None:
                hi = lo + step
            else:
                lo, step = max(lo + step, int(found) if not math.isinf(found) else lo + step), step * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if solver.reaches(obj, mid, assuming):
                lo = mid
            else:
                hi = mid
        return lo

    def bounds(self, node: Expr, view: View) -> tuple[int | float, int | float, int | float] | None:
        """`(prec, exp, mag)` of *node* over the values with digits it takes
        in any run; `None` where nothing is said of it: never evaluated, or in
        a statement that was abandoned."""
        at = self.interpreter.site(node, view)
        if at in self.interpreter.void or (isinstance(at, tuple) and at[0] in self.interpreter.void):
            return None
        insts = self.interpreter.inst.of.get(at)
        if not insts or all(r.msb is None for r, _ in insts):
            # never run; or an integer followed exactly on every run, whose
            # range format inference has
            return None
        hit = self._cache.get(at)
        if hit is not None and hit[0] == len(insts):
            return hit[1]
        nums = [(self.interpreter.sys.digits(r), guard) for r, guard in insts]
        known = self.interpreter.formats.get(at)
        top = math.inf if known is None or known.hi is None else known.hi
        low = math.inf if known is None or known.grid is None else -known.grid
        most = math.inf if known is None or known.prec is None else known.prec
        prec: int | float = -math.inf
        mag: int | float = -math.inf
        nexp: int | float = -math.inf
        for r, guard in nums:
            d = self.interpreter.sys.has_digits(r)
            if d is False:
                continue
            assert r.msb is not None and r.lsb is not None
            where = self.interpreter.sys.terms.and_(*guard, d)
            mag = self.maximum(r.msb, where, mag, top)
            if mag == -math.inf:
                continue
            nexp = self.maximum(-r.lsb, where, nexp, low)
            prec = self.maximum(r.msb - r.lsb + 1, where, prec, min(most, mag + nexp + 1))
        out = (max(prec, 0), -nexp, mag)
        self._cache[at] = (len(insts), out)
        return out

    def always_finite(self, node: Expr, view: View) -> bool:
        """Is *node* finite in every run of it?"""
        at = self.interpreter.site(node, view)
        insts = self.interpreter.inst.of.get(at)
        if at in self.interpreter.void or (isinstance(at, tuple) and at[0] in self.interpreter.void) or not insts:
            return False
        for r, guard in insts:
            fin = self.interpreter.sys.digits(r).fin
            if fin is True:
                continue
            if fin is False or self._satisfiable(self._assuming(self.interpreter.sys.terms.and_(*guard, self.interpreter.sys.terms.not_(fin)))):
                return False
        return True


class DigitBoundAnalysis:
    """What format inference reads of digit-bound inference."""

    func: FuncDef
    view: View
    params: DigitBoundParams | None
    error: str | None
    """Why there are no bounds: a rule missing where nothing could be said."""
    interpreter: Interpreter
    by_call: dict[Call, '_Called']
    _answers: dict[int, _Queries]
    """The queries of each interpreter it answers from, by id: this one, and
    those of calls analysed apart, all held by its root."""

    def __init__(self, func: FuncDef, view: View, params: DigitBoundParams | None = None) -> None:
        self.func = func
        self.view = view
        self.params = params
        self.error = None
        self._answers = {}
        self.interpreter = Interpreter() if params is None else params.store
        self.by_call = _Lazy(lambda: {call: _Called(self, sub, call, view) for call, sub in view.by_call.items()})
        try:
            if params is not None:
                self.resume(params)
            else:
                self.interpreter.run(func, func.env, self.interpreter.parameters(func, view), view)
        except Unsupported as why:
            self.error = str(why)

    def resume(self, params: DigitBoundParams) -> None:
        """The callee once more in the caller's system, as each run of the
        call: what it computes is related to what its caller did."""
        self.interpreter.resume(self.func, self.func.env, self.view, params.runs)

    def _ran(self, view: View) -> Interpreter:
        """The interpreter that ran *view*: this one, or one a callee was
        analysed apart in."""
        mine = self.interpreter.root.owner.get(id(view))
        return self.interpreter if mine is None else mine[0]

    def _owner(self, view: View) -> _Queries:
        """The queries of the interpreter that ran *view*."""
        interpreter = self._ran(view)
        q = self._answers.get(id(interpreter))
        if q is None:
            q = self._answers[id(interpreter)] = _Queries(interpreter)
        return q

    def bounds(self, e: Expr, view: View | None = None) -> Bounds | None:
        if self.error is not None:
            return None
        at = self.view if view is None else view
        q = self._owner(at)
        b = q.bounds(e, at)
        if b is None or all(math.isinf(v) for v in b):
            return None
        prec, exp, mag = b
        if mag == -math.inf:
            # never a value with digits: "always a zero" to format inference,
            # so said only where it is never an infinity or a NaN either
            return Bounds(0, 0, 0) if q.always_finite(e, at) else None
        return Bounds(min(prec, mag - exp + 1), exp, mag)

    def assume_at(self, e: Expr, view: View | None = None) -> frozenset[int]:
        """What holds wherever the call *e* runs, as a set to compare."""
        at = self.view if view is None else view
        interpreter = self._ran(at)
        runs = interpreter.inst.calls.get(interpreter.site(e, at), ())
        return frozenset(id(g) for _, guard, _ in runs for g in guard)


class _Lazy(dict):
    """A dict filled when first read: the calls are known once the interpreter has
    run."""

    def __init__(self, fill: Callable[[], dict]) -> None:
        super().__init__()
        self._fill: Callable[[], dict] | None = fill

    def _ready(self) -> '_Lazy':
        if self._fill is not None:
            fill, self._fill = self._fill, None
            self.update(fill())
        return self

    def __getitem__(self, k: object) -> object:
        return dict.__getitem__(self._ready(), k)

    def __contains__(self, k: object) -> bool:
        return dict.__contains__(self._ready(), k)

    def get(self, k: object, default: object = None) -> object:
        return dict.get(self._ready(), k, default)


class _Called:
    """A callee's analysis at one call site: the caller's, read at the
    callee's own sites."""

    res: DigitBoundAnalysis
    view: View
    by_call: dict[Call, '_Called']
    params: DigitBoundParams | None
    """What a specialised copy of the callee continues: `None` where some run
    was analysed apart, as the copy then is."""

    def __init__(self, res: DigitBoundAnalysis, view: View, call: Call, outer: View) -> None:
        self.res = res
        self.view = view
        self.by_call = _Lazy(lambda: {c: _Called(res, sub, c, view) for c, sub in view.by_call.items()})
        caller = res._ran(outer)
        if res._ran(view) is not caller:
            self.params = None
        else:
            self.params = DigitBoundParams(caller, tuple(caller.inst.calls.get(caller.site(call, outer), ())))

    def bounds(self, e: Expr) -> Bounds | None:
        return self.res.bounds(e, self.view)

    def assume_at(self, e: Expr) -> frozenset[int]:
        return self.res.assume_at(e, self.view)


type DigitBounds = DigitBoundAnalysis | _Called
"""Digit bounds of a function: on its own, or at a call site."""


class DigitBoundInfer:
    """Digit-bound inference by symbolic execution."""

    @staticmethod
    def analyze(func: FuncDef, view: View, params: DigitBoundParams | None = None) -> DigitBoundAnalysis:
        return DigitBoundAnalysis(func, view, params)

