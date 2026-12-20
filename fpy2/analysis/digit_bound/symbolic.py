"""
Digit-bound inference by symbolic execution: what format inference reads.

A bound of an expression is the maximum, over every evaluation that stands for
runs of it, of the position asked about, under that evaluation's guard.  Only
the solver's refutations are relied on.
"""

import math
from dataclasses import dataclass, field
from functools import cached_property

from ...ast.fpyast import Call, Expr, FuncDef
from .interpret import Guard, Heap, Interpreter, Site, View
from .solver import Formula
from .system import IntTerm, System, Unsupported

__all__ = ['Bounds', 'DigitBoundAnalysis', 'DigitBoundInfer', 'DigitBoundParams', 'DigitBounds']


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

    interpreter: Interpreter
    runs: tuple[Run, ...] = field(compare=False)
    assume: frozenset[int] = frozenset()
    """What holds wherever the call runs (:meth:`DigitBoundAnalysis.assume_at`)."""

    @property
    def args(self) -> tuple[tuple[int, ...], ...]:
        """What tells two calls' bindings apart: the arguments of its runs."""
        return tuple(dict.fromkeys(tuple(id(v) for v in args) for args, _, _ in self.runs))


class _Queries:
    """The bounds an interpreter's system gives."""

    interpreter: Interpreter
    sys: System
    _cache: dict[Site, tuple[int, tuple[int | float, int | float, int | float]]]
    _named: dict[Formula, int]
    """A condition -> the literal stated equal to it."""

    def __init__(self, interpreter: Interpreter) -> None:
        self.interpreter = interpreter
        self.sys = interpreter.sys
        self._cache = {}
        self._named = {}

    def _assuming(self, c: Formula) -> frozenset[int]:
        """The literals a query assumes to assume *c*."""
        if c is True:
            return frozenset()
        g = self._named.get(c)
        if g is None:
            g = self._named[c] = self.sys.terms.literal()
            self.sys.state(self.sys.terms.iff(self.sys.terms.lit(g), c))
        return frozenset({g})

    def maximum(self, obj: IntTerm, where: Formula, floor: float, ceil: float) -> int | float:
        """The greater of *floor* and the greatest value of *obj* where
        *where* holds, given that *obj* stays within *ceil* there: `-inf`
        where *where* cannot hold, `inf` where unbounded."""
        if floor >= ceil or where is False:
            return floor
        # the facts about every element, at the indices asked about by now
        self.interpreter.elements.saturate()
        assuming = self._assuming(where)
        if isinstance(obj, int):
            return floor if obj <= floor or not self.sys.solver.satisfiable(assuming) else obj
        return self.sys.solver.maximize(obj, assuming, floor, ceil)

    def _runs(self, node: Expr, view: View) -> list | None:
        """The evaluations of *node* that stand for its runs; `None` where
        nothing is said of it: never evaluated, or in a statement that was
        abandoned."""
        at = self.interpreter.site(node, view)
        if at in self.interpreter.void or (isinstance(at, tuple) and at[0] in self.interpreter.void):
            return None
        return self.interpreter.inst.of.get(at) or None

    def bounds(self, node: Expr, view: View) -> tuple[int | float, int | float, int | float] | None:
        """`(prec, exp, mag)` of *node* over the values with digits it takes
        in any run; `None` where nothing is said of it."""
        insts = self._runs(node, view)
        if insts is None or all(r.msb is None for r, _ in insts):
            # an integer followed exactly on every run, whose range format
            # inference has
            return None
        at = self.interpreter.site(node, view)
        hit = self._cache.get(at)
        if hit is not None and hit[0] == len(insts):
            return hit[1]
        known = self.interpreter.formats.get(at)
        top = math.inf if known is None or known.hi is None else known.hi
        low = math.inf if known is None or known.grid is None else -known.grid
        most = math.inf if known is None or known.prec is None else known.prec
        prec: int | float = -math.inf
        mag: int | float = -math.inf
        nexp: int | float = -math.inf
        for r, guard in [(self.sys.digits(r), guard) for r, guard in insts]:
            d = self.sys.has_digits(r)
            if d is False:
                continue
            assert r.msb is not None and r.lsb is not None
            where = self.sys.terms.and_(*guard, d)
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
        insts = self._runs(node, view)
        if insts is None:
            return False
        for r, guard in insts:
            fin = self.sys.digits(r).fin
            if fin is True:
                continue
            if fin is False or self.sys.solver.satisfiable(
                    self._assuming(self.sys.terms.and_(*guard, self.sys.terms.not_(fin)))):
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
    _answers: dict[int, _Queries]
    """The queries of each interpreter it answers from, by id: this one, and
    those of calls analysed apart, all held by its root."""

    def __init__(self, func: FuncDef, view: View, params: DigitBoundParams | None = None) -> None:
        self.func = func
        self.view = view
        self.params = params
        self.error = None
        self._answers = {}
        self.interpreter = Interpreter() if params is None else params.interpreter
        try:
            if params is not None:
                # the callee once more in the caller's system, as each run of
                # the call: what it computes is related to what its caller did
                self.interpreter.resume(func, func.env, view, params.runs)
            else:
                self.interpreter.run(func, func.env, self.interpreter.parameters(func, view), view)
        except Unsupported as why:
            self.error = str(why)

    @cached_property
    def by_call(self) -> dict[Call, '_Called']:
        return {call: _Called(self, sub, call, self.view) for call, sub in self.view.by_call.items()}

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


class _Called:
    """A callee's analysis at one call site: the caller's, read at the
    callee's own sites."""

    res: DigitBoundAnalysis
    view: View
    params: DigitBoundParams | None
    """What a specialised copy of the callee continues: `None` where some run
    was analysed apart, as the copy then is."""

    def __init__(self, res: DigitBoundAnalysis, view: View, call: Call, outer: View) -> None:
        self.res = res
        self.view = view
        caller = res._ran(outer)
        if res._ran(view) is not caller:
            self.params = None
        else:
            self.params = DigitBoundParams(caller, tuple(caller.inst.calls.get(caller.site(call, outer), ())))

    @cached_property
    def by_call(self) -> dict[Call, '_Called']:
        return {c: _Called(self.res, sub, c, self.view) for c, sub in self.view.by_call.items()}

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
