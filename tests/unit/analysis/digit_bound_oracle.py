"""
A checker for digit-bound inference against runs, and the inputs it runs.

:func:`check` runs a program and holds what it computes against its analysis:
every value within the bound `DigitBoundAnalysis.bounds` gives its expression,
and every run a model of the system the analysis built.
"""

import ast as pyast
import math
import random
from collections.abc import Callable, Mapping
from enum import Enum, auto
from fractions import Fraction
from typing import Any, NamedTuple

import fpy2 as fp
from fpy2.analysis import FormatInfer, memo
from fpy2.analysis.digit_bound import DigitBoundAnalysis, DigitBounds, Z3Solver
from fpy2.analysis.digit_bound.solver import Formula, Status
from fpy2.analysis.digit_bound.system import Num, System
from fpy2.analysis.format_infer import AbstractFormat
from fpy2.ast.fpyast import Call, Expr, ForStmt, FuncDef, ListComp, WhileStmt
from fpy2.ast.visitor import DefaultVisitor
from fpy2.env import ForeignEnv
from fpy2.interpret import get_default_interpreter
from fpy2.interpret.byte import CTX_NAME, BytecodeCompiler
from fpy2.interpret.value import to_value
from fpy2.number import Context, Float
from fpy2.strategies import monomorphize
from fpy2.types import ListType, RealType, Type

L4 = ListType(RealType(fp.FP32), 4)


class Undecided(Z3Solver):
    """A backend that decides nothing."""

    def _check(self, into: object, literals: tuple[int, ...], bound: object = None) -> Status:
        return Status.UNKNOWN


class _Site(NamedTuple):
    """Where a hooked value came from: its expression, and the analysis
    naming it."""

    e: Expr
    db: DigitBounds


class _Hooked(BytecodeCompiler):
    """The compiler, with each call to an analyzed FPy function compiled the
    same way, so its values are seen too: against the callee's analysis
    *callees* names, else its caller's reading of it.  Every compiler of one
    run shares :attr:`hook_sites` and :attr:`sites`."""

    sites: list[_Site]
    _db: DigitBounds
    _callees: Mapping[str, DigitBounds]

    def __init__(
        self, func: FuncDef, env: ForeignEnv, hook: Callable[[int, Any], Any],
        db: DigitBounds, callees: Mapping[str, DigitBounds], parent: '_Hooked | None' = None,
    ) -> None:
        super().__init__(func, env, hook=hook)
        if parent is not None:
            self.hook_sites, self.sites = parent.hook_sites, parent.sites
        else:
            self.sites = []
        self._db = db
        self._callees = callees

    def _visit_expr(self, e: Expr, ctx: None) -> Any:
        out = super()._visit_expr(e, ctx)
        while len(self.sites) < len(self.hook_sites):
            # the sites a callee hooked are its own, already recorded
            self.sites.append(_Site(e, self._db))
        return out

    def _visit_call(self, e: Call, ctx: None) -> Any:
        if not isinstance(e.fn, fp.Function):
            return super()._visit_call(e, ctx)
        sub = self._callees.get(e.fn.name, self._db.by_call.get(e))
        if sub is None:
            return super()._visit_call(e, ctx)
        fn = e.fn
        assert self.hook is not None
        callee = _Hooked(fn.ast, fn.env, self.hook, sub, self._callees, parent=self).compile()
        interp = get_default_interpreter()
        name = str(self.gensym.fresh('__fpy_traced'))
        self.foreign_vals[name] = lambda c, *args: callee(*args, __ctx__=interp._func_ctx(fn.ast, c))
        attrs = self._location_to_attributes(e.loc)
        args = [self._visit_expr(arg, ctx) for arg in e.args]
        return pyast.Call(pyast.Name(name, pyast.Load(), **attrs),
                          [pyast.Name(CTX_NAME, pyast.Load(), **attrs), *args], [], **attrs)


class _InLoops(DefaultVisitor):
    """The expressions a loop may evaluate more than once."""

    out: set[Expr]
    _depth: int

    def __init__(self) -> None:
        self.out = set()
        self._depth = 0

    def _visit_expr(self, e: Expr, ctx: Any) -> None:
        if self._depth:
            self.out.add(e)
        super()._visit_expr(e, ctx)

    def _visit_for(self, stmt: ForStmt, ctx: Any) -> None:
        self._visit_expr(stmt.iterable, ctx)
        self._depth += 1
        self._visit_block(stmt.body, ctx)
        self._depth -= 1

    def _visit_while(self, stmt: WhileStmt, ctx: Any) -> None:
        self._depth += 1
        super()._visit_while(stmt, ctx)
        self._depth -= 1

    def _visit_list_comp(self, e: ListComp, ctx: Any) -> None:
        self._depth += 1
        super()._visit_list_comp(e, ctx)
        self._depth -= 1


def _finite(v: Any) -> Float | None:
    """*v* as a finite `Float`, where it is a finite dyadic number."""
    if isinstance(v, Fraction) and v.denominator & (v.denominator - 1) == 0:
        v = Float.from_rational(v)
    return v if isinstance(v, Float) and v.is_finite() else None


def _leaves(v: Any) -> list[Any]:
    """The innermost elements of *v*; a scalar alone; none for a tuple."""
    if isinstance(v, list):
        return [x for e in v for x in _leaves(e)]
    return [] if isinstance(v, tuple) else [v]


def _digits(v: Float) -> tuple[int, int]:
    """`(E, G)`: the leading digit, and the last."""
    return v.e, v.exp + (v.c & -v.c).bit_length() - 1


_UNSIZED = 3
"""The length :func:`_inputs` gives a list of unknown length, besides empty."""


class _Pick(Enum):
    """Which value of its format an input takes."""

    BIG = auto()
    TINY = auto()
    ZERO = auto()
    INF = auto()
    NAN = auto()


def _inputs(arg_types: list[Type]) -> list[list[Any]]:
    """Each list with one element at its format's largest magnitude and the
    rest at its smallest, the reverse, and one zero, infinity or NaN -- where
    its format has one -- among the largest, at every position, and the first
    negated; each argument infinite or NaN with the rest at their largest; then
    a few random draws."""
    def scalar(t: RealType, pick: _Pick) -> Float:
        af = AbstractFormat.from_format(t.fmt.format() if isinstance(t.fmt, Context) else t.fmt)
        match pick:
            case _Pick.BIG:
                return t.fmt.maxval()
            case _Pick.TINY:
                return t.fmt.minval()
            case _Pick.INF if af.has_pos_inf:
                return Float(isinf=True)
            case _Pick.NAN if af.has_nan:
                return Float(isnan=True)
            case _Pick.INF | _Pick.NAN:
                return t.fmt.maxval()
            case _Pick.ZERO:
                return Float.zero()
            case _:
                raise RuntimeError(f'unreachable: {pick}')

    def length(t: ListType) -> int:
        return _UNSIZED if t.length is None else t.length

    def fill(t: Type, leaf: Callable[[RealType, int], Float], k: int = 0) -> Any:
        """A value of *t*, element `k` of each innermost list `leaf(elt, k)`."""
        if isinstance(t, ListType):
            return [fill(t.elt, leaf, i) for i in range(length(t))]
        assert isinstance(t, RealType)
        return leaf(t, k)

    def neg(v: Any) -> Any:
        return [neg(x) for x in v] if isinstance(v, list) else -v

    def width(t: Type) -> int:
        if not isinstance(t, ListType):
            return 1
        return width(t.elt) if isinstance(t.elt, ListType) else length(t)

    def at(p: int, here: _Pick, rest: _Pick) -> Callable[[RealType, int], Float]:
        return lambda e, i: scalar(e, here if i == p else rest)

    runs = []
    for p in range(max(map(width, arg_types), default=1)):
        for here, rest in ((_Pick.BIG, _Pick.TINY), (_Pick.TINY, _Pick.BIG), (_Pick.ZERO, _Pick.BIG),
                           (_Pick.INF, _Pick.BIG), (_Pick.NAN, _Pick.BIG)):
            runs.append([fill(t, at(p, here, rest)) if isinstance(t, ListType) else scalar(t, here)
                         for t in arg_types])
    runs.append([neg(a) for a in runs[0]])
    if any(isinstance(t, ListType) and t.length is None for t in arg_types):
        runs.append([[] if isinstance(t, ListType) and t.length is None else a
                     for t, a in zip(arg_types, runs[0], strict=True)])
    for j in range(len(arg_types) if len(arg_types) > 1 else 0):
        for pick in (_Pick.INF, _Pick.NAN):
            # every element of argument `j`
            runs.append([fill(t, at(-1, pick, pick if a == j else _Pick.BIG)) for a, t in enumerate(arg_types)])
    rng = random.Random(0)

    def draw(t: RealType, _: int) -> Float:
        top = t.fmt.to_ordinal(t.fmt.maxval())
        return t.fmt.from_ordinal(rng.randint(-top, top))

    for _ in range(4):
        runs.append([fill(t, draw) for t in arg_types])
    return runs


# -- the bounds against runs ----------------------------------------------

type Arg = float | int | Fraction | list[Arg]
"""An input as a test writes it."""


def _arg(a: Arg) -> Any:
    """*a* as an interpreter value: exactly, where it is finite."""
    if isinstance(a, list):
        return [_arg(x) for x in a]
    if isinstance(a, float) and not math.isfinite(a):
        return Float.from_float(a)
    return Float.from_rational(Fraction(a))


def check(
    fn: fp.Function, arg_types: list[Type], runs: list[list[Arg]] | None = None, *, analyses: int = 2,
    callees: Mapping[str, DigitBounds] | None = None,
) -> list[str]:
    """Every way a run of *fn* contradicts its analysis: a value outside the
    bound its expression has -- at its call site for a callee's, or in the
    callee's own analysis where *callees* names one -- or a run that is not a
    model of the system.  Runs *runs*, else adversarial inputs.  The function
    is analyzed *analyses* times in one process and the last is checked, as a
    compiler does, to expose caches keyed by the `id` of a freed object."""
    mono = monomorphize(fn, args=arg_types)
    ast = mono.ast
    with memo.disabled():
        for _ in range(analyses):
            info = FormatInfer.analyze(ast, use_digit_bounds=True)
    db = info.digit_bound
    if db is None:
        return []
    assert isinstance(db, DigitBoundAnalysis)
    # hook index -> [greatest first digit, least last digit, most digits]
    seen: dict[int, list[int]] = {}
    now: dict[int, list[Any]] = {}

    def observe(i: int, v: Any) -> Any:
        now.setdefault(i, []).append(v)
        for x in map(_finite, _leaves(v)):
            if x is not None and x.is_nonzero():
                e, g = _digits(x)
                s = seen.setdefault(i, [e, g, e - g + 1])
                s[:] = max(s[0], e), min(s[1], g), max(s[2], e - g + 1)
        return v

    compiler = _Hooked(ast, mono.env, observe, db, callees or {})
    run = compiler.compile()
    ctx = get_default_interpreter()._func_ctx(ast, fp.REAL)
    args = [[_arg(a) for a in r] for r in runs] if runs is not None else _inputs(arg_types)
    finished: list[dict[Expr, Float]] = []
    for r in args:
        now.clear()
        try:
            run(*[to_value(a) for a in r], __ctx__=ctx)
        except Exception:  # noqa: BLE001, S112 -- what it computed before stopping still counts
            continue
        # each value of the function's own that the run took once
        finished.append({compiler.sites[i].e: vs[0] for i, vs in now.items()
                         if len(vs) == 1 and isinstance(vs[0], Float) and compiler.sites[i].db is db})

    bad = []
    for i, (e, g, p) in seen.items():
        site = compiler.sites[i]
        b = site.db.bounds(site.e)
        if b is not None and (p > b.prec or g < b.exp or e > b.mag):
            bad.append(f'{site.e.format()}: {p} digits from {g} to {e}, bound {b}')
    if db.error is None:
        bad += _not_models(db, ast, finished)
    return list(dict.fromkeys(bad))


def _is(system: System, r: Num, x: Float) -> Formula:
    """The abstract number *r* is the value *x*."""
    if r.val is not None:
        # an integer followed exactly: its term is its value
        if x.is_finite() and x.as_rational().denominator == 1:
            return system.terms.eq(r.val, int(x.as_rational()))
        return True
    if x.isnan:
        return r.nan
    sign: Formula = True if r.neg is None else r.neg if x.s else system.terms.not_(r.neg)
    if x.isinf:
        return system.terms.and_(system.is_inf(r), sign)
    assert r.z is not None and r.msb is not None and r.lsb is not None
    if x.is_zero():
        return system.terms.and_(r.fin, r.z)
    e, g = _digits(x)
    return system.terms.and_(r.fin, system.terms.not_(r.z), system.terms.not_(r.nan),
                             system.terms.eq(r.msb, e), system.terms.eq(r.lsb, g), sign)


def _not_models(db: DigitBoundAnalysis, ast: FuncDef, finished: list[dict[Expr, Float]]) -> list[str]:
    """The runs, as the values each took once, that are not models of *db*'s
    system: each expression is claimed to have, in one of its instances, the
    value it took.  Two values taken for one, or a value made under the wrong
    condition, make the claims unsatisfiable on a run where they differ,
    whether or not a bound breaks."""
    interpreter = db.interpreter
    system = interpreter.sys
    in_loops = _InLoops()
    in_loops._visit_function(ast, None)

    def holds(claim: Formula) -> bool:
        g = system.terms.literal()
        system.solver.assume(system.terms.implies(system.terms.lit(g), claim))
        return claim is not False and system.solver.satisfiable(frozenset({g}))

    bad = []
    for values in finished:
        # one evaluation of a loop's body stands for each iteration, so the
        # values a loop's expressions took are claimed one at a time: two
        # may come from different iterations
        outside: list[Formula] = []
        inside: list[Formula] = []
        for node, x in values.items():
            insts = interpreter.inst.of.get(node)
            if insts:
                c = system.terms.or_(*(system.terms.and_(*guard, _is(system, system.digits(r), x))
                                       for r, guard in insts))
                (inside if node in in_loops.out else outside).append(c)
        base = system.terms.and_(*outside)
        if not all(holds(system.terms.and_(base, c)) for c in inside or [True]):
            bad.append('not a model: ' + str({n.format()[:40]: str(v) for n, v in list(values.items())[:6]}))
    return bad
