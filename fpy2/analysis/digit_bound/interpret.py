"""
An interpreter over abstract values: statements, expressions, loops and
calls.

One pass over the program, as the interpreter would run it.  What depends on
the run is a condition on the guard: a branch evaluates both arms, each under
its test, and joins the names; `return` clears the frame's "not yet returned"
condition, and every statement after it runs where that still holds.

A loop is unrolled, up to a budget; past it, or with a trip count that is not
known, it is the *loop rule*: the body once from a state nothing is known of.
A statement with something in it there is no rule for is *abandoned*: what
it may have changed becomes unknown, and nothing is said of the expressions
in it.

A list is a value nothing is known of (`ANY`): reading one gives a value with
format inference's facts, and storing into one changes nothing followed.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction
from typing import Any, Protocol

from ...ast.accessors import subexprs
from ...ast.fpyast import *
from ...env import ForeignEnv
from ...function import Function
from ...interpret import byte
from ...interpret.value import unwrap_foreign
from ...number import Context, Float, RealFloat
from ...types import BoolType, ListType, RealType, TupleType, Type
from ..context_use import ContextUseAnalysis, PartialContext
from ..format_infer.analysis import FormatBound, TupleFormat, to_abstract
from ..format_infer.format import AbstractFormat
from ..type_infer import TypeAnalysis
from . import solver as sv
from .arith import Arith
from .arith import Remainder as RemainderKind
from .rounding import Case, Fmt, Outcome, Rounder, ToInteger
from .solver import Formula
from .system import ANY, UNSET, IntTerm, Num, System, Unknown, Unsupported, value

__all__ = ['Interpreter', 'Range', 'Value', 'View']


ROUNDED = tuple(
    t for table in (byte._NULLARY_TABLE, byte._UNARY_TABLE, byte._BINARY_TABLE, byte._TERNARY_TABLE)
    for t in table
    if t not in (Fst, Snd, Enumerate, Sum, Dim, Size, IsFinite, IsInf, IsNan, IsNormal, Signbit)
)
"""The operations the interpreter applies under the context: its own tables,
less those that take the context and do not round."""

UNKNOWN_CONTEXT = Fmt(('unknown',), None, None, (None, None), True, False, {}, (False, False))
"""A context nothing is known of: a value rounded under it is some number."""


class View(Protocol):
    """What the interpreter reads of format inference: its first pass, which reads
    nothing from here."""

    type_info: TypeAnalysis
    ctx_use: ContextUseAnalysis
    by_expr: dict
    by_def: dict
    by_call: dict
    scopes: dict

    def int_range(self, loc: Expr) -> tuple[int, int] | None: ...
    def logb_range(self, loc: Expr) -> tuple[int | None, int | None]: ...
    def has_non_finite(self, loc: Expr) -> bool: ...
    def rounds_exactly(self, e: Expr) -> bool: ...
    def view_of_call(self, e: Call) -> 'View | None': ...


@dataclass(frozen=True)
class Range:
    """A `range` being iterated: *n* elements, element `p` made by *at*."""

    n: IntTerm
    at: Callable[[IntTerm], Num]


type Value = Num | Formula | tuple['Value', ...] | Unknown | Range


class Exit(Enum):
    """A frame's own entries among its names."""

    GO = auto()
    """Where it has not returned yet."""
    RET = auto()
    """What it returned."""


type Env = dict[NamedId | Exit, object]
type Site = Expr | tuple[int, Expr]
type Guard = list[Formula]


@dataclass
class Frame:
    """A call being evaluated: its function, format inference's view of it,
    the contexts around the statement being evaluated, how each `with`
    resolves, and how deep in calls it is."""

    fn: FuncDef
    env: ForeignEnv
    view: View
    ctxs: list[Fmt | None]
    scopes: dict
    depth: int

    def copy(self) -> 'Frame':
        return Frame(self.fn, self.env, self.view, list(self.ctxs), self.scopes, self.depth)


@dataclass
class _Known:
    """What format inference has of every value an expression takes."""

    lo: int | None
    hi: int | None
    grid: int | None
    prec: int | None
    rng: tuple[int, int] | None
    finite: bool


@dataclass
class Instances:
    """Every evaluation that stands for runs of an expression, and of a call."""

    of: dict[Site, list[tuple[Num, Guard]]] = field(default_factory=dict)
    calls: dict[Site, list[tuple[list[object], Guard]]] = field(default_factory=dict)


class Interpreter:
    """One function, and what it calls, evaluated in one system."""

    UNROLL = 64
    """A loop is unrolled up to this many iterations ..."""
    BUDGET = 1500
    """... and until it has stated this many facts; the rest is the loop rule."""
    CALL_DEPTH = 3
    """A call deeper than this is analysed apart, in a system of its own."""

    sys: System
    arith: Arith
    rounder: Rounder
    inst: Instances
    made: list[tuple[dict, Site]]
    """What was recorded, in order, to take back."""
    void: set[object]
    """Sites, and callee views (by id), of which nothing is said."""
    voided: list[View]
    """The views voided, kept so their ids stay theirs."""
    skipped: list[tuple[Stmt, str]]
    """Statements abandoned, and why."""
    formats: dict[Site, _Known]
    exacts: dict[Site, bool]
    top: View | None
    root: 'Interpreter'
    owner: dict[int, tuple['Interpreter', View]]
    """In the root: a callee's view (by id) -> the interpreter that ran it."""
    apart_from: list['Interpreter']
    """In the root: the interpreters of calls analysed apart."""
    lifted: dict[int, tuple[object, object]]
    """A host value (by id) -> the value it was lifted to, once per interpreter."""
    _loose: set[IntTerm]
    """Values made from nothing: format inference's facts go on them where read."""

    def __init__(self, root: 'Interpreter | None' = None) -> None:
        self.sys = System()
        self.arith = Arith(self.sys)
        self.rounder = Rounder(self.arith)
        self.inst = Instances()
        self.made = []
        self.void = set()
        self.voided = []
        self.skipped = []
        self.formats = {}
        self.exacts = {}
        self.top = None
        self.root = self if root is None else root
        self.owner = {}
        self.apart_from = []
        self.lifted = {}
        self._loose = set()

    # -- calls -------------------------------------------------------------

    def run(self, fn: FuncDef, env: ForeignEnv, args: list[object], view: View, depth: int = 0) -> object:
        """*fn* on the abstract values *args*; *view* is its format analysis."""
        names: Env = {a.name: v for a, v in zip(fn.args, args, strict=True) if isinstance(a.name, NamedId)}
        names[Exit.GO], names[Exit.RET] = True, None
        scopes = {sc.site: view.scopes.get(sc, sc.ctx) for sc in view.ctx_use.scopes}
        frame = Frame(fn, env, view, [self.context(scopes.get(fn, fn.ctx))], scopes, depth)
        if self.top is None:
            self.top = view
        self.root.owner[id(view)] = (self, view)
        self.block(fn.body, names, frame)
        ret = names[Exit.RET]
        return ANY if ret is None else ret

    def parameters(self, fn: FuncDef, view: View) -> list[object]:
        """Any values of the formats and types format inference has for
        *fn*'s parameters."""
        du, out = view.type_info.def_use, []
        for arg in fn.args:
            if isinstance(arg.name, NamedId):
                d = du.find_def_from_site(arg.name, arg)
                out.append(self.parameter(view.by_def.get(d), view.type_info.by_def.get(d)))
            else:
                out.append(ANY)
        return out

    def parameter(self, fmt: FormatBound | None, t: Type | None) -> object:
        match t:
            case ListType():
                return ANY
            case TupleType():
                elts = fmt.elts if isinstance(fmt, TupleFormat) else (None,) * len(t.elts)
                return tuple(self.parameter(f, x) for f, x in zip(elts, t.elts, strict=True))
            case BoolType():
                return self.sys.flag()
            case _:
                return self.input(to_abstract(fmt) if fmt is not None else None)

    def input(self, af: AbstractFormat | None) -> Num:
        """Some value of the abstract format *af*."""
        if af is None:
            return self.sys.num('in')
        inf = af.has_pos_inf or af.has_neg_inf
        if af.exp >= 0 and not inf and not af.has_nan:
            # only integers: followed exactly, its digits where the format's are
            x = self.sys.integer(self.sys.fresh('in'))
            assert x.val is not None
            for b, above in ((af.pos_bound, False), (af.neg_bound, True)):
                if not isinstance(b, float):
                    k = int(Fraction(b.as_rational()))
                    self.sys.hold(self.sys.terms.ge(x.val, k) if above else self.sys.terms.le(x.val, k))
            self.sys.digits(x)
        else:
            x = self.sys.num('in', fin=None if af.has_nan or inf else True, nan=None if af.has_nan else False)
        assert x.msb is not None and x.lsb is not None
        if af.has_nan and not inf:
            # no infinity: not finite only as a NaN
            self.sys.hold(self.sys.terms.or_(x.fin, x.nan))
        tops = [b.e for b in (af.pos_bound, af.neg_bound) if not isinstance(b, float) and not b.is_zero()]
        bounded = not any(isinstance(b, float) and math.isinf(b) for b in (af.pos_bound, af.neg_bound))
        facts = [self.sys.terms.le(x.msb, max(tops))] if bounded and tops else []
        if bounded and not tops:
            assert x.z is not None
            self.sys.hold(self.sys.terms.implies(x.fin, x.z))
        if not math.isinf(af.exp):
            facts += [self.sys.terms.ge(x.lsb, int(af.exp)), self.sys.terms.ge(x.msb, int(af.exp))]
        if not math.isinf(af.prec):
            facts.append(self.sys.terms.le(x.msb - x.lsb + 1, int(af.prec)))
        self.sys.hold(self.sys.terms.implies(self.sys.has_digits(x), self.sys.terms.and_(*facts)))
        return x

    def apart(self, fn: FuncDef, env: ForeignEnv, sub: View) -> None:
        """Analyse a callee on its own, in a system of its own: its arguments
        any values of their formats, nothing it computes related to its
        caller.  What its expressions are asked is asked of that interpreter."""
        root = self.root
        child = Interpreter(root)
        child.run(fn, env, child.parameters(fn, sub), sub)
        root.apart_from.append(child)
        root.skipped.extend(child.skipped)

    def context(self, c: object) -> Fmt | None:
        if c is None or isinstance(c, Context):
            return self.rounder.fmt(c)
        return UNKNOWN_CONTEXT

    def rounded(self, x: Num, fmt: Fmt | None) -> Num:
        if fmt is UNKNOWN_CONTEXT:
            return self.loosen(self.sys.num('unk'))
        return self.rounder.rounded(x, fmt)

    # -- statements --------------------------------------------------------

    def block(self, block: StmtBlock, env: Env, frame: Frame) -> None:
        for s in block.stmts:
            go = _formula(env[Exit.GO])
            if go is False:
                return
            if go is True:
                self.attempt(s, env, frame)
            else:
                # where it has not returned
                child = dict(env)
                with self.sys.under(go):
                    self.attempt(s, child, frame)
                self.join(go, child, env, env)

    def join(self, c: Formula, a: Env, b: Env, out: Env) -> None:
        """Into *out*: the names of *a* where *c* holds, of *b* elsewhere."""
        for k in a.keys() | b.keys():
            if k not in a or k not in b:
                # bound on one side: read only there
                out[k] = a[k] if k in a else b[k]
                continue
            x, y = a[k], b[k]
            if x is y:
                out[k] = x
            elif k is Exit.GO:
                out[k] = self.sys.terms.select(c, _formula(x), _formula(y))
            else:
                out[k] = self.merge(c, x, y)

    def attempt(self, s: Stmt, env: Env, frame: Frame) -> None:
        """Statement *s*; or, where there is no rule for something in it,
        whatever it may have changed made unknown."""
        mark, depth, go, ret = len(self.made), len(self.sys.guard), env[Exit.GO], env[Exit.RET]
        try:
            self.stmt(s, env, frame)
        except Unsupported as ex:
            self.skipped.append((s, str(ex)))
            self.undo(mark)
            self.sys.cut(depth)
            for name in _assigned([s]):
                env[name] = ANY
            self.void_stmt(s, frame.view)
            env[Exit.GO], env[Exit.RET] = go, ret
            if _returns([s]):
                # it may have returned, anything
                env[Exit.GO], env[Exit.RET] = self.sys.terms.and_(_formula(go), self.sys.flag()), ANY

    def undo(self, mark: int) -> None:
        """Take back what was recorded since *mark*: one run of an expression
        does not speak for the others."""
        for table, site in reversed(self.made[mark:]):
            table[site].pop()
        del self.made[mark:]

    def void_stmt(self, s: Stmt, view: View) -> None:
        """Nothing is said of the expressions in *s*, nor of those in what it
        calls."""
        todo: list[Stmt | Expr] = [s]
        while todo:
            x = todo.pop()
            if isinstance(x, Expr):
                self.void.add(self.site(x, view))
                if isinstance(x, Call) and isinstance(x.fn, Function):
                    self.void_call(view.view_of_call(x), x.fn.ast)
            else:
                todo.extend(st for b in _blocks(x) for st in b.stmts)
            todo.extend(e for _, _, e in subexprs(x))

    def void_call(self, sub: View | None, fn: FuncDef) -> None:
        if sub is None or id(sub) in self.void:
            return
        self.void.add(id(sub))
        self.voided.append(sub)
        todo: list[Stmt | Expr] = list(fn.body.stmts)
        while todo:
            x = todo.pop()
            if isinstance(x, Call) and isinstance(x.fn, Function):
                self.void_call(sub.view_of_call(x), x.fn.ast)
            if not isinstance(x, Expr):
                todo.extend(y for b in _blocks(x) for y in b.stmts)
            todo.extend(e for _, _, e in subexprs(x))

    def bind(self, target: Id | TupleBinding, v: object, env: Env) -> None:
        match target:
            case TupleBinding():
                vs = (v,) * len(target.elts) if isinstance(v, Unknown) else v
                if not isinstance(vs, tuple):
                    raise Unsupported('a tuple binding of a value that is not a tuple')
                for t, x in zip(target.elts, vs, strict=True):
                    self.bind(t, x, env)
            case NamedId():
                env[target] = v
            case UnderscoreId():
                pass
            case _:
                raise RuntimeError(f'unreachable: {target}')

    def stmt(self, s: Stmt, env: Env, frame: Frame) -> None:

        def ev(e: Expr) -> object:
            return self.expr(e, env, frame)

        match s:
            case Assign():
                self.bind(s.target, ev(s.expr), env)
            case IndexedAssign():
                # into a list nothing is followed of: nothing changes
                self.lookup(s.var, env, frame)
                for ix in s.indices:
                    ev(ix)
                ev(s.expr)
            case ForStmt():
                self.for_loop(s, ev(s.iterable), env, frame)
            case WhileStmt():
                self.while_loop(s, env, frame)
            case If1Stmt():
                self.branch(self.cond(ev(s.cond)), s.body, None, env, frame)
            case IfStmt():
                self.branch(self.cond(ev(s.cond)), s.ift, s.iff, env, frame)
            case ContextStmt():
                frame.ctxs.append(self.with_context(s, env, frame))
                try:
                    self.block(s.body, env, frame)
                finally:
                    frame.ctxs.pop()
            case AssertStmt():
                self.sys.assume(self.cond(ev(s.test)))
            case PassStmt():
                pass
            case ReturnStmt():
                env[Exit.RET], env[Exit.GO] = ev(s.expr), False
            case EffectStmt():
                ev(s.expr)
            case _:
                raise Unsupported(type(s).__name__)

    def cond(self, c: object) -> Formula:
        if isinstance(c, Unknown):
            return self.sys.flag()
        if not _is_formula(c):
            raise Unsupported('a condition that is not a truth value')
        return _formula(c)

    def branch(self, c: Formula, ift: StmtBlock, iff: StmtBlock | None, env: Env, frame: Frame) -> None:
        """Both arms, each under its test, then the names of whichever ran."""
        known = self.sys.truth(c)
        if known is not None:
            arm = ift if known else iff
            if arm is not None:
                self.block(arm, env, frame)
            return
        a, b = dict(env), dict(env)
        with self.sys.under(c):
            self.block(ift, a, frame)
        if iff is not None:
            with self.sys.under(self.sys.terms.not_(c)):
                self.block(iff, b, frame)
        self.join(c, a, b, env)

    def with_context(self, s: ContextStmt, env: Env, frame: Frame) -> Fmt | None:
        """The context of *s*, as context-use analysis resolved it."""
        c = frame.scopes.get(s)
        if not (isinstance(c, PartialContext) and c.args):
            return self.context(c)
        # built at run time: at a position the program computes
        args = [_host(a) for a in c.args[1:]]
        kwargs = {k: _host(v) for k, v in c.kwargs}
        if any(isinstance(a, Expr) for a in [*args, *kwargs.values()]):
            return UNKNOWN_CONTEXT
        build: Callable[..., Context] = c.cls
        try:
            asked = build(0, *args, **kwargs)
        except Exception:  # noqa: BLE001 -- a context the analysis cannot build: some context
            return UNKNOWN_CONTEXT
        fmt, pos = self.rounder.fmt(asked), c.args[0]
        if fmt is None or fmt.least != 1 or fmt.prec is not None or fmt.top != (None, None):
            # not a grid that moves with its first argument
            return UNKNOWN_CONTEXT
        if isinstance(pos, Expr):
            # a context's arguments are evaluated exactly
            frame.ctxs.append(None)
            try:
                p = self.expr(pos, env, frame)
            finally:
                frame.ctxs.pop()
        else:
            p = self.lift(_host(pos))
        # building the context needs its position finite, and an integer
        if not isinstance(p, Num) or p.val is None:
            if isinstance(p, Num):
                self.sys.assume(p.fin)
            return self.rounder.fmt_at(asked, self.sys.fresh('pos') + 1)
        assert p.lim is not None
        self.sys.assume(self.sys.terms.and_(*p.lim))
        return self.rounder.fmt_at(asked, value(p.val + 1))

    # -- loops -------------------------------------------------------------

    def for_loop(self, s: ForStmt, src: object, env: Env, frame: Frame) -> None:
        if not isinstance(src, Range):
            self.loop_rule(s, env, frame, src)
            return
        n = src.n
        if isinstance(n, int) and n == 0:
            return
        if not isinstance(n, int) or n > self.UNROLL:
            self.loop_rule(s, env, frame, src)
            return
        start = self.sys.stated
        for p in range(n):
            if env[Exit.GO] is False:
                break
            if self.sys.stated - start > self.BUDGET:
                # too much to carry: the rest as one
                self.loop_rule(s, env, frame, src)
                return
            self.bind(s.target, src.at(p), env)
            self.block(s.body, env, frame)

    def while_loop(self, s: WhileStmt, env: Env, frame: Frame) -> None:
        for _ in range(self.UNROLL):
            if env[Exit.GO] is not True:
                break
            c = self.sys.truth(self.cond(self.expr(s.cond, env, frame)))
            if c is False:
                return
            if c is None:
                break
            self.block(s.body, env, frame)
        self.loop_rule(s, env, frame)

    def loop_rule(self, s: ForStmt | WhileStmt, env: Env, frame: Frame, src: object = None) -> None:
        """A loop taken a number of times that is not known: its body once,
        from a state nothing is known of but what format inference has at
        each read, then such a state again."""
        names = _assigned([s])
        for name in names:
            env[name] = ANY
        child, depth = dict(env), len(self.sys.guard)
        try:
            if isinstance(s, ForStmt):
                if isinstance(src, Range):
                    # some element of what it iterates
                    w = self.sys.fresh('w')
                    self.sys.enter(self.sys.terms.and_(self.sys.terms.ge(w, 0), self.sys.terms.lt(w, src.n)))
                    self.bind(s.target, src.at(w), child)
                else:
                    self.bind(s.target, ANY, child)
            else:
                self.sys.enter(self.cond(self.expr(s.cond, child, frame)))
            self.block(s.body, child, frame)
        finally:
            self.sys.cut(depth)
        for name in names:
            env[name] = ANY
        left: Formula = self.sys.flag() if _returns(s.body.stmts) else False
        if left is not False:
            env[Exit.RET] = self.merge(left, child[Exit.RET], env[Exit.RET])
            env[Exit.GO] = self.sys.terms.and_(_formula(env[Exit.GO]), self.sys.terms.not_(left))
        if isinstance(s, WhileStmt):
            # it stopped
            c = self.cond(self.expr(s.cond, env, frame))
            self.sys.assume(self.sys.terms.or_(left, self.sys.terms.not_(c)))

    # -- values ------------------------------------------------------------

    def loosen[V](self, v: V) -> V:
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
        if a is b or b is None:
            return a
        if a is None:
            return b
        if a is UNSET or b is UNSET:
            # no run uses it where it was never stored: the other
            return b if a is UNSET else a
        if a is ANY or b is ANY:
            other = b if a is ANY else a
            if not (isinstance(other, Num) or _is_formula(other)):
                return ANY
            # a value nothing is known of there, the known one elsewhere
            some = self.loosen(self.sys.num('any')) if isinstance(other, Num) else self.sys.flag()
            return self.loosen(self.merge(c, some if a is ANY else a, some if b is ANY else b))
        if isinstance(a, Num) and isinstance(b, Num):
            return self.sys.merge_nums(c, a, b)
        if _is_formula(a) and _is_formula(b):
            return self.sys.terms.select(c, _formula(a), _formula(b))
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return tuple(self.merge(c, x, y) for x, y in zip(a, b, strict=True))
        raise Unsupported(f'one of a {type(a).__name__} and a {type(b).__name__}')

    def lookup(self, name: NamedId, env: Env, frame: Frame) -> object:
        if name in env:
            return env[name]
        if str(name) not in frame.env:
            raise Unsupported(f'a name with no value: {name}')
        free = frame.env[str(name)]
        hit = self.lifted.get(id(free))
        if hit is None:
            # once: a host value is a constant, and it exists everywhere
            with self.sys.guarded([]):
                hit = self.lifted[id(free)] = (free, self.lift(free))
        return hit[1]

    def lift(self, v: object) -> object:
        """A value of the host program as an abstract one."""
        v = _host(v)
        match v:
            case bool():
                return v
            case int() | Fraction():
                return self.sys.const(v)
            case float() if math.isfinite(v):
                return self.sys.const(Fraction(v))
            case tuple():
                return tuple(self.lift(x) for x in v)
            case list():
                return ANY
            case _:
                return self.lift_number(v)

    def lift_number(self, v: object) -> object:
        if isinstance(v, RealFloat) or (isinstance(v, Float) and v.is_finite()):
            return self.sys.const(Fraction(v.as_rational()))
        return v

    def site(self, e: Expr, view: View | None) -> Site:
        """*e* as a key: under each call a site of its own, as it has a format
        analysis of its own there."""
        return e if view is None or view is self.top else (id(view), e)

    def unknown(self, t: Type | None) -> object:
        """Some value of type *t*, of which nothing is known."""
        match t:
            case RealType():
                return self.loosen(self.sys.num('unk'))
            case BoolType():
                return self.sys.flag()
            case TupleType():
                return tuple(self.unknown(x) for x in t.elts)
            case _:
                return ANY

    def resolve(self, e: Expr, v: object, view: View) -> object:
        """The value *e* has, made now if nothing is known of it; and what
        format inference has of it there, if it was made from nothing."""
        if v is ANY:
            if view.int_range(e) is not None:
                # an integer: finite only where its format has nothing else
                lim = (True, True) if not view.has_non_finite(e) else (self.sys.flag(), self.sys.flag())
                v = self.loosen(self.sys.integer(self.sys.fresh('unk'), *lim))
            else:
                v = self.unknown(view.type_info.by_expr.get(e))
        if self.is_loose(v):
            assert isinstance(v, Num)
            self.known(e, v, view)
        return v

    def known(self, e: Expr, v: Num, view: View) -> None:
        """State what format inference already knows of every value *e*
        takes."""
        at = self.site(e, view)
        k = self.formats.get(at)
        if k is None:
            lo, hi = view.logb_range(e)
            fmt = view.by_expr.get(e)
            af = to_abstract(fmt) if fmt is not None else None
            grid = None if af is None or math.isinf(af.exp) else int(af.exp)
            prec = None if af is None or math.isinf(af.prec) else int(af.prec)
            k = self.formats[at] = _Known(lo, hi, grid, prec, view.int_range(e), not view.has_non_finite(e))
        if v.msb is None:
            if k.rng is not None:
                assert v.lim is not None and v.val is not None
                self.sys.hold(self.sys.terms.implies(self.sys.terms.and_(*v.lim), self.sys.terms.and_(self.sys.terms.ge(v.val, k.rng[0]), self.sys.terms.le(v.val, k.rng[1]))))
            return
        assert v.lsb is not None
        facts: list[Formula] = []
        if k.hi is not None:
            facts.append(self.sys.terms.le(v.msb, k.hi))
        if k.lo is not None:
            facts.append(self.sys.terms.ge(v.msb, k.lo))
        if k.grid is not None:
            facts.append(self.sys.terms.ge(v.lsb, k.grid))
        if k.prec is not None:
            facts.append(self.sys.terms.le(v.msb - v.lsb + 1, k.prec))
        self.sys.hold(self.sys.terms.and_(v.fin if k.finite else True, self.sys.terms.implies(self.sys.has_digits(v), self.sys.terms.and_(*facts))))

    # -- expressions -------------------------------------------------------

    def expr(self, e: Expr, env: Env, frame: Frame) -> object:
        view = frame.view
        v = self.expr_(e, env, frame)
        if isinstance(e, (Var, ListRef)) or v is ANY:
            was = v
            v = self.resolve(e, v, view)
            if isinstance(e, Var) and was is ANY and e.name in env:
                # the one value, however often it is read
                env[e.name] = v
        if isinstance(v, Num) and isinstance(e, ROUNDED) and self.rounds(e, v, frame):
            v = self.rounded(v, frame.ctxs[-1])
        if isinstance(v, Num):
            if not isinstance(e, (Var, ListRef, RealVal, ForeignVal, Attribute)) and v.q is None:
                self.known(e, v, view)
            at = self.site(e, view)
            self.inst.of.setdefault(at, []).append((v, list(self.sys.guard)))
            self.made.append((self.inst.of, at))
        return v

    def rounds(self, e: Expr, v: Num, frame: Frame) -> bool:
        """Can the context's rounding change *e*'s exact result *v*?  It is
        rounded; this is where that provably leaves it as it is."""
        fmt, view = frame.ctxs[-1], frame.view
        if fmt is None:
            return False
        if fmt is UNKNOWN_CONTEXT:
            return True
        least = fmt.least
        on_integers = least is None or (isinstance(least, int) and least <= 0)
        kept = v.lim == (True, True) or all(_kept(fmt.case.get(k), k) for k in (Case.NAN, Case.POS_INF, Case.NEG_INF))
        if v.val is not None and on_integers and kept:
            if fmt.prec is None and fmt.top == (None, None):
                # an integer, onto a grid of the integers or finer with no top
                return False
            if fmt.prec is not None and all(t is None or (t is not False and t >= fmt.prec) for t in fmt.top):
                # an integer short of 2**p is in the format, and rounding never
                # moves a value across 2**p
                rng = view.int_range(e)
                if rng is not None and max(abs(rng[0]), abs(rng[1])) < 2 ** fmt.prec:
                    return False
        at = self.site(e, view)
        if at not in self.exacts:
            self.exacts[at] = view.rounds_exactly(e)
        return not self.exacts[at]

    def num_of(self, v: object) -> Num:
        if isinstance(v, Num):
            return v
        if isinstance(v, Unknown):
            return self.loosen(self.sys.num('unk'))
        raise Unsupported(f'not a number: {type(v).__name__}')

    def index(self, v: object) -> IntTerm:
        """*v* as an integer the program goes on only where it is one."""
        if isinstance(v, Unknown):
            v = self.sys.integer(self.sys.fresh('ix'))
        if not isinstance(v, Num) or v.val is None:
            raise Unsupported('an integer that is not followed')
        assert v.lim is not None
        self.sys.assume(self.sys.terms.and_(*v.lim))
        return v.val

    def range(self, *args: object) -> Range:
        lo: IntTerm
        hi: IntTerm
        step: IntTerm
        if len(args) == 1:
            lo, hi, step = 0, self.index(args[0]), 1
        elif len(args) == 2:
            lo, hi, step = self.index(args[0]), self.index(args[1]), 1
        else:
            lo, hi, step = self.index(args[0]), self.index(args[1]), self.index(args[2])
        if step == 1:
            n = value(hi - lo)
            count = max(n, 0) if isinstance(n, int) else self.sys.ite(self.sys.terms.gt(n, 0), n, 0)
            return Range(count, lambda j: self.sys.integer(lo + j))
        if isinstance(lo, int) and isinstance(hi, int) and isinstance(step, int) and step != 0:
            return Range(len(range(lo, hi, step)), lambda j: self.sys.integer(lo + j * step))
        # how many steps is not known: each element some integer the range holds
        self.sys.assume(self.sys.terms.not_(self.sys.terms.eq(step, 0)))
        n = self.sys.fresh('len')
        self.sys.state(self.sys.terms.ge(n, 0))

        def some(j: IntTerm) -> Num:
            if isinstance(j, int) and isinstance(step, int):
                return self.sys.integer(lo + j * step)
            v = self.sys.fresh('i')
            # where the element is read, not outright: the range may be empty
            self.sys.hold(self.sys.terms.and_(self.sys.terms.implies(self.sys.terms.gt(step, 0), self.sys.terms.and_(self.sys.terms.ge(v, lo), self.sys.terms.lt(v, hi))),
                             self.sys.terms.implies(self.sys.terms.lt(step, 0), self.sys.terms.and_(self.sys.terms.le(v, lo), self.sys.terms.gt(v, hi)))))
            return self.sys.integer(v)
        return Range(n, some)

    def expr_(self, e: Expr, env: Env, frame: Frame) -> object:

        def ev(x: Expr) -> object:
            return self.expr(x, env, frame)

        def num(x: Expr) -> Num:
            return self.num_of(ev(x))

        match e:
            case Var():
                return self.lookup(e.name, env, frame)
            case Integer() | Rational() | Decnum() | Hexnum():
                return self.sys.const(e.as_rational())
            case ForeignVal():
                return self.lift(e.val)
            case Attribute():
                # a host value's attribute: what the interpreter reads
                return self.lift(getattr(ev(e.value), e.attr))
            case BoolVal():
                return e.val
            case Digits():
                return self.sys.const(Fraction(e.m) * Fraction(e.b) ** e.e)
            case ConstInf():
                return self.sys.special(neg=False)
            case ConstNan():
                return self.sys.special(nan=True)
            case Len():
                src = ev(e.args[0])
                return self.sys.integer(src.n) if isinstance(src, Range) else ANY
            case Range1() | Range2() | Range3():
                return self.range(*(ev(a) for a in e.args))
            case TupleExpr():
                return tuple(ev(x) for x in e.elts)
            case Fst() | Snd():
                v = ev(e.args[0])
                if isinstance(v, Unknown):
                    return v
                if not isinstance(v, tuple):
                    raise Unsupported('a projection of a value that is not a tuple')
                return v[1] if isinstance(e, Snd) else v[0]
            case ListRef():
                ev(e.value)
                ev(e.index)
                return ANY
            case ListExpr() | ListSlice() | Empty() | Zip() | Enumerate():
                for x in _operands(e):
                    ev(x)
                return ANY
            case ListComp():
                for it in e.iterables:
                    ev(it)
                return ANY
            case Add() | Sub():
                return self.arith.plus(num(e.args[0]), num(e.args[1]), sub=isinstance(e, Sub))
            case Mul():
                return self.arith.mul(num(e.args[0]), num(e.args[1]))
            case Fma():
                return self.arith.fma(*(num(x) for x in e.args))
            case Neg():
                return self.arith.neg(num(e.args[0]))
            case Abs():
                return self.arith.abs(num(e.args[0]))
            case Hypot():
                return self.arith.hypot(num(e.args[0]), num(e.args[1]))
            case Copysign():
                return self.arith.copysign(num(e.args[0]), num(e.args[1]))
            case Div():
                return self.arith.div(num(e.args[0]), num(e.args[1]))
            case Fdim():
                return self.arith.fdim(num(e.args[0]), num(e.args[1]))
            case Fmod():
                return self.arith.rem(num(e.args[0]), num(e.args[1]), RemainderKind.FMOD)
            case Mod():
                return self.arith.rem(num(e.args[0]), num(e.args[1]), RemainderKind.MOD)
            case Remainder():
                return self.arith.rem(num(e.args[0]), num(e.args[1]), RemainderKind.NEAREST)
            case Ceil() | Floor() | Trunc() | NearbyInt() | RoundInt():
                return self.to_integer(e, num(e.args[0]))
            case Logb():
                return self.arith.logb(num(e.args[0]))
            case Exp2():
                r = self.arith.exp2(num(e.args[0]))
                return r if r is not None else self.loosen(self.sys.num('unk'))
            case Pow():
                a, b = num(e.args[0]), num(e.args[1])
                if a.q is not None and b.q is not None and b.q.denominator == 1 and (a.q != 0 or b.q >= 0):
                    return self.sys.const(a.q ** int(b.q))
                r = self.arith.exp2(b) if a.q == 2 else None
                return r if r is not None else self.loosen(self.sys.num('unk'))
            case Max() | Min():
                return self.arith.extremum([num(a) for a in e.args], isinstance(e, Max))
            case AMax() | AMin() | Sum() | AnyOf() | AllOf():
                ev(e.args[0])
                return ANY
            case Round() | Cast():
                # the rounding is `expr`'s
                return num(e.args[0])
            case IsFinite():
                return self.arith.is_finite(num(e.args[0]))
            case IsNan():
                return self.arith.is_nan(num(e.args[0]))
            case IsInf():
                return self.arith.is_inf(num(e.args[0]))
            case Signbit():
                return self.arith.sign_bit(num(e.args[0]))
            case IsNormal():
                return self.arith.some_truth(num(e.args[0]))
            case Not():
                return self.sys.terms.not_(self.cond(ev(e.args[0])))
            case And() | Or():
                # an operand is evaluated only where those before did not settle it
                both = isinstance(e, And)
                acc = self.cond(ev(e.args[0]))
                for arg in e.args[1:]:
                    go = acc if both else self.sys.terms.not_(acc)
                    if self.sys.truth(go) is False:
                        break
                    with self.sys.under(go):
                        nxt = self.cond(ev(arg))
                    acc = self.sys.terms.and_(acc, nxt) if both else self.sys.terms.or_(acc, nxt)
                return acc
            case Compare():
                lhs, rhs = num(e.args[0]), num(e.args[1])
                holds = self.arith.compare(e.ops[0], lhs, rhs)
                for op, x in zip(e.ops[1:], e.args[2:], strict=True):
                    if self.sys.truth(holds) is False:
                        break
                    # as `and`: the next operand only where it holds so far
                    with self.sys.under(holds):
                        lhs, rhs = rhs, num(x)
                    holds = self.sys.terms.and_(holds, self.arith.compare(op, lhs, rhs))
                return holds
            case IfExpr():
                test = self.cond(ev(e.cond))
                known = self.sys.truth(test)
                if known is not None:
                    return ev(e.ift) if known else ev(e.iff)
                with self.sys.under(test):
                    then = ev(e.ift)
                with self.sys.under(self.sys.terms.not_(test)):
                    other = ev(e.iff)
                return self.merge(test, then, other)
            case Call(fn=Function() as fn):
                return self.call(e, fn, [ev(a) for a in e.args], frame)
            case NaryExpr() if isinstance(e, ROUNDED):
                for arg in e.args:
                    ev(arg)
                # no rule: some number, then rounded
                return self.loosen(self.sys.num('unk'))
            case _:
                raise Unsupported(type(e).__name__)

    def to_integer(self, e: Expr, x: Num) -> Num:
        """`ceil`, `floor`, `trunc`, `nearbyint`, `roundint`: to the integers.
        Which operation tells `ceil(x)` from `floor(x)`; `nearbyint` also goes
        by the context, so is never shared."""
        if x.val is not None:
            return x
        match e:
            case Trunc():
                mode = ToInteger.DOWN
            case RoundInt():
                mode = ToInteger.NEAREST
            case Ceil() | Floor() | NearbyInt():
                mode = ToInteger.UP
            case _:
                raise RuntimeError(f'unreachable: {e}')
        what = self.arith.unique() if isinstance(e, NearbyInt) else type(e)
        return self.rounder.rounded(x, self.rounder.to_integer(mode), what)

    def call(self, e: Call, fn: Function, args: list[object], frame: Frame) -> object:
        sub = frame.view.view_of_call(e)
        if sub is None:
            raise Unsupported('a call format inference did not analyze')
        if frame.depth >= self.CALL_DEPTH:
            # deep enough: the callee on its own, and here some result
            self.apart(fn.ast, fn.env, sub)
            return ANY
        at = self.site(e, frame.view)
        self.inst.calls.setdefault(at, []).append((args, list(self.sys.guard)))
        self.made.append((self.inst.calls, at))
        return self.run(fn.ast, fn.env, args, sub, frame.depth + 1)


def _host(v: Any) -> Any:
    """A host value, past the interpreter's wrapping."""
    return unwrap_foreign(v)


def _is_formula(x: object) -> bool:
    return isinstance(x, (bool, sv.Lit, sv.Cmp, sv.And, sv.Or, sv.Not))


def _formula(x: object) -> Formula:
    assert _is_formula(x), f'not a truth value: {x}'
    return x  # type: ignore[return-value]


def _kept(out: Outcome | object, case: Case) -> bool:
    """Does a context leave an operand of this case as it is, or raise?"""
    if out is Outcome.RAISE:
        return True
    if not isinstance(out, Float):
        return False
    return out.isnan if case is Case.NAN else out.isinf and bool(out.s) == (case is Case.NEG_INF)


def _operands(e: Expr) -> Iterator[Expr]:
    for _, _, x in subexprs(e):
        yield x


def _blocks(st: Stmt) -> list[StmtBlock]:
    match st:
        case If1Stmt() | WhileStmt() | ForStmt() | ContextStmt():
            return [st.body]
        case IfStmt():
            return [st.ift, st.iff]
        case _:
            return []


def _targets(t: Id | TupleBinding) -> set[NamedId]:
    match t:
        case TupleBinding():
            return set().union(*(_targets(x) for x in t.elts))
        case NamedId():
            return {t}
        case _:
            return set()


def _returns(stmts: list[Stmt]) -> bool:
    """Does some statement among *stmts* return?"""
    return any(isinstance(st, ReturnStmt) or any(_returns(b.stmts) for b in _blocks(st)) for st in stmts)


def _assigned(stmts: list[Stmt]) -> set[NamedId]:
    """Every name some statement among *stmts* binds."""
    out: set[NamedId] = set()
    for st in stmts:
        if isinstance(st, (Assign, ForStmt)):
            out |= _targets(st.target)
        for b in _blocks(st):
            out |= _assigned(b.stmts)
    return out
