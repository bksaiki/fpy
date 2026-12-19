"""
An interpreter over abstract values: statements, expressions, loops and
calls.

One pass over the program, as the interpreter would run it.  What depends on
the run is a condition on the guard: a branch evaluates both arms, each under
its test, and joins the names; a store is a change to its list where the
tests around it hold (`Lists.store`), so lists need no joining; `return`
clears the frame's "not yet returned" condition, and every statement after it
runs where that still holds.

A loop is evaluated in the first of three ways that applies: once for all
iterations, where no iteration sees what another left (`map_loop`); one
iteration after another, up to a budget; or once from a state nothing is
known of (the *loop rule*).  A statement with something in it there is no
rule for is *abandoned*: what it may have changed becomes unknown, and
nothing is said of the expressions in it.
"""

import math
from collections.abc import Hashable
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
from ..escape import Escape
from ..format_infer.analysis import FormatBound, ListFormat, TupleFormat, to_abstract
from ..format_infer.format import AbstractFormat
from ..type_infer import TypeAnalysis
from .arith import Arith
from .arith import Remainder as RemainderKind
from .lists import (
    POISON,
    Contents,
    Either,
    Lazy,
    ListObject,
    Lists,
    NotMap,
    as_formula,
    is_formula,
)
from .rounding import Case, Fmt, Outcome, Rounder, ToInteger
from .solver import Formula, Term, _Var
from .system import ANY, UNSET, IntTerm, Num, System, Unknown, Unsupported, value

__all__ = ['Interpreter', 'View']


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
    """What the interpreter reads of format inference: its first pass, which
    reads nothing from here."""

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


class Exit(Enum):
    """A frame's own entries among its names."""

    GO = auto()
    """Where it has not returned yet."""
    RET = auto()
    """What it returned."""


type Env = dict[NamedId | Exit, object]
type Site = Expr | tuple[int, Expr]
type Guard = list[Formula]
type Heap = dict[ListObject, Contents]


@dataclass
class Frame:
    """A call being evaluated: its function, its host values, format
    inference's view of it, the contexts around the statement being
    evaluated, and how each `with` resolves."""

    fn: FuncDef
    env: ForeignEnv
    view: View
    ctxs: list[Fmt | None]
    scopes: dict

    def copy(self) -> 'Frame':
        return Frame(self.fn, self.env, self.view, list(self.ctxs), self.scopes)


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
    calls: dict[Site, list[tuple[list[object], Guard, Heap]]] = field(default_factory=dict)


@dataclass
class _Iteration:
    """What one evaluation of a map loop's body did: where it stored into
    each list, what it left in its names and in the lists, what it read, and
    under what guard."""

    stored: dict[ListObject, list[tuple[IntTerm, Formula, list[Formula], object]]]
    names: Env
    heap: Heap
    reads: set[tuple[int, Hashable]]
    guard: Guard


class Interpreter:
    """One function, and what it calls, evaluated in one system."""

    UNROLL = 64
    """A loop that is not a map is unrolled up to this many iterations ..."""
    BUDGET = 1500
    """... and until it has stated this many facts; the rest is the loop rule."""
    WORK = 600
    """A call made once the system has stated this many facts is analysed
    apart, in a system of its own."""

    sys: System
    arith: Arith
    rounder: Rounder
    lists: Lists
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
    sizes: dict[Hashable, Term]
    """A size the types name -> its length."""
    top: View | None
    root: 'Interpreter'
    owner: dict[int, tuple['Interpreter', View]]
    """In the root: a callee's view (by id) -> the interpreter that ran it."""
    apart_from: list['Interpreter']
    """In the root: the interpreters of calls analysed apart."""
    lifted: dict[int, tuple[object, object]]
    """A host value (by id) -> the value it was lifted to, once per interpreter."""

    def __init__(self, root: 'Interpreter | None' = None) -> None:
        self.sys = System()
        self.arith = Arith(self.sys)
        self.rounder = Rounder(self.arith)
        self.lists = Lists(self.arith, self.rounder)
        self.inst = Instances()
        self.made = []
        self.void = set()
        self.voided = []
        self.skipped = []
        self.formats = {}
        self.exacts = {}
        self.sizes = {}
        self.top = None
        self.root = self if root is None else root
        self.owner = {}
        self.apart_from = []
        self.lifted = {}

    # -- calls -------------------------------------------------------------

    def run(self, fn: FuncDef, env: ForeignEnv, args: list[object], view: View) -> object:
        """*fn* on the abstract values *args*; *view* is its format analysis."""
        names: Env = {a.name: v for a, v in zip(fn.args, args, strict=True) if isinstance(a.name, NamedId)}
        names[Exit.GO], names[Exit.RET] = True, None
        scopes = {sc.site: view.scopes.get(sc, sc.ctx) for sc in view.ctx_use.scopes}
        frame = Frame(fn, env, view, [self.context(scopes.get(fn, fn.ctx))], scopes)
        if self.top is None:
            self.top = view
        self.root.owner[id(view)] = (self, view)
        self.block(fn.body, names, frame)
        ret = names[Exit.RET]
        return ANY if ret is None else ret

    def parameters(self, fn: FuncDef, view: View, lists_unknown: bool = False) -> list[object]:
        """Any values of the formats and types format inference has for
        *fn*'s parameters."""
        du, out = view.type_info.def_use, []
        for arg in fn.args:
            if isinstance(arg.name, NamedId):
                d = du.find_def_from_site(arg.name, arg)
                out.append(self.parameter(view.by_def.get(d), view.type_info.by_def.get(d), lists_unknown))
            else:
                out.append(ANY)
        return out

    def parameter(self, fmt: FormatBound | None, t: Type | None, lists_unknown: bool = False) -> object:
        """A parameter of format *fmt* and type *t*.  A list of lists is a list
        of distinct rows: the parameters of the function analysed are taken
        not to alias each other.  A list whose length the type does not give
        has some length, the same for the same name of it; of a list of lists
        of such a length, each row is read at whatever index, not stored into."""
        match t:
            case ListType():
                if lists_unknown:
                    return ANY
                elt = fmt.elt if isinstance(fmt, ListFormat) else None
                n = self.size(t.length)
                if isinstance(t.elt, ListType) and isinstance(n, int):
                    return self.lists.new(self.lists.from_items([self.parameter(elt, t.elt) for _ in range(n)]))
                if isinstance(t.elt, ListType):
                    # a row for each index term it is read at, to read only
                    return self.lists.new(Contents(n, lambda j: self.row(elt, t.elt), []))
                return self.lists.new(Contents(n, lambda j: self.parameter(elt, t.elt), []))
            case TupleType():
                elts = fmt.elts if isinstance(fmt, TupleFormat) else (None,) * len(t.elts)
                return tuple(self.parameter(f, x, lists_unknown) for f, x in zip(elts, t.elts, strict=True))
            case BoolType():
                return self.sys.flag()
            case _:
                return self.input(to_abstract(fmt) if fmt is not None else None)

    def row(self, fmt: FormatBound | None, t: Type) -> object:
        """A row of a list of lists whose length is not known: two index terms
        may name one row, so it is not to be stored into."""
        obj = self.parameter(fmt, t)
        assert isinstance(obj, ListObject)
        self.lists.frozen.add(obj)
        return obj

    def size(self, length: object) -> IntTerm:
        """A list length as the type gives it: a number, or one length for
        each name the types use for one that is not known."""
        if isinstance(length, int):
            return length
        key: Hashable = str(length) if length is not None else object()
        n = self.sizes.get(key)
        if n is None:
            n = self.sizes[key] = self.lists.symbol('len', 0, math.inf)
            self.sys.state(self.sys.terms.ge(n, 0))
        return n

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

    def apart(self, fn: Function, sub: View) -> None:
        """Analyse a callee on its own, in a system of its own: its arguments
        any values of their formats, nothing it computes related to its
        caller.  What its expressions are asked is asked of that interpreter."""
        root = self.root
        child = Interpreter(root)
        # its lists may be one another, for all it knows: if it stores into
        # one, nothing is known of any
        child.run(fn.ast, fn.env, child.parameters(fn.ast, sub, lists_unknown=_writes(fn)), sub)
        root.apart_from.append(child)
        root.skipped.extend(child.skipped)

    def resume(self, fn: FuncDef, env: ForeignEnv, view: View,
               runs: tuple[tuple[list[object], Guard, Heap], ...]) -> None:
        """*fn* once more in this same system, as each of *runs* -- the
        arguments, guard and lists a call had -- so what it computes is related
        to what its caller did.  For a specialised copy of a callee."""
        saved = self.lists.heap
        try:
            for args, guard, heap in runs:
                self.lists.heap = dict(heap)
                with self.sys.guarded(list(guard)):
                    self.run(fn, env, args, view)
        finally:
            self.lists.heap = saved

    def context(self, c: object) -> Fmt | None:
        if c is None or isinstance(c, Context):
            return self.rounder.fmt(c)
        return UNKNOWN_CONTEXT

    def rounded(self, x: Num, fmt: Fmt | None) -> Num:
        if fmt is UNKNOWN_CONTEXT:
            return self.lists.loosen(self.sys.num('unk'))
        return self.rounder.rounded(x, fmt)

    # -- statements --------------------------------------------------------

    def block(self, block: StmtBlock, env: Env, frame: Frame) -> None:
        for s in block.stmts:
            go = as_formula(env[Exit.GO])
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
                out[k] = self.sys.terms.select(c, as_formula(x), as_formula(y))
            else:
                out[k] = self.lists.merge(c, x, y)

    def attempt(self, s: Stmt, env: Env, frame: Frame) -> None:
        """Statement *s*; or, where there is no rule for something in it,
        whatever it may have changed made unknown."""
        mark, depth, heap = len(self.made), len(self.sys.guard), dict(self.lists.heap)
        go, ret = env[Exit.GO], env[Exit.RET]
        try:
            self.stmt(s, env, frame)
        except Unsupported as why:
            self.skipped.append((s, str(why)))
            self.undo(mark)
            self.sys.cut(depth)
            self.lists.heap = heap
            self.forget(_assigned([s]), _effects(s), env)
            self.void_stmt(s, frame.view)
            env[Exit.GO], env[Exit.RET] = go, ret
            if _returns([s]):
                # it may have returned, anything
                env[Exit.GO], env[Exit.RET] = self.sys.terms.and_(as_formula(go), self.sys.flag()), ANY

    def undo(self, mark: int) -> None:
        """Take back what was recorded since *mark*: one run of an expression
        does not speak for the others."""
        for table, site in reversed(self.made[mark:]):
            table[site].pop()
        del self.made[mark:]

    def forget(self, names: set[NamedId], effects: bool | set[ListObject], env: Env) -> None:
        """Forget what *names* hold and, where there were *effects*, what the
        lists hold: every list (`True`), or the given ones."""
        for name in names:
            env[name] = ANY
        if effects:
            for obj in self.lists.objects if effects is True else effects:
                old = self.lists.holds(obj)
                self.lists.heap[obj] = Contents(old.n, lambda j: ANY, old.guard)

    def stored(self, s: Stmt, env: Env) -> bool | set[ListObject]:
        """The lists *s* can store into, from what its names hold on entry:
        `False` (none), the lists, or `True` (any)."""
        into = _stored(s)
        if isinstance(into, bool):
            return into
        # a name unbound on entry holds a list *s* makes before storing into it
        held = [env[name] for name in into if name in env]
        held = [v.get() if isinstance(v, Lazy) else v for v in held]
        objs = {v for v in held if isinstance(v, ListObject)}
        if any(not isinstance(v, ListObject) for v in held) or objs & (self.lists.frozen | self.lists.strangers):
            return True
        return objs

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
        match s:
            case Assign():
                self.bind(s.target, self.expr(s.expr, env, frame), env)
            case IndexedAssign():
                lst = self.lookup(s.var, env, frame)
                # the indices, then the value
                ks = [self.expr(ix, env, frame) for ix in s.indices]
                v = self.expr(s.expr, env, frame)
                for k in ks[:-1]:
                    lst = self.element(lst, k)
                t = self.index(ks[-1], self.lists.content(lst).n)
                if t is not None:
                    self.lists.store(lst, t, v)
            case ForStmt():
                self.for_loop(s, self.expr(s.iterable, env, frame), env, frame)
            case WhileStmt():
                self.while_loop(s, env, frame)
            case If1Stmt():
                self.branch(self.cond(self.expr(s.cond, env, frame)), s.body, None, env, frame)
            case IfStmt():
                self.branch(self.cond(self.expr(s.cond, env, frame)), s.ift, s.iff, env, frame)
            case ContextStmt():
                frame.ctxs.append(self.with_context(s, env, frame))
                try:
                    self.block(s.body, env, frame)
                finally:
                    frame.ctxs.pop()
            case AssertStmt():
                self.sys.assume(self.cond(self.expr(s.test, env, frame)))
            case PassStmt():
                pass
            case ReturnStmt():
                env[Exit.RET], env[Exit.GO] = self.expr(s.expr, env, frame), False
            case EffectStmt():
                self.expr(s.expr, env, frame)
            case _:
                raise Unsupported(type(s).__name__)

    def cond(self, c: object) -> Formula:
        if isinstance(c, Unknown):
            return self.sys.flag()
        if not is_formula(c):
            raise Unsupported('a condition that is not a truth value')
        return as_formula(c)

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
        build: Any = c.cls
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
        it = self.lists.content(src)
        n = it.n
        if isinstance(n, int) and n == 0:
            return
        # one iteration is simply run
        once = isinstance(n, int) and n == 1
        if not once and self.map_loop(s, it, env, frame):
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
            # the list as it is by now
            self.bind(s.target, self.lists.at(src, p), env)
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
        terms = self.sys.terms
        names, effects = _assigned([s]), self.stored(s, env)
        self.forget(names, effects, env)
        child, depth = dict(env), len(self.sys.guard)
        # the lists it makes keep what it stored into them: one may be returned
        with self.lists.at_heap(self.lists.heap):
            try:
                if isinstance(s, ForStmt):
                    # some element of the list it walks
                    fn = self.lists.content(src)
                    w = self.lists.symbol('w', 0, math.inf)
                    self.sys.enter(terms.and_(terms.ge(w, 0), terms.lt(w, fn.n)))
                    self.bind(s.target, self.lists.at(fn, w), child)
                else:
                    self.sys.enter(self.cond(self.expr(s.cond, child, frame)))
                self.block(s.body, child, frame)
            finally:
                self.sys.cut(depth)
        self.forget(names, effects, env)
        # it returned from inside
        left: Formula = self.sys.flag() if _returns(s.body.stmts) else False
        if left is not False:
            env[Exit.RET] = self.lists.merge(left, child[Exit.RET], env[Exit.RET])
            env[Exit.GO] = terms.and_(as_formula(env[Exit.GO]), terms.not_(left))
        if isinstance(s, WhileStmt):
            # it stopped
            c = self.cond(self.expr(s.cond, env, frame))
            self.sys.assume(terms.or_(left, terms.not_(c)))

    def map_loop(self, s: ForStmt, it: Contents, env: Env, frame: Frame) -> bool:
        """Evaluate the `for` loop *s* over *it* once for all its iterations,
        where no iteration can see what another left: no name is read before
        the iteration binds it, and each list that changes is stored into at
        one index per iteration -- the iteration's own, shifted or mirrored --
        and read only there.  `False` where it is not such a loop."""
        sys, lists, terms = self.sys, self.lists, self.sys.terms
        if _returns(s.body.stmts) or _carries(s):
            return False
        n = it.n
        targets = _targets(s.target)
        carried = _assigned(s.body.stmts) - targets
        entry, kinds, heap, base = list(sys.guard), list(sys.assumed), dict(lists.heap), dict(env)
        memo: dict[Hashable, _Iteration] = {}
        # the contexts around the loop, whenever an iteration is asked for
        own = frame.copy()
        # "the loop is this": the body evaluated once says nothing until it is
        sure = sys.flag()
        # the program got past the loop: every iteration ran
        past = sys.flag()

        def body(p: IntTerm, covering: bool = False) -> _Iteration:
            """Iteration *p*."""
            if p not in memo:
                child: Env = dict(base)
                reads: set[tuple[int, Hashable]] = set()
                for name in carried:
                    child[name] = POISON
                inside = [] if lists.within(p, 0, n) else [terms.and_(terms.ge(p, 0), terms.lt(p, n))]
                guard = [*entry, sure, *inside]
                saved = lists.stored, lists.covering
                lists.stored, lists.covering = {}, lists.covering and covering
                lists.stack.append(reads)
                try:
                    with sys.guarded(guard, kinds), lists.at_heap(heap):
                        self.bind(s.target, lists.at(it, p), child)
                        self.block(s.body, child, own.copy())
                        assert lists.stored is not None
                        memo[p] = _Iteration(lists.stored, child, lists.heap, reads, guard)
                        needed = lists.assumptions(len(entry) + 1 + len(inside))
                finally:
                    lists.stored, lists.covering = saved
                    lists.stack.pop()
                lists.once_past(past, guard, needed)
            # whoever asks for this iteration is built from what it read
            lists.note_reads(memo[p].reads)
            return memo[p]

        g, mark, facts, born = lists.generic(n), len(self.made), len(lists.facts), lists.births
        lists.depth += 1
        try:
            ran = body(g, True)
            # a list made before the loop, not among those the loop started
            # with, that the body changed: not one this follows through the loop
            strays = any(obj not in heap and obj.born <= born and fn is not obj.first for obj, fn in ran.heap.items())
            plan = None if strays else self.plan(ran, g, heap)
        except NotMap:
            plan = None
        finally:
            lists.depth -= 1
        if plan is None:
            self.undo(mark)
            del lists.facts[facts:]
            sys.state(terms.not_(sure))
            return False
        sys.state(sure)
        sys.settled.add(sure)
        sys.assume(past)
        for obj, (a, c) in plan.items():
            old = heap[obj]

            def iteration(j: IntTerm, a: int = a, c: IntTerm = c) -> IntTerm:
                return value(j - c) if a == 1 else value(c - j)

            def left(j: IntTerm, obj: ListObject = obj, old: Contents = old,
                     iteration: Any = iteration) -> Contents:
                # the list as the iteration storing element `j` left it
                fn = body(iteration(j)).heap[obj]
                if not _stores_onto(fn, old):
                    raise Unsupported('an iteration that is not like the others')
                return fn

            def when(j: IntTerm, old: Contents = old, iteration: Any = iteration) -> list[Formula]:
                # that iteration ran
                p = iteration(j)
                if lists.within(p, 0, n) is False:
                    return [False]
                seen = set(old.guard)
                ran_p = body(p)
                return [c for c, assumed in zip(ran_p.guard, [*kinds, False, False, False], strict=False)
                        if not assumed and c not in seen]

            def new(j: IntTerm, left: Any = left) -> object:
                return lists.at(left(j), j)

            lists.heap[obj] = lists.patched(old, when, new)
        # what the body leaves in a name is the last iteration's; or, of a
        # name bound on some paths only, some iteration's or what it was
        last = value(n - 1)
        generic = memo[g].names
        here, held = list(sys.guard), list(sys.assumed)

        def after(name: NamedId, before: object) -> object:
            # as of the loop's end, whoever reads the name first
            with sys.guarded(here, held):
                v = lists.merge(True if isinstance(n, int) else terms.gt(n, 0), body(last).names.get(name, before), before)
            # the mark of a name a body may not read stays in its loop
            return ANY if v is POISON else v

        for name in carried | targets:
            before, mine = base.get(name), generic.get(name)
            if isinstance(mine, Lazy):
                mine = mine.get()
            def later(name: NamedId = name, before: object = before) -> object:
                return after(name, before)

            env[name] = ANY if mine is POISON else Lazy(later)
        return True

    def plan(self, ran: _Iteration, g: Term, heap: Heap) -> dict[ListObject, tuple[int, IntTerm]] | None:
        """For the body evaluated at the generic iteration *g*: each list it
        changed, as `(a, c)` where it stored at index `a*g + c`.  `None` where
        it is not a map."""
        lists = self.lists
        ((g_atom, _),) = g.coeffs
        plan: dict[ListObject, tuple[int, IntTerm]] = {}
        for obj, old in heap.items():
            if ran.heap.get(obj) is old:
                # untouched
                continue
            stores = ran.stored.get(obj, ())
            if not stores or not _stores_onto(ran.heap[obj], old):
                # changed some other way than by storing into it
                return None
            k = stores[0][0]
            if any(x[0] != k or isinstance(x[3], (ListObject, Either, Lazy)) for x in stores):
                # two indices; or a row, which other iterations could reach
                return None
            # the offset from the iteration's index: only variables older
            # than `g`, so the same in every iteration
            a = next((a for a in (1, -1) if not isinstance(k, int) and all(
                isinstance(v, _Var) and v.index < g_atom.index for v in lists.affine(value(k - g * a))[0])), None)
            if a is None:
                # not the iteration's own index, shifted or mirrored
                return None
            if any(i == id(old) and key != k for i, key in ran.reads):
                # it read an element another iteration stores
                return None
            plan[obj] = (a, value(k - g * a))
        return plan

    # -- values ------------------------------------------------------------

    def lookup(self, name: NamedId, env: Env, frame: Frame) -> object:
        if name in env:
            v = env[name]
            if isinstance(v, Lazy):
                v = env[name] = v.get()
            if v is POISON:
                raise NotMap
            return v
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
                obj = self.lists.new(self.lists.from_items([self.lift(x) for x in v]))
                # host values do not change: see `Lists.store`
                self.lists.hosts.add(obj)
                return obj
            case RealFloat():
                return self.sys.const(Fraction(v.as_rational()))
            case Float() if v.is_finite():
                return self.sys.const(Fraction(v.as_rational()))
            case _:
                return v

    def site(self, e: Expr, view: View | None) -> Site:
        """*e* as a key: under each call a site of its own, as it has a format
        analysis of its own there."""
        return e if view is None or view is self.top else (id(view), e)

    def index(self, k: object, n: IntTerm) -> IntTerm | None:
        """*k* as an index into a list of *n* elements: an index term, and the
        program goes on only where it is one.  `None` where it never is."""
        t = self.integer_of(k)
        inside = self.lists.within(t, 0, n)
        if inside is None:
            self.sys.assume(self.sys.terms.and_(self.sys.terms.ge(t, 0), self.sys.terms.lt(t, n)))
        elif inside is False:
            self.sys.assume(False)
            return None
        return t

    def integer_of(self, k: object) -> IntTerm:
        """*k* as an integer the program goes on only where it is one."""
        if isinstance(k, Unknown):
            k = self.sys.integer(self.sys.fresh('ix'))
        if not isinstance(k, Num) or k.val is None:
            raise Unsupported('an integer that is not followed')
        assert k.lim is not None
        self.sys.assume(self.sys.terms.and_(*k.lim))
        return k.val

    def element(self, lst: object, k: object) -> object:
        if isinstance(lst, Unknown):
            return ANY
        t = self.index(k, self.lists.content(lst).n)
        return ANY if t is None else self.lists.at(lst, t)

    def unknown(self, t: Type | None) -> object:
        """Some value of type *t*, of which nothing is known."""
        match t:
            case RealType():
                return self.lists.loosen(self.sys.num('unk'))
            case BoolType():
                return self.sys.flag()
            case TupleType():
                return tuple(self.unknown(x) for x in t.elts)
            case ListType() if isinstance(t.length, int) and not isinstance(t.elt, ListType):
                # made where it is first read, but a list the program already
                # had: one that exists wherever its name does, and that other
                # names may hold too
                with self.sys.guarded([]):
                    obj = self.lists.new(Contents(t.length, lambda j: ANY, []))
                self.lists.strangers.add(obj)
                return obj
            case _:
                return ANY

    def resolve(self, e: Expr, v: object, view: View) -> object:
        """The value *e* has, made now if nothing is known of it; and what
        format inference has of it there, if it was made from nothing."""
        if v is ANY:
            if view.int_range(e) is not None:
                # an integer: finite only where its format has nothing else
                lim = (True, True) if not view.has_non_finite(e) else (self.sys.flag(), self.sys.flag())
                v = self.lists.loosen(self.sys.integer(self.sys.fresh('unk'), *lim))
            else:
                v = self.unknown(view.type_info.by_expr.get(e))
        if self.lists.is_loose(v):
            assert isinstance(v, Num)
            self.known(e, v, view)
        return v

    def known(self, e: Expr, v: Num, view: View) -> None:
        """State what format inference already knows of every value *e*
        takes."""
        terms = self.sys.terms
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
                self.sys.hold(terms.implies(terms.and_(*v.lim),
                                            terms.and_(terms.ge(v.val, k.rng[0]), terms.le(v.val, k.rng[1]))))
            return
        assert v.lsb is not None
        facts: list[Formula] = []
        if k.hi is not None:
            facts.append(terms.le(v.msb, k.hi))
        if k.lo is not None:
            facts.append(terms.ge(v.msb, k.lo))
        if k.grid is not None:
            facts.append(terms.ge(v.lsb, k.grid))
        if k.prec is not None:
            facts.append(terms.le(v.msb - v.lsb + 1, k.prec))
        self.sys.hold(terms.and_(v.fin if k.finite else True,
                                 terms.implies(self.sys.has_digits(v), terms.and_(*facts))))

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
            if self.lists.covering:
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
            return self.lists.loosen(self.sys.num('unk'))
        raise Unsupported(f'not a number: {type(v).__name__}')

    def count_of(self, v: object) -> IntTerm:
        """*v* as a length."""
        n = self.integer_of(v)
        self.sys.assume(self.sys.terms.ge(n, 0))
        return n

    def range(self, args: list[object]) -> Contents:
        terms = self.sys.terms
        lo: IntTerm
        hi: IntTerm
        step: IntTerm
        if len(args) == 1:
            lo, hi, step = 0, self.integer_of(args[0]), 1
        elif len(args) == 2:
            lo, hi, step = self.integer_of(args[0]), self.integer_of(args[1]), 1
        else:
            lo, hi, step = self.integer_of(args[0]), self.integer_of(args[1]), self.integer_of(args[2])
        guard = list(self.sys.guard)
        if step == 1:
            # the bounds may move with a loop; the length may not
            n = value(hi - lo)
            count = max(n, 0) if isinstance(n, int) else self.sys.ite(terms.gt(n, 0), n, 0)
            return Contents(count, lambda j: self.sys.integer(lo + j), guard).unnamed()
        if isinstance(lo, int) and isinstance(hi, int) and isinstance(step, int) and step != 0:
            return Contents(len(range(lo, hi, step)), lambda j: self.sys.integer(lo + j * step), guard).unnamed()
        # how many steps is not known: each element some integer the range holds
        self.sys.assume(terms.not_(terms.eq(step, 0)))
        n = self.lists.symbol('len', 0, math.inf)
        self.sys.state(terms.ge(n, 0))

        def some(j: IntTerm) -> Num:
            if isinstance(j, int) and isinstance(step, int):
                return self.sys.integer(lo + j * step)
            v = self.sys.fresh('i')
            # where the element is read, not outright: the range may be empty
            self.sys.hold(terms.and_(
                terms.implies(terms.gt(step, 0), terms.and_(terms.ge(v, lo), terms.lt(v, hi))),
                terms.implies(terms.lt(step, 0), terms.and_(terms.le(v, lo), terms.gt(v, hi)))))
            return self.sys.integer(v)
        return Contents(n, some, guard).unnamed()

    def expr_(self, e: Expr, env: Env, frame: Frame) -> object:
        sys, lists, arith = self.sys, self.lists, self.arith
        terms = sys.terms

        def ev(x: Expr) -> object:
            return self.expr(x, env, frame)

        def num(x: Expr) -> Num:
            return self.num_of(ev(x))

        match e:
            case Var():
                return self.lookup(e.name, env, frame)
            case Integer() | Rational() | Decnum() | Hexnum():
                return sys.const(e.as_rational())
            case ForeignVal():
                return self.lift(e.val)
            case Attribute():
                # a host value's attribute: what the interpreter reads
                return self.lift(getattr(ev(e.value), e.attr))
            case BoolVal():
                return e.val
            case Digits():
                return sys.const(Fraction(e.m) * Fraction(e.b) ** e.e)
            case ConstInf():
                return sys.special(neg=False)
            case ConstNan():
                return sys.special(nan=True)
            case Len():
                return sys.integer(lists.content(ev(e.args[0])).n)
            case Empty() if len(e.args) == 1:
                n = self.count_of(ev(e.args[0]))
                return lists.new(Contents(n, lambda j: UNSET, list(sys.guard)))
            case Range1() | Range2() | Range3():
                return lists.new(self.range([ev(a) for a in e.args]))
            case Zip():
                parts = [lists.content(ev(a)) for a in e.args]
                for p in parts[1:]:
                    # it is an error for the lengths to differ
                    sys.assume(terms.eq(p.n, parts[0].n))
                return lists.new(Contents(parts[0].n, lambda j: tuple(lists.at(p, j) for p in parts), list(sys.guard)))
            case Enumerate():
                src = lists.content(ev(e.args[0]))
                return lists.new(Contents(src.n, lambda j: (sys.integer(j), lists.at(src, j)), list(sys.guard)))
            case ListExpr():
                return lists.new(lists.from_items([ev(x) for x in e.elts]))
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
                lst = ev(e.value)
                return self.element(lst, ev(e.index))
            case ListSlice():
                # a slice is a new list of what is there now
                src = lists.content(ev(e.value))
                start: IntTerm = self.integer_of(ev(e.start)) if e.start is not None else 0
                stop: IntTerm = self.integer_of(ev(e.stop)) if e.stop is not None else src.n
                sys.assume(terms.and_(terms.ge(start, 0), terms.le(start, stop), terms.le(stop, src.n)))
                return lists.new(Contents(value(stop - start), lambda j: lists.at(src, value(j + start)),
                                          list(sys.guard), view=(src, start)).unnamed())
            case ListComp():
                return self.comprehension(e, env, frame)
            case Add() | Sub():
                return arith.plus(num(e.args[0]), num(e.args[1]), sub=isinstance(e, Sub))
            case Mul():
                return arith.mul(num(e.args[0]), num(e.args[1]))
            case Fma():
                return arith.fma(*(num(x) for x in e.args))
            case Neg():
                return arith.neg(num(e.args[0]))
            case Abs():
                return arith.abs(num(e.args[0]))
            case Hypot():
                return arith.hypot(num(e.args[0]), num(e.args[1]))
            case Copysign():
                return arith.copysign(num(e.args[0]), num(e.args[1]))
            case Div():
                return arith.div(num(e.args[0]), num(e.args[1]))
            case Fdim():
                return arith.fdim(num(e.args[0]), num(e.args[1]))
            case Fmod():
                return arith.rem(num(e.args[0]), num(e.args[1]), RemainderKind.FMOD)
            case Mod():
                return arith.rem(num(e.args[0]), num(e.args[1]), RemainderKind.MOD)
            case Remainder():
                return arith.rem(num(e.args[0]), num(e.args[1]), RemainderKind.NEAREST)
            case Ceil() | Floor() | Trunc() | NearbyInt() | RoundInt():
                return self.to_integer(e, num(e.args[0]))
            case Logb():
                return arith.logb(num(e.args[0]))
            case Exp2():
                r = arith.exp2(num(e.args[0]))
                return r if r is not None else lists.loosen(sys.num('unk'))
            case Pow():
                a, b = num(e.args[0]), num(e.args[1])
                if a.q is not None and b.q is not None and b.q.denominator == 1 and (a.q != 0 or b.q >= 0):
                    return sys.const(a.q ** int(b.q))
                r = arith.exp2(b) if a.q == 2 else None
                return r if r is not None else lists.loosen(sys.num('unk'))
            case Max() | Min():
                return arith.extremum([num(a) for a in e.args], isinstance(e, Max))
            case AMax() | AMin():
                return lists.extreme(lists.content(ev(e.args[0])), isinstance(e, AMax))
            case Sum():
                return lists.total(lists.content(ev(e.args[0])), frame.ctxs[-1])
            case AnyOf() | AllOf():
                return lists.any_all(lists.content(ev(e.args[0])), isinstance(e, AnyOf))
            case Round() | Cast():
                # the rounding is `expr`'s
                return num(e.args[0])
            case IsFinite():
                return arith.is_finite(num(e.args[0]))
            case IsNan():
                return arith.is_nan(num(e.args[0]))
            case IsInf():
                return arith.is_inf(num(e.args[0]))
            case Signbit():
                return arith.sign_bit(num(e.args[0]))
            case IsNormal():
                return arith.some_truth(num(e.args[0]))
            case Not():
                return terms.not_(self.cond(ev(e.args[0])))
            case And() | Or():
                # an operand is evaluated only where those before did not settle it
                both = isinstance(e, And)
                acc = self.cond(ev(e.args[0]))
                for arg in e.args[1:]:
                    go = acc if both else terms.not_(acc)
                    if sys.truth(go) is False:
                        break
                    with sys.under(go):
                        nxt = self.cond(ev(arg))
                    acc = terms.and_(acc, nxt) if both else terms.or_(acc, nxt)
                return acc
            case Compare():
                lhs, rhs = num(e.args[0]), num(e.args[1])
                holds = arith.compare(e.ops[0], lhs, rhs)
                for op, x in zip(e.ops[1:], e.args[2:], strict=True):
                    if sys.truth(holds) is False:
                        break
                    # as `and`: the next operand only where it holds so far
                    with sys.under(holds):
                        lhs, rhs = rhs, num(x)
                    holds = terms.and_(holds, arith.compare(op, lhs, rhs))
                return holds
            case IfExpr():
                test = self.cond(ev(e.cond))
                known = sys.truth(test)
                if known is not None:
                    return ev(e.ift) if known else ev(e.iff)
                with sys.under(test):
                    then = ev(e.ift)
                with sys.under(terms.not_(test)):
                    other = ev(e.iff)
                return lists.merge(test, then, other)
            case Call(fn=Function() as fn):
                return self.call(e, fn, [ev(a) for a in e.args], env, frame)
            case NaryExpr() if isinstance(e, ROUNDED):
                for arg in e.args:
                    ev(arg)
                # no rule: some number, then rounded
                return lists.loosen(sys.num('unk'))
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

    def call(self, e: Call, fn: Function, args: list[object], env: Env, frame: Frame) -> object:
        sub = frame.view.view_of_call(e)
        if sub is None:
            raise Unsupported('a call format inference did not analyze')
        if self.sys.stated > self.WORK:
            # too much to relate it to: the callee on its own, and here some result
            self.apart(fn, sub)
            self.forget(set(), _writes(fn), env)
            return ANY
        if self.lists.covering:
            at = self.site(e, frame.view)
            self.inst.calls.setdefault(at, []).append((args, list(self.sys.guard), dict(self.lists.heap)))
            self.made.append((self.inst.calls, at))
        return self.run(fn.ast, fn.env, args, sub)

    def comprehension(self, e: ListComp, env: Env, frame: Frame) -> object:
        lists = self.lists
        its: list[object] | None = None
        elt_type = frame.view.type_info.by_expr.get(e)
        rows = isinstance(elt_type, ListType) and isinstance(elt_type.elt, ListType)
        if len(e.targets) == 1:
            src = self.expr(e.iterables[0], env, frame)
            it = lists.content(src)
            if not (_effects(e.elt) or rows):
                return self.lazy_comprehension(e, it, env, frame)
            its = [src]
        # an element that changes a list, or is one: one element after another
        items: list[object] = []
        child = dict(env)

        def clause(k: int) -> None:
            if k == len(e.targets):
                items.append(self.expr(e.elt, child, frame))
                return
            src = its[k] if its is not None else self.expr(e.iterables[k], child, frame)
            n = lists.content(src).n
            if not isinstance(n, int) or n > self.UNROLL:
                raise Unsupported('a comprehension evaluated one element after another, over a long or unknown length')
            for i in range(n):
                self.bind(e.targets[k], lists.at(src, i), child)
                clause(k + 1)

        clause(0)
        return lists.new(lists.from_items(items))

    def lazy_comprehension(self, e: ListComp, it: Contents, env: Env, frame: Frame) -> object:
        """Each element when it is first read, at whatever index; and once now
        at an index that stands for all, which is what a query asks about."""
        lists = self.lists
        base, heap, own = dict(env), dict(lists.heap), frame.copy()

        def f(p: IntTerm) -> object:
            child = dict(base)
            with lists.at_heap(heap):
                self.bind(e.targets[0], lists.at(it, p), child)
                return self.expr(e.elt, child, own.copy())

        fn = Contents(it.n, f, list(self.sys.guard), past=self.sys.flag())
        if not (isinstance(it.n, int) and it.n == 0):
            # asked before going a level down, as `map_loop` asks: two
            # indices live at once are never one symbol
            g = lists.generic(it.n)
            lists.depth += 1
            try:
                lists.at(fn, g, generic=True)
            finally:
                lists.depth -= 1
        # every element was made
        assert fn.past is not None
        self.sys.assume(fn.past)
        return lists.new(fn)


def _host(v: Any) -> Any:
    """A host value, past the interpreter's wrapping."""
    return unwrap_foreign(v)


def _kept(out: Outcome | object, case: Case) -> bool:
    """Does a context leave an operand of this case as it is, or raise?"""
    if out is Outcome.RAISE:
        return True
    if not isinstance(out, Float):
        return False
    return out.isnan if case is Case.NAN else out.isinf and bool(out.s) == (case is Case.NEG_INF)


def _stores_onto(fn: Contents, old: Contents) -> bool:
    """Is the list *fn* the list *old* after stores into it, and nothing else?"""
    while fn is not old:
        if fn.patch is None:
            return False
        fn = fn.patch.old
    return True


# -- what a statement can do -------------------------------------------------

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


def _writes(fn: Function) -> bool:
    """May a call to *fn* store into a list its caller has?"""
    return bool(Escape.analyze(fn.ast).written)


def _effects(x: Stmt | Expr) -> bool:
    """Can *x* change a list its caller has: store into one, or call
    something that does?"""
    if isinstance(x, IndexedAssign):
        return True
    todo: list[Expr] = [x] if isinstance(x, Expr) else [e for _, _, e in subexprs(x)]
    while todo:
        e = todo.pop()
        if isinstance(e, Call) and isinstance(e.fn, Function) and _writes(e.fn):
            return True
        todo.extend(y for _, _, y in subexprs(e))
    return isinstance(x, Stmt) and any(_effects(y) for b in _blocks(x) for y in b.stmts)


def _stored(st: Stmt) -> bool | frozenset[NamedId]:
    """What *st* can store into: `False` (nothing), the names of the lists it
    stores into where that is all it can do -- no call stores, and each name
    it stores through is bound in *st* only to lists made there -- else `True`
    (any list)."""
    if not _effects(st):
        return False
    inside = _assigned([st])
    made: set[NamedId] = set()
    into: set[NamedId] = set()
    other = False

    def walk(x: Stmt) -> None:
        nonlocal other
        if isinstance(x, IndexedAssign):
            into.add(x.var)
            if len(x.indices) > 1:
                # through a row: some other list
                other = True
        if isinstance(x, Assign) and isinstance(x.target, NamedId) and isinstance(x.expr, (Empty, ListExpr, ListComp)):
            made.add(x.target)
        todo = [e for _, _, e in subexprs(x)]
        while todo:
            e = todo.pop()
            if isinstance(e, Call) and isinstance(e.fn, Function) and _writes(e.fn):
                other = True
            todo.extend(y for _, _, y in subexprs(e))
        for b in _blocks(x):
            for y in b.stmts:
                walk(y)

    walk(st)
    rebound = {x for x in inside if x in into and x not in made}
    if other or rebound or any(_rebinds(st, x) for x in made & into):
        return True
    return frozenset(into)


def _rebinds(st: Stmt, name: NamedId) -> bool:
    """Is *name* bound in *st* to anything but a list made there?"""
    if isinstance(st, Assign) and name in _targets(st.target):
        return not (isinstance(st.target, NamedId) and isinstance(st.expr, (Empty, ListExpr, ListComp)))
    if isinstance(st, ForStmt) and name in _targets(st.target):
        return True
    return any(_rebinds(y, name) for b in _blocks(st) for y in b.stmts)


def _carries(loop: ForStmt) -> bool:
    """Does *loop* plainly carry a value from one iteration to the next: read
    a name before binding it in the same iteration?  Only a quick way out for
    `map_loop`: what rules a carried value out is that reading one fails there."""
    assigned = _assigned(loop.body.stmts)

    def reads(st: Stmt) -> set[NamedId]:
        names: set[NamedId] = {st.var} if isinstance(st, IndexedAssign) else set()
        todo = [x for _, _, x in subexprs(st)]
        while todo:
            x = todo.pop()
            if isinstance(x, Var) and isinstance(x.name, NamedId):
                names.add(x.name)
            todo.extend(y for _, _, y in subexprs(x))
        return names

    def scan(block: StmtBlock, defined: set[NamedId] | None) -> set[NamedId] | None:
        """The names bound on every path through *block*; `None` once one is
        read unbound."""
        for st in block.stmts:
            if defined is None or any(name in assigned and name not in defined for name in reads(st)):
                return None
            match st:
                case Assign():
                    defined = defined | _targets(st.target)
                case ContextStmt():
                    defined = scan(st.body, defined)
                case IfStmt():
                    a, b = scan(st.ift, defined), scan(st.iff, defined)
                    defined = None if a is None or b is None else a & b
                case If1Stmt() | WhileStmt():
                    if scan(st.body, defined) is None:
                        return None
                case ForStmt():
                    if scan(st.body, defined | _targets(st.target)) is None:
                        return None
                case _:
                    pass
        return defined

    return scan(loop.body, _targets(loop.target)) is None
