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
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction
from functools import partial
from typing import Any

from ...ast.accessors import subblocks, subexprs
from ...ast.fpyast import *
from ...env import ForeignEnv
from ...function import Function
from ...interpret import byte
from ...interpret.value import unwrap_foreign
from ...number import Context, Float, RealFloat
from ...types import BoolType, ListType, RealType, TupleType, Type
from ..context_use import PartialContext
from ..format_infer.analysis import (
    FormatAnalysis,
    FormatBound,
    ListFormat,
    TupleFormat,
    to_abstract,
)
from ..format_infer.format import AbstractFormat
from .arith import Arith
from .arith import Remainder as RemainderKind
from .elements import Elements
from .lists import (
    POISON,
    Contents,
    Effects,
    Either,
    Lazy,
    ListObject,
    Lists,
    NotMap,
    Read,
    as_formula,
    is_formula,
)
from .reductions import Reductions
from .rounding import Fmt, Rounder, ToInteger, plain_specials
from .solver import Formula, IntVar, Term, TermManager
from .syntax import (
    assigned,
    carries,
    changes_lists,
    returns,
    stores_into,
    writes,
)
from .system import ANY, UNSET, IntTerm, Num, System, Unknown, Unsupported, value

__all__ = ['Interpreter', 'View']


ROUNDED = tuple(
    t for t in byte.CONTEXT_OPS
    if t not in (Fst, Snd, Enumerate, Sum, Dim, Size, IsFinite, IsInf, IsNan, IsNormal, Signbit)
)
"""The operations the interpreter applies under the context, less those that
do not round."""

UNKNOWN_CONTEXT = Fmt(('unknown',), prec=None, least=None, top=(None, None), carry=True, nearest=False, case={},
                      below=(False, False))
"""A context nothing is known of: a value rounded under it is some number."""


type View = FormatAnalysis
"""What the interpreter reads of format inference: its first pass, which
reads nothing from here."""


class Exit(Enum):
    """Reserved environment keys."""

    GO = auto()
    """Where it has not returned yet."""
    RET = auto()
    """What it returned."""


type Env = dict[NamedId | Exit, object]
type Site = Expr | tuple[int, Expr]
type Guard = list[Formula]
type Heap = dict[ListObject, Contents]
type Run = tuple[list[object], Guard, Heap]
"""One run of a call: its arguments, guard and lists."""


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
    calls: dict[Site, list[Run]] = field(default_factory=dict)


@dataclass
class _Iteration:
    """What one evaluation of a map loop's body did: where it stored into
    each list, what lists it forgot, what it left in its names and in the
    lists, what it read, and under what guard."""

    stored: dict[ListObject, list[tuple[IntTerm, object]]]
    forgot: Effects
    names: Env
    heap: Heap
    reads: set[Read]
    guard: Guard


@dataclass
class _MapLoop:
    """A `for` loop evaluated once for all its iterations: what an iteration
    is evaluated from, whenever one is asked for."""

    s: ForStmt
    it: Contents
    carried: set[NamedId]
    entry: Guard
    assumed: list[bool]
    heap: Heap
    base: Env
    frame: Frame
    """The contexts around the loop."""
    sure: Formula
    """Guards the generic iteration's formulas: stated true if this is a map
    loop, false otherwise."""
    past: Formula
    """The program got past the loop: every iteration ran."""
    memo: dict[IntTerm, _Iteration] = field(default_factory=dict)
    end: int | None = None
    """Once the loop has ended: when, for the lists an iteration asked for
    then makes."""


class Interpreter:
    """One function, and what it calls, evaluated in one system."""

    UNROLL = 64
    """A loop that is not a map is unrolled up to this many iterations ..."""
    BUDGET = 1500
    """... and until it has stated this many formulas; the rest is the loop
    rule."""
    WORK = 300
    """A call to a function that states more than this many formulas on its
    own is analyzed apart, in a system of its own."""

    sys: System
    terms: TermManager
    arith: Arith
    rounder: Rounder
    lists: Lists
    elements: Elements
    reductions: Reductions
    inst: Instances
    made: list[tuple[dict, Site]]
    """What was recorded, in order, to take back."""
    void: set[Site]
    """Sites of which nothing is said."""
    void_views: dict[int, View]
    """Callee views (by id) of which nothing is said, kept alive so their ids
    are not reused."""
    skipped: list[tuple[Stmt, str]]
    """Statements abandoned, and why."""
    formats: dict[Site, _Known]
    exacts: dict[Site, bool]
    sizes: dict[str, Term]
    """A size the types name -> its length."""
    top: View | None
    root: 'Interpreter'
    owner: dict[int, tuple['Interpreter', View]]
    """In the root: a callee's view (by id) -> the interpreter that ran it."""
    work: dict[tuple[FuncDef, tuple[int | None, ...]], int]
    """In the root: how many formulas each callee states on its own, on
    arguments of the list lengths given."""
    lifted: dict[int, tuple[object, object]]
    """A host value (by id) -> the value it was lifted to, once per interpreter."""

    def __init__(self, root: 'Interpreter | None' = None) -> None:
        self.sys = System()
        self.terms = self.sys.terms
        self.arith = Arith(self.sys)
        self.rounder = Rounder(self.arith)
        self.lists = Lists(self.sys)
        self.elements = Elements(self.lists)
        self.reductions = Reductions(self.lists, self.elements, self.rounder)
        self.inst = Instances()
        self.made = []
        self.void = set()
        self.void_views = {}
        self.skipped = []
        self.formats = {}
        self.exacts = {}
        self.sizes = {}
        self.top = None
        self.root = self if root is None else root
        self.owner = {}
        self.work = {}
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

    def parameters(self, fn: FuncDef, view: View, lists_unknown: bool = False,
                   lengths: tuple[int | None, ...] | None = None) -> list[object]:
        """Any values of the formats and types format inference has for
        *fn*'s parameters; a list one of *lengths* long, where given."""
        du, out = view.type_info.def_use, []
        for i, arg in enumerate(fn.args):
            if isinstance(arg.name, NamedId):
                d = du.find_def_from_site(arg.name, arg)
                t = view.type_info.by_def.get(d)
                if lengths is not None and lengths[i] is not None and isinstance(t, ListType):
                    t = ListType(t.elt, lengths[i])
                out.append(self.parameter(view.by_def.get(d), t, lists_unknown))
            else:
                out.append(ANY)
        return out

    def parameter(self, fmt: FormatBound | None, t: Type | None, lists_unknown: bool = False) -> object:
        """A parameter of format *fmt* and type *t*.  A list of lists is a list
        of distinct rows: the parameters of the function analyzed are taken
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
                    items = [self.parameter(elt, t.elt) for _ in range(n)]
                    obj = self.lists.new(self.lists.from_items(items))
                    self.lists.rows[obj] = {x for x in items if isinstance(x, ListObject)}
                    return obj
                if isinstance(t.elt, ListType):
                    # a row for each index term it is read at, to read only
                    obj = self.lists.new(Contents(n, lambda j: self.row(elt, t.elt, obj), []))
                    self.lists.rows[obj] = set()
                    return obj
                return self.lists.new(Contents(n, lambda j: self.parameter(elt, t.elt), []))
            case TupleType():
                elts = fmt.elts if isinstance(fmt, TupleFormat) else (None,) * len(t.elts)
                return tuple(self.parameter(f, x, lists_unknown) for f, x in zip(elts, t.elts, strict=True))
            case BoolType():
                return self.sys.flag()
            case _:
                return self.input(to_abstract(fmt) if fmt is not None else None)

    def row(self, fmt: FormatBound | None, t: Type, rows: ListObject) -> object:
        """A row of *rows*, a list of lists whose length is not known: two
        index terms may name one row, so it is not to be stored into."""
        obj = self.parameter(fmt, t)
        assert isinstance(obj, ListObject)
        self.lists.frozen.add(obj)
        self.lists.rows[rows].add(obj)
        return obj

    def size(self, length: object) -> IntTerm:
        """A list length as the type gives it: a number, or one length for
        each name the types use for one that is not known."""
        if isinstance(length, int):
            return length
        n = self.sizes.get(str(length)) if length is not None else None
        if n is None:
            n = self.lists.symbol('len', 0, math.inf)
            self.sys.state(self.terms.ge(n, 0))
            if length is not None:
                self.sizes[str(length)] = n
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
                    self.sys.hold(self.terms.ge(x.val, k) if above else self.terms.le(x.val, k))
            self.sys.digits(x)
        else:
            x = self.sys.num('in', fin=None if af.has_nan or inf else True, nan=None if af.has_nan else False)
        assert x.msb is not None and x.lsb is not None
        if af.has_nan and not inf:
            # no infinity: not finite only as a NaN
            self.sys.hold(self.terms.or_(x.fin, x.nan))
        tops = [b.e for b in (af.pos_bound, af.neg_bound) if not isinstance(b, float) and not b.is_zero()]
        bounded = not any(isinstance(b, float) and math.isinf(b) for b in (af.pos_bound, af.neg_bound))
        facts = [self.terms.le(x.msb, max(tops))] if bounded and tops else []
        if bounded and not tops:
            assert x.z is not None
            self.sys.hold(self.terms.implies(x.fin, x.z))
        if not math.isinf(af.exp):
            facts += [self.terms.ge(x.lsb, int(af.exp)), self.terms.ge(x.msb, int(af.exp))]
        if not math.isinf(af.prec):
            facts.append(self.terms.le(x.msb - x.lsb + 1, int(af.prec)))
        self.sys.hold(self.terms.implies(self.sys.has_digits(x), self.terms.and_(*facts)))
        return x

    def length(self, v: object) -> int | None:
        """The list *v*'s length, where it is a number, without working out
        anything deferred."""
        if isinstance(v, ListObject):
            v = self.lists.holds(v)
        return v.n if isinstance(v, Contents) and isinstance(v.n, int) else None

    def apart(self, fn: Function, sub: View) -> None:
        """Analyze a callee on its own, in a system of its own: its arguments
        any values of their formats, nothing it computes related to its
        caller.  What its expressions are asked is asked of that interpreter."""
        child = Interpreter(self.root)
        # its parameters may alias: if it writes any list, all are unknown
        child.run(fn.ast, fn.env, child.parameters(fn.ast, sub, lists_unknown=writes(fn)), sub)
        self.root.skipped.extend(child.skipped)

    def measure(self, fn: Function, sub: View, lengths: tuple[int | None, ...]) -> int:
        """How many formulas a callee states on its own, on lists of
        *lengths*: under a root of its own, so nothing is asked of it."""
        child = Interpreter()
        child.work = self.root.work
        child.run(fn.ast, fn.env, child.parameters(fn.ast, sub, writes(fn), lengths), sub)
        return child.sys.stated

    def resume(self, fn: FuncDef, env: ForeignEnv, view: View,
               runs: tuple[Run, ...]) -> None:
        """*fn* once more in this same system, as each of *runs* -- the
        arguments, guard and lists a call had -- so what it computes is related
        to what its caller did.  For a specialized copy of a callee."""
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
            return self.lists.unknown_number()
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
                out[k] = self.terms.select(c, as_formula(x), as_formula(y))
            else:
                out[k] = self.lists.merge(c, x, y)

    def attempt(self, s: Stmt, env: Env, frame: Frame) -> None:
        """Statement *s*; or, where there is no rule for something in it,
        whatever it may have changed made unknown."""
        mark, depth, heap = len(self.made), len(self.sys.guard), dict(self.lists.heap)
        go, ret, entry = env[Exit.GO], env[Exit.RET], dict(env)
        try:
            self.stmt(s, env, frame)
        except Unsupported as why:
            self.skipped.append((s, str(why)))
            self.undo(mark)
            self.sys.cut(depth)
            # keeping the lists made since: a name worked out then holds one
            made = {obj: fn for obj, fn in self.lists.heap.items() if obj not in heap}
            self.lists.heap = heap | made
            self.forget(assigned([s]), self.may_store(s, entry), env)
            self.void_stmt(s, frame.view)
            env[Exit.GO], env[Exit.RET] = go, ret
            if returns([s]):
                # it may have returned, anything
                env[Exit.GO], env[Exit.RET] = self.terms.and_(as_formula(go), self.sys.flag()), ANY

    def undo(self, mark: int) -> None:
        """Take back what was recorded since *mark*: one run of an expression
        does not speak for the others."""
        for table, site in reversed(self.made[mark:]):
            table[site].pop()
        del self.made[mark:]

    def forget(self, names: set[NamedId], effects: Effects | None, env: Env) -> None:
        """Forget what *names* hold, and what the lists *effects* names hold
        (every list where `None`)."""
        for name in names:
            env[name] = ANY
        if effects is None:
            effects = Effects(set(self.lists.objects))
        for obj in effects.lists:
            old = self.lists.holds(obj)
            self.lists.heap[obj] = Contents(old.n, lambda j: ANY, old.guard)
        for obj in effects.rows - effects.lists:
            old = self.lists.holds(obj)
            self.lists.heap[obj] = Contents(old.n, self.lost(old.f), old.guard)
        if self.lists.forgot is not None:
            self.lists.forgot.lists |= effects.lists
            self.lists.forgot.rows |= effects.rows - effects.lists

    def lost(self, rows: Callable[[IntTerm], object]) -> Callable[[IntTerm], object]:
        """*rows*, each row of which nothing is known."""
        def f(j: IntTerm) -> object:
            row = rows(j)
            if isinstance(row, ListObject):
                self.lists.heap[row] = Contents(self.lists.holds(row).n, lambda k: ANY, [])
            return row
        return f

    def may_store(self, s: Stmt, env: Env) -> Effects | None:
        """What *s* can store into, from what its names hold on entry; `None`
        where it may store into any list."""
        into = stores_into(s)
        if into is None:
            return None
        names, of = into
        objs: set[ListObject] = set()
        outer: set[ListObject] = set()
        for name in names & env.keys():
            v = env[name]
            v = v.get() if isinstance(v, Lazy) else v
            if not isinstance(v, ListObject) or v in self.lists.strangers:
                return None
            objs.add(v)
        for name in of:
            # a row of this list: any of its rows
            v = env.get(name)
            v = v.get() if isinstance(v, Lazy) else v
            if not isinstance(v, ListObject) or v not in self.lists.rows:
                return None
            outer.add(v)
        while True:
            for obj in outer:
                if obj in self.lists.holds_any:
                    return None
                objs |= self.lists.rows[obj]
            # a row of a list of unknown length may be any row of it
            more: set[ListObject] = set()
            for v in objs & self.lists.frozen:
                parents = {obj for obj, rows in self.lists.rows.items() if v in rows}
                if not parents:
                    return None
                more |= parents
            if more <= outer:
                return Effects(objs, outer)
            outer |= more

    def void_stmt(self, s: Stmt, view: View) -> None:
        """Nothing is said of the expressions in *s*, nor of those in what it
        calls."""
        for e in _exprs([s]):
            self.void.add(self.site(e, view))
            if isinstance(e, Call) and isinstance(e.fn, Function):
                self.void_call(view.view_of_call(e), e.fn.ast)

    def void_call(self, sub: View | None, fn: FuncDef) -> None:
        if sub is None or id(sub) in self.void_views:
            return
        self.void_views[id(sub)] = sub
        for e in _exprs(fn.body.stmts):
            if isinstance(e, Call) and isinstance(e.fn, Function):
                self.void_call(sub.view_of_call(e), e.fn.ast)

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
            with self.sys.under(self.terms.not_(c)):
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
        self.sys.assume(self.terms.and_(*p.lim))
        return self.rounder.fmt_at(asked, value(p.val + 1))

    # -- loops -------------------------------------------------------------

    def for_loop(self, s: ForStmt, src: object, env: Env, frame: Frame) -> None:
        it = self.lists.content(src)
        n = it.n
        if n == 0:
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
        names, changed = assigned([s]), self.may_store(s, env)
        self.forget(names, changed, env)
        child, depth = dict(env), len(self.sys.guard)
        # keep the lists made in the body (one may be returned); stores into
        # older lists are forgotten
        with self.lists.at_heap(self.lists.heap):
            try:
                if isinstance(s, ForStmt):
                    # some element of the list it walks
                    fn = self.lists.content(src)
                    w = self.lists.symbol('w', 0, math.inf)
                    self.sys.enter(self.terms.and_(self.terms.ge(w, 0), self.terms.lt(w, fn.n)))
                    self.bind(s.target, self.lists.at(fn, w), child)
                else:
                    self.sys.enter(self.cond(self.expr(s.cond, child, frame)))
                self.block(s.body, child, frame)
            finally:
                self.sys.cut(depth)
        self.forget(names, changed, env)
        # it returned from inside
        left: Formula = self.sys.flag() if returns(s.body.stmts) else False
        if left is not False:
            env[Exit.RET] = self.lists.merge(left, child[Exit.RET], env[Exit.RET])
            env[Exit.GO] = self.terms.and_(as_formula(env[Exit.GO]), self.terms.not_(left))
        if isinstance(s, WhileStmt):
            # it stopped
            c = self.cond(self.expr(s.cond, env, frame))
            self.sys.assume(self.terms.or_(left, self.terms.not_(c)))

    def map_loop(self, s: ForStmt, it: Contents, env: Env, frame: Frame) -> bool:
        """Evaluate the `for` loop *s* over *it* once for all its iterations,
        where no iteration can see what another left: no name is read before
        the iteration binds it, and each list that changes is stored into at
        one index per iteration -- the iteration's own, shifted or mirrored --
        and read only there.  `False` where it is not such a loop."""
        if returns(s.body.stmts) or carries(s):
            return False
        loop = _MapLoop(s, it, assigned(s.body.stmts) - s.target.names(), list(self.sys.guard),
                        list(self.sys.assumed), dict(self.lists.heap), dict(env), frame.copy(),
                        self.sys.flag(), self.sys.flag())
        g, mark, facts, born = self.lists.generic(it.n), len(self.made), self.elements.mark(), self.lists.births
        try:
            with self.lists.nested():
                ran = self.iteration(loop, g, True)
            # a list made before the loop that the body reached first (a name
            # worked out there): one the loop started with, holding what it did
            for obj in ran.heap:
                if obj not in loop.heap and obj.born <= born:
                    loop.heap[obj] = obj.first
            plan = self.plan(ran, g, loop.heap)
        except NotMap:
            plan = None
        if plan is None:
            self.undo(mark)
            self.elements.undo(facts)
            self.sys.state(self.terms.not_(loop.sure))
            return False
        loop.end = self.lists.births if self.lists.deferred_at is None else self.lists.deferred_at
        self.sys.state(loop.sure)
        self.sys.settled.add(loop.sure)
        self.sys.assume(loop.past)
        self.forget(set(), Effects(ran.forgot.lists & loop.heap.keys(), ran.forgot.rows & loop.heap.keys()), env)
        for obj, (a, c) in plan.items():
            self.lists.heap[obj] = self.patch(loop, obj, a, c)
        # what the body leaves in a name is the last iteration's; or, of a
        # name bound on some paths only, some iteration's or what it was
        here, held = list(self.sys.guard), list(self.sys.assumed)
        for name in loop.carried | s.target.names():
            if ran.names.get(name) is POISON:
                env[name] = ANY
            else:
                env[name] = Lazy(partial(self.after, loop, name, loop.base.get(name), here, held))
        return True

    def iteration(self, loop: _MapLoop, p: IntTerm, covering: bool = False) -> _Iteration:
        """Iteration *p* of *loop*."""
        if p not in loop.memo:
            first, deferred = len(self.lists.objects), self.lists.deferred_at
            child: Env = dict(loop.base)
            reads: set[Read] = set()
            for name in loop.carried:
                child[name] = POISON
            inside = [] if self.lists.within(p, 0, loop.it.n) else [
                self.terms.and_(self.terms.ge(p, 0), self.terms.lt(p, loop.it.n))]
            guard = [*loop.entry, loop.sure, *inside]
            self.lists.stack.append(reads)
            try:
                with self.lists.map_body(covering, loop.end if loop.end is not None else deferred), \
                        self.sys.guarded(guard, loop.assumed), self.lists.at_heap(loop.heap):
                    self.bind(loop.s.target, self.lists.at(loop.it, p), child)
                    self.block(loop.s.body, child, loop.frame.copy())
                    assert self.lists.stored is not None and self.lists.forgot is not None
                    loop.memo[p] = _Iteration(self.lists.stored, self.lists.forgot, child, self.lists.heap, reads,
                                              guard)
                    needed = self.lists.assumptions(len(loop.entry) + 1 + len(inside))
            finally:
                self.lists.stack.pop()
            if loop.end is not None:
                for obj in self.lists.objects[first:]:
                    if obj.born > loop.end:
                        # it came to be at the loop's end, holding what the
                        # iteration left in it
                        obj.born, obj.first = loop.end, loop.memo[p].heap.get(obj, obj.first)
            self.lists.once_past(loop.past, guard, needed)
        # whoever asks for this iteration is built from what it read
        self.lists.note_reads(loop.memo[p].reads)
        return loop.memo[p]

    def patch(self, loop: _MapLoop, obj: ListObject, a: int, c: IntTerm) -> Contents:
        """What *obj* holds after *loop*, whose iteration `p` stored its
        element `a*p + c`."""
        old = loop.heap[obj]
        seen = set(old.guard)
        tests = [t for t, assumed in zip(loop.entry, loop.assumed, strict=True) if not assumed]

        def storing(j: IntTerm) -> IntTerm:
            # the iteration that stored element `j`
            return value(j - c) if a == 1 else value(c - j)

        def when(j: IntTerm) -> list[Formula]:
            # that iteration ran
            p = storing(j)
            if self.lists.within(p, 0, loop.it.n) is False:
                return [False]
            ran = self.iteration(loop, p)
            return [t for t in (*tests, *ran.guard[len(loop.entry):]) if t not in seen]

        def new(j: IntTerm) -> object:
            # the element as that iteration left it
            fn = self.iteration(loop, storing(j)).heap[obj]
            if not _stores_onto(fn, old):
                raise Unsupported('an iteration that is not like the others')
            return self.lists.at(fn, j)

        return self.lists.patched(old, when, new)

    def after(self, loop: _MapLoop, name: NamedId, before: object, here: Guard, held: list[bool]) -> object:
        """*name* as of the end of *loop*, whoever reads it first: the last
        iteration's where any ran, else *before*."""
        with self.sys.guarded(here, held):
            last = self.iteration(loop, value(loop.it.n - 1))
            v = self.lists.merge(self.terms.gt(loop.it.n, 0), last.names.get(name, before), before)
        # POISON does not escape the loop
        return ANY if v is POISON else v

    def plan(self, ran: _Iteration, g: Term, heap: Heap) -> dict[ListObject, tuple[int, IntTerm]] | None:
        """For the body evaluated at the generic iteration *g*: each list it
        changed, as `(a, c)` where it stored at index `a*g + c`.  `None` where
        it is not a map."""
        plan: dict[ListObject, tuple[int, IntTerm]] = {}
        for obj, old in heap.items():
            if ran.heap.get(obj) is old:
                # untouched
                continue
            if obj in ran.forgot.lists | ran.forgot.rows:
                # forgotten after the loop, where no iteration read it: what it
                # held, or what its rows held where it holds the same rows
                # (nothing was stored into it)
                if obj not in ran.forgot.lists and obj in ran.stored:
                    return None
                read = {old} if obj in ran.forgot.lists else {row.first for row in self.lists.rows[obj]}
                if any(fn in read for fn, _ in ran.reads):
                    return None
                continue
            stores = ran.stored.get(obj, ())
            if not stores or not _stores_onto(ran.heap[obj], old):
                # changed some other way than by storing into it
                return None
            k, _ = stores[0]
            if any(j != k or isinstance(v, (ListObject, Either, Lazy)) for j, v in stores):
                # two indices; or a row, which other iterations could reach
                return None
            at = _offset(k, g)
            if at is None:
                # not the iteration's own index, shifted or mirrored
                return None
            if any(fn is old and t != k for fn, t in ran.reads):
                # it read an element another iteration stores
                return None
            plan[obj] = at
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
            self.sys.assume(self.terms.and_(self.terms.ge(t, 0), self.terms.lt(t, n)))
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
        self.sys.assume(self.terms.and_(*k.lim))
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
                return self.lists.unknown_number()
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
                low, high = k.rng
                self.sys.hold(self.terms.implies(
                    self.terms.and_(*v.lim), self.terms.and_(self.terms.ge(v.val, low), self.terms.le(v.val, high))))
            return
        assert v.lsb is not None
        facts: list[Formula] = []
        if k.hi is not None:
            facts.append(self.terms.le(v.msb, k.hi))
        if k.lo is not None:
            facts.append(self.terms.ge(v.msb, k.lo))
        if k.grid is not None:
            facts.append(self.terms.ge(v.lsb, k.grid))
        if k.prec is not None:
            facts.append(self.terms.le(v.msb - v.lsb + 1, k.prec))
        self.sys.hold(self.terms.and_(v.fin if k.finite else True,
                                 self.terms.implies(self.sys.has_digits(v), self.terms.and_(*facts))))

    # -- expressions -------------------------------------------------------

    def expr(self, e: Expr, env: Env, frame: Frame) -> object:
        v = self.expr_(e, env, frame)
        if isinstance(e, (Var, ListRef)) or v is ANY:
            was = v
            v = self.resolve(e, v, frame.view)
            if isinstance(e, Var) and was is ANY and e.name in env:
                # the one value, however often it is read
                env[e.name] = v
        if isinstance(v, Num) and isinstance(e, ROUNDED) and self.rounds(e, v, frame):
            v = self.rounded(v, frame.ctxs[-1])
        if isinstance(v, Num):
            if not isinstance(e, (Var, ListRef, RealVal, ForeignVal, Attribute)) and v.q is None:
                self.known(e, v, frame.view)
            if self.lists.covering:
                at = self.site(e, frame.view)
                self.inst.of.setdefault(at, []).append((v, list(self.sys.guard)))
                self.made.append((self.inst.of, at))
        return v

    def rounds(self, e: Expr, v: Num, frame: Frame) -> bool:
        """Can rounding under the current context change *v*, *e*'s exact
        result?  `False` only where provably exact."""
        fmt = frame.ctxs[-1]
        if fmt is None:
            return False
        if fmt is UNKNOWN_CONTEXT:
            return True
        on_integers = fmt.least is None or (isinstance(fmt.least, int) and fmt.least <= 0)
        kept = v.lim == (True, True) or plain_specials(fmt)
        if v.val is not None and on_integers and kept:
            if fmt.prec is None and fmt.top == (None, None):
                # an integer, onto a grid of the integers or finer with no top
                return False
            if fmt.prec is not None and all(t is None or (t is not False and t >= fmt.prec) for t in fmt.top):
                # an integer short of 2**p is in the format, and rounding never
                # moves a value across 2**p
                rng = frame.view.int_range(e)
                if rng is not None and max(abs(rng[0]), abs(rng[1])) < 2 ** fmt.prec:
                    return False
        at = self.site(e, frame.view)
        if at not in self.exacts:
            self.exacts[at] = frame.view.rounds_exactly(e)
        return not self.exacts[at]

    def count_of(self, v: object) -> IntTerm:
        """*v* as a length."""
        n = self.integer_of(v)
        self.sys.assume(self.terms.ge(n, 0))
        return n

    def range(self, args: list[object]) -> Contents:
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
            # `hi - lo` folds to a constant where the bounds move together
            # (`range(i, i + 4)`)
            n = value(hi - lo)
            count = self.sys.ite(self.terms.gt(n, 0), n, 0)
            return Contents(count, lambda j: self.sys.integer(lo + j), guard, named=False)
        if isinstance(lo, int) and isinstance(hi, int) and isinstance(step, int) and step != 0:
            return Contents(len(range(lo, hi, step)), lambda j: self.sys.integer(lo + j * step), guard, named=False)
        # how many steps is not known: each element some integer the range holds
        self.sys.assume(self.terms.not_(self.terms.eq(step, 0)))
        n = self.lists.symbol('len', 0, math.inf)
        self.sys.state(self.terms.ge(n, 0))

        def some(j: IntTerm) -> Num:
            if isinstance(j, int) and isinstance(step, int):
                return self.sys.integer(lo + j * step)
            v = self.sys.fresh('i')
            # where the element is read, not outright: the range may be empty
            self.sys.hold(self.terms.and_(
                self.terms.implies(self.terms.gt(step, 0),
                                   self.terms.and_(self.terms.ge(v, lo), self.terms.lt(v, hi))),
                self.terms.implies(self.terms.lt(step, 0),
                                   self.terms.and_(self.terms.le(v, lo), self.terms.gt(v, hi)))))
            return self.sys.integer(v)
        return Contents(n, some, guard, named=False)

    def expr_(self, e: Expr, env: Env, frame: Frame) -> object:

        def ev(x: Expr) -> object:
            return self.expr(x, env, frame)

        def num(x: Expr) -> Num:
            return self.lists.as_num(ev(x))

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
                return self.sys.integer(self.lists.content(ev(e.args[0])).n)
            case Empty() if len(e.args) == 1:
                n = self.count_of(ev(e.args[0]))
                return self.lists.new(Contents(n, lambda j: UNSET, list(self.sys.guard)))
            case Range1() | Range2() | Range3():
                return self.lists.new(self.range([ev(a) for a in e.args]))
            case Zip():
                parts = [self.lists.content(ev(a)) for a in e.args]
                for p in parts[1:]:
                    # it is an error for the lengths to differ
                    self.sys.assume(self.terms.eq(p.n, parts[0].n))
                return self.lists.new(Contents(parts[0].n, lambda j: tuple(self.lists.at(p, j) for p in parts),
                                               list(self.sys.guard)))
            case Enumerate():
                src = self.lists.content(ev(e.args[0]))
                return self.lists.new(Contents(src.n, lambda j: (self.sys.integer(j), self.lists.at(src, j)),
                                               list(self.sys.guard)))
            case ListExpr():
                return self.lists.new(self.lists.from_items([ev(x) for x in e.elts]))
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
                src = self.lists.content(ev(e.value))
                start: IntTerm = self.integer_of(ev(e.start)) if e.start is not None else 0
                stop: IntTerm = self.integer_of(ev(e.stop)) if e.stop is not None else src.n
                self.sys.assume(self.terms.and_(self.terms.ge(start, 0), self.terms.le(start, stop),
                                                self.terms.le(stop, src.n)))
                return self.lists.new(Contents(value(stop - start), lambda j: self.lists.at(src, value(j + start)),
                                          list(self.sys.guard), window=(src, start), named=False))
            case ListComp():
                return self.comprehension(e, env, frame)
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
                return r if r is not None else self.lists.unknown_number()
            case Pow():
                a, b = num(e.args[0]), num(e.args[1])
                if a.q is not None and b.q is not None and b.q.denominator == 1 and (a.q != 0 or b.q >= 0):
                    return self.sys.const(a.q ** int(b.q))
                r = self.arith.exp2(b) if a.q == 2 else None
                return r if r is not None else self.lists.unknown_number()
            case Max() | Min():
                return self.arith.extremum([num(a) for a in e.args], isinstance(e, Max))
            case AMax() | AMin():
                return self.reductions.extreme(self.lists.content(ev(e.args[0])), isinstance(e, AMax))
            case Sum():
                return self.reductions.total(self.lists.content(ev(e.args[0])), frame.ctxs[-1])
            case AnyOf() | AllOf():
                return self.reductions.any_all(self.lists.content(ev(e.args[0])), isinstance(e, AnyOf))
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
                return self.terms.not_(self.cond(ev(e.args[0])))
            case And() | Or():
                # an operand is evaluated only where those before did not settle it
                both = isinstance(e, And)
                acc = self.cond(ev(e.args[0]))
                for arg in e.args[1:]:
                    go = acc if both else self.terms.not_(acc)
                    if self.sys.truth(go) is False:
                        break
                    with self.sys.under(go):
                        nxt = self.cond(ev(arg))
                    acc = self.terms.and_(acc, nxt) if both else self.terms.or_(acc, nxt)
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
                    holds = self.terms.and_(holds, self.arith.compare(op, lhs, rhs))
                return holds
            case IfExpr():
                test = self.cond(ev(e.cond))
                known = self.sys.truth(test)
                if known is not None:
                    return ev(e.ift) if known else ev(e.iff)
                with self.sys.under(test):
                    then = ev(e.ift)
                with self.sys.under(self.terms.not_(test)):
                    other = ev(e.iff)
                return self.lists.merge(test, then, other)
            case Call(fn=Function() as fn):
                return self.call(e, fn, [ev(a) for a in e.args], env, frame)
            case NaryExpr() if isinstance(e, ROUNDED):
                for arg in e.args:
                    ev(arg)
                # no rule: some number, then rounded
                return self.lists.unknown_number()
            case _:
                raise Unsupported(type(e).__name__)

    def to_integer(self, e: Expr, x: Num) -> Num:
        """`ceil`, `floor`, `trunc`, `nearbyint`, `roundint`: to the integers.
        Keyed by operation, so `ceil(x)` and `floor(x)` differ; `nearbyint`
        depends on the context, so is never shared."""
        if x.val is not None:
            return x
        match e:
            case Trunc():
                mode = ToInteger.NO_CARRY
            case RoundInt():
                mode = ToInteger.NEAREST
            case Ceil() | Floor() | NearbyInt():
                mode = ToInteger.CARRY
            case _:
                raise RuntimeError(f'unreachable: {e}')
        what = self.arith.unique() if isinstance(e, NearbyInt) else type(e)
        return self.rounder.rounded(x, self.rounder.to_integer(mode), what)

    def call(self, e: Call, fn: Function, args: list[object], env: Env, frame: Frame) -> object:
        sub = frame.view.view_of_call(e)
        if sub is None:
            raise Unsupported('a call format inference did not analyze')
        # measured at the lengths passed: a loop runs once per element
        lengths = tuple(self.length(a) for a in args)
        work = self.root.work.get((fn.ast, lengths))
        if work is None:
            work = self.root.work[fn.ast, lengths] = self.measure(fn, sub, lengths)
        if work > self.WORK:
            # the callee is large: analyzed apart; the result is unknown
            self.apart(fn, sub)
            if writes(fn):
                self.forget(set(), None, env)
            return ANY
        if self.lists.covering:
            at = self.site(e, frame.view)
            self.inst.calls.setdefault(at, []).append((args, list(self.sys.guard), dict(self.lists.heap)))
            self.made.append((self.inst.calls, at))
        return self.run(fn.ast, fn.env, args, sub)

    def comprehension(self, e: ListComp, env: Env, frame: Frame) -> object:
        its: list[object] | None = None
        elt_type = frame.view.type_info.by_expr.get(e)
        rows = isinstance(elt_type, ListType) and isinstance(elt_type.elt, ListType)
        if len(e.targets) == 1:
            src = self.expr(e.iterables[0], env, frame)
            it = self.lists.content(src)
            if not (changes_lists(e.elt) or rows):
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
            n = self.lists.content(src).n
            if not isinstance(n, int) or n > self.UNROLL:
                raise Unsupported('a comprehension evaluated one element after another, over a long or unknown length')
            for i in range(n):
                self.bind(e.targets[k], self.lists.at(src, i), child)
                clause(k + 1)

        clause(0)
        return self.lists.new(self.lists.from_items(items))

    def lazy_comprehension(self, e: ListComp, it: Contents, env: Env, frame: Frame) -> object:
        """Each element when it is first read, at whatever index; and once now
        at an index that stands for all, which is what a query asks about."""
        base, heap, own = dict(env), dict(self.lists.heap), frame.copy()

        def f(p: IntTerm) -> object:
            child = dict(base)
            with self.lists.at_heap(heap):
                self.bind(e.targets[0], self.lists.at(it, p), child)
                return self.expr(e.elt, child, own.copy())

        fn = Contents(it.n, f, list(self.sys.guard), past=self.sys.flag())
        if it.n != 0:
            # the generic index at this depth, as `map_loop` takes it, so
            # nested generic indices are distinct
            g = self.lists.generic(it.n)
            with self.lists.nested():
                self.lists.at(fn, g, generic=True)
        # every element was made
        assert fn.past is not None
        self.sys.assume(fn.past)
        return self.lists.new(fn)


def _offset(k: IntTerm, g: Term) -> tuple[int, IntTerm] | None:
    """`(a, c)` where `k = a*g + c`, `a` is `1` or `-1`, and `c` has only
    variables older than `g`, so is the same in every iteration."""
    ((g_atom, _),) = g.coeffs
    if isinstance(k, int):
        return None
    for a in (1, -1):
        c = value(k - g * a)
        coeffs, _ = Lists.affine(c)
        if all(isinstance(v, IntVar) and v.index < g_atom.index for v in coeffs):
            return a, c
    return None


def _exprs(stmts: list[Stmt]) -> Iterator[Expr]:
    """Every expression in *stmts*, those in nested blocks included."""
    todo: list[Stmt | Expr] = list(stmts)
    while todo:
        x = todo.pop()
        if isinstance(x, Expr):
            yield x
        else:
            todo.extend(y for _, b in subblocks(x) for y in b.stmts)
        todo.extend(e for _, _, e in subexprs(x))


def _host(v: Any) -> Any:
    """A host value, past the interpreter's wrapping (untyped: host values
    are any Python value)."""
    return unwrap_foreign(v)


def _stores_onto(fn: Contents, old: Contents) -> bool:
    """Is the list *fn* the list *old* after stores into it, and nothing else?"""
    while fn is not old:
        if fn.patch is None:
            return False
        fn = fn.patch.old
    return True
