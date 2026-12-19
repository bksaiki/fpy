"""
The solver interface for digit-bound inference.

The constraint language -- affine terms over integer atoms, and formulas over
them -- the interface a backend answers questions about it through, and what
every backend shares.  The z3 backend is :mod:`z3_solver`.  A
:class:`TermManager` mints a system's names and builds its terms; nothing
here walks an AST or knows what a variable means.
"""

import math
import time
from collections import ChainMap
from collections.abc import Callable, Iterator, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from enum import Enum, auto
from typing import NamedTuple, Protocol, cast

from ...utils import Unionfind

__all__ = [
    'And',
    'App',
    'Cmp',
    'Constraint',
    'Fact',
    'Fn',
    'Formula',
    'Iff',
    'Implies',
    'Ite',
    'Lit',
    'MeasuredSolver',
    'Not',
    'Or',
    'Pred',
    'QueryRecord',
    'Select',
    'Solver',
    'SolverStats',
    'Term',
    'TermManager',
]



@dataclass(frozen=True)
class _Var:
    """An integer variable.  ``index`` orders terms deterministically, which
    ``id()`` would not."""

    index: int
    name: str

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Fn:
    """An uninterpreted function from integers to an integer, or to a truth
    value where *boolean*: equal arguments, equal results."""

    index: int
    name: str
    arity: int
    boolean: bool = False

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Term:
    """An affine combination of atoms, ``sum(coeff * atom) + const``.

    Arithmetic builds terms; a :class:`TermManager` builds atoms and formulas
    over them.  ``==`` is structural equality, not a constraint.
    """

    coeffs: tuple[tuple['Atom', int], ...]
    const: int

    @staticmethod
    def _build(coeffs: 'dict[Atom, int]', const: int) -> 'Term':
        items = sorted(
            ((v, c) for v, c in coeffs.items() if c != 0),
            key=lambda kv: kv[0].index,
        )
        return Term(tuple(items), const)

    def __add__(self, other: 'Term | int') -> 'Term':
        if isinstance(other, int):
            return Term(self.coeffs, self.const + other)
        if not isinstance(other, Term):
            return NotImplemented
        coeffs = dict(self.coeffs)
        for v, c in other.coeffs:
            coeffs[v] = coeffs.get(v, 0) + c
        return Term._build(coeffs, self.const + other.const)

    __radd__ = __add__

    def __neg__(self) -> 'Term':
        return Term(tuple((v, -c) for v, c in self.coeffs), -self.const)

    def __sub__(self, other: 'Term | int') -> 'Term':
        return self + (-other)

    def __rsub__(self, other: 'Term | int') -> 'Term':
        return (-self) + other

    def rename(self, subst: 'dict[int, Term]') -> 'Term':
        """This term with every variable *subst* names replaced by its image."""
        out = Term((), self.const)
        for v, c in self.coeffs:
            out = out + subst.get(v.index, Term(((v, 1),), 0)) * c
        return out

    def __mul__(self, k: int) -> 'Term':
        if not isinstance(k, int):
            return NotImplemented
        return Term._build({v: c * k for v, c in self.coeffs}, self.const * k)

    __rmul__ = __mul__

    def __repr__(self) -> str:
        parts = [f'{c}*{v}' if c != 1 else str(v) for v, c in self.coeffs]
        if self.const or not parts:
            parts.append(str(self.const))
        return ' + '.join(parts)


class Rel(Enum):
    """A constraint's relation between its sides."""

    LE = auto()
    EQ = auto()
    LE_MAX = auto()
    """``lhs <= max(rhs)``: a disjunction rather than anything affine, and the
    shape every upper bound through a ``max`` takes."""


@dataclass(frozen=True)
class Constraint:
    """One constraint of the store.

    A *guard* makes it conditional: it holds where every literal named does,
    and a query says which literals it assumes.
    """

    op: Rel
    lhs: Term
    rhs: tuple[Term, ...]
    guard: tuple[int, ...] = ()


# Composite nodes are built once each by a `TermManager`, so equal nodes are
# one object: `eq=False` compares them by identity, in constant time.  Each
# has an index from its manager's one count, which also orders atoms.

@dataclass(frozen=True, eq=False)
class Ite:
    """``then if cond else other``: an atom."""

    index: int
    cond: 'Formula'
    then: Term
    other: Term


@dataclass(frozen=True, eq=False)
class App:
    """``fn(*args)``: an atom."""

    index: int
    fn: Fn
    args: tuple[Term, ...]


@dataclass(frozen=True, eq=False)
class Pred:
    """``fn(*args)`` for a boolean *fn*: a formula."""

    index: int
    fn: Fn
    args: tuple[Term, ...]


@dataclass(frozen=True, eq=False)
class Lit:
    """A literal, as a formula: what a query can assume."""

    index: int
    literal: int


@dataclass(frozen=True, eq=False)
class Cmp:
    """``term <= 0`` (`Rel.LE`) or ``term == 0`` (`Rel.EQ`)."""

    index: int
    op: Rel
    term: Term


@dataclass(frozen=True, eq=False)
class And:
    index: int
    args: tuple['Formula', ...]


@dataclass(frozen=True, eq=False)
class Or:
    index: int
    args: tuple['Formula', ...]


@dataclass(frozen=True, eq=False)
class Not:
    index: int
    arg: 'Formula'


@dataclass(frozen=True, eq=False)
class Implies:
    index: int
    a: 'Formula'
    b: 'Formula'


@dataclass(frozen=True, eq=False)
class Iff:
    index: int
    a: 'Formula'
    b: 'Formula'


@dataclass(frozen=True, eq=False)
class Select:
    """``then if cond else other``, for formulas."""

    index: int
    cond: 'Formula'
    then: 'Formula'
    other: 'Formula'


type Atom = _Var | Ite | App
type Node = Ite | App | Pred | Lit | Cmp | And | Or | Not | Implies | Iff | Select
type Formula = bool | Pred | Lit | Cmp | And | Or | Not | Implies | Iff | Select


@dataclass(frozen=True)
class Fact:
    """A formula the system states, where every literal of *guard* holds."""

    formula: Formula
    guard: tuple[int, ...] = ()


def _const(t: Term | int) -> Term:
    return t if isinstance(t, Term) else Term((), t)


class TermManager:
    """The names of one constraint system, and the terms and formulas built
    from them.

    Variables, functions, literals and nodes are numbered from one count,
    so no two share an index.  Each node is built once; the builders fold
    constants, so a formula settled outright is a `bool`.
    """

    _count: int
    _nodes: dict[tuple[object, ...], Node]

    def __init__(self) -> None:
        self._count = 0
        self._nodes = {}

    def _next(self) -> int:
        self._count += 1
        return self._count

    def _node[N: (Ite, App, Pred, Lit, Cmp, And, Or, Not, Implies, Iff, Select)](self, make: Callable[[int], N], *key: object) -> N:
        """The node *key* names, made by *make* from a fresh index the first
        time; the key leads with the node's kind, so the cast holds."""
        node = self._nodes.get(key)
        if node is None:
            node = self._nodes[key] = make(self._next())
        return cast(N, node)

    def var(self, name: str) -> Term:
        return Term(((_Var(self._next(), name), 1),), 0)

    def literal(self) -> int:
        return self._next()

    def function(self, name: str, arity: int, boolean: bool = False) -> Fn:
        return Fn(self._next(), name, arity, boolean)

    def lit(self, literal: int) -> Lit:
        return self._node(lambda i: Lit(i, literal), Lit, literal)

    def app(self, fn: Fn, *args: Term | int) -> Term:
        assert len(args) == fn.arity and not fn.boolean, f'{fn} takes {fn.arity} arguments to an integer'
        terms = tuple(map(_const, args))
        return Term(((self._node(lambda i: App(i, fn, terms), App, fn, terms), 1),), 0)

    def pred(self, fn: Fn, *args: Term | int) -> Pred:
        assert len(args) == fn.arity and fn.boolean, f'{fn} takes {fn.arity} arguments to a truth value'
        terms = tuple(map(_const, args))
        return self._node(lambda i: Pred(i, fn, terms), Pred, fn, terms)

    def ite(self, cond: Formula, then: Term | int, other: Term | int) -> Term:
        a, b = _const(then), _const(other)
        if isinstance(cond, bool):
            return a if cond else b
        if a == b:
            return a
        return Term(((self._node(lambda i: Ite(i, cond, a, b), Ite, cond, a, b), 1),), 0)

    def _cmp(self, op: Rel, t: Term) -> Formula:
        if not t.coeffs:
            return t.const <= 0 if op is Rel.LE else t.const == 0
        return self._node(lambda i: Cmp(i, op, t), Cmp, op, t)

    def le(self, a: Term | int, b: Term | int) -> Formula:
        return self._cmp(Rel.LE, _const(a) - b)

    def lt(self, a: Term | int, b: Term | int) -> Formula:
        return self._cmp(Rel.LE, _const(a) - b + 1)

    def ge(self, a: Term | int, b: Term | int) -> Formula:
        return self.le(b, a)

    def gt(self, a: Term | int, b: Term | int) -> Formula:
        return self.lt(b, a)

    def eq(self, a: Term | int, b: Term | int) -> Formula:
        return self._cmp(Rel.EQ, _const(a) - b)

    def and_(self, *fs: Formula) -> Formula:
        args: list[Formula] = []
        for f in fs:
            if f is False:
                return False
            for g in f.args if isinstance(f, And) else (f,):
                if g is not True and g not in args:
                    args.append(g)
        if not args:
            return True
        if len(args) == 1:
            return args[0]
        conj = tuple(args)
        return self._node(lambda i: And(i, conj), And, conj)

    def or_(self, *fs: Formula) -> Formula:
        args: list[Formula] = []
        for f in fs:
            if f is True:
                return True
            for g in f.args if isinstance(f, Or) else (f,):
                if g is not False and g not in args:
                    args.append(g)
        if not args:
            return False
        if len(args) == 1:
            return args[0]
        disj = tuple(args)
        return self._node(lambda i: Or(i, disj), Or, disj)

    def not_(self, f: Formula) -> Formula:
        if isinstance(f, bool):
            return not f
        if isinstance(f, Not):
            return f.arg
        return self._node(lambda i: Not(i, f), Not, f)

    def implies(self, a: Formula, b: Formula) -> Formula:
        if a is True or b is True:
            return b
        if a is False:
            return True
        if b is False:
            return self.not_(a)
        return self._node(lambda i: Implies(i, a, b), Implies, a, b)

    def iff(self, a: Formula, b: Formula) -> Formula:
        if isinstance(a, bool):
            return b if a else self.not_(b)
        if isinstance(b, bool):
            return a if b else self.not_(a)
        if a is b:
            return True
        return self._node(lambda i: Iff(i, a, b), Iff, a, b)

    def select(self, cond: Formula, a: Formula, b: Formula) -> Formula:
        """``a if cond else b``, for formulas."""
        if isinstance(cond, bool):
            return a if cond else b
        if a is b:
            return a
        if a is True and b is False:
            return cond
        if a is False and b is True:
            return self.not_(cond)
        if b is cond or b is False:
            return self.and_(cond, a)
        if a is cond or a is True:
            return self.or_(cond, b)
        if a is False:
            return self.and_(self.not_(cond), b)
        if b is True:
            return self.or_(self.not_(cond), a)
        return self._node(lambda i: Select(i, cond, a, b), Select, cond, a, b)


def _parts(x: Node) -> Iterator[Term | Formula | Fn | int]:
    """What node *x* is built from: a literal as its number."""
    match x:
        case Ite():
            yield from (x.cond, x.then, x.other)
        case App() | Pred():
            yield x.fn
            yield from x.args
        case Lit():
            yield x.literal
        case Cmp():
            yield x.term
        case And() | Or():
            yield from x.args
        case Not():
            yield x.arg
        case Implies() | Iff():
            yield from (x.a, x.b)
        case Select():
            yield from (x.cond, x.then, x.other)
        case _:
            raise RuntimeError(f'unreachable: {x}')


class Solver(Protocol):
    """Backend interface, kept small so the store is not tied to z3.

    Incremental: the store states each constraint once, as it is made, and
    asks many objectives against the accumulated system.
    """

    def assume(self, constraint: Constraint | Fact) -> None:
        """State *constraint*.  Constraints only ever narrow."""
        ...

    def establish(self, literal: int) -> None:
        """*literal* holds everywhere: every constraint it guards holds, with
        no query assuming it."""
        ...

    def maximize(
        self, objectives: Sequence[Term], assuming: frozenset[int] = frozenset(),
        above: Sequence[int | None] | None = None,
    ) -> list[int | float]:
        """An upper bound on the greatest value each of *objectives* can take
        under what was assumed, and the literals *assuming* -- every caller
        may use each answer as one.  One call is one query.  *above* gives,
        per objective, a proven upper bound to start from, or `None`; a
        backend may ignore it.

        The maxima are independent: each may be attained by a different
        solution, as the bounds of one format are.  A backend that can
        optimize several objectives in one search may ask them together.

        ``math.inf`` where unbounded **or** undecided: a backend that cannot
        answer must degrade rather than raise.  ``-math.inf`` when the
        constraints are unsatisfiable.
        """
        ...

    def reaches(
        self, objective: Term, k: int, assuming: frozenset[int] = frozenset(),
    ) -> bool:
        """Can *objective* reach *k* under what was assumed, and the literals
        *assuming*?  One query, and a decision rather than an optimization:
        one satisfiability check, where a maximum is a search.

        ``True`` where undecided: a ``False`` is a refutation every caller
        may rely on.
        """
        ...

    def find(
        self, objective: Term, k: int | None, assuming: frozenset[int] = frozenset(),
    ) -> int | float | None:
        """A value *objective* takes where it is at least *k* (where *k* is
        given) under what was assumed, and the literals *assuming*.  One
        query: one satisfiability check, and its model.

        ``None`` is a refutation every caller may rely on; ``math.inf`` where
        undecided, or where the model gives no value.
        """
        ...


class MeasuredSolver(Solver, Protocol):
    """A backend that reports what it did, as every one here does: what
    the sensitivity evaluation reads, and nothing the store needs."""

    stats: 'SolverStats'
    """What the backend has done so far."""

    trace: 'list[QueryRecord]'
    """Each query the backend answered, in order, where it was built to keep
    them (``keep_trace``); empty otherwise."""


@dataclass
class SolverStats:
    """What a backend has done, and the time it took.

    Always kept.  Each update is a counter or a clock read, which a solver
    check outweighs by orders of magnitude.
    """

    solver_time: float = 0.0
    """Seconds in the backend: stating constraints, which the backends
    encode into live solvers as they arrive, and answering queries."""
    queries: int = 0
    """Calls to :meth:`Solver.maximize` and :meth:`Solver.reaches`."""
    degraded: int = 0
    """Queries with an answer loosened because the backend could not decide: a timeout or an
    unknown."""
    constraints: int = 0
    """Calls to :meth:`Solver.assume`."""
    checks: int = 0
    """Satisfiability checks: a query is one or more."""
    variables: int = 0
    """Distinct variables the assumed constraints name."""
    confirmed: int = 0
    """Maxima settled by confirming the proven upper bound they started
    from, in one check."""

    def __add__(self, other: 'SolverStats') -> 'SolverStats':
        return SolverStats(*(a + b for a, b in zip(astuple(self), astuple(other))))


class QueryRecord(NamedTuple):
    """One query, as :attr:`Solver.trace` keeps it."""

    constraints: int
    """Constraints in the component it was asked of: all the backend saw."""
    seconds: float
    """Time in the backend answering it."""


class Status(Enum):
    """A backend call's result."""

    SAT = auto()
    UNSAT = auto()
    UNKNOWN = auto()


_REVISIONS = 64
"""How often one propagation may tighten one variable: a cycle of
constraints no solution satisfies tightens forever."""

type _Linear = tuple[tuple[tuple[int, int], ...], int]
"""``sum(coeff * var) + const <= 0``, over variable indices."""


def _conjuncts(f: Formula) -> tuple[Formula, ...]:
    return f.args if isinstance(f, And) else (f,)


def _vars(c: Constraint | Fact) -> set[int]:
    """The indices of the atoms *c* relates affinely: what propagation reads."""
    if isinstance(c, Constraint):
        terms = (c.lhs, *c.rhs)
    else:
        terms = tuple(f.term for f in _conjuncts(c.formula) if isinstance(f, Cmp))
    return {a.index for t in terms for a, _ in t.coeffs}


def _linear(lhs: Term, rhs: Term | int) -> _Linear:
    """``lhs <= rhs`` as a :data:`_Linear`."""
    t = lhs - rhs
    return tuple((v.index, c) for v, c in t.coeffs), t.const


def _affine(c: Constraint | Fact) -> tuple[_Linear, ...]:
    """The affine forms *c* states where its guard holds, but a `max`'s."""
    out: tuple[_Linear, ...]
    if isinstance(c, Constraint):
        out = (_linear(c.lhs, c.rhs[0]),)
        return out + (_linear(c.rhs[0], c.lhs),) if c.op is Rel.EQ else out
    out = ()
    for f in _conjuncts(c.formula):
        if isinstance(f, Cmp):
            out += (_linear(f.term, 0),)
            if f.op is Rel.EQ:
                out += (_linear(-f.term, 0),)
    return out


class _Bounds:
    """Interval bounds on each variable, propagated from the constraints that
    hold.

    Each step deduces a bound from one constraint and the bounds of its other
    variables, so every bound holds of every solution wherever propagation
    stops: stopping early costs precision, never soundness.  Constraints are
    only ever added, so bounds only tighten, and each addition propagates
    from the current ones.  :meth:`under` layers a query's own constraints
    over them without changing them.
    """

    upper: MutableMapping[int, int | float]
    lower: MutableMapping[int, int | float]

    _parent: '_Bounds | None'

    _uses: dict[int, list[Constraint | Fact]]
    """The constraints added here naming each variable."""

    _forms: dict[int, tuple[_Linear, ...]]
    """Each affine constraint as :data:`_Linear` forms, by ``id``; shared
    with every layer."""

    def __init__(self, parent: '_Bounds | None' = None) -> None:
        self._parent = parent
        self._uses = {}
        if parent is None:
            self.upper = {}
            self.lower = {}
            self._forms = {}
        else:
            self.upper = ChainMap({}, parent.upper)
            self.lower = ChainMap({}, parent.lower)
            self._forms = parent._forms

    def under(self, constraints: Sequence[Constraint | Fact]) -> '_Bounds':
        """These bounds, with *constraints* added as well."""
        layer = _Bounds(self)
        layer.add(constraints)
        return layer

    def maximum(self, t: Term) -> int | float:
        """An upper bound on *t*."""
        out: int | float = t.const
        for v, c in t.coeffs:
            out += c * (self.upper.get(v.index, math.inf) if c > 0
                        else self.lower.get(v.index, -math.inf))
        return out

    def add(self, constraints: Sequence[Constraint | Fact]) -> None:
        for c in constraints:
            for v in _vars(c):
                self._uses.setdefault(v, []).append(c)
        queue = list(constraints)
        queued = {id(c) for c in queue}
        revisions: dict[int, int] = {}
        while queue:
            c = queue.pop()
            queued.discard(id(c))
            for v, is_upper, k in self._deduce(c):
                side = self.upper if is_upper else self.lower
                old = side.get(v, math.inf if is_upper else -math.inf)
                if (k < old if is_upper else k > old) and revisions.get(v, 0) < _REVISIONS:
                    side[v] = k
                    revisions[v] = revisions.get(v, 0) + 1
                    for user in self._users(v):
                        if id(user) not in queued:
                            queued.add(id(user))
                            queue.append(user)

    def _users(self, v: int) -> Iterator[Constraint | Fact]:
        layer: _Bounds | None = self
        while layer is not None:
            yield from layer._uses.get(v, ())
            layer = layer._parent

    def _deduce(self, c: Constraint | Fact) -> Iterator[tuple[int, bool, int]]:
        """``(var, is_upper, bound)`` for each bound *c* gives a variable."""
        if isinstance(c, Constraint) and c.op is Rel.LE_MAX and len(c.rhs) > 1:
            top = max(self.maximum(r) for r in c.rhs)
            if top != math.inf:
                yield from self._from(_linear(c.lhs, int(top)))
            return
        forms = self._forms.get(id(c))
        if forms is None:
            forms = _affine(c)
            self._forms[id(c)] = forms
        for form in forms:
            yield from self._from(form)

    def _from(self, form: _Linear) -> Iterator[tuple[int, bool, int]]:
        """The bounds *form* gives each of its variables from the others'."""
        coeffs, const = form
        # the least each `coeff * var` can be
        least = [c * (self.lower.get(v, -math.inf) if c > 0 else self.upper.get(v, math.inf))
                 for v, c in coeffs]
        unbounded = [i for i, m in enumerate(least) if m == -math.inf]
        if len(unbounded) > 1:
            return
        total = const + sum(m for m in least if m != -math.inf)
        for i, (v, c) in enumerate(coeffs):
            if unbounded and unbounded[0] != i:
                continue
            # `c * v <= -rest`, the rest at their least
            rest = int(total if unbounded else total - least[i])
            if c > 0:
                yield v, True, -rest // c
            else:
                yield v, False, -(rest // c)


class _ComponentSolver[S]:
    """What every backend shares: components, bisection, and the
    statistics.

    A backend supplies :meth:`_new`, :meth:`_encode`, :meth:`_check` and
    :meth:`_value`; *S* is its solver for one component.
    """

    timeout_ms: int

    stats: SolverStats

    keep_trace: bool
    """Whether each query is kept in :attr:`trace`: only the sensitivity
    evaluation reads it, so an ordinary compilation does not pay for it."""

    trace: list[QueryRecord]

    _components: Unionfind[int]
    """Indices grouped into components: constraints that share no variable,
    node, function or formula literal cannot bear on each other, so they
    never meet a solver together."""

    _joined: set[int]
    """The nodes joined to the components of their parts."""

    _seen: set[int]
    """The variables named so far, for :attr:`SolverStats.variables`."""

    _group: dict[int, list[Constraint | Fact]]
    """Constraints by component root, kept unencoded until asked for."""

    _built: dict[int, S]
    """Each component's solver, by root.  Each is encoded once and then
    learns incrementally."""

    _guards: dict[int, set[int]]
    """The literals each component's constraints are guarded by, by root: a
    query passes only these, since an assumption no constraint names cannot
    change an answer."""

    _held: set[int]
    """The literals that hold everywhere (:meth:`establish`): stated once into
    each solver whose constraints they guard, never passed by a query."""

    _units: dict[int, set[int]]
    """The held literals stated into each component's solver, by root."""

    _span: int
    """Total magnitude of the constants assumed so far."""

    _scale: int
    """Largest coefficient magnitude assumed so far.

    With :attr:`_span` this says how far a bound the system implies can
    reach, which is where the upward probe stops and answers ``inf``.
    Crossing it only loosens the answer, so a ceiling set too low costs
    precision, never soundness.  There is no matching floor: a satisfiable
    system has some solution, so the downward probe always terminates.
    """

    _degraded: bool
    """Whether the query being answered has met an undecided call."""

    _inconsistent: bool
    """Whether `False` was stated outright: every query is then refuted."""

    _bounds: _Bounds
    """Propagated bounds over the constraints the held literals make hold:
    where each search starts."""

    _waiting: dict[int, list[Constraint | Fact]]
    """Constraints guarded by a literal not held, each under one such."""

    _layers: dict[tuple[int, ...], _Bounds]
    """:meth:`_bounds_under` by its literals, until the next statement."""

    def __init__(self, timeout_ms: int = 10_000, keep_trace: bool = False) -> None:
        self.timeout_ms = timeout_ms
        self.stats = SolverStats()
        self.keep_trace = keep_trace
        self.trace = []
        self._components = Unionfind()
        self._joined = set()
        self._seen = set()
        self._group = {}
        self._built = {}
        self._guards = {}
        self._held = set()
        self._units = {}
        self._span = 0
        self._scale = 1
        self._degraded = False
        self._inconsistent = False
        self._bounds = _Bounds()
        self._waiting = {}
        self._layers = {}

    # -- what a backend supplies -------------------------------------------

    def _new(self) -> S:
        """An empty solver."""
        raise NotImplementedError

    def _encode(self, into: S, constraint: Constraint | Fact) -> None:
        """State *constraint* into the solver *into*."""
        raise NotImplementedError

    def _encode_literal(self, into: S, literal: int) -> None:
        """State that *literal* holds into the solver *into*."""
        raise NotImplementedError

    def _check(
        self, into: S, literals: tuple[int, ...], bound: tuple[Term, int] | None = None,
    ) -> Status:
        """Is what *into* holds satisfiable where the literals *literals* hold,
        and, given *bound* ``(t, k)``, where ``t >= k``?"""
        raise NotImplementedError

    def _value(self, into: S, objective: Term) -> int | None:
        """*objective*'s value in the model of *into*'s last satisfiable
        check, where it has one."""
        raise NotImplementedError

    # -- components --------------------------------------------------------

    def _union(self, vs: set[int]) -> int:
        """Merge every component the variables *vs* touch into one, and
        return the root it now has.

        The side holding the most constraints survives, so the fewest move
        and its live solvers just learn what moved in.
        """
        roots = {self._components.add(v) for v in vs}
        root = max(roots, key=lambda r: len(self._group.get(r, ())))
        for other in roots - {root}:
            self._components.union(root, other)   # *root* stays the leader
            moved = self._group.pop(other, [])
            self._group.setdefault(root, []).extend(moved)
            self._guards.setdefault(root, set()).update(self._guards.pop(other, ()))
            live = self._built.get(root)
            if live is not None:
                for c in moved:
                    self._state(live, root, c)
            self._built.pop(other, None)
            self._units.pop(other, None)
        return root

    def _keys(self, *xs: Term | Formula) -> set[int]:
        """The component keys *xs* name: each atom's index, and a node's.
        Each node met for the first time is joined to its parts."""
        out: set[int] = set()
        for x in xs:
            if isinstance(x, Term):
                out |= self._term_keys(x)
            elif not isinstance(x, bool):
                self._join(x)
                out.add(x.index)
        return out

    def _term_keys(self, t: Term, stated: bool = True) -> set[int]:
        """*t*'s atoms, each node among them joined."""
        keys, nodes = self._atoms(t, stated)
        for n in nodes:
            self._join(n)
        return keys

    def _atoms(self, t: Term, stated: bool) -> tuple[set[int], list[Ite | App]]:
        """*t*'s atoms' indices, and those that are nodes; where *stated*, its
        constants count toward :attr:`_span` and its variables toward the
        statistics."""
        if stated:
            self._span += abs(t.const)
        keys, nodes = set(), []
        for a, k in t.coeffs:
            self._scale = max(self._scale, abs(k))
            if not isinstance(a, _Var):
                nodes.append(a)
            elif stated and a.index not in self._seen:
                self._seen.add(a.index)
                self.stats.variables += 1
            keys.add(a.index)
        return keys, nodes

    def _join(self, node: Node) -> None:
        """Merge *node*, and each node it is built from, into the component
        of its parts, once each: a formula's literal goes with it, so what
        assuming it says reaches every constraint it bears on."""
        todo = [node]
        while todo:
            x = todo.pop()
            if x.index in self._joined:
                continue
            self._joined.add(x.index)
            keys = {x.index}
            for p in _parts(x):
                match p:
                    case Term():
                        atoms, nodes = self._atoms(p, True)
                        keys |= atoms
                        todo.extend(nodes)
                    case bool():
                        pass
                    case int():
                        keys.add(p)
                    case Fn():
                        keys.add(p.index)
                    case _:
                        keys.add(p.index)
                        todo.append(p)
            root = self._union(keys)
            if isinstance(x, Lit):
                self._guards.setdefault(root, set()).add(x.literal)

    def assume(self, constraint: Constraint | Fact) -> None:
        start = time.perf_counter()
        self.stats.constraints += 1
        if isinstance(constraint, Constraint):
            named = self._keys(constraint.lhs, *constraint.rhs)
            # every constraint the store builds names at least one variable:
            # each of `le`/`ge`/`eq`/`le_max` takes a term the store minted
            assert named, f'constraint over no variable: {constraint}'
        else:
            named = self._keys(constraint.formula) | set(constraint.guard)
            if not named:
                # a `bool`, settled outright
                self._inconsistent |= constraint.formula is False
                self.stats.solver_time += time.perf_counter() - start
                return
        root = self._union(named)
        self._group.setdefault(root, []).append(constraint)
        self._guards.setdefault(root, set()).update(constraint.guard)
        # the backends are incremental: state it into the live solver rather
        # than discarding one that has already learned from its neighbours
        live = self._built.get(root)
        if live is not None:
            self._state(live, root, constraint)
        self._bounds.add(self._ready([constraint]))
        self._layers.clear()
        self.stats.solver_time += time.perf_counter() - start

    def establish(self, literal: int) -> None:
        start = time.perf_counter()
        self._held.add(literal)
        for root, live in self._built.items():
            if literal in self._guards.get(root, ()):
                self._state_literal(live, root, literal)
        self._bounds.add(self._ready(self._waiting.pop(literal, [])))
        self._layers.clear()
        self.stats.solver_time += time.perf_counter() - start

    def _ready(self, constraints: list[Constraint | Fact]) -> list[Constraint | Fact]:
        """Those of *constraints* whose literals are all held; each other
        waits on one that is not."""
        out = []
        for c in constraints:
            unheld = next((g for g in c.guard if g not in self._held), None)
            if unheld is None:
                out.append(c)
            else:
                self._waiting.setdefault(unheld, []).append(c)
        return out

    def _bounds_under(self, literals: tuple[int, ...]) -> _Bounds:
        """:attr:`_bounds`, with the constraints the held literals and
        *literals* together make hold."""
        layer = self._layers.get(literals)
        if layer is None:
            assumed = set(literals)
            extra = [c for g in literals for c in self._waiting.get(g, ())
                     if all(h in assumed or h in self._held for h in c.guard)]
            layer = self._bounds.under(extra) if extra else self._bounds
            self._layers[literals] = layer
        return layer

    def _state(self, into: S, root: int, constraint: Constraint | Fact) -> None:
        """Encode *constraint* into *into*, *root*'s solver, with each held
        literal it is guarded by."""
        self._encode(into, constraint)
        for g in constraint.guard:
            if g in self._held:
                self._state_literal(into, root, g)

    def _state_literal(self, into: S, root: int, literal: int) -> None:
        units = self._units.setdefault(root, set())
        if literal not in units:
            units.add(literal)
            self._encode_literal(into, literal)

    def _root(self, named: set[int]) -> int:
        """The one component holding the variables *named*, merged where
        they span several; ``-1``, holding nothing, where *named* is empty.

        An objective spanning several components names no single one, so its
        solver would be built from scratch every time.  What is asked
        together will be asked together again, and merging does not change
        any answer.
        """
        roots = {self._components.add(v) for v in named}
        if len(roots) > 1:
            return self._union(named)
        return min(roots, default=-1)

    def _solver_for_vars(self, named: set[int]) -> S:
        """A solver holding just what can bear on the variables *named*.

        A constraint reaching none of them cannot move a bound over them, so
        leaving it out is exact, not an approximation -- and most of them
        reach nothing, so most never need encoding at all.
        """
        root = self._root(named)
        cached = self._built.get(root)
        if cached is not None:
            return cached
        s = self._new()
        self._units[root] = set()
        for c in self._group.get(root, ()):
            self._state(s, root, c)
        self._built[root] = s
        return s

    # -- queries -----------------------------------------------------------

    def maximize(
        self, objectives: Sequence[Term], assuming: frozenset[int] = frozenset(),
        above: Sequence[int | None] | None = None,
    ) -> list[int | float]:
        keys = [self._term_keys(t, stated=False) for t in objectives]
        named = set().union(*keys)
        if self._inconsistent:
            return [-math.inf] * len(objectives)
        with self._query(named):
            # each objective alone, against its own component: merging every
            # component a query happens to name would only grow later queries
            out = []
            for t, vs, stale in zip(objectives, keys, above or [None] * len(objectives), strict=True):
                literals = self._assumed(vs, assuming)
                bound = self._bounds_under(literals).maximum(t)
                start = bound if isinstance(bound, int) else None
                if stale is not None:
                    start = stale if start is None else min(start, stale)
                out.append(self._bisect(self._solver_for_vars(vs), t, literals, start))
            return out

    def reaches(
        self, objective: Term, k: int, assuming: frozenset[int] = frozenset(),
    ) -> bool:
        named = self._term_keys(objective, stated=False)
        if self._inconsistent:
            return False
        with self._query(named):
            literals = self._assumed(named, assuming)
            if self._bounds_under(literals).maximum(objective) < k:
                return False
            return self._reaches(self._solver_for_vars(named), objective, k, literals)

    def find(
        self, objective: Term, k: int | None, assuming: frozenset[int] = frozenset(),
    ) -> int | float | None:
        named = self._term_keys(objective, stated=False)
        if self._inconsistent:
            return None
        with self._query(named):
            literals = self._assumed(named, assuming)
            solver = self._solver_for_vars(named)
            status = self._status(solver, literals, None if k is None else (objective, k))
            if status is Status.UNSAT:
                return None
            if status is not Status.SAT:
                return math.inf
            found = self._value(solver, objective)
            return math.inf if found is None else found

    def _guarding(self, named: set[int], assuming: frozenset[int]) -> frozenset[int]:
        """The literals of *assuming* the component of *named* is guarded by."""
        return assuming & self._guards.get(self._root(named), set())

    def _assumed(self, named: set[int], assuming: frozenset[int]) -> tuple[int, ...]:
        """:meth:`_guarding`, but for the literals held, which the component's
        solver already states."""
        return tuple(sorted(self._guarding(named, assuming) - self._held))

    @contextmanager
    def _query(self, named: set[int]) -> Iterator[None]:
        """Count and time one query over the variables *named*, and trace it
        where :attr:`keep_trace`."""
        start = time.perf_counter()
        self._degraded = False
        try:
            yield
        finally:
            seconds = time.perf_counter() - start
            self.stats.queries += 1
            self.stats.degraded += self._degraded
            self.stats.solver_time += seconds
            if self.keep_trace:
                self.trace.append(QueryRecord(self._size(named), seconds))

    def _size(self, named: set[int]) -> int:
        """How many constraints the components of *named* hold: what a query
        over them saw, whether asked of one solver or of one per component."""
        roots = {self._components.add(v) for v in named}
        return sum(len(self._group.get(r, ())) for r in roots)

    def _record(self, status: Status) -> Status:
        """Note a backend call's result: an undecided one degrades the query
        it serves."""
        self.stats.checks += 1
        if status is Status.UNKNOWN:
            self._degraded = True
        return status

    def _status(
        self, into: S, literals: tuple[int, ...], bound: tuple[Term, int] | None = None,
    ) -> Status:
        return self._record(self._check(into, literals, bound))

    def _reaches(
        self, solver: S, objective: Term, k: int, literals: tuple[int, ...],
    ) -> bool:
        """Can the objective reach *k*?

        An undecided check reads as ``True``, which widens the bracket and
        so the answer -- the direction a backend that cannot answer must
        fail in."""
        return self._status(solver, literals, (objective, k)) is not Status.UNSAT

    def _ceiling(self, objective: Term) -> int:
        """How far a bound on *objective* can reach: the constants either
        side, scaled by the widest coefficient over them."""
        scale = self._scale
        for _, k in objective.coeffs:
            scale = max(scale, abs(k))
        return (self._span + abs(objective.const)) * scale

    def _bisect(
        self, solver: S, objective: Term, literals: tuple[int, ...], above: int | None = None,
    ) -> int | float:
        """The maximum by refutation: ``max >= k`` is one satisfiability
        question, and monotone in *k*, so a bracket and a bisection inside it
        settle it in a handful of cheap checks.

        The first check carries a model, and the objective's value there is
        one it genuinely attains, so the bracket starts from a real lower
        bound; doubling to widen keeps the search logarithmic.

        With *above*, a proven upper bound, the first check asks whether it is
        reached, which settles the maximum; otherwise it tops the bracket.

        Sound because ``unsat`` is never spurious: every ``k`` it rules out is
        a genuine upper bound, so the answer is never below the true maximum.
        """

        if above is not None and self._reaches(solver, objective, above, literals):
            self.stats.confirmed += 1
            return above

        status = self._status(solver, literals)
        if status is Status.UNSAT:
            return -math.inf
        if status is not Status.SAT:
            return math.inf if above is None else above

        ceiling = self._ceiling(objective)

        # start from a value the objective actually takes, so the bracket does
        # not have to be walked to from zero
        found = self._value(solver, objective)
        lo = found if found is not None else 0

        if above is not None and above > lo:
            hi = above
        else:
            # past the ceiling is unbounded, which one check settles
            top = ceiling + 1
            if self._reaches(solver, objective, top, literals):
                return math.inf
            # widen upward by doubling the gap until the objective cannot reach
            step, hi = 1, lo + 1
            while hi < top and self._reaches(solver, objective, hi, literals):
                lo, step = hi, step * 2
                hi = min(lo + step, top)

        # invariant: reaches(lo), not reaches(hi); the maximum is in [lo, hi)
        while hi - lo > 1:
            mid = lo + (hi - lo) // 2
            if self._reaches(solver, objective, mid, literals):
                lo = mid
            else:
                hi = mid
        return lo
