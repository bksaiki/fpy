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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from enum import Enum, auto
from typing import NamedTuple, Protocol, cast

from ...utils import Unionfind

__all__ = [
    'And',
    'App',
    'Cmp',
    'Fn',
    'Formula',
    'Iff',
    'Implies',
    'IntVar',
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
class IntVar:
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
    def from_coeffs(coeffs: 'dict[Atom, int]', const: int) -> 'Term':
        """`sum(c * x) + const`, in the canonical order."""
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
        return Term.from_coeffs(coeffs, self.const + other.const)

    __radd__ = __add__

    def __neg__(self) -> 'Term':
        return Term(tuple((v, -c) for v, c in self.coeffs), -self.const)

    def __sub__(self, other: 'Term | int') -> 'Term':
        return self + (-other)

    def __rsub__(self, other: 'Term | int') -> 'Term':
        return (-self) + other

    def __mul__(self, k: int) -> 'Term':
        if not isinstance(k, int):
            return NotImplemented
        return Term.from_coeffs({v: c * k for v, c in self.coeffs}, self.const * k)

    __rmul__ = __mul__

    def __repr__(self) -> str:
        parts = [f'{c}*{v}' if c != 1 else str(v) for v, c in self.coeffs]
        if self.const or not parts:
            parts.append(str(self.const))
        return ' + '.join(parts)


class Rel(Enum):
    """A comparison's relation to zero."""

    LE = auto()
    EQ = auto()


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


type Atom = IntVar | Ite | App
type Node = Ite | App | Pred | Lit | Cmp | And | Or | Not | Implies | Iff | Select
type Formula = bool | Pred | Lit | Cmp | And | Or | Not | Implies | Iff | Select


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

    def _node[N: Node](self, make: Callable[[int], N], *key: object) -> N:
        """The node *key* names, made by *make* from a fresh index the first
        time; the key leads with the node's kind, so the cast holds."""
        node = self._nodes.get(key)
        if node is None:
            node = self._nodes[key] = make(self._next())
        return cast(N, node)

    def var(self, name: str) -> Term:
        return Term(((IntVar(self._next(), name), 1),), 0)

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


def _nodes_in(x: Node) -> list[Node]:
    """The nodes *x* is built from directly, through its terms' atoms too."""
    out: list[Node] = []
    for p in _parts(x):
        match p:
            case Term():
                out.extend(a for a, _ in p.coeffs if not isinstance(a, IntVar))
            case bool() | int() | Fn():
                pass
            case Pred() | Lit() | Cmp() | And() | Or() | Not() | Implies() | Iff() | Select():
                out.append(p)
            case _:
                raise RuntimeError(f'unreachable: {p}')
    return out


BIG = 1 << 20
"""Past any digit position a format reaches: where a search with no cap
stops, reading anything beyond as unbounded."""


@dataclass
class SolverStats:
    """What a backend has done, and the time it took."""

    solver_time: float = 0.0
    """Seconds in the backend: stating formulas, which the backends encode
    into live solvers as they arrive, and answering queries."""
    queries: int = 0
    """Questions asked: calls to `satisfiable`, `reaches`, `find` and
    `maximize`."""
    degraded: int = 0
    """Queries with an answer loosened because the backend could not decide: a timeout or an
    unknown."""
    constraints: int = 0
    """Calls to :meth:`Solver.assume`."""
    checks: int = 0
    """Satisfiability checks: a query is none or more."""
    variables: int = 0
    """Distinct variables the stated formulas name."""

    def __add__(self, other: 'SolverStats') -> 'SolverStats':
        return SolverStats(*(a + b for a, b in zip(astuple(self), astuple(other))))


class QueryRecord(NamedTuple):
    """One query, as :attr:`MeasuredSolver.trace` keeps it."""

    constraints: int
    """Formulas in the components it was asked of: all the backend saw."""
    seconds: float
    """Time in the backend answering it."""


class Solver(Protocol):
    """Backend interface.

    Incremental: a system states each formula once, as it is made, and asks
    many questions of what has accumulated.  Each answer can be relied on in
    one direction: a refutation is never spurious, and a question a backend
    cannot decide is answered as though anything were possible.
    """

    def assume(self, formula: Formula) -> None:
        """State *formula*.  What is stated only ever narrows."""
        ...

    def satisfiable(self, assuming: frozenset[int] = frozenset()) -> bool:
        """Can what was stated hold where the literals *assuming* do?"""
        ...

    def maximize(
        self, objective: Term, assuming: frozenset[int] = frozenset(),
        floor: float = -math.inf, ceil: float = math.inf,
    ) -> int | float:
        """The greater of *floor* and the greatest value *objective* takes where
        the literals *assuming* hold: *floor* where nothing is greater, *ceil*
        once it reaches *ceil* (or :data:`BIG` where *ceil* is infinite)."""
        ...


class MeasuredSolver(Solver, Protocol):
    """A backend that records statistics and, optionally, a query trace (for
    evaluation only)."""

    stats: SolverStats
    """What the backend has done so far."""

    trace: list[QueryRecord]
    """Each query the backend answered, in order, where it was built to keep
    them (``keep_trace``); empty otherwise."""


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


def _affine(f: Formula) -> tuple[_Linear, ...]:
    """The affine forms *f* states outright: its comparisons, as conjuncts."""
    out: tuple[_Linear, ...] = ()
    for g in f.args if isinstance(f, And) else (f,):
        if isinstance(g, Cmp):
            t = g.term
            form = tuple((v.index, c) for v, c in t.coeffs)
            out += ((form, t.const),)
            if g.op is Rel.EQ:
                out += ((tuple((v, -c) for v, c in form), -t.const),)
    return out


class _Bounds:
    """Interval bounds on each variable, propagated from the comparisons
    stated outright.

    Each step deduces a bound from one comparison and the bounds of its other
    variables, so every bound holds of every solution wherever propagation
    stops: stopping early costs precision, never soundness.  Formulas are
    only ever added, so bounds only tighten, and each addition propagates
    from the current ones.
    """

    upper: dict[int, int | float]
    lower: dict[int, int | float]

    _forms: dict[Formula, tuple[_Linear, ...]]
    """Each formula's affine forms."""

    _uses: dict[int, list[Formula]]
    """The formulas naming each variable."""

    def __init__(self) -> None:
        self.upper = {}
        self.lower = {}
        self._forms = {}
        self._uses = {}

    def maximum(self, t: Term) -> int | float:
        """An upper bound on *t*."""
        out: int | float = t.const
        for v, c in t.coeffs:
            out += c * (self.upper.get(v.index, math.inf) if c > 0
                        else self.lower.get(v.index, -math.inf))
        return out

    def add(self, f: Formula) -> None:
        forms = _affine(f)
        if not forms:
            return
        self._forms[f] = forms
        for v in {v for coeffs, _ in forms for v, _ in coeffs}:
            self._uses.setdefault(v, []).append(f)
        queue = [f]
        queued = {f}
        revisions: dict[int, int] = {}
        while queue:
            g = queue.pop()
            queued.discard(g)
            for form in self._forms[g]:
                for v, is_upper, k in self._from(form):
                    side = self.upper if is_upper else self.lower
                    old = side.get(v, math.inf if is_upper else -math.inf)
                    if (k < old if is_upper else k > old) and revisions.get(v, 0) < _REVISIONS:
                        side[v] = k
                        revisions[v] = revisions.get(v, 0) + 1
                        for user in self._uses.get(v, ()):
                            if user not in queued:
                                queued.add(user)
                                queue.append(user)

    def _from(self, form: _Linear) -> Iterator[tuple[int, bool, int]]:
        """``(var, is_upper, bound)``: the bounds *form* gives each of its
        variables from the others'."""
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


class _ComponentSolver[S, E]:
    """What every backend shares: components, encoding, the searches, and
    the statistics.

    A backend supplies its solver for one component (*S*), its expressions
    (*E*), and :meth:`_new`, :meth:`_add`, :meth:`_check`, :meth:`_value`,
    :meth:`_var`, :meth:`_new_literal`, :meth:`_truth`, :meth:`_sum` and
    :meth:`_build`.
    """

    timeout_ms: int

    stats: SolverStats

    keep_trace: bool
    """Whether to record each query in :attr:`trace`."""

    trace: list[QueryRecord]

    _components: Unionfind[int]
    """Indices grouped into components: formulas that share no variable,
    node, function or literal cannot bear on each other, so they never meet a
    solver together."""

    _joined: set[int]
    """The nodes joined to the components of their parts."""

    _seen: set[int]
    """The variables named so far, for :attr:`SolverStats.variables`."""

    _group: dict[int, list[Formula]]
    """Formulas by component root, kept unencoded until asked for."""

    _built: dict[int, S]
    """Each component's solver, by root.  Each is encoded once and then
    learns incrementally."""

    _named: dict[int, set[int]]
    """The literals each component's formulas name, by root: a query passes
    only these, since an assumption nothing names cannot change an answer."""

    _degraded: bool
    """Whether the query being answered has met an undecided check."""

    _inconsistent: bool
    """Whether `False` was stated outright: every query is then refuted."""

    _bounds: _Bounds
    """Bounds propagated from what was stated: what a search starts from."""

    _terms: dict[Term, E]
    _nodes: dict[Node, E]
    _vars: dict[IntVar, E]
    _literals: dict[int, E]
    """Each term, node, variable and literal encoded, once each."""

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
        self._named = {}
        self._degraded = False
        self._inconsistent = False
        self._bounds = _Bounds()
        self._terms = {}
        self._nodes = {}
        self._vars = {}
        self._literals = {}

    # -- what a backend supplies -------------------------------------------

    def _new(self) -> S:
        """An empty solver."""
        raise NotImplementedError

    def _add(self, into: S, formula: E) -> None:
        """State the encoded *formula* into the solver *into*."""
        raise NotImplementedError

    def _check(self, into: S, literals: tuple[int, ...], bound: tuple[Term, int] | None = None) -> Status:
        """Is what *into* holds satisfiable where the literals *literals* hold,
        and, given *bound* ``(t, k)``, where ``t >= k``?"""
        raise NotImplementedError

    def _value(self, into: S, objective: Term) -> int | None:
        """*objective*'s value in the model of *into*'s last satisfiable
        check, where it has one."""
        raise NotImplementedError

    def _modeled(self, into: S, objective: Term, literals: tuple[int, ...]) -> int | None:
        """*objective*'s value in a model of *into*'s formulas in which the
        literals *literals* are true, where one is at hand: a value it
        reaches."""
        return None

    def _var(self, v: IntVar) -> E:
        """A new integer constant for *v*."""
        raise NotImplementedError

    def _new_literal(self, literal: int) -> E:
        """A new truth-valued constant for *literal*."""
        raise NotImplementedError

    def _truth(self, value: bool) -> E:
        raise NotImplementedError

    def _sum(self, coeffs: list[tuple[E, int]], const: int) -> E:
        """`sum(c * x) + const`."""
        raise NotImplementedError

    def _build(self, x: Node) -> E:
        """*x*, every node it is built from already encoded."""
        raise NotImplementedError

    # -- encoding ----------------------------------------------------------

    def _term(self, t: Term) -> E:
        out = self._terms.get(t)
        if out is None:
            out = self._terms[t] = self._sum([(self._atom(a), c) for a, c in t.coeffs], t.const)
        return out

    def _atom(self, a: Atom) -> E:
        if isinstance(a, IntVar):
            out = self._vars.get(a)
            if out is None:
                out = self._vars[a] = self._var(a)
            return out
        return self._node(a)

    def _formula(self, f: Formula) -> E:
        return self._truth(f) if isinstance(f, bool) else self._node(f)

    def _literal(self, literal: int) -> E:
        out = self._literals.get(literal)
        if out is None:
            out = self._literals[literal] = self._new_literal(literal)
        return out

    def _node(self, node: Node) -> E:
        """*node* encoded, each node it is built from first, without
        recursing: a chain of `Ite` can be deeper than Python's stack."""
        todo = [node]
        while todo:
            x = todo[-1]
            if x in self._nodes:
                todo.pop()
                continue
            missing = [n for n in _nodes_in(x) if n not in self._nodes]
            if missing:
                todo.extend(missing)
                continue
            todo.pop()
            self._nodes[x] = self._literal(x.literal) if isinstance(x, Lit) else self._build(x)
        return self._nodes[node]

    # -- components --------------------------------------------------------

    def _union(self, keys: set[int]) -> int:
        """Merge every component *keys* touch into one, and return the root
        it now has.

        The side holding the most formulas survives, so the fewest move and
        its live solver just learns what moved in.
        """
        roots = {self._components.add(k) for k in keys}
        root = max(roots, key=lambda r: len(self._group.get(r, ())))
        for other in roots - {root}:
            self._components.union(root, other)   # *root* stays the leader
            moved = self._group.pop(other, [])
            self._group.setdefault(root, []).extend(moved)
            self._named.setdefault(root, set()).update(self._named.pop(other, ()))
            live = self._built.get(root)
            if live is not None:
                for f in moved:
                    self._add(live, self._formula(f))
            self._built.pop(other, None)
        return root

    def _term_keys(self, t: Term) -> set[int]:
        """*t*'s atoms, each node among them joined."""
        keys, nodes = self._atoms(t, False)
        for n in nodes:
            self._join(n)
        return keys

    def _atoms(self, t: Term, stated: bool) -> tuple[set[int], list[Ite | App]]:
        """*t*'s atoms' indices, and those that are nodes; where *stated*, its
        variables count toward the statistics."""
        keys, nodes = set(), []
        for a, _ in t.coeffs:
            if not isinstance(a, IntVar):
                nodes.append(a)
            elif stated and a.index not in self._seen:
                self._seen.add(a.index)
                self.stats.variables += 1
            keys.add(a.index)
        return keys, nodes

    def _join(self, node: Node) -> None:
        """Merge *node*, and each node it is built from, into the component
        of its parts, once each: a formula's literal goes with it, so what
        assuming it says reaches every formula it bears on."""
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
                    case Pred() | Lit() | Cmp() | And() | Or() | Not() | Implies() | Iff() | Select():
                        keys.add(p.index)
                        todo.append(p)
                    case _:
                        raise RuntimeError(f'unreachable: {p}')
            root = self._union(keys)
            if isinstance(x, Lit):
                self._named.setdefault(root, set()).add(x.literal)

    def _root(self, keys: set[int]) -> int:
        """The one component holding *keys*, merged where they span several;
        ``-1``, holding nothing, where *keys* is empty.

        What is asked together will be asked together again, and merging
        does not change any answer.
        """
        roots = {self._components.add(k) for k in keys}
        if len(roots) > 1:
            return self._union(keys)
        return min(roots, default=-1)

    def _solver_for(self, keys: set[int]) -> S:
        """The solver for the component of *keys*; other components cannot
        affect the answer."""
        root = self._root(keys)
        cached = self._built.get(root)
        if cached is not None:
            return cached
        s = self._new()
        for f in self._group.get(root, ()):
            self._add(s, self._formula(f))
        self._built[root] = s
        return s

    def assume(self, formula: Formula) -> None:
        start = time.perf_counter()
        self.stats.constraints += 1
        if isinstance(formula, bool):
            self._inconsistent |= not formula
        else:
            self._join(formula)
            root = self._union({formula.index})
            self._group.setdefault(root, []).append(formula)
            # add to the live solver incrementally
            live = self._built.get(root)
            if live is not None:
                self._add(live, self._formula(formula))
            self._bounds.add(formula)
        self.stats.solver_time += time.perf_counter() - start

    # -- queries -----------------------------------------------------------

    def satisfiable(self, assuming: frozenset[int] = frozenset()) -> bool:
        keys = set(assuming)
        if self._inconsistent:
            return False
        with self._query(keys):
            literals = self._assumed(keys, assuming)
            return self._status(self._solver_for(keys), literals) is not Status.UNSAT

    def reaches(self, objective: Term, k: int, assuming: frozenset[int] = frozenset()) -> bool:
        """Can *objective* reach *k* where the literals *assuming* hold?  One
        satisfiability check at most."""
        keys = self._term_keys(objective)
        if self._inconsistent:
            return False
        with self._query(keys):
            return self._reaches(self._solver_for(keys), objective, k, self._assumed(keys, assuming))

    def find(
        self, objective: Term, k: int | None, assuming: frozenset[int] = frozenset(),
    ) -> int | float | None:
        """A value *objective* takes where it is at least *k* (where *k* is
        given) and the literals *assuming* hold: one satisfiability check, and
        its model.  ``None`` where there is none; ``math.inf`` where undecided,
        or where the model gives no value."""
        keys = self._term_keys(objective)
        if self._inconsistent:
            return None
        with self._query(keys):
            return self._find(self._solver_for(keys), objective, k, self._assumed(keys, assuming))

    def maximize(
        self, objective: Term, assuming: frozenset[int] = frozenset(),
        floor: float = -math.inf, ceil: float = math.inf,
    ) -> int | float:
        if floor >= ceil:
            return floor
        keys = self._term_keys(objective)
        if self._inconsistent:
            return floor
        with self._query(keys):
            return self._maximum(keys, objective, self._assumed(keys, assuming), floor, ceil)

    def _maximum(self, keys: set[int], objective: Term, literals: tuple[int, ...], floor: float, ceil: float,
                 ) -> int | float:
        """:meth:`maximize` in the component of *keys*: by bisection."""
        return self._search(self._solver_for(keys), objective, literals, floor, ceil)

    def _assumed(self, keys: set[int], assuming: frozenset[int]) -> tuple[int, ...]:
        """The literals of *assuming* the component of *keys* names."""
        return tuple(sorted(assuming & self._named.get(self._root(keys), set())))

    @contextmanager
    def _query(self, keys: set[int]) -> Iterator[None]:
        """Count and time one query over *keys*, and trace it where
        :attr:`keep_trace`."""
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
                self.trace.append(QueryRecord(self._size(keys), seconds))

    def _size(self, keys: set[int]) -> int:
        """How many formulas the components of *keys* hold: what a query over
        them saw."""
        roots = {self._components.add(k) for k in keys}
        return sum(len(self._group.get(r, ())) for r in roots)

    def _status(self, into: S, literals: tuple[int, ...], bound: tuple[Term, int] | None = None) -> Status:
        """One check; an undecided one degrades the query it serves."""
        self.stats.checks += 1
        status = self._check(into, literals, bound)
        if status is Status.UNKNOWN:
            self._degraded = True
        return status

    def _reaches(self, solver: S, objective: Term, k: int, literals: tuple[int, ...]) -> bool:
        """Can the objective reach *k*?  Past the propagated bound it cannot;
        an undecided check reads as ``True``."""
        if self._bounds.maximum(objective) < k:
            return False
        return self._status(solver, literals, (objective, k)) is not Status.UNSAT

    def _find(self, solver: S, objective: Term, k: int | None, literals: tuple[int, ...]) -> int | float | None:
        if k is not None and self._bounds.maximum(objective) < k:
            return None
        status = self._status(solver, literals, None if k is None else (objective, k))
        if status is Status.UNSAT:
            return None
        if status is not Status.SAT:
            return math.inf
        found = self._value(solver, objective)
        return math.inf if found is None else found

    def _search(
        self, solver: S, objective: Term, literals: tuple[int, ...], floor: float, ceil: float,
    ) -> int | float:
        """The maximum by refutation: ``max >= k`` is one satisfiability
        question, and monotone in *k*.

        First a model at hand: past the cap, the cap is the answer.  Then the
        cap: reached, that is the answer; refuted, the search has a top to
        close in from.  Then a value past *floor* and the model's, from a new
        model; with no cap, a nearer top in growing steps, each model's value
        moving the bottom up; then halving.  Sound because a refutation is
        never spurious: every ``k`` ruled out is a genuine upper bound.
        """
        top = int(ceil) if not math.isinf(ceil) else BIG
        seen = self._modeled(solver, objective, literals)
        if seen is not None and seen >= top:
            return ceil
        if self._reaches(solver, objective, top, literals):
            return ceil
        start = floor if seen is None else max(floor, seen)
        found = self._find(solver, objective, None if math.isinf(start) else int(start) + 1, literals)
        if found is None:
            return start
        if found >= top:
            return ceil
        lo = int(found)
        step, hi = 1, top
        while math.isinf(ceil) and lo + step < hi:
            found = self._find(solver, objective, lo + step, literals)
            if found is None:
                hi = lo + step
            else:
                lo, step = max(lo + step, int(found) if not math.isinf(found) else lo + step), step * 2
        # invariant: reaches(lo), not reaches(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self._reaches(solver, objective, mid, literals):
                lo = mid
            else:
                hi = mid
        return lo
