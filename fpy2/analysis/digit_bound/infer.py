"""
Digit-bound inference over an FPy program.

Each real-valued expression and definition gets two integer variables:
``msb``, an upper bound on ``logb`` of its value, and ``lsb``, a lower bound
on the position of its least significant digit.  Constraints relate them, and
their difference answers the one question this analysis exists for --

    precision of v  =  max(msb(v) - lsb(v) + 1)

-- which for a rounded value is the precision of the fixed-point result.  See
``docs/todos/digit-bound.md``.

A reduced product with :class:`fpy2.analysis.FormatInfer`, iterated to a
fixpoint: its formats bound the terms here, restated each round by
:attr:`DigitBoundAnalysis.refine`, and it consumes the precisions derived here.
Nothing here builds a :class:`Format`, and nothing in the format lattice names a
term.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import KW_ONLY, dataclass, field, replace
from enum import Enum, auto
from fractions import Fraction
from typing import Any, Protocol

from ...ast.accessors import subblocks, subexprs
from ...ast.fpyast import *
from ...ast.visitor import DefaultVisitor
from ...function import Function
from ...interpret.value import unwrap_foreign
from ...number import (
    Context,
    EFloatContext,
    MPBFixedContext,
    MPBFloatContext,
    MPFloatContext,
    MPSFloatContext,
    OverflowMode,
    RoundingMode,
)
from ...number.context.context import SizedContext
from ...number.context.mp_fixed import MPFixedContext
from ...number.context.real import RealContext
from ...types import ListType, RealType
from ..alias import Alias, Region
from ..array_size import ArraySizeAnalysis, ArraySizeBound, ListSize, concrete_size
from ..context_use import ContextScope, ContextUseAnalysis, PartialContext
from ..define_use import DefineUse, DefineUseAnalysis
from ..reaching_defs import AssignDef, Definition, DefSite, PhiDef
from ..type_infer import TypeAnalysis
from ..value_class import ValueClass, ValueClassAnalysis, ValueClassInfer
from .spaces import Binder, Elements, IndexSpaces, Key
from .store import DigitBoundStore, Term

__all__ = [
    'Bounds',
    'DigitBoundAnalysis',
    'DigitBoundInfer',
    'DigitBoundParams',
    'FormatView',
    'Terms',
]

type _Operand = int | Definition
"""A range operand's identity: a literal by its value, a variable by its
definition."""


@dataclass(frozen=True)
class _Range:
    """`range(start, stop, step)`."""

    start: _Operand
    stop: _Operand
    step: _Operand = 1


@dataclass(frozen=True)
class _Elts:
    """The elements `start + step * k` for `k` over `range(n)`."""

    start: _Operand
    step: _Operand
    n: _Operand


@dataclass(frozen=True)
class _Witness:
    """An index an existential picks -- an aggregate's worst element, a loop's
    iteration before, an element's writer -- by the `id` of what picks it."""

    loc: int | tuple[int, int]


@dataclass(frozen=True)
class _Last:
    """A loop's last iteration, by the loop's `id`."""

    loc: int


@dataclass(frozen=True)
class _Read:
    """Reads at *binder*'s index of lists the invariant keeps from
    corresponding with it (digit-bound.md, "Element reads")."""

    binder: Key


@dataclass(frozen=True)
class _Apart:
    """An index set enumerated by a binder nested with the one enumerating it
    first: the *n*-th such, apart from the rest."""

    loc: _Range | _Elts
    n: int


type _IndexKey = _Range | _Elts | _Witness | _Last | _Read | _Apart
"""An index set a copy is taken over."""


@dataclass
class _IndexSet:
    """One copy of some variables at another index: a part, an element read,
    or a witness."""

    tag: str
    binders: tuple[Key, ...] = ()
    """The binders the copy varies with."""
    elements: set[Key] = field(default_factory=set)
    """The spaces the copy moves over."""
    subst: dict[int, Term] = field(default_factory=dict)
    literals: dict[int, int] = field(default_factory=dict)
    """The literals renamed onto it that no variable owns."""
    done: set[int] = field(default_factory=set)
    """The constraints replayed onto it."""
    through_literal: set[int] = field(default_factory=set)
    """The variables copied onto it only through a literal (see
    :meth:`DigitBoundStore.instance`)."""
    minted: int = 0
    """How many of :attr:`subst`'s copies have their index spaces."""


class _BoundKind(Enum):
    """Which range of a format bounds a term, and from which side."""

    LOGB_UPPER = auto()
    """The term is at most the greatest finite `logb`."""
    LOGB_LOWER = auto()
    """The term is at least the least finite `logb`."""
    INT_RANGE = auto()
    """The term is within the integer range."""

    def bounds(self, view: 'FormatView', loc: Expr | Definition) -> tuple[int | None, int | None]:
        match self:
            case _BoundKind.LOGB_UPPER:
                return None, view.logb_range(loc)[1]
            case _BoundKind.LOGB_LOWER:
                return view.logb_range(loc)[0], None
            case _BoundKind.INT_RANGE:
                return view.int_range(loc) or (None, None)
            case _:
                raise RuntimeError(f'unreachable: {self}')


class _Fact(Enum):
    """A fact about a format, which a literal stands for."""

    FINITE = auto()
    """Every value is finite."""
    ZERO = auto()
    """Every value is a zero."""
    NO_DIGITS = auto()
    """No value is finite and non-zero."""
    NO_FINITE = auto()
    """No value is finite."""
    EXACT_INT = auto()
    """The integer result is represented exactly by its context, as its
    integer range shows (:func:`_range_exact`)."""
    EXACT = auto()
    """The rounding leaves the exact result as it is."""

    def holds(self, view: 'FormatView', loc: Expr | Definition) -> bool:
        match self:
            case _Fact.FINITE:
                return not view.has_non_finite(loc)
            case _Fact.ZERO:
                return view.int_value(loc) == 0
            case _Fact.NO_DIGITS:
                return not view.has_digits(loc)
            case _Fact.NO_FINITE:
                return not view.has_finite(loc)
            case _Fact.EXACT_INT:
                assert isinstance(loc, Expr)
                return _range_exact(_resolved_ctx(view, loc), view.int_range(loc))
            case _Fact.EXACT:
                assert isinstance(loc, Expr)
                return view.rounds_exactly(loc)
            case _:
                raise RuntimeError(f'unreachable: {self}')


@dataclass
class _Waiting:
    """A statement guarded by fact literals, made once every one holds."""

    literals: tuple[int, ...]
    state: Callable[[tuple[int, ...]], None]
    """Makes the statement, given the literals as its guard."""
    done: bool = False


@dataclass
class _FactSite:
    """A literal standing for a fact about *loc*'s format, established once a
    view proves it.  No binder keys: the fact holds at every index."""

    literal: int
    loc: Expr | Definition
    fact: _Fact
    waiting: list[_Waiting] = field(default_factory=list)
    """The statements waiting for it to hold (:meth:`_DigitBoundInferInstance._when`)."""


@dataclass
class _FormatBoundSite:
    """Where a format bounds a term: restated from each view
    :meth:`DigitBoundAnalysis.refine` is given."""

    term: Term
    loc: Expr | Definition
    kind: _BoundKind
    arms: tuple[int, ...]
    """The literals of the `if` arms around *loc*."""
    low: tuple[int, ...]
    """The literals a lower bound holds under, beside *arms*."""
    low_where_finite: bool
    """Whether the lower bound also holds wherever *loc* is finite, *low*
    aside."""
    lo: int | None = None
    hi: int | None = None
    """The tightest bounds stated so far."""


@dataclass
class Terms:
    """What a value names in the store.

    ``msb`` and ``lsb`` bracket it from above and below; their difference is
    its precision.  ``value`` is the exact value, for the integer-valued
    expressions a rounding position is built from, and is filled lazily since a
    context expression is not part of the walk.

    For a *list* all three describe an arbitrary element, as ``ListFormat`` does
    for formats: a fact stated about one is a claim about every element.
    """

    msb: Term | None = None
    lsb: Term | None = None
    value: Term | None = None


@dataclass(frozen=True)
class Bounds:
    """What the store can say about a value.  Turning these into a
    :class:`Format` is the format domain's business."""

    prec: int | float
    """significant digits, never more than *exp* and *mag* leave room for"""

    exp: int | float
    """position of the least significant digit"""

    mag: int | float
    """the value is below ``2 ** (mag + 1)``"""


@dataclass(frozen=True)
class DigitBoundParams:
    """A callee's parameters as a caller bound them: the constraint system,
    and one term per parameter in it.

    The digit-bound analogue of :attr:`FunctionFormat.arg_fmts`, and it
    cannot take that shape: a relation *between* two arguments -- ``n`` is
    ``xs``'s greatest exponent less twelve -- lives in the store and reduces
    to no per-argument bound, so the terms travel with the system that gives
    them meaning.
    """

    store: DigitBoundStore
    args: tuple[Terms, ...]
    assume: frozenset[int] = frozenset()
    """The literals every call reaching the callee proved, which hold
    wherever its body runs."""
    outer: tuple[Key, ...] = ()
    """The caller's binders around the call, which the callee varies with."""
    elements: tuple[tuple[Key, ...], ...] = ()
    """Each list argument's element spaces, which its parameter's are."""


@dataclass
class DigitBoundAnalysis:
    """Result of digit-bound inference: the constraint system, and what names it."""

    by_expr: dict[Expr, Terms] = field(default_factory=dict)
    """the terms naming each expression"""
    by_def: dict[Definition, Terms] = field(default_factory=dict)
    """the terms naming each definition"""
    by_call: dict[Call, 'DigitBoundAnalysis'] = field(default_factory=dict)
    """the callee's analysis at each call site"""
    ret_elements: tuple[Key, ...] = ()
    """The element spaces of a list it returns."""
    ret: Terms = field(default_factory=Terms)
    """the terms naming the return value"""
    ret_fields: tuple[Terms | None, ...] | None = None
    """The result's fields, where it is a tuple."""
    assume_at: Callable[[Expr], frozenset[int]] = lambda _e: frozenset()
    """The guard literals that hold wherever an expression is evaluated."""
    refine: Callable[['FormatView'], bool] = lambda _v: False
    """Restate every format bound and fact, callees' included, from a later
    view of the same function; whether any tightened."""
    _: KW_ONLY
    func: FuncDef
    """the function analyzed"""
    view: 'FormatView'
    """the formats the walk started from; :attr:`refine` restates from later ones"""
    params: DigitBoundParams
    """The binding this function was walked under, so the same one can be
    replayed on a specialized copy of it."""
    classes: ValueClassAnalysis | None
    """the value classes it was given; `None` for none"""

    @property
    def store(self) -> DigitBoundStore:
        return self.params.store

    def query_at(self, e: Expr) -> frozenset[int]:
        """The literals a query about *e* assumes: what holds wherever it is
        evaluated, and that the instance asked about is finite and non-zero
        (digit-bound.md, section 5)."""
        terms = self.by_expr.get(e)
        own = () if terms is None or terms.msb is None else self.store.finite(terms.msb)
        return self.assume_at(e) | frozenset(own)

    def bounds(self, e: Expr) -> Bounds | None:
        """*e*'s precision, digit position and magnitude, each infinite where
        the store leaves it open (an open magnitude is a format with
        `b = inf`).  ``None`` where all three are open.
        """
        terms = self.by_expr.get(e)
        if terms is None or terms.msb is None or terms.lsb is None:
            return None
        prec, exp, mag = self.store.digit_bounds(terms.msb, terms.lsb, self.query_at(e))
        if math.isinf(prec) and math.isinf(exp) and math.isinf(mag):
            return None
        # The three are independent maxima and need not be attained together,
        # so a precision can exceed what the other two leave room for.  Each is
        # sound alone, but only the narrowed precision names a real format.
        return Bounds(min(prec, mag - exp + 1), exp, mag)


class FixedView(Protocol):
    """What the walk reads from the format domain to decide which terms and
    index spaces exist: format inference's first round, which digit-bound
    inference does not influence.  :class:`fpy2.analysis.FormatAnalysis`
    satisfies it structurally, so neither module imports the other.
    """

    type_info: TypeAnalysis
    ctx_use: ContextUseAnalysis
    array_size: ArraySizeAnalysis

    scopes: dict[ContextScope, Context | PartialContext]
    """Each context scope's resolved context, concrete or partial."""

    def int_value(self, loc: Expr | Definition) -> int | None:
        """The value, when it is exactly one integer."""
        ...

    def int_range(self, loc: Expr | Definition) -> tuple[int, int] | None:
        """The least and greatest values, when only integers are held.  The
        walk reads only whether it is known; the range itself is a format
        bound."""
        ...

    def view_of_call(self, e: Call) -> 'FixedView | None':
        """The view for *e*'s callee, or ``None`` when it was not analyzed."""
        ...


class FormatView(FixedView, Protocol):
    """What digit-bound inference reads from the format domain, and all it
    reads: :class:`FixedView`, and the readings that bound a term or state a
    fact, which a later round may tighten."""

    def logb_range(self, loc: Expr | Definition) -> tuple[int | None, int | None]:
        """``logb``'s least and greatest value, where each is finite."""
        ...

    def has_finite(self, loc: Expr | Definition) -> bool:
        """Does *loc*'s format hold any finite value?"""
        ...

    def has_non_finite(self, loc: Expr | Definition) -> bool:
        """Can *loc* be an infinity or NaN?"""
        ...

    def has_digits(self, loc: Expr | Definition) -> bool:
        """Does *loc*'s format hold a finite non-zero value?"""
        ...

    def rounds_exactly(self, e: Expr) -> bool:
        """Does *e*'s rounding leave its exact result as it is?"""
        ...

    def view_of_call(self, e: Call) -> 'FormatView | None':
        """The view for *e*'s callee, or ``None`` when it was not analyzed."""
        ...


_FLOAT_CTXS = (EFloatContext, MPFloatContext, MPBFloatContext, MPSFloatContext)
"""Float formats: a rounding to one keeps its operand's binade or carries."""


_PROPAGATING = (Add, Sub, Mul, Neg, Abs, Round, Cast, Hypot, Fma, Trunc, Floor, Ceil, RoundInt, NearbyInt)
"""Operations whose result is not finite where an operand is not, and is
finite but for an overflow where every operand is."""

_NEAREST = (RoundingMode.RNE, RoundingMode.RNA)
"""The modes rounding to nearest: a value below half the least subnormal
rounds to zero, so none carries further than one binade."""


def _round_will_carry(rm: RoundingMode | None) -> bool:
    """Whether rounding under *rm* can carry out of the top binade.

    Only ``RTZ`` never increases a magnitude; every other mode carries on at
    least one sign, and this domain does not track sign.  An unresolved mode
    has to be assumed to carry.  ``RTO`` is not excepted; see
    ``TestRoundCarry``.
    """
    return rm is not RoundingMode.RTZ


def _placed(block: StmtBlock, loops: tuple[Stmt, ...] = ()) -> Iterator[tuple[Stmt, tuple[Stmt, ...]]]:
    """Every statement in *block*, in program order, with the loops around it."""
    for s in block.stmts:
        yield s, loops
        inner = (*loops, s) if isinstance(s, WhileStmt | ForStmt) else loops
        for _, sub in subblocks(s):
            yield from _placed(sub, inner)


def _stmts(block: StmtBlock) -> Iterator[Stmt]:
    """Every statement in *block*, nested ones included."""
    return (s for s, _ in _placed(block))


def _exprs(node: Stmt | Expr) -> Iterator[Expr]:
    """Every expression in *node*, not in a block it holds."""
    for _, _, e in subexprs(node):
        yield e
        yield from _exprs(e)


def _written_params(fn: FuncDef) -> frozenset[int]:
    """The parameters whose lists *fn* may store into."""
    alias = Alias.analyze(fn)
    return frozenset(i for i, r in alias.param_regions().items() if alias.may_write(r))


def _is_empty_alloc(d: Definition) -> bool:
    """Was *d* defined by `fp.empty(...)` -- holding no element to describe?"""
    return isinstance(d.site, Assign) and isinstance(d.site.expr, Empty)


def _encloses(outer: tuple[Stmt, ...] | None, inner: tuple[Stmt, ...]) -> bool:
    """Whether the loops *outer* are the outermost of *inner*."""
    return outer is not None and inner[:len(outer)] == outer


def _all[T](ts: Iterable[T | None]) -> list[T] | None:
    """*ts* as a list, or `None` if any is missing."""
    out: list[T] = []
    for t in ts:
        if t is None:
            return None
        out.append(t)
    return out


def _size(bound: ArraySizeBound) -> int | None:
    """*bound*'s length, when it is statically known."""
    return concrete_size(bound.size) if isinstance(bound, ListSize) else None


def _binade_of(c: Fraction) -> int:
    """`floor(log2 c)`, for ``c > 0``."""
    k = c.numerator.bit_length() - c.denominator.bit_length()
    return k - 1 if Fraction(2) ** k > c else k


def _resolved_ctx(view: FixedView, e: Expr) -> object:
    """The context *e* is evaluated under, resolved, or `None`."""
    if e not in view.ctx_use.use_to_scope:
        return None
    scope = view.ctx_use.find_scope_from_use(e)
    return view.scopes.get(scope, scope.ctx)


def _overflow_lands_finite(ctx: object) -> bool:
    """Can a rounding under *ctx* take a value past its largest to a finite
    one -- the largest, a saturated or a wrapped value -- rather than an
    infinity, a NaN or an error?"""
    if isinstance(ctx, PartialContext):
        return ctx.cls is not MPFixedContext
    if not isinstance(ctx, Context):
        return True
    if not isinstance(ctx, SizedContext):
        return False
    for s in (False, True):
        try:
            if ctx.round(2 * ctx.maxval(s).as_rational()).is_finite():
                return True
        except OverflowError:
            pass
    return False


def _range_exact(ctx: object, rng: tuple[int, int] | None) -> bool:
    """Does *ctx* represent an integer result in *rng* exactly?  A rounded
    result outside what the context represents was rounded from outside it
    too, so its range answers for the exact one."""
    if rng is None:
        return False
    mag = max(abs(rng[0]), abs(rng[1]))
    if isinstance(ctx, MPBFixedContext):
        return ctx.nmin < 0 and ctx.overflow is not OverflowMode.WRAP and mag < ctx.maxval()
    if isinstance(ctx, _FLOAT_CTXS) and isinstance(ctx.pmax, int):
        return mag < 2 ** ctx.pmax and (not isinstance(ctx, SizedContext) or mag < ctx.maxval())
    return False


class _DigitBoundInferInstance(DefaultVisitor):
    """One function, instantiated at one call site's terms.

    Shares its caller's store, so a callee's rounding can cancel against a
    position the caller built.  The body is walked once: a term is per
    definition and the rules are structural, so another iteration would restate
    the same constraints.  A loop-carried value joins the pre-loop value with a
    copy of the body's at the iteration before (digit-bound.md, "Control").
    """

    func: FuncDef
    fixed: FixedView
    """The identity reads: which terms and index spaces exist."""
    view: FormatView
    """The walk's view, read only to state a site's first bounds and facts."""
    store: DigitBoundStore
    type_info: TypeAnalysis
    def_use: DefineUseAnalysis
    ctx_use: ContextUseAnalysis
    array_size: ArraySizeAnalysis
    scopes: dict[ContextScope, Context | PartialContext]
    out: DigitBoundAnalysis
    params: DigitBoundParams
    """The caller's binding of this function."""
    outer: Callable[[], frozenset[int]]
    """The literals holding wherever this body runs: its call site's."""
    _loop_index: dict[Definition, int]
    _trip: tuple[Definition, _Operand] | None
    """The innermost loop's index and trip count, where it counts one: only
    its `a + s * k` is element `k` of an index set, as only the innermost
    `range`'s target is for :attr:`_gather`."""
    _builders: dict[Region, tuple[ForStmt, Definition, PhiDef]]
    """Each index function a loop builds: the loop, and the `empty` it fills
    (digit-bound.md, "Lists")."""
    _built: dict[Region, Terms]
    """Each built list's element terms, which every definition of it shares."""
    _in_build: set[Definition]
    """The definitions of built lists inside their builders' bodies, which
    have terms of their own: the list along one path of one iteration."""
    _built_stores: dict[Region, list[IndexedAssign]]
    _built_fields: dict[Region, tuple[Terms | None, ...]]
    """A built list of tuples' element, field by field."""
    _fields: dict[Expr | Definition, tuple[Terms | None, ...]]
    """A tuple-valued expression or definition's terms, field by field."""
    _elt_fields: dict[Expr | Definition, tuple[Terms | None, ...]]
    """A list of tuples' element terms, field by field."""
    _return_fields: list[tuple[Terms | None, ...] | None]
    """Each return's fields, or `None` where it has none."""
    _built_expr: dict[Region, Expr]
    """A built list's element, where one store writes it."""
    _lsb_vars: set[int]
    _index_sets: dict[_IndexKey, list[_IndexSet]]
    """Each index set's copies, one per set of classes moved (digit-bound.md, section
    6)."""
    _enumerators: dict[_Range | _Elts, list[Key]]
    """The binders enumerating each index set, one per index set apart."""
    _gather: tuple[_Range, Definition] | None
    _returns: list[tuple[Expr, Terms]]
    _classes: ValueClassAnalysis
    _unvalued_regions: set[Region]
    """The regions whose lists are region summaries; see :meth:`_unvalued`."""
    _written_args: list[Expr]
    """The arguments of calls whose callee may store into them."""
    _read_phis: set[PhiDef]
    """The phis something reads, directly or through another phi."""
    _summary_reads: list[tuple[Terms, Expr | Definition, Region | None]]
    """Each read of a list that is not an index function: its terms, what
    they are of, and the region of the elements it reads."""
    _guards: dict[Definition, int]
    """The literal "this definition is finite", for each one a guard names."""
    _elt_guards: dict[Region, int]
    """The literal "every element of this list is finite", for each list whose
    elements a guard names."""
    _loops: tuple[Stmt, ...]
    """The loops enclosing the walk, outermost first."""
    _binders: tuple[Key, ...]
    """The binders enclosing the walk, outermost first; see :mod:`.spaces`."""
    _binders_of: dict[Expr | Stmt, tuple[Key, ...]]
    _list_keys: set[Key]
    """The element keys opened so far."""
    _arms: tuple[int, ...]
    """The literals of the `if` arms around the walk."""
    _arms_of: dict[Expr | Stmt, tuple[int, ...]]
    _index_binder: dict[Definition, Key]
    """The binder whose index each loop target is."""
    _callees: dict[Call, '_DigitBoundInferInstance']
    """The walks of the calls this one made, whose copies it replays last."""
    _walk: int
    """This walk's identity in its keys."""
    _loops_of_stmt: dict[Stmt, tuple[Stmt, ...]]
    _loops_of_expr: dict[Expr, tuple[Stmt, ...]]
    _scope_of: dict[ContextStmt, ContextScope]
    _established: frozenset[tuple[int, int]]
    """What every `with` dominating the walk's position makes true: each
    variable of its position finite, with the literals saying so."""
    _established_at: dict[Expr, frozenset[tuple[int, int]]]
    _summaries: set[int] | None
    """:meth:`_summary_vars`, once the walk is over."""
    _sites: list[_FormatBoundSite]
    _facts: dict[tuple[_Fact, Expr | Definition], _FactSite]
    _merges: list[tuple[Term, Term, Term, frozenset[int]]]
    """Each arm merge's value, its arms, and the facts the `else` arm holds
    under (:meth:`_bound_merges_below`)."""
    _carried: list[tuple[Term, Term, Term, Term | None, bool]]
    """Each carried integer's value at the top of an iteration, after its
    body, past the loop, and before it, and whether the loop surely runs
    (:meth:`_bound_carried`)."""

    def __init__(
        self,
        func: FuncDef,
        view: FormatView,
        params: DigitBoundParams,
        classes: ValueClassAnalysis | None = None,
        outer: Callable[[], frozenset[int]] | None = None,
    ) -> None:
        self.func = func
        self.params = params
        self.outer = outer if outer is not None else lambda: params.assume
        self.fixed = view
        self.view = view
        self.store = params.store
        self.type_info = view.type_info
        self.def_use = view.type_info.def_use
        self.ctx_use = view.ctx_use
        self.array_size = view.array_size
        self.scopes = view.scopes
        self.out = DigitBoundAnalysis(func=func, view=view, params=params, classes=classes)
        self._loop_index = {}
        self._trip = None
        self._builders = {}
        self._built = {}
        self._in_build = set()
        self._built_stores = {}
        self._built_fields = {}
        self._fields = {}
        self._elt_fields = {}
        self._return_fields = []
        self._built_expr = {}
        self._lsb_vars = set()
        self._index_sets = {}
        self._enumerators = {}
        self._gather = None
        self._returns = []
        self._classes = classes if classes is not None else ValueClassInfer.analyze(
            func, def_use=self.def_use, type_info=self.type_info, ctx_use=self.ctx_use)
        self._unvalued_regions = set()
        self._written_args = []
        self._read_phis = set()
        self._summary_reads = []
        self._guards = {}
        self._elt_guards = {}
        self._loops = ()
        # a callee varies with the caller's binders around the call
        self._binders = params.outer
        self._binders_of = {}
        self._list_keys = set()
        self._arms = ()
        self._arms_of = {}
        self._index_binder = {}
        self._walk = self.store.spaces.walk()
        self._callees = {}
        self._loops_of_stmt = {}
        self._loops_of_expr = {}
        self._scope_of = {s.site: s for s in self.ctx_use.scopes if isinstance(s.site, ContextStmt)}
        self._established = frozenset()
        self._established_at = {}
        self._summaries = None
        self._sites = []
        self._facts = {}
        self._merges = []
        self._carried = []

    def analyze(self) -> DigitBoundAnalysis:
        # one term per parameter, or none: `zip` would hide a mismatch
        args = self.params.args
        if args and len(args) != len(self.func.args):
            raise RuntimeError(
                f'digit-bound params for `{self.func.name}` have {len(args)} '
                f'terms for {len(self.func.args)} parameters'
            )
        for arg, src in zip(self.func.args, args):
            if isinstance(arg.name, NamedId):
                d = self.def_use.find_def_from_site(arg.name, arg)
                self._share(d, src)
        # a list parameter is the argument's list, element for element
        for arg, keys in zip(self.func.args, self.params.elements):
            if isinstance(arg.name, NamedId):
                d = self.def_use.find_def_from_site(arg.name, arg)
                for k, key in enumerate(keys):
                    self.store.spaces.unify(self._elements(d, k), key)
        with self.store.stating():
            self._unvalued_regions = self._unvalued()    # and which loops build index functions
            self._visit_block(self.func.body, None)
            self._bound_summaries()
            # a fact stated after a part was read, such as a `max` over the whole
            # list, still holds of the part
            self._replay_all()
            self.out.ret = self._merge_returns()
            self.out.ret_fields = self._merge_return_fields()
            self.out.ret_elements = self._return_elements()
            self._summaries = self._summary_vars()
            self.out.assume_at = self._assumed
            self.out.refine = self._refine
        return self.out

    def _finite_param(self, d: Definition, msb: Term) -> None:
        """Where format inference proves parameter *d* finite (each element,
        for a list), so is its term, unguarded: a parameter holds everywhere.
        Skipped in a callee's walk, whose parameters are its caller's terms."""
        if self.params.args or not isinstance(self._type_of(d), RealType | ListType):
            return

        def finite(guard: tuple[int, ...]) -> None:
            for literal in self.store.high(msb):
                self.store.imply(guard, literal)

        self._when(((_Fact.FINITE, d),), finite)

    def _all_merges(self) -> Iterator[tuple[Term, Term, Term, frozenset[int]]]:
        yield from self._merges
        for walk in self._callees.values():
            yield from walk._all_merges()

    def _refine(self, view: FormatView) -> bool:
        if not self._restate_all(view):
            return False
        self._replay_all()
        return True

    def _restate_all(self, view: FormatView) -> bool:
        changed = False
        for site in self._sites:
            changed |= self._restate(site, view)
        for fact in list(self._facts.values()):
            changed |= self._establish(fact, view)
        for e, walk in self._callees.items():
            sub = view.view_of_call(e)
            if sub is not None:
                changed |= walk._restate_all(sub)
        return changed

    def _all_carried(self) -> Iterator[tuple[Term, Term, Term, Term | None, bool]]:
        yield from self._carried
        for walk in self._callees.values():
            yield from walk._all_carried()

    def _bound_carried(self) -> None:
        """Bound each carried integer past its loop, this walk's and its
        callees', by the one before the loop and, where the loop surely runs,
        every iteration's value, where its body never lowers it -- each
        iteration's is then at least the one before -- or never raises it.
        A loop that may not run has only a virtual iteration, which the past
        value need not bound.  Run after every walk: a walk may not query.
        Not replayed: a copy of an iteration's value without the bound is only
        weaker."""
        for top, body, out, pre, runs in list(self._all_carried()):
            if not self.store.reaches([(top - body, 1)]):
                bound = self.store.ge
            elif not self.store.reaches([(body - top, 1)]):
                bound = self.store.le
            else:
                continue
            if runs:
                bound(out, body)
            if pre is not None:
                bound(out, pre)

    def _bound_merges_below(self) -> None:
        """Bound each arm merge (:meth:`_merge_arms`), this walk's and its
        callees', below by its arms' lesser minimum, and replay.  Run after
        every walk: a walk may not query."""
        bounds = [(m, min(self._minimum(ift), self._minimum(iff, facts)))
                  for m, ift, iff, facts in self._all_merges()]
        for m, lo in bounds:
            if isinstance(lo, int):
                self.store.ge(m, lo)
        self._replay_all()

    # -- terms ---------------------------------------------------------

    def _var(self, name: str) -> Term:
        """A fresh variable, varying with the binders around the walk."""
        t = self.store.var(name)
        for v, _ in t.coeffs:
            self.store.spaces.mint(v.index, self._binders)
        return t

    def _mark_elt(self, loc: Expr | Definition, *ts: Term | None) -> None:
        """Record *ts* as varying with the list *loc*'s index, whoever minted
        them: a list's terms describe an element wherever it came from.  Its
        lsb is not among them, being already at or below every element's --
        unless what bounds it varies (`_grid_ge`)."""
        if not isinstance(self._type_of(loc), ListType):
            return
        keys = self._all_elements(loc)
        for t in ts:
            for v, _ in (t.coeffs if t is not None else ()):
                self.store.spaces.bound(v.index, keys)

    def _binder(self, node: Stmt | Expr, clause: int = 0) -> Key:
        """A loop's, or a comprehension clause's, key: this walk's own, so two
        calls to one function keep theirs apart."""
        return Binder(self._walk, id(node), clause)

    def _elements(self, loc: Expr | Definition | FuncDef, depth: int = 0) -> Key:
        """The key of the list *loc*'s element space at index *depth*, opened
        inside the binders the list varies with and its outer indices, so that
        no equation puts it with one of them.

        A list that only names another -- a use, a parameter, a row -- has
        no binders of its own: its class takes them from what it names.  Every
        definition of a built list has the `empty`'s."""
        if isinstance(loc, Definition):
            r = self._built_of(loc)
            if r is not None:
                loc = self._builders[r][1]
        key = Elements(self._walk, id(loc), depth=depth)
        if key not in self._list_keys:
            self._list_keys.add(key)
            around = self._list_binders_of(loc) or ()
            outer = (self._elements(loc, depth - 1),) if depth else ()
            self.store.spaces.open(key, (*around, *outer))
        return key

    def _depth(self, loc: Expr | Definition) -> int:
        """How many indices the list *loc* has: 0 for what is not a list."""
        t, n = self._type_of(loc), 0
        while isinstance(t, ListType):
            t, n = t.elt, n + 1
        return n

    def _all_elements(self, loc: Expr | Definition) -> tuple[Key, ...]:
        """The keys of every index of the list *loc*, outermost first."""
        return tuple(self._elements(loc, k) for k in range(self._depth(loc)))

    def _list_binders_of(self, loc: Expr | Definition | FuncDef) -> tuple[Key, ...] | None:
        """The binders the list *loc* is made under, or `None` where it names
        another list."""
        if isinstance(loc, FuncDef):
            return self.params.outer
        if isinstance(loc, Definition):
            site = loc.site
            if isinstance(site, Argument | FuncDef):
                return None
            if isinstance(site, Assign) and isinstance(site.expr, Var):
                return None
            return self._def_binders(loc)
        if isinstance(loc, Var):
            return None
        return self._binders_of.get(loc, self._binders)

    def _unify_elements(self, a: Expr | Definition, b: Expr | Definition, shift: int = 0) -> None:
        """*a*'s index `k` is *b*'s index `k + shift`, where they are lists --
        one list, at `0`; a row of *b*, at `1` -- where the invariant lets the
        two be one index."""
        n = self._depth(b)
        for k in range(self._depth(a)):
            if 0 <= k + shift < n:
                self.store.spaces.correspond(self._elements(a, k), self._elements(b, k + shift))

    def _index_of(self, idx: Expr) -> Key | None:
        """The binder whose index *idx* is, if any."""
        return self._index_binder.get(self.def_use.find_def_from_use(idx)) if isinstance(idx, Var) else None

    def _reads_summary(self, d_lst: Definition, binder: Key | None) -> bool:
        """Make *binder* correspond with *d_lst*'s elements where the invariant
        allows; whether the read is the representative."""
        return binder is None or self.store.spaces.correspond(binder, self._elements(d_lst))

    def _read_apart(self, t: Terms, d_lst: Definition, binder: Key) -> Terms:
        """*t*, of the list *d_lst*'s element, at *binder*'s index: a copy
        every list read apart there shares."""
        around = (*self.store.spaces.around(binder), binder)
        return self._copy(t, (self._elements(d_lst),), _Read(binder), around)

    def _note_fields(self, e: Expr) -> None:
        """Record *e*'s fields, where it is a tuple, or a list of tuples whose
        elements have them."""
        match e:
            case TupleExpr():
                # a field can be a rounding position, and `value_of` is lazy, so
                # its value is named before the tuple is taken apart
                for el in e.elts:
                    self.value_of(el)
                self._fields[e] = tuple(self.out.by_expr.get(el) for el in e.elts)
            case Var():
                self._alias_fields(e, self.def_use.find_def_from_use(e))
            case ListExpr() if e.elts and all(el in self._fields for el in e.elts):
                # the shared fields, where every element has the same terms
                first = self._fields[e.elts[0]]
                if all(self._fields[el] == first for el in e.elts):
                    self._elt_fields[e] = first
            case ListComp() if len(e.targets) == 1 and e.elt in self._fields:
                # where element `k` comes from iteration `k`
                if self.store.spaces.correspond(self._elements(e), self._binder(e)):
                    self._elt_fields[e] = self._fields[e.elt]
            case _:
                pass

    def _alias_fields(self, dst: Expr | Definition, src: Expr | Definition) -> None:
        """Give *dst* *src*'s fields, or its element's."""
        for table in (self._fields, self._elt_fields):
            if src in table:
                table[dst] = table[src]

    def _fields_at(self, d_lst: Definition, binder: Key | None) -> tuple[Terms | None, ...] | None:
        """The list *d_lst*'s element's fields at *binder*'s index, as
        :meth:`_element` reads its terms; none from a region summary, whose
        stores need not be the ones its fields were noted from."""
        if self._is_unvalued(d_lst):
            return None
        fields = self._elt_fields.get(d_lst)
        if fields is None or self._reads_summary(d_lst, binder):
            return fields
        assert binder is not None
        return tuple(None if f is None else self._read_apart(f, d_lst, binder) for f in fields)

    def _share_fields(self, site: DefSite, target: TupleBinding, fields: tuple[Terms | None, ...]) -> None:
        """Destructure *fields* into *target*'s names."""
        for sub, f in zip(target.elts, fields):
            if isinstance(sub, NamedId) and f is not None:
                self._share(self.def_use.find_def_from_site(sub, site), f)

    def _element(self, d_lst: Definition, binder: Key | None) -> Terms:
        """The list *d_lst*'s element at *binder*'s index: its representative, or
        where the binder cannot correspond with it, a copy."""
        src = self._def(d_lst)
        if self._reads_summary(d_lst, binder):
            return src
        assert binder is not None
        return self._read_apart(src, d_lst, binder)

    def _fresh_interval(self, terms: Terms, loc: Expr | Definition, tag: str) -> tuple[Term, Term]:
        """Give *terms* a bracketing pair, bounded by *loc*'s inferred range.

        ``logb`` gets no lower format bound: it bounds a magnitude from above, and a
        zero has no magnitude to bound.  Pinning it above the format's least
        non-zero value would make a zero's own reading contradictory.
        """
        terms.msb = self._var(f'msb{tag}')
        terms.lsb = self._var(f'lsb{tag}')
        self._lsb_vars.update(v.index for v, _ in terms.lsb.coeffs)
        self._mark_elt(loc, terms.msb)
        self._format_bound(terms.msb, loc, _BoundKind.LOGB_UPPER)
        self._format_bound(terms.lsb, loc, _BoundKind.LOGB_LOWER)
        return terms.msb, terms.lsb

    def _format_bound(
        self, t: Term, loc: Expr | Definition, kind: _BoundKind,
        low: tuple[int, ...] = (), low_where_finite: bool = False,
    ) -> None:
        """Bound *t* by *loc*'s format range, the one place a format bounds a
        term (digit-bound.md, "Pointwise facts"): its finite values -- above
        under `high` or *loc*'s finiteness, below under *low* -- and only where
        the arms around *loc* run.  Recorded as a site, which :meth:`_refine`
        restates."""
        site = _FormatBoundSite(t, loc, kind, self._arms_at(loc), low, low_where_finite)
        self._sites.append(site)
        self._restate(site, self.view)

    def _restate(self, site: _FormatBoundSite, view: FormatView) -> bool:
        """State *site*'s bounds as *view* reads them, where strictly tighter
        than stated so far; whether either was."""
        lo, hi = site.kind.bounds(view, site.loc)
        changed = False
        if hi is not None and (site.hi is None or hi < site.hi):
            self._where_finite(site.loc, self.store.high(site.term),
                               lambda guard: self.store.le(site.term, hi, guard=(*guard, *site.arms)))
            site.hi, changed = hi, True
        if lo is not None and (site.lo is None or lo > site.lo):
            if site.low_where_finite:
                self._where_finite(site.loc, site.low,
                                   lambda guard: self.store.ge(site.term, lo, guard=(*guard, *site.arms)))
            else:
                self.store.ge(site.term, lo, guard=(*site.low, *site.arms))
            site.lo, changed = lo, True
        return changed

    def _where_finite(
        self, loc: Expr | Definition, literals: tuple[int, ...],
        state: Callable[[tuple[int, ...]], None],
    ) -> None:
        """Make *state*, a statement true of *loc*'s finite values, under
        *literals* -- unless *loc* is known finite -- and unguarded once it is.
        The fact implies nothing: it holds only where *loc* runs."""
        if not literals:
            state(())
            return
        if not self.store.holds(self._fact(_Fact.FINITE, loc)):
            state(literals)
        self._when(((_Fact.FINITE, loc),), state)

    def _when(
        self, facts: Sequence[tuple[_Fact, Expr | Definition]],
        state: Callable[[tuple[int, ...]], None],
    ) -> None:
        """Make *state*, given the facts' literals as its guard, once every fact
        holds: now where they do, else when :meth:`_establish` proves the last.
        It runs in the walk's current scope."""
        sites = [self._fact_site(fact, loc) for fact, loc in facts]
        scope = self._binders, self._loops, self._arms, self._gather, self._trip

        def run(literals: tuple[int, ...]) -> None:
            with self._scoped():
                self._binders, self._loops, self._arms, self._gather, self._trip = scope
                state(literals)

        waiting = _Waiting(tuple(site.literal for site in sites), run)
        if not self._try(waiting):
            for site in sites:
                if not self.store.holds(site.literal):
                    site.waiting.append(waiting)

    def _try(self, waiting: _Waiting) -> bool:
        """Make *waiting* where every literal holds; whether it is made."""
        if not waiting.done and all(self.store.holds(literal) for literal in waiting.literals):
            waiting.done = True
            waiting.state(waiting.literals)
        return waiting.done

    def _fact(self, fact: _Fact, loc: Expr | Definition) -> int:
        """The literal for *fact* about *loc*."""
        return self._fact_site(fact, loc).literal

    def _fact_site(self, fact: _Fact, loc: Expr | Definition) -> _FactSite:
        """The site of *fact* about *loc*, established where the walk's view
        proves it."""
        site = self._facts.get((fact, loc))
        if site is None:
            site = self._facts[fact, loc] = _FactSite(self.store.literal(), loc, fact)
            self._establish(site, self.view)
        return site

    def _establish(self, site: _FactSite, view: FormatView) -> bool:
        """Establish *site*'s literal where *view* proves its fact, and make what
        waited on it; whether it is new."""
        if not (site.fact.holds(view, site.loc) and self.store.establish(site.literal)):
            return False
        for waiting in site.waiting:
            self._try(waiting)
        site.waiting.clear()
        return True

    def _arms_at(self, loc: Expr | Definition) -> tuple[int, ...]:
        """The literals of the `if` arms around *loc*."""
        site = loc if isinstance(loc, Expr) else loc.site
        return self._arms_of.get(site, ()) if isinstance(site, Expr | Stmt) else ()

    def _def(self, d: Definition) -> Terms:
        """*d*'s terms, minted on first reference.

        A definition, not its defining expression, is what uses share: a
        parameter has no defining expression, and two reads of one have to land
        on the same variable or nothing cancels.
        """
        terms = self.out.by_def.get(d)
        if terms is None:
            r = self._built_region(d)
            if r is not None:
                terms = self.out.by_def[d] = self._built_terms(r)
        if terms is None:
            terms = self.out.by_def[d] = Terms()
            # minted where it is first read, but varying as its definition does
            with self._scoped():
                self._binders = self._def_binders(d)
                self._fresh_interval(terms, d, f'd{len(self.out.by_def)}')
            if isinstance(d.site, Argument) and terms.msb is not None:
                self._finite_param(d, terms.msb)
        return terms

    def _built_of(self, d: Definition) -> Region | None:
        """The region of the built list *d* is a definition of, if it is one."""
        if not self._builders or not isinstance(self._type_of(d), ListType):
            return None
        r = self._classes.alias.region_of(d)
        return r if r in self._builders else None

    def _built_region(self, d: Definition) -> Region | None:
        """The region of the built list *d* is a definition of, outside its
        builder's body: the list as a whole, which shares the built terms."""
        return None if d in self._in_build else self._built_of(d)

    def _mid_build(self, e: Var | ListRef) -> bool:
        """Does *e* read a built list inside the loop building it, anywhere but
        at the loop's own index?  Its builder states its terms as the loop
        ends, so a read before that names none of them."""
        lst = e if isinstance(e, Var) else e.value
        assert isinstance(lst, Var)
        r = self._built_of(self.def_use.find_def_from_use(lst))
        if r is None:
            return False
        loop = self._builders[r][0]
        if loop not in self._loops:
            return False
        return not (isinstance(e, ListRef) and self._index_of(e.index) == self._binder(loop))

    def _built_terms(self, r: Region) -> Terms:
        """The element terms of the list built into region *r*: one value per
        index wherever a read sees it, so every definition shares them.  Seeded
        by the list as its loop leaves it; bounded by its stores there."""
        terms = self._built.get(r)
        if terms is None:
            _, alloc, done = self._builders[r]
            terms = self._built[r] = Terms()
            with self._scoped():
                self._binders = self._def_binders(alloc)
                self._fresh_interval(terms, done, f'B{len(self._built)}')
        return terms

    def _def_binders(self, d: Definition) -> tuple[Key, ...]:
        """The binders *d* varies over: those around its site, and the site's
        own where it binds per iteration -- a loop's target and phis, a
        comprehension's targets."""
        site = d.site
        match site:
            case Argument() | FuncDef():
                return self.params.outer
            case ListComp():
                outer = self._binders_of.get(site, self._binders)
                return (*outer, *(self._binder(site, k) for k in range(len(site.targets))))
            case ForStmt() | WhileStmt():
                return (*self._binders_of.get(site, self._binders), self._binder(site))
            case _:
                return self._binders_of.get(site, self._binders)

    def _share(self, d: Definition, src: Terms) -> None:
        """Adopt *src*'s terms for *d*, field by field, where *d* has none.

        States nothing.  The two end up naming the *same* store variables, so
        every constraint on either binds both -- which is what lets a callee's
        rounding cancel against a position its caller built, and is a stronger
        claim than `_bracket`'s one-directional one.

        A field *d* already has is kept, so the lookup mints nothing.
        """
        dst = self.out.by_def.setdefault(d, Terms())
        dst.msb = dst.msb if dst.msb is not None else src.msb
        dst.lsb = dst.lsb if dst.lsb is not None else self._elt_lsb(d, src)
        dst.value = dst.value if dst.value is not None else src.value
        # a list's terms vary with its own elements, a row's as well as its
        # matrix's
        self._mark_elt(d, dst.msb, dst.value)

    def _bracket(
        self, terms: Terms, d: Expr | Definition, srcs: list[Terms], *,
        finite: bool = False, guard: tuple[int, ...] = (),
    ) -> None:
        """Bound *terms*, *d*'s, by every one of *srcs*, where *guard* holds.
        With *finite*, only where *d* is finite: what *srcs* leave out may not
        be."""
        srcs = self._aligned(d, srcs)
        msbs = [s.msb for s in srcs if s.msb is not None]
        lsbs = [t for t in (self._elt_lsb(d, s) for s in srcs) if t is not None]
        if terms.msb is not None and len(msbs) == len(srcs):
            high = self.store.high(terms.msb) if finite else ()
            self.store.le_max(terms.msb, msbs, guard=(*guard, *high))
            if not finite:
                # one of them, so finite wherever every one is
                self._implied_high(terms.msb, msbs, guard)
        if terms.lsb is not None and len(lsbs) == len(srcs):
            self._grid_ge(terms.lsb, *lsbs, guard=guard)

    def _aligned(
        self, d: Expr | Definition | FuncDef, srcs: list[Terms], keys: tuple[Key, ...] | None = None,
    ) -> list[Terms]:
        """*srcs* as sources of the list *d*'s element.  One varying with
        another element space is read at a witness element of it, varying
        with *d*'s: a constraint over two element spaces is read for every
        pair (digit-bound.md, "The abstract domain"), and an element is one
        source's at some index of it, not every."""
        if keys is None:
            if isinstance(d, FuncDef) or not isinstance(self._type_of(d), ListType):
                return srcs
            keys = self._all_elements(d)
        spaces = self.store.spaces
        own = {spaces.find(k) for k in keys}
        out = []
        for i, src in enumerate(srcs):
            moved = {
                k for t in (src.msb, src.lsb, src.value) if t is not None
                for k in self._varies(t) if isinstance(k, Elements) and spaces.find(k) not in own
            }
            if moved:
                src = self._copy(src, moved, _Witness((id(d), i)), (*self._binders, *keys))
            out.append(src)
        return out

    def _one_space(self, *loc: Expr | Definition) -> bool:
        """Are the lists *loc* one index, element for element?  Trivially, for
        what is not a list."""
        find = self.store.spaces.find
        return len({tuple(find(k) for k in self._all_elements(x)) for x in loc}) == 1

    def _type_of(self, loc: Expr | Definition) -> Any:
        if isinstance(loc, Definition):
            return self.type_info.by_def.get(loc)
        return self.type_info.by_expr.get(loc)

    def _msb_of(self, e: Expr) -> Term | None:
        terms = self.out.by_expr.get(e)
        return terms.msb if terms is not None else None

    def _lsb_of(self, e: Expr) -> Term | None:
        terms = self.out.by_expr.get(e)
        return terms.lsb if terms is not None else None

    def _msbs(self, *es: Expr) -> list[Term] | None:
        """Every operand's `logb`, or `None` where any lacks one.

        All-or-nothing, as `_bracket` is: a bound over a strict subset of the
        operands is one the dropped operand never had to satisfy.  No
        operands at all is a list of none, which the store reads as no claim.
        """
        return _all(self._msb_of(e) for e in es)

    def _lsbs(self, *es: Expr) -> list[Term] | None:
        """Every operand's grid, or `None` where any lacks one; see
        :meth:`_msbs`."""
        return _all(self._lsb_of(e) for e in es)

    # -- emission ------------------------------------------------------

    def _visit_expr(self, e: Expr, ctx: Any) -> None:
        self._binders_of[e] = self._binders
        self._arms_of[e] = self._arms
        self._loops_of_expr[e] = self._loops
        self._established_at[e] = self._established
        super()._visit_expr(e, ctx)
        self._note_fields(e)
        if not isinstance(self.type_info.by_expr.get(e), RealType | ListType):
            return
        terms = self.out.by_expr.setdefault(e, Terms())
        if terms.msb is not None:
            return

        # A variable reads what its definition wrote, and `xs[i]` over the
        # whole list *is* an element, so both share terms rather than
        # getting their own.
        match e:
            case ListRef(value=Var() as lst) if self._depth(e):
                # a row: its indices are the list's inner ones
                self._unify_elements(e, self.def_use.find_def_from_use(lst), 1)
            case ListExpr() | ListComp() if self._depth(e) > 1:
                for el in (e.elts if isinstance(e, ListExpr) else (e.elt,)):
                    self._unify_elements(el, e, 1)
            case _:
                pass
        src: Terms | None
        field = self._fields.get(e.arg) if isinstance(e, Fst | Snd) else None
        match e:
            case Fst() | Snd() if field is not None:
                src = field[0 if isinstance(e, Fst) else 1]
            case Var() | ListRef(value=Var()) if self._mid_build(e):
                src = None      # what other iterations wrote, or nothing yet: format-bounded alone
            case Var() if self._is_unvalued(self.def_use.find_def_from_use(e)):
                src = None      # a region summary: bounded by what enters it, once the walk is over
                self._summary_reads.append((terms, e, self._inner_region(e)))
            case Var():
                d = self.def_use.find_def_from_use(e)
                src = self._def(d)
                self._unify_elements(e, d)
            case ListRef(value=Var() as lst) if self._is_unvalued(self.def_use.find_def_from_use(lst)):
                src = None
                self._summary_reads.append((terms, e, self._inner_region(lst)))
            case ListRef(value=Var() as lst, index=idx) if self._covers(
                idx, self._len_of(lst)
            ):
                src = self._element(self.def_use.find_def_from_use(lst), self._index_of(idx))
            case ListRef(value=Var() as lst, index=idx):
                src = None
                inst = self._at_index(lst, idx)
                if inst is not None:
                    # an element of a *part* of the list: the value comes too,
                    # since what a gathered exponent goes on to build cancels
                    # against it
                    terms.msb, terms.lsb, terms.value = inst.msb, inst.lsb, inst.value
                    return
            case ListComp() if len(e.targets) == 1 and self.store.spaces.correspond(
                self._elements(e), self._binder(e),
            ):
                src = self.out.by_expr.get(e.elt)
            case _:
                src = None
        if src is not None:
            terms.msb, terms.lsb = src.msb, self._elt_lsb(e, src)
            return

        logb, grid = self._fresh_interval(terms, e, f'e{len(self.out.by_expr)}')
        if isinstance(e, RationalVal):
            # a constant is finite everywhere, so unguarded
            for literal in self.store.high(logb):
                self.store.establish(literal)
        if self._summary_reads and self._summary_reads[-1][0] is terms:
            # a summary read's grid is bounded per read, at a witness of its own
            for v, _ in grid.coeffs:
                self.store.spaces.bound(v.index, self._binders)
        if isinstance(e, IfExpr) and isinstance(self._type_of(e), ListType):
            # one of the arm lists, element for element -- where it can be
            for arm in (e.ift, e.iff):
                self._unify_elements(e, arm)
            if not self._one_space(e, e.ift, e.iff):
                return
        if isinstance(e, ListComp):
            # several clauses, or one whose index is not the list's: element
            # `k` is built at a point of them, which is no clause's index
            src = self.out.by_expr.get(e.elt)
            if src is not None:
                over = [self._binder(e, k) for k in range(len(e.targets))]
                w = self._copy(src, over, _Witness(id(e)), (*self._binders, *self._all_elements(e)))
                self._bracket(terms, e, [w])
            return
        exact, exact_grid = self._active(e, logb, grid)
        if exact is logb and not self._rules_hold_everywhere(e):
            # an exact rule bounds the result only where it is finite
            x = self._var(f'X{len(self.out.by_expr)}')
            self._where_rules_hold(e, logb, lambda guard: self.store.le(logb, x, guard=guard))
            exact = x
        self._emit_logb(e, exact)
        self._emit_grid(e, exact_grid)
        self._emit_finite(e, logb)

    def _grid_ge(self, grid: Term, *ts: Term, guard: tuple[int, ...] = ()) -> None:
        """Bound *grid* below by the least of *ts*, noting what that costs.

        Every such bound is true of the value in hand.  It stays true of a
        whole *list* only while nothing it was built from moves with that
        list's index, so *grid* inherits what its bounds vary over: see
        :meth:`_elt_lsb`.
        """
        self.store.ge_min(grid, ts, guard=guard)
        keys = {k for t in ts for k in self._varies(t)}
        for v, _ in grid.coeffs:
            self.store.spaces.bound(v.index, keys)

    def _varies(self, t: Term) -> set[Key]:
        """What *t* varies over, entering a bound: where its variables were
        minted and what bounds them -- except that an lsb of its own is already
        at or below every element's, so only what bounds it counts.  Negated it
        is a ceiling, not a floor, and that exception lapses."""
        return {k for v, c in t.coeffs for k in self.store.spaces.keys(
            v.index, minted=not (c > 0 and v.index in self._lsb_vars))}

    def _elt_lsb(self, loc: Expr | Definition, src: Terms) -> Term | None:
        """*src*'s grid, as *loc*'s -- dropped where *loc* is a list and the
        grid moves with its index.

        A list's terms are read as uniform: at or below *every* element's
        grid.  One that moves with the index is at or below one element's,
        and reading it uniformly would claim the smallest element sits as
        high as the widest.  No grid at all is the weaker, true reading.
        """
        if src.lsb is None or not isinstance(self._type_of(loc), ListType):
            return src.lsb
        spaces = self.store.spaces
        here = {spaces.find(b) for b in self._binders}
        if any(spaces.find(k) not in here for k in self._varies(src.lsb)):
            return None
        return src.lsb

    def _active(self, e: Expr, logb: Term, grid: Term) -> tuple[Term, Term]:
        """Account for the context *e* is evaluated under: the terms the exact
        rules bound, for its `logb` and its grid.

        The rules below bound the *exact* result, but an expression denotes
        it rounded at the active context (digit-bound.md, "Pointwise facts").  A
        carrying mode reaches past the exact binade, so the rules bound a
        fresh term the result reaches past; the context floors the grid,
        which is what pays for the carry.  A context this does not model
        leaves the result unrelated to the exact one: the rules bound fresh
        terms nothing reads.

        `Round`/`Cast` model their context themselves; a selection, a
        projection or a call hands back a value it did not round, as does a
        `sum` of one element or unknown length.
        """
        if isinstance(e, Round | Cast | Min | Max | AMin | AMax | Fst | Snd | Call):
            return logb, grid
        if e not in self.ctx_use.use_to_scope:
            return logb, grid
        # a fold's length, `None` for a single rounding
        n = self._len_of(e.arg) if isinstance(e, Sum) else None
        if isinstance(e, Sum) and (n is None or n < 2):
            # one element comes back unrounded, and an unknown length may be one
            return logb, grid
        tag = len(self.out.by_expr)
        found = self._rounding(e)
        ctx = _resolved_ctx(self.fixed, e)
        if found is not None:
            pos, rm = found
            self._grid_ge(grid, pos + 1)
            if not _round_will_carry(rm):
                return logb, grid
            exact = self._var(f'X{tag}')
            # each of a fold's `n - 1` roundings moves it by under a quantum
            steps = 0 if n is None else math.ceil(math.log2(n))
            self._where_rules_hold(
                e, logb, lambda guard: self.store.le_max(logb, [exact + 1, pos + 1 + steps], guard=guard))
            if n is None:
                self._no_carry_where_exact(e, logb, exact)
            return exact, grid
        if isinstance(ctx, RealContext):
            return logb, grid
        if isinstance(ctx, _FLOAT_CTXS) and isinstance(ctx.pmax, int):
            p = ctx.pmax
            self._grid_ge(grid, logb - (p - 1))
            rm = None if ctx.is_stochastic() else ctx.rm
            if not _round_will_carry(rm):
                return logb, grid
            expmin = None if isinstance(ctx, MPFloatContext) else ctx.expmin
            exact = self._var(f'X{tag}')
            if n is None:
                # a tiny result rounds up to the least subnormal, unless to
                # nearest, which reaches it from at most one binade below
                floor = [] if expmin is None or rm in _NEAREST else [expmin]
                self._where_rules_hold(
                    e, logb, lambda guard: self.store.le_max(logb, [exact + 1, *floor], guard=guard))
                self._no_carry_where_exact(e, logb, exact)
                return exact, grid
            # A fold's `n - 1` roundings grow it by at most a factor
            # `(1 + 2 ** (1 - p)) ** (n - 1)`, under 2 while `n - 1 <= 2 ** (p - 2)`,
            # and each by under the least subnormal besides.
            if n - 1 > 2 ** (p - 2):
                return exact, self._var(f'Y{tag}')
            if expmin is None:
                self._where_rules_hold(e, logb, lambda guard: self.store.le(logb, exact + 1, guard=guard))
            else:
                bound: list[Term | int] = [exact + 2, expmin + 1 + math.ceil(math.log2(n))]
                self._where_rules_hold(e, logb, lambda guard: self.store.le_max(logb, bound, guard=guard))
            return exact, grid
        if isinstance(ctx, MPBFixedContext):
            # wraps or saturates: neither keeps the exact result's binade or grid
            self._grid_ge(grid, Term((), ctx.nmin + 1))
        return self._var(f'X{tag}'), self._var(f'Y{tag}')

    def _exact_int(self, e: Expr) -> bool | None:
        """Does *e*'s context represent its integer result exactly?  `None`
        where its integer range decides (:func:`_range_exact`)."""
        if e not in self.ctx_use.use_to_scope:
            return True
        ctx = _resolved_ctx(self.fixed, e)
        if isinstance(ctx, RealContext):
            return True
        if isinstance(ctx, MPFixedContext):
            return ctx.nmin < 0
        if isinstance(ctx, (MPBFixedContext, *_FLOAT_CTXS)):
            return None
        return False

    def _operands(self, e: Expr) -> tuple[Expr, ...]:
        """The operands *e*'s own bound is taken over, for the rules that
        just take a bound over all of them."""
        match e:
            case Neg() | Abs() | AMin() | AMax() | Sum():
                return (e.arg,)
            case Copysign():
                return (e.first,)   # magnitude from the first, sign from the second
            case Mod() | Fmod() | Remainder():
                return (e.second,)  # a remainder is smaller than its divisor
            case Add() | Sub():
                return (e.first, e.second)
            case IfExpr():
                return (e.ift, e.iff)
            case ListExpr():
                return tuple(e.elts)
            case Min() | Max():
                return tuple(e.args)
            case _:
                return ()

    def _emit_logb(self, e: Expr, t: Term) -> None:
        """Bound ``logb(e)`` from its operands'."""
        store = self.store
        match e:
            case (Neg() | Abs() | Copysign() | IfExpr() | ListExpr()
                  | Min() | Max()
                  | Mod() | Fmod() | Remainder()):
                ts = self._msbs(*self._operands(e))
                if ts is not None:
                    store.le_max(t, ts)
                for zero, other in self._zero_arms(e):
                    u = self._msb_of(other)
                    if u is not None:
                        def below(guard: tuple[int, ...], u: Term = u) -> None:
                            store.le(t, u, guard=guard)
                        self._when((zero,), below)
            case AMin() | AMax():
                # one element, and not every element: the worst one
                w = self._witness(e)
                if w is not None:
                    store.le(t, w)
            case Mul():
                lhs, rhs = self._msb_of(e.first), self._msb_of(e.second)
                if lhs is not None and rhs is not None:
                    # Two mantissas in `[1, 2)` multiply below 4, hence the
                    # extra binade -- unless one is exactly 1, i.e. a power of
                    # two.
                    exact = self._exp2_arg(e.first) is not None \
                        or self._exp2_arg(e.second) is not None
                    store.le(t, lhs + rhs + (0 if exact else 1))
            case Add() | Sub() | Hypot() | Fdim():
                # `|a + b| <= 2 * max(|a|, |b|)`.  No alignment needed: in
                # exponent space addition loses only the *lower* bound.
                ts = self._msbs(e.first, e.second)
                if ts is not None:
                    store.le_max(t, [v + 1 for v in ts])
            case Trunc():
                # toward zero, so the binade cannot grow; a magnitude below
                # one lands at one
                ts = self._msbs(e.arg)
                if ts is not None:
                    store.le_max(t, [*ts, 0])
            case Floor() | Ceil() | RoundInt() | NearbyInt():
                # the others round *away* from zero on one sign or both, and
                # that carries out of the binade: `ceil(1.75) == 2`
                ts = self._msbs(e.arg)
                if ts is not None:
                    store.le_max(t, [v + 1 for v in ts] + [0])
            case Sum():
                # `n` terms below `2 ** (L + 1)` sum below `2 ** (L + 1 + ceil(log2 n))`,
                # `L` the worst term's
                w, n = self._witness(e), self._len_of(e.arg)
                if w is not None and n is not None and n > 0:
                    store.le(t, w + math.ceil(math.log2(n)))
            case Round() | Cast():
                src, found = self._msb_of(e.args[0]), self._rounding(e)
                if src is not None and found is not None:
                    pos, rm = found
                    if _round_will_carry(rm):
                        # A carrying mode reaches one binade further, and one
                        # quantum however coarse the grid is -- the larger of
                        # the two once the grid passes the value's own reach.
                        store.le_max(t, [src + 1, pos + 1])
                        self._no_carry_where_exact(e, t, src)
                    else:
                        store.le(t, src)
                elif src is not None:
                    ctx = _resolved_ctx(self.fixed, e)
                    if isinstance(ctx, RealContext):
                        store.le(t, src)    # the identity
                    elif isinstance(ctx, _FLOAT_CTXS):
                        # a float format keeps the binade, or carries out of it --
                        # a tiny value as far as the least subnormal; an overflow
                        # is an infinity, or the bound, which is smaller
                        rm = None if ctx.is_stochastic() else ctx.rm
                        expmin = None if isinstance(ctx, MPFloatContext) else ctx.expmin
                        if not _round_will_carry(rm):
                            store.le(t, src)
                        elif rm not in _NEAREST and expmin is not None:
                            store.le_max(t, [src + 1, expmin])
                            self._no_carry_where_exact(e, t, src)
                        else:
                            store.le(t, src + 1)
                            self._no_carry_where_exact(e, t, src)
            case Exp2() | Pow():
                k = self._exp2_arg(e)
                if k is not None:
                    store.le(t, k)
            case _:
                pass    # no rule: the term keeps only its format bound

    def _emit_finite(self, e: Expr, logb: Term) -> None:
        """Relate *e*'s finiteness to its operands': *e* finite implies each
        strict operand is; under a context that never overflows, finite total
        operands imply *e* is."""
        match e:
            case Sum() | AMin() | AMax():
                every = self._every_finite(e.arg)
                if every is not None:
                    for h in self.store.high(logb):
                        if isinstance(e, Sum):
                            self.store.imply(h, every)
                        if self._never_overflows(e):
                            self.store.imply(every, h)
            case Exp2() | Pow():
                k = self._exp2_arg(e)
                if k is not None:
                    # `2 ** inf` is `inf`, and `2 ** k` finite for finite `k`
                    self._implied_high(k, [logb])
                    if self._never_overflows(e):
                        self._implied_high(logb, [k])
            case _:
                pass
        for op in self._strict_operands(e):
            t = self._msb_of(op)
            if t is not None:
                self._implied_high(t, [logb])
        total = self._total_operands(e)
        if total and self._never_overflows(e):
            msbs = self._msbs(*total)
            if msbs is not None:
                self._implied_high(logb, msbs)
            for zero, other in self._zero_arms(e):
                u = self._msb_of(other)
                if u is not None:
                    def finite(guard: tuple[int, ...], u: Term = u) -> None:
                        self._implied_high(logb, [u], guard)
                    self._when((zero,), finite)

    @staticmethod
    def _strict_operands(e: Expr) -> tuple[Expr, ...]:
        """The operands of *e* that make it not finite where they are not."""
        if isinstance(e, (*_PROPAGATING, Sqrt)):
            return tuple(e.args)
        match e:
            case Div() | Copysign():
                return (e.first,)
            case _:
                return ()

    def _total_operands(self, e: Expr) -> tuple[Expr, ...] | None:
        """The operands that, finite, make *e* finite but for an overflow;
        ``None`` for an operation that can fail on finite ones (a division, a
        root, a remainder) or has no rule here."""
        if isinstance(e, (*_PROPAGATING, Min, Max, Fdim)):
            return tuple(e.args)
        match e:
            case Copysign():
                return (e.first,)
            case IfExpr():
                return (e.ift, e.iff)
            case ListExpr():
                return tuple(e.elts)
            case _:
                return None

    def _rules_hold_everywhere(self, e: Expr) -> bool:
        """Do *e*'s exact rules hold unguarded?  Where the result is finite or
        is not only because an operand is not -- then its `logb` is `+inf` and
        so is the rule's bound."""
        return self._total_operands(e) is not None and self._never_overflows(e)

    def _no_carry_where_exact(self, e: Expr, logb: Term, exact: Term) -> None:
        """Where format inference proves *e*'s rounding exact, *logb*, the
        rounded result's, is at most *exact*."""
        def same(guard: tuple[int, ...]) -> None:
            self.store.le(logb, exact, guard=guard)
        self._when(((_Fact.EXACT, e),), same)

    def _where_rules_hold(self, e: Expr, logb: Term, state: Callable[[tuple[int, ...]], None]) -> None:
        """Make *state*, one of *e*'s exact rules: unguarded where
        :meth:`_rules_hold_everywhere`, else where *e* is finite
        (:meth:`_where_finite`)."""
        if self._rules_hold_everywhere(e):
            state(())
        else:
            self._where_finite(e, self.store.high(logb), state)

    def _never_overflows(self, e: Expr) -> bool:
        """Does *e*'s context leave a finite result finite?"""
        if e not in self.ctx_use.use_to_scope:
            return True
        ctx = _resolved_ctx(self.fixed, e)
        if isinstance(ctx, PartialContext):
            return ctx.cls is MPFixedContext
        if isinstance(ctx, MPBFixedContext):
            return ctx.overflow in (OverflowMode.WRAP, OverflowMode.SATURATE)
        return isinstance(ctx, RealContext | MPFixedContext | MPFloatContext | MPSFloatContext)

    def _implied_high(self, t: Term, by: Sequence[Term], given: tuple[int, ...] = ()) -> None:
        """Every one of *by* finite implies *t* is, where *given* holds."""
        premises = [*given, *(literal for u in by for literal in self.store.high(u))]
        for b in self.store.high(t):
            self.store.imply(premises, b)

    def _every_finite(self, lst: Expr) -> int | None:
        """A literal for "every element of *lst* is finite"."""
        match lst:
            case Var():
                d = self.def_use.find_def_from_use(lst)
                elt, keys = self._def(d), self._list_binders(d, lst)
            case ListComp():
                found = self.out.by_expr.get(lst)
                if found is None:
                    return None
                elt, keys = found, self._binders_of.get(lst, self._binders)
            case _:
                return None
        literal = self.store.literal(keys)
        self._every(literal, elt)
        return literal

    def _emit_grid(self, e: Expr, g: Term) -> None:
        """Bound *e*'s least significant digit from its operands'."""
        match e:
            # `Add`/`Sub` take the finer of the two, which aligned summands share;
            # a selection is one of its operands
            case (Neg() | Abs() | Copysign() | IfExpr() | ListExpr()
                  | Min() | Max() | Add() | Sub() | Sum()):
                gs = self._lsbs(*self._operands(e))
                if gs is not None:
                    self._grid_ge(g, *gs)
                for zero, other in self._zero_arms(e):
                    u = self._lsb_of(other)
                    if u is not None:
                        def above(guard: tuple[int, ...], u: Term = u) -> None:
                            self._grid_ge(g, u, guard=guard)
                        self._when((zero,), above)
            case Mul():
                lhs, rhs = self._lsb_of(e.first), self._lsb_of(e.second)
                if lhs is not None and rhs is not None:
                    self._grid_ge(g, lhs + rhs)
            case Round() | Cast():
                # a multiple of the quantum it rounded at, and of its operand's:
                # a value already on the grid rounds to itself
                found = self._rounding(e)
                if found is not None:
                    self._grid_ge(g, found[0] + 1)
                    self._format_bound(g, e.arg, _BoundKind.LOGB_LOWER)
                ctx = _resolved_ctx(self.fixed, e)
                # an overflow to the largest value can leave digits below both
                if not _overflow_lands_finite(ctx):
                    lsb = self._lsb_of(e.args[0])
                    if lsb is not None and not self._varies(lsb):
                        # not a term varying with a list's index: the grid would
                        # vary with it too, and an aggregate over the results
                        # loses the grid they share
                        self._grid_ge(g, lsb)
                    src = self._msb_of(e.args[0])
                    if found is None and src is not None and isinstance(ctx, _FLOAT_CTXS) \
                            and isinstance(ctx.pmax, int):
                        # rounding leaves the operand's binade only upward, to
                        # an infinity, or among the subnormals, whose digits
                        # are all above it
                        self._grid_ge(g, src - (ctx.pmax - 1))
            case Exp2() | Pow():
                k = self._exp2_arg(e)
                if k is not None:
                    self._grid_ge(g, k)   # one digit, at position `k`
            case _:
                pass    # no rule: the grid keeps only its format bound

    # -- the value channel ---------------------------------------------
    #
    # `logb` bridges the two sorts: the value of `logb(x)` is the variable
    # bounding `x`'s exponent, which is what lets a rounding position and the
    # value being rounded cancel.

    def value_of(self, e: Expr) -> Term | None:
        """*e*'s exact value as an affine term, for an expression used as a
        rounding position.  ``None`` when it is not affine over ``logb``\\ s and
        literals.  Memoized: computing it mints variables and states
        constraints.
        """
        terms = self.out.by_expr.setdefault(e, Terms())
        if terms.value is None:
            # under *e*'s own binders, not the asker's: a value is memoized,
            # and one built outside a loop is shared by uses inside it
            with self._scoped():
                self._binders = self._binders_of.get(e, self._binders)
                terms.value = self._value_uncached(e)
        return terms.value

    def _value_uncached(self, e: Expr) -> Term | None:
        store = self.store
        # A literal, a captured constant, and anything partial evaluation
        # folded all arrive the same way: as one integer.
        const = self.fixed.int_value(e)
        if const is not None:
            return Term((), const)
        match e:
            # A context expression is not part of the walk, so its literals and
            # variables may have no recorded term of their own.
            case Integer():
                return Term((), int(e.as_rational()))
            case Logb() | Neg() | Add() | Sub():
                exact = self._exact_int(e)
                if exact:
                    return self._exact_value(e)
                # rounded: the exact integer only where its range shows so
                v = self._fresh_value(e) if self.fixed.int_range(e) else None
                if v is not None and exact is None:
                    t = self._exact_value(e)
                    if t is not None:
                        def equal(guard: tuple[int, ...], v: Term = v, t: Term = t) -> None:
                            store.le(v, t, guard=guard)
                            store.ge(v, t, guard=guard)
                        self._when(((_Fact.EXACT_INT, e),), equal)
                return v
            case IfExpr() if self._one_space(e, e.ift, e.iff):
                m = self._merge_arms(
                    f'V{len(self.out.by_expr)}', e.cond,
                    self.value_of(e.ift), self.value_of(e.iff),
                )
                self._mark_elt(e, m)
                return m
            case AMax() | AMin() | Max() | Min():
                # `max(...) >= every operand`; an operand with no term
                # contributes none, and the ordering still holds for the rest.
                # A `max` of operands is also one of them, so at most the
                # greatest -- over all of them, or it says nothing.
                m = self._fresh_value(e)
                operands = [e.arg] if isinstance(e, AMax | AMin) else list(e.args)
                ts = [self.value_of(a) for a in operands]
                for t in ts:
                    if t is None:
                        continue
                    if isinstance(e, AMax | Max):
                        store.ge(m, t)
                    else:
                        store.le(m, t)
                known = _all(ts)
                if isinstance(e, Max | Min) and known is not None:
                    if isinstance(e, Max):
                        store.le_max(m, known)
                    else:
                        store.ge_min(m, known)
                return m
            case ListComp():
                return self.value_of(e.elt) if len(e.targets) == 1 else None
            case Var() if self._is_unvalued(self.def_use.find_def_from_use(e)):
                return self._fresh_value(e) if self.fixed.int_range(e) else None
            case Var():
                # a list built by a loop has no defining expression at all
                return self._def_value(self.def_use.find_def_from_use(e))
            case _:
                # No rule, but a range still keeps a `max` over it bounded --
                # enough for a position built from it to materialize.
                return self._fresh_value(e) if self.fixed.int_range(e) else None

    def _zero_arms(self, e: Expr) -> list[tuple[tuple[_Fact, Expr], Expr]]:
        """For an `IfExpr`, each arm's fact "only zero" with the other arm: a
        zero has no digits, so where one arm is zero, the other bounds *e*."""
        if not isinstance(e, IfExpr):
            return []
        return [((_Fact.ZERO, e.ift), e.iff), ((_Fact.ZERO, e.iff), e.ift)]

    def _exact_value(self, e: Logb | Neg | Add | Sub) -> Term | None:
        """*e*'s exact integer value, from its operands'."""
        store = self.store
        match e:
            case Logb():
                t = self._msb_of(e.arg)
                loc: Expr | Definition = e.arg
                if isinstance(e.arg, Var):
                    d = self.def_use.find_def_from_use(e.arg)
                    loc = d
                    t = t if t is not None else self._def(d).msb
                # What anchors the term absolutely -- where the argument is
                # non-zero, since `logb(0)` is `-inf`.  A `with` at a position
                # built from it establishes so (`_visit_context`).
                if t is not None:
                    self._format_bound(t, loc, _BoundKind.LOGB_LOWER, low=store.not_neg_inf(t))
                return t
            case Neg():
                inner = self.value_of(e.arg)
                return None if inner is None else -inner
            case Add() | Sub():
                lhs, rhs = self.value_of(e.first), self.value_of(e.second)
                if lhs is None or rhs is None:
                    return None
                return lhs + rhs if isinstance(e, Add) else lhs - rhs
            case _:
                raise RuntimeError(f'unreachable: {e}')

    def _merge_arms(
        self, tag: str, cond: Expr, ift: Term | None, iff: Term | None,
    ) -> Term | None:
        """A value that is whichever of two arms *cond* selects.

        Where *cond* tests something against zero, the `then` arm is reached
        only where that value *is* zero, and a zero's `logb` is below every
        bound.  So either `iff` is the answer, or nothing the subject's
        magnitude goes on to bound has to hold -- which is one disjunction,
        and is what ties a rounding position built from an exponent back to
        the value it came from.
        """
        if ift is None or iff is None:
            return None
        m = self._var(tag)
        # `m` is one of the two arms, which is what keeps it placed at all ...
        self.store.le_max(m, [ift, iff])
        self.store.ge_min(m, [ift, iff])
        # ... and, where the `then` arm carries no magnitude, `m` tracks the
        # other one.  Both hold; the second alone would leave `m` free below,
        # and an absolute position is as necessary as a relative one.
        vacuous = self._vacuous(cond)
        if vacuous is not None:
            self.store.ge_min(m, [iff, *vacuous])
        # Each arm is reached only where its facts hold, so `m` is at least the
        # lesser arm minimum under them: a constant, carrying none of the `else`
        # arm's facts onto the `then` path, stated by `_bound_merges_below`.
        facts = self._else_facts(cond)
        if facts:
            self._merges.append((m, ift, iff, facts))
        return m

    def _minimum(self, t: Term, assuming: frozenset[int] = frozenset()) -> int | float:
        """The least value *t* can take; `-inf` where nothing bounds it below."""
        return -self.store.maximum(-t, assuming)

    def _vacuous(self, cond: Expr) -> list[Term] | None:
        """`logb`s that every path into the arm *cond* guards leaves free.

        The store satisfies a `ge_min` one way, so a disjunct naming a value
        only *one* path zeroes lets it drive the merge down while the value the
        bound is actually about stays high.  What is usable is a value zero on
        every path -- `sum(group) * scale` is, where neither the group nor the
        scale is.  It is all-or-nothing: a path zeroing nothing would leave the
        disjunction unsatisfiable, which reads as `-inf`.
        """
        paths = self._zero_paths(cond)
        if not paths:
            return None
        every = self._universal_zeros(cond)
        out: list[Term] = []
        seen: set[Term] = set()
        for e in list(self.out.by_expr):
            t = self._msb_of(e)
            if t is None or t in seen:
                continue
            if all(self._forced_zero(e, atoms, every) for atoms in paths):
                seen.add(t)
                out.append(t - 1)
        return out or None

    def _else_facts(self, cond: Expr) -> frozenset[int]:
        """The literals *cond* failing proves: each value some path zeroes
        alone is non-zero.  Not one tested of every element -- `all(...)`
        failing names no element."""
        paths = self._zero_paths(cond, exact=True)
        if not paths:
            return frozenset()
        every = self._universal_zeros(cond)
        summaries = self._summary_vars()
        return frozenset(
            literal for atoms in paths if len(atoms) == 1
            for t in atoms if t not in every
            for (v, _), literal in zip(t.coeffs, self.store.not_neg_inf(t))
            if v.index not in summaries
        )

    def _forced_zero(
        self, e: Expr, atoms: set[Term], every: set[Term],
    ) -> bool:
        """Is *e* zero wherever every term in *atoms* names a zero?

        Only what annihilates: a product with a zero factor, and a sum whose
        every summand is zero.

        *every* is the subset of *atoms* a test made about the whole list --
        `all(x == 0 for x in xs)` -- rather than about one element.  A list's
        term describes an arbitrary element either way, so the two are
        indistinguishable once in the store, but only the universal one makes
        a `Sum` zero: `xs[i] == 0` says nothing about the other summands.
        """
        t = self._msb_of(e)
        if t is not None and t in atoms:
            return True
        match e:
            case Mul():
                return (self._forced_zero(e.first, atoms, every)
                        or self._forced_zero(e.second, atoms, every))
            case Sum():
                # zero on *this* path, and zero for every element rather than
                # the one the guard tested
                inner = self._msb_of(e.arg)
                return inner is not None and inner in atoms and inner in every
            case Neg() | Abs():
                return self._forced_zero(e.arg, atoms, every)
            case _:
                return False

    def _universal_zeros(self, cond: Expr) -> set[Term]:
        """The list summaries *cond* zeroes for **every** element, via an
        `all(...)`.  A bare `xs[i] == 0` names the same term and is not here.
        """
        match cond:
            case Or() | And():
                out: set[Term] = set()
                for a in cond.args:
                    out |= self._universal_zeros(a)
                return out
            case AllOf():
                # `_zero_paths` already reads both shapes an `all` takes --
                # over a comprehension, and over the list a loop filled.  Only
                # one path is every element's: `all(a or b)` is not `all(a)`.
                paths = self._zero_paths(cond)
                return paths[0] if paths is not None and len(paths) == 1 else set()
            case Var():
                return self._universal_zeros_of(
                    self.def_use.find_def_from_use(cond)
                )
            case _:
                return set()

    def _universal_zeros_of(self, d: Definition) -> set[Term]:
        """:meth:`_universal_zeros`, reached through a definition."""
        if isinstance(d, PhiDef):
            if d.is_loop:
                return set()
            return (self._universal_zeros_of(self.def_use.defs[d.lhs])
                    | self._universal_zeros_of(self.def_use.defs[d.rhs]))
        return (self._universal_zeros(d.site.expr)
                if isinstance(d.site, Assign) else set())

    def _zero_paths(self, cond: Expr, exact: bool = False) -> list[set[Term]] | None:
        """One set of zeroed `logb`s per path making *cond* true.

        ``None`` where some path zeroes nothing.  Lowering leaves `a or b` as a
        phi over two conditions and `all(xs)` as a reduce over a list an inner
        loop filled, so both are read through.

        With *exact*, each path must also *make* *cond* true, which is what a
        failed *cond* can be read back from: a phi is not read, since it may be
        an `and`.
        """
        match cond:
            case Compare(ops=(CompareOp.EQ,), args=(lhs, rhs)):
                for value, other in ((rhs, lhs), (lhs, rhs)):
                    if self.fixed.int_value(value) == 0:
                        t = self._msb_of(other)
                        return None if t is None else [{t}]
                return None
            case Or():
                # `And` is the dual and is not handled
                return self._zero_paths_all(cond.args, exact)
            case AllOf(arg=ListComp() as comp):
                # every element true, so whatever the element tests is zero
                return self._every_element(
                    comp, self._zero_paths(comp.elt, exact),
                    [self._binder(comp, k) for k in range(len(comp.targets))])
            case AllOf(arg=Var() as xs):
                # ... and the same after the comprehension became a loop
                d = self.def_use.find_def_from_use(xs)
                r = self._built_region(d)
                elt = self._built_expr.get(r) if r is not None else None
                return None if elt is None else self._every_element(
                    xs, self._zero_paths(elt, exact), [self._elements(d)])
            case Var():
                return self._zero_paths_of(self.def_use.find_def_from_use(cond), exact)
            case _:
                return None

    def _every_element(
        self, lst: Expr, paths: list[set[Term]] | None, over: list[Key],
    ) -> list[set[Term]] | None:
        """*paths*, an element's, as `all` over the list *lst* reads them.  An
        empty list makes `all` true and zeroes nothing, so where *lst* may be
        empty a path keeps only values varying with its element (*over*), which
        an empty list has none of; one keeping nothing leaves no paths."""
        n = self._len_of(lst)
        if paths is None or (n is not None and n > 0):
            return paths
        spaces = self.store.spaces
        classes = {spaces.find(k) for k in over}
        out = []
        for atoms in paths:
            kept = {t for t in atoms if any(spaces.find(k) in classes for k in self._varies(t))}
            if not kept:
                return None
            out.append(kept)
        return out

    def _zero_paths_of(self, d: Definition, exact: bool = False) -> list[set[Term]] | None:
        """*d*'s paths, taking a merge as the paths that reach it."""
        if isinstance(d, PhiDef):
            if d.is_loop or exact:
                return None     # carried, or maybe an `and`, not the `a or b` this reads
            return self._zero_paths_all(
                [self.def_use.defs[i] for i in (d.lhs, d.rhs)]
            )
        return self._zero_paths(d.site.expr, exact) if isinstance(d.site, Assign) else None

    def _zero_paths_all(
        self, branches: Sequence[Expr] | Sequence[Definition], exact: bool = False,
    ) -> list[set[Term]] | None:
        """Every branch's paths together, or `None` if any branch has none."""
        found: list[set[Term]] = []
        for b in branches:
            part = (
                self._zero_paths(b, exact) if isinstance(b, Expr)
                else self._zero_paths_of(b, exact)
            )
            if part is None:
                return None
            found.extend(part)
        return found

    def _def_value(self, d: Definition) -> Term | None:
        """*d*'s value, looking through to whatever expression defines it."""
        const = self.fixed.int_value(d)
        if const is not None:
            return Term((), const)
        r = self._built_region(d)
        known = self._built_terms(r) if r is not None else self.out.by_def.get(d)
        if known is not None and known.value is not None:
            return known.value
        return self.value_of(d.site.expr) if isinstance(d.site, Assign) else None

    def _visit_branches(self, stmt: If1Stmt | IfStmt, cond: Expr) -> None:
        """Merge what the two paths through *stmt* leave behind."""
        phis = self.def_use.phis[stmt]
        if not phis:
            return
        then_fin = self._arm_finite(stmt, 0)
        else_fin = self._arm_finite(stmt, 1)
        # the guards under which each arm did not run
        then_untaken: list[tuple[int, ...]] = [(literal,) for literal in self._arm_non_finite(stmt, 0)]
        else_untaken: list[tuple[int, ...]] = [(literal,) for literal in self._arm_non_finite(stmt, 1)]
        for phi in phis:
            ift, iff = self._arm_defs(stmt, phi)
            self._unify_elements(phi, ift)
            self._unify_elements(phi, iff)
            self._finite_backward(phi, (then_fin | self._implied_by(ift)) & (else_fin | self._implied_by(iff)))
            # An arm leaving a built element unwritten is left out: it is
            # uninitialized.  An arm with no digits -- no finite non-zero
            # value -- states nothing, so where it has none, the other arm
            # alone bounds the phi, as `_skip_non_finite` does for returns.
            unwritten = {d for d in (ift, iff) if phi in self._in_build and d not in self._in_build}
            written = [d for d in (ift, iff) if d not in unwritten]
            terms = _all(self.out.by_def.get(d) for d in written)
            if written and terms is not None:
                self._bracket(self._def(phi), phi, terms)
            for gone, kept in ((ift, iff), (iff, ift)) if not unwritten else ():
                t = self.out.by_def.get(kept)
                if t is None:
                    continue
                def kept_alone(guard: tuple[int, ...], phi: PhiDef = phi, t: Terms = t) -> None:
                    # where the arm left out is not finite, neither is the phi
                    self._bracket(self._def(phi), phi, [t], finite=True, guard=guard)

                def kept_finite(guard: tuple[int, ...], phi: PhiDef = phi, t: Terms = t) -> None:
                    self._bracket(self._def(phi), phi, [t], guard=guard)

                self._when(((_Fact.NO_DIGITS, gone),), kept_alone)
                self._when(((_Fact.NO_DIGITS, gone), (_Fact.FINITE, gone)), kept_finite)
            if unwritten:
                value = next((self._def_value(d) for d in (ift, iff) if d not in unwritten), None)
            elif not self._one_space(phi, ift, iff):
                value = None
            else:
                arms = self._def_value(ift), self._def_value(iff)
                value = self._merge_arms(f'V{len(self.out.by_def)}', cond, *arms)
                if value is None:
                    value = self._finite_arm_value(phi, (ift, iff), arms)
            if value is not None:
                self.out.by_def.setdefault(phi, Terms()).value = value
                self._mark_elt(phi, value)
            then_untaken += self._left_non_finite(phi, ift)
            else_untaken += self._left_non_finite(phi, iff)
        for phi in phis:
            ift, iff = self._arm_defs(stmt, phi)
            for guard in then_untaken:
                self._untaken(phi, iff, guard)
            for guard in else_untaken:
                self._untaken(phi, ift, guard)

    def _finite_arm_value(
        self, phi: PhiDef, defs: tuple[Definition, Definition], values: tuple[Term | None, Term | None],
    ) -> Term | None:
        """*phi*'s value where one arm leaves it only infinite, so with no
        value, and the other has one: that one, wherever *phi*'s value is
        finite -- an infinity's is past every bound."""
        ift, iff = defs
        a, b = values
        for d, gone, kept in ((ift, a, b), (iff, b, a)):
            cls = self._classes.by_def.get(d)
            if gone is None and kept is not None and isinstance(cls, ValueClass) \
                    and cls and not cls & ~ValueClass.INF:
                v = self._fresh_value(phi)
                self._one_of(Terms(value=v), [Terms(value=kept)], self.store.finite(v))
                return v
        return None

    def _left_non_finite(self, phi: PhiDef, d: Definition) -> list[tuple[int, ...]]:
        """Guards under which the arm defining *phi* as *d* did not run, where
        *d* is never finite: *phi* finite, and, where *d* is only ever
        infinite, *phi*'s value finite -- an infinity's is past every bound,
        and a NaN's is unconstrained."""
        cls = self._classes.by_def.get(d)
        if not isinstance(cls, ValueClass) or cls & (ValueClass.ZERO | ValueClass.FINITE):
            return []
        out: list[tuple[int, ...]] = [(self._lit(phi),)]
        value = self.out.by_def[phi].value if phi in self.out.by_def else None
        if value is not None and value.coeffs and not cls & ValueClass.NAN:
            out.append(self.store.finite(value))
        return out

    def _arm_defs(self, stmt: If1Stmt | IfStmt, phi: PhiDef) -> tuple[Definition, Definition]:
        """*phi*'s definitions on the `then` path and the other."""
        # `lhs` is the `then` arm of an `if`/`else`, but the *untaken* path of
        # a one-armed `if`, where the body is `rhs`
        ift, iff = self.def_use.defs[phi.rhs], self.def_use.defs[phi.lhs]
        return (iff, ift) if isinstance(stmt, IfStmt) else (ift, iff)

    def _arm_finite(self, stmt: If1Stmt | IfStmt, arm: int) -> frozenset[int]:
        """The literals "*d* is finite" for each *d* that arm *arm* of *stmt*
        runs only where finite, and that is one value wherever *stmt* runs."""
        non_finite = ValueClass.NAN | ValueClass.INF
        return frozenset(
            self._lit(d) for d, cls in self._classes.arm_facts.get(stmt, ((), ()))[arm]
            if not cls & non_finite and _encloses(self._loops_of_def(d), self._loops)
        )

    def _implied_by(self, d: Definition) -> frozenset[int]:
        """What *d* being finite implies."""
        msb = self.out.by_def[d].msb if d in self.out.by_def else None
        if msb is None or len(msb.coeffs) != 1:
            return frozenset()
        return self.store.closed(frozenset(self.store.high(msb)))

    def _finite_backward(self, phi: Definition, implied: frozenset[int]) -> None:
        """*phi* is finite only where the arm it took is, so it implies
        *implied*: what both arms, finite, would."""
        msb = self._def(phi).msb if isinstance(self._type_of(phi), RealType) else None
        for h in self.store.high(msb) if msb is not None else ():
            for literal in implied:
                self.store.imply(h, literal)

    def _arm_non_finite(self, stmt: If1Stmt | IfStmt, arm: int) -> list[int]:
        """The literals "*d* is finite" for each *d* that arm *arm* (0 `then`, 1
        `else`) of *stmt* runs only where non-finite: where one holds, that
        arm is untaken."""
        out: list[int] = []
        for d, cls in self._classes.arm_facts.get(stmt, ((), ()))[arm]:
            if not cls & (ValueClass.ZERO | ValueClass.FINITE):
                for literal in self._finite_lits(d):
                    if literal not in out:
                        out.append(literal)
        return out

    def _finite_lits(self, d: Definition) -> list[int]:
        """Literals each implying "*d* is finite": its own, and where *d*
        reads an element over the whole of a list nothing changes, "every
        element is finite", at whatever index and in whatever iteration."""
        out = [self._lit(d)]
        ref = d.site.expr if isinstance(d, AssignDef) and isinstance(d.site, Assign) else None
        if (
            isinstance(ref, ListRef)
            and isinstance(ref.value, Var)
            and isinstance(self._type_of(ref), RealType)
            and self._covers(ref.index, self._len_of(ref.value))
        ):
            d_lst = self.def_use.find_def_from_use(ref.value)
            region = self._classes.alias.region_of(d_lst)
            if region is not None and not self._classes.alias.may_change(d_lst):
                literal = self._elt_guards.get(region)
                if literal is None:
                    literal = self._elt_guards[region] = self.store.literal(self._list_binders(d_lst, ref))
                self._every(literal, self._def(d_lst))
                out.append(literal)
        return out

    def _lit(self, d: Definition) -> int:
        """The literal "*d* is finite": its `msb`'s `high`, which a parameter
        shares with its argument along with the variable."""
        literal = self._guards.get(d)
        if literal is None:
            msb = self._def(d).msb
            if msb is not None and len(msb.coeffs) == 1:
                (literal,) = self.store.high(msb)
            else:
                literal = self.store.literal(self._def_binders(d))
            self._guards[d] = literal
        return literal

    def _list_binders(self, d: Definition, at: Expr) -> tuple[Key, ...]:
        """The binders the list *d*, read at *at*, is one value for: those
        around the read but its own elements', which a literal about every
        element does not vary with."""
        spaces = self.store.spaces
        own = {spaces.find(k) for k in self._all_elements(d)}
        return tuple(k for k in self._binders_of.get(at, self._binders) if spaces.find(k) not in own)

    def _every(self, literal: int, elt: Terms) -> None:
        """*literal* says every element is finite, so each one's `high`."""
        for h in self.store.high(elt.msb) if elt.msb is not None else ():
            self.store.imply(literal, h)

    def _untaken(self, phi: Definition, other: Definition, guard: tuple[int, ...]) -> None:
        """*phi* is *other* wherever *guard* holds, the arm untaken."""
        src = self.out.by_def.get(other)
        if src is not None and self._one_space(phi, other):
            self._one_of(self._def(phi), [replace(src, value=self._def_value(other))], guard)

    def _unvalued(self) -> set[Region]:
        """The regions whose lists are region summaries (digit-bound.md,
        "Lists"): stored into while another name's definition may be live, or
        through a row; stored into by a loop iterating them; not index
        functions (:meth:`_not_index_functions`); or handed to a callee that
        may store into them.  Drops those regions' builders, and records the
        definitions inside a builder."""
        alias = self._classes.alias
        placed = dict(_placed(self.func.body))
        order = {s: k for k, s in enumerate(placed)}

        def later(d: Definition, w: Stmt) -> bool:
            # defined only past *w*, in no loop around it: dead wherever *w* runs
            site = d.site
            return (isinstance(site, Stmt) and site in order and order[site] > order[w]
                    and not set(placed[site]) & set(placed[w]))

        out: set[Region] = set()
        for stmt in placed:
            match stmt:
                case IndexedAssign():
                    r = alias.region_of(self.def_use.find_def_from_use(stmt), len(stmt.indices) - 1)
                    if r is not None and any(
                        len(stmt.indices) > 1 or (d.name != stmt.var and not later(d, stmt))
                        for d in alias.defs_in(r)
                    ):
                        out.add(r)
                case ForStmt(iterable=Var() as xs):
                    r = alias.region_of(self.def_use.find_def_from_use(xs))
                    if r is not None and any(
                        isinstance(s, IndexedAssign)
                        and alias.region_of(self.def_use.find_def_from_use(s)) == r
                        for s in _stmts(stmt.body)
                    ):
                        out.add(r)
                case _:
                    pass
        out |= self._not_index_functions(placed)
        calls = (e for stmt in placed for e in _exprs(stmt) if isinstance(e, Call))
        writes: dict[FuncDef, frozenset[int]] = {}
        for e in calls:
            if isinstance(e.fn, Function):
                if e.fn.ast not in writes:
                    writes[e.fn.ast] = _written_params(e.fn.ast)
                for i in writes[e.fn.ast]:
                    self._written_args.append(e.args[i])
                    r = alias.region_of_expr(e.args[i])
                    while r is not None:
                        out.add(r)
                        r = alias.region_at(r)
        self._builders = {
            r: b for r, b in self._builders.items()
            if not any(alias.region_of(b[1], k) in out for k in range(self._depth(b[1])))
        }
        for d in self.def_use.defs:
            r = alias.region_of(d) if isinstance(self._type_of(d), ListType) else None
            site = d.site
            if r in self._builders and isinstance(site, Stmt) and self._builders[r][0] in placed.get(site, ()):
                self._in_build.add(d)
        return out

    def _not_index_functions(self, placed: dict[Stmt, tuple[Stmt, ...]]) -> set[Region]:
        """The regions whose lists are not index functions (digit-bound.md,
        "Lists"): stored into other than by a :meth:`_builder`, or carried by
        another loop.  Records each builder, and the phis that are read."""
        alias = self._classes.alias
        stores: dict[Region, list[IndexedAssign]] = {}
        for stmt in placed:
            if isinstance(stmt, IndexedAssign):
                r = alias.region_of(self.def_use.find_def_from_use(stmt))
                if r is not None:
                    stores.setdefault(r, []).append(stmt)
        # A phi is read where something uses it, or a phi that is read takes it:
        # an iteration then sees what an earlier one left.  A list built anew
        # in each iteration has a phi nothing reads.
        read = {d for d, us in self.def_use.uses.items() if isinstance(d, PhiDef) and us}
        todo = list(read)
        while todo:
            p = todo.pop()
            for q in (self.def_use.defs[p.lhs], self.def_use.defs[p.rhs]):
                if isinstance(q, PhiDef) and q not in read:
                    read.add(q)
                    todo.append(q)
        self._read_phis = read
        out: set[Region] = set()
        for d in self.def_use.defs:
            r = alias.region_of(d) if isinstance(self._type_of(d), ListType) else None
            if r is None or r in out:
                continue
            built = self._builder(r, stores.get(r, []), placed)
            loop = built[0] if built is not None else None
            carried = isinstance(d, PhiDef) and d.is_loop and d.site is not loop and d in read
            if carried or (stores.get(r) and built is None):
                out.add(r)
            elif built is not None:
                self._builders[r] = built
        return out

    def _builder(
        self, r: Region, stores: list[IndexedAssign], placed: dict[Stmt, tuple[Stmt, ...]],
    ) -> tuple[ForStmt, Definition, PhiDef] | None:
        """The loop building the list of region *r*, the `empty` it fills and
        the loop's phi of it,
        where every store into it writes element `k` at the `k`-th iteration
        of that loop, the innermost around it, for every `k`, and the region
        holds no other object."""
        loops = {placed[stmt][-1] if placed[stmt] else None for stmt in stores}
        if len(loops) != 1:
            return None
        loop = loops.pop()
        if not isinstance(loop, ForStmt):
            return None
        for stmt in stores:
            if len(stmt.indices) != 1:
                return None
            idx = stmt.indices[0]
            # the loop's own index, or a count of its iterations (a gather)
            target = isinstance(idx, Var) and isinstance(loop.iterable, Range1) and isinstance(loop.target, NamedId) and (
                self.def_use.find_def_from_use(idx) == self.def_use.find_def_from_site(loop.target, loop))
            if not target and not self._counts(loop, idx):
                return None
        alias = self._classes.alias
        phis = [p for p in self.def_use.phis.get(loop, ()) if alias.region_of(p) == r]
        if len(phis) != 1:
            return None
        alloc = self.def_use.defs[phis[0].lhs]
        if not _is_empty_alloc(alloc):
            return None
        n = _size(self.array_size.by_def.get(alloc))
        if n is None or self._len_of(loop.iterable) != n:
            return None
        # the `empty` is the region's one object: another put in it later is not built
        for d in alias.defs_in(r):
            site = d.site
            if site is not alloc.site and (isinstance(site, Argument) or (
                    isinstance(site, Assign) and not isinstance(site.expr, Var | ListRef | IfExpr))):
                return None
        return loop, alloc, phis[0]

    def _inner_region(self, loc: Expr | Definition) -> Region | None:
        """The region holding the innermost elements of the list *loc*."""
        alias = self._classes.alias
        r = alias.region_of(loc) if isinstance(loc, Definition) else alias.region_of_expr(loc)
        for _ in range(self._depth(loc) - 1):
            r = alias.region_at(r) if r is not None else None
        return r

    def _bound_summaries(self) -> None:
        """Each read of a list that is not an index function is one of the
        values entering its region, at some index and iteration (digit-bound.md,
        "Lists")."""
        entries, made = self._region_entries()
        spaces = self.store.spaces
        for terms, loc, r in self._summary_reads:
            if r is None:
                continue
            srcs = entries.get(r)
            if not srcs or terms.msb is None:
                continue
            # what a read is one of is at its own iteration of every loop the
            # region's objects are all made in, and at some point of the rest
            here = (*self.params.outer, *made.get(r, ()))
            kept = {spaces.find(k) for k in here}
            at = self._binders_of.get(loc, self._binders) if isinstance(loc, Expr) else self._def_binders(loc)
            anywhere = []
            for i, src in enumerate(srcs):
                moved = {k for t in (src.msb, src.lsb, src.value) if t is not None
                         for k in self._varies(t) if spaces.find(k) not in kept}
                # each read is its own value: a witness of its own, varying with it
                anywhere.append(self._copy(src, moved, _Witness((id(terms), i)), at) if moved else src)
            self._bracket(terms, loc, anywhere)

    def _region_entries(self) -> tuple[dict[Region, list[Terms]], dict[Region, tuple[Key, ...]]]:
        """What enters each region of innermost list elements: a parameter's
        or an allocation's elements, and every value stored.  A region with
        an entry nothing bounds -- a callee's store, an unmodeled list -- has
        none: nothing bounds what it holds.  And the binders every object in
        the region is made inside, where no phi carries one past an
        iteration: a read there sees that iteration's objects alone."""
        out: dict[Region, list[Terms]] = {}
        unknown: set[Region] = set()
        made: dict[Region, set[Key]] = {}
        carried: dict[Region, set[Key]] = {}
        for d in self.def_use.defs:
            if not self._depth(d):
                continue
            r = self._inner_region(d)
            if r is None:
                continue
            match d.site:
                case Argument():
                    made[r] = set()
                    t = self.out.by_def.get(d)
                case IndexedAssign() as w:
                    t = self.out.by_expr.get(w.expr)
                case Assign(expr=Var() | ListRef() | IfExpr()):
                    continue    # names a list in the region
                case Assign(expr=x) as site:
                    around = set(self._binders_of.get(site, ())) - set(self.params.outer)
                    made[r] = around if r not in made else made[r] & around
                    if isinstance(x, Empty):
                        continue    # holds nothing yet
                    t = self.out.by_expr.get(x)
                case ForStmt() | WhileStmt() as loop if d in self._read_phis:
                    carried.setdefault(r, set()).add(self._binder(loop))
                    continue
                case _:
                    continue    # a phi or a loop target: names a list in the region
            if t is None or t.msb is None:
                unknown.add(r)
            else:
                out.setdefault(r, []).append(t)
        unknown.update(r for r in (self._inner_region(a) for a in self._written_args) if r is not None)
        fixed = {r: tuple(made.get(r, set()) - carried.get(r, set())) for r in out}
        return {r: ts for r, ts in out.items() if r not in unknown}, fixed

    def _is_unvalued(self, d: Definition) -> bool:
        """Is *d* a region summary at any depth (:meth:`_unvalued`)?  A list
        holding such rows is."""
        alias = self._classes.alias
        return any(alias.region_of(d, k) in self._unvalued_regions for k in range(self._depth(d)))

    def _assumed(self, e: Expr) -> frozenset[int]:
        """The guard literals *e* may assume: each definition
        `ValueClassInfer` proves finite where *e* is evaluated, and only where
        that definition is one value for every evaluation of *e* -- a
        definition in a loop *e* is outside of is one per iteration.

        And what every `with` dominating *e* makes true; see
        :meth:`_visit_context`."""
        outer = self.outer()
        outer |= frozenset(self._arms_of.get(e, ()))
        summaries = self._summaries if self._summaries is not None else self._summary_vars()
        outer |= frozenset(
            literal for v, literal in self._established_at.get(e, ()) if v not in summaries
        )
        at = self._loops_of_expr.get(e)
        if at is None:
            return outer
        non_finite = ValueClass.NAN | ValueClass.INF
        return outer | frozenset(
            literal for d, literal in self._guards.items()
            if _encloses(self._loops_of_def(d), at)
            and not self._classes.class_at(d, e) & non_finite
        ) | frozenset(
            literal for region, literal in self._elt_guards.items()
            if not self._classes.elements_at(region, e) & non_finite
        )

    def _loops_of_def(self, d: Definition) -> tuple[Stmt, ...] | None:
        """The loops *d* takes a value in, or ``None`` where not known."""
        site = d.site
        if isinstance(site, Argument):
            return ()
        loops = self._loops_of_stmt.get(site) if isinstance(site, Stmt) else None
        if loops is None:
            return None
        # a loop's own target and phis take a value per iteration of it
        return (*loops, site) if isinstance(site, ForStmt | WhileStmt) else loops

    def _visit_context(self, stmt: ContextStmt, ctx: Any) -> None:
        """Constructing a fixed-point context needs its position finite, so
        whatever the `with` dominates may assume it."""
        self._visit_expr(stmt.ctx, ctx)
        scope = self._scope_of.get(stmt)
        found = self._position(scope) if scope is not None else None
        if found is not None:
            pos = found[0]
            for literals in (self.store.not_neg_inf(pos), self.store.high(pos)):
                self._established |= {(v.index, literal) for (v, _), literal in zip(pos.coeffs, literals, strict=True)}
        self._visit_block(stmt.body, ctx)

    def _summary_vars(self) -> set[int]:
        """The variables some list's terms name.  Each stands for every element,
        so a fact about one element -- a failed `xs[i] == 0`, or a `with` at
        `logb(xs[i]) - k` -- is no fact about it."""
        out: set[int] = set()
        for loc, terms in (*self.out.by_expr.items(), *self.out.by_def.items()):
            if isinstance(self._type_of(loc), ListType):
                for t in (terms.msb, terms.lsb, terms.value):
                    if t is not None:
                        out.update(v.index for v, _ in t.coeffs)
        return out

    def _visit_block(self, block: StmtBlock, ctx: Any) -> None:
        # a `with` dominates the rest of its block, and nothing past it
        established = self._established
        super()._visit_block(block, ctx)
        self._established = established

    def _visit_statement(self, stmt: Stmt, ctx: Any) -> Any:
        self._arms_of[stmt] = self._arms
        self._loops_of_stmt[stmt] = self._loops
        self._binders_of[stmt] = self._binders
        return super()._visit_statement(stmt, ctx)

    def _visit_while(self, stmt: WhileStmt, ctx: Any) -> None:
        # A binder no copy moves and no equation names, so its phis are not
        # joined: what the body computes varies with its iterations, and past
        # it a phi has terms of its own (digit-bound.md, "Control").
        w = self._binder(stmt)
        self.store.spaces.open(w, self._binders)
        with self._scoped():
            self._loops, self._binders = (*self._loops, stmt), (*self._binders, w)
            tops = self._carried_values(stmt)
            super()._visit_while(stmt, ctx)
        for phi in self.def_use.phis[stmt]:
            if isinstance(self._type_of(phi), RealType | ListType):
                terms = Terms()
                self._fresh_interval(terms, phi, f'x{len(self.out.by_def)}')
                if phi in tops:
                    self._carry(phi, tops[phi], terms, False)
                self.out.by_def[phi] = terms

    def _visit_if1(self, stmt: If1Stmt, ctx: Any) -> None:
        self._visit_expr(stmt.cond, ctx)
        self._visit_arm(stmt.body, ctx, stmt.cond, True)
        self._visit_branches(stmt, stmt.cond)

    def _visit_if(self, stmt: IfStmt, ctx: Any) -> None:
        self._visit_expr(stmt.cond, ctx)
        self._visit_arm(stmt.ift, ctx, stmt.cond, True)
        self._visit_arm(stmt.iff, ctx, stmt.cond, False)
        self._visit_branches(stmt, stmt.cond)

    def _visit_arm(self, block: StmtBlock, ctx: Any, cond: Expr, truth: bool) -> None:
        """*block* under a literal "this arm runs", which guards what holds
        only there and every expression in it assumes, and where *cond* is
        *truth*."""
        with self._scoped():
            arm = self.store.literal(self._binders)
            self._arms = (*self._arms, arm)
            self._bound_by_test(cond, truth, arm)
            self._visit_block(block, ctx)

    def _bound_by_test(self, cond: Expr, truth: bool, arm: int) -> None:
        """What `abs(x) >= c`, *truth* on the arm *arm*, says of `logb(x)`
        there: at least `c`'s binade, which no format states -- a format
        cannot exclude a neighborhood of zero -- where the `abs` rounds
        exactly.  A NaN fails every
        comparison, so reaches a negated test's arm, but its `logb` is `+inf`.
        An upper bound is the refined format's."""
        match cond:
            case Not():
                self._bound_by_test(cond.arg, not truth, arm)
            case And() if truth:
                for a in cond.args:
                    self._bound_by_test(a, True, arm)
            case Or() if not truth:
                for a in cond.args:
                    self._bound_by_test(a, False, arm)
            case Var():
                d = self.def_use.find_def_from_use(cond)
                if isinstance(d, AssignDef) and isinstance(d.site, Assign):
                    self._bound_by_test(d.site.expr, truth, arm)
            case Compare() if len(cond.ops) == 1:
                op = cond.ops[0] if truth else cond.ops[0].negate()
                a, b = cond.args
                for x, y, o in ((a, b, op), (b, a, op.invert())):
                    if o not in (CompareOp.GE, CompareOp.GT) or not (
                        isinstance(x, Abs) and isinstance(x.arg, Var) and isinstance(y, RationalVal)
                    ) or y.as_rational() <= 0:
                        continue
                    t = self._def(self.def_use.find_def_from_use(x.arg)).msb
                    if t is not None:
                        def at_least(g: tuple[int, ...], t: Term = t, lo: int = _binade_of(y.as_rational())) -> None:
                            self.store.ge(t, lo, guard=(arm, *g))
                        self._when(((_Fact.EXACT, x),), at_least)
            case _:
                pass

    @contextmanager
    def _scoped(self) -> Iterator[None]:
        """Undo the body's changes to the walk's scoped fields."""
        saved = self._binders, self._loops, self._arms, self._gather, self._trip
        try:
            yield
        finally:
            self._binders, self._loops, self._arms, self._gather, self._trip = saved

    def _fresh_value(self, loc: Expr | Definition) -> Term:
        """A value variable for *loc*, bounded by the range its format gives."""
        v = self._var(f'V{len(self.out.by_expr)}')
        # `min(logb(0), 5)` is not finite
        self._format_bound(v, loc, _BoundKind.INT_RANGE, low=self.store.not_neg_inf(v), low_where_finite=True)
        return v

    def _carried_values(self, stmt: ForStmt | WhileStmt) -> dict[PhiDef, Term]:
        """Each carried integer's value at the top of an iteration, minted in
        the loop for its body to read."""
        out: dict[PhiDef, Term] = {}
        for phi in self.def_use.phis[stmt]:
            if isinstance(self._type_of(phi), RealType) and self.fixed.int_range(phi) is not None:
                top = self._def(phi)
                if top.value is None:
                    top.value = self._fresh_value(phi)
                out[phi] = top.value
        return out

    def _carry(self, phi: PhiDef, top: Term, out: Terms, runs: bool) -> None:
        """Give *out*, *phi*'s terms past its loop, a value, which
        :meth:`_bound_carried` relates to the loop's, and where it surely
        *runs*, its iterations'.  Like the value at the
        top of an iteration, it is fresh: relating either to the iteration
        before or the last would copy the body's value, and everything it is
        built from."""
        body = self._def_value(self.def_use.defs[phi.rhs])
        out.value = self._fresh_value(phi)
        if body is not None:
            self._carried.append((top, body, out.value, self._def_value(self.def_use.defs[phi.lhs]), runs))

    def _exp2_arg(self, e: Expr) -> Term | None:
        """*e*'s exponent when it is a power of two, directly or through a name
        bound to one.  Only base two: a general power is irrational, and
        nothing states it exactly."""
        match self.def_use.defining_expr(e):
            case Exp2() as p:
                return self.value_of(p.arg)
            case Pow() as p if self.fixed.int_value(p.first) == 2:
                return self.value_of(p.second)
            case _:
                return None

    def _rounding(self, e: Expr) -> tuple[Term, RoundingMode | None] | None:
        """The digit position *e* rounds at, and the mode it rounds with.

        A *concrete* fixed-point context counts too: it is unbounded above, so
        what limits the result is the operand's own reach.  A rescaled program
        is entirely of that shape.

        ``None`` for an expression that uses no context at all -- a bare
        literal, say -- which `_active` asks about as readily as a rounding.
        """
        if e not in self.ctx_use.use_to_scope:
            return None
        return self._position(self.ctx_use.find_scope_from_use(e))

    def _position(self, scope: ContextScope) -> tuple[Term, RoundingMode | None] | None:
        """The digit position *scope* rounds at, and the mode it rounds with."""
        ctx = self.scopes.get(scope, scope.ctx)
        pos: object
        rm: object
        if isinstance(ctx, MPFixedContext) or (
            # a bounded one, where an overflow does not wrap or saturate
            isinstance(ctx, MPBFixedContext)
            and ctx.overflow in (OverflowMode.OVERFLOW, OverflowMode.ASSERT)
        ):
            pos = ctx.nmin
            # a stochastic context rounds away from zero whatever `rm` says,
            # so it reports no mode and is assumed to carry
            rm = None if ctx.is_stochastic() else ctx.rm
        elif isinstance(ctx, PartialContext) and ctx.cls is MPFixedContext and ctx.args:
            pos = ctx.args[0]
            # partial evaluation hands back foreign values wrapped
            arg_rm = ctx.args[1] if len(ctx.args) > 1 else None
            given: Any = next((v for k, v in ctx.kwargs if k == 'rm'), arg_rm)
            rm = unwrap_foreign(given)
        else:
            return None
        if not isinstance(rm, RoundingMode):
            rm = None
        if isinstance(pos, int):
            return Term((), pos), rm
        if isinstance(pos, Expr):
            n = self.value_of(pos)
            return None if n is None else (n, rm)
        return None

    # -- index sets ------------------------------------------------------
    #
    # A list has one set of terms, its *representative*, describing an
    # arbitrary element.  A part gets a copy, with every fact replayed onto it
    # (`DigitBoundStore.instance`).
    #
    def _len_of(self, e: Expr) -> int | None:
        return _size(self.array_size.by_expr.get(e))

    def _covers(self, index: Expr, length: int | None) -> bool:
        """Does *index* run over every element of a list of *length*?

        True when it reads a loop variable this walk registered and the list is
        exactly as long as the loop has iterations.  That check separates an
        element access from an arbitrary index: ``xs[i]`` under
        ``for i in range(len(xs))`` visits all of ``xs``, and the same
        expression under ``range(16)`` visits some of it.
        """
        if not isinstance(index, Var) or length is None:
            return False
        return self._loop_index.get(self.def_use.find_def_from_use(index)) == length

    def _range_key(self, e: Expr) -> _Range | None:
        """An identity for a range, so two loops over the same one land on
        the same index set."""
        match e:
            case Range2():
                step: _Operand | None = 1
            case Range3():
                step = self._part_key(e.third)
            case _:
                return None
        start, stop = self._part_key(e.first), self._part_key(e.second)
        if start is None or stop is None or step is None:
            return None
        return _Range(start, stop, step)

    def _part_key(self, e: Expr) -> _Operand | None:
        """*e* as an :data:`_Operand`, or `None`."""
        const = self.fixed.int_value(e)
        if const is not None:
            return const
        if isinstance(e, Var):
            return self.def_use.find_def_from_use(e)
        return None

    def _elt_key(self, d: Definition) -> _Elts | None:
        """The index set of *d* if it is `a + s * k` for `k` over
        `range(n)`."""
        if not isinstance(d, AssignDef) or not isinstance(d.site, Assign):
            return None
        return self._elt_key_of(d.site.expr)

    def _elt_key_of(self, e: Expr) -> _Elts | None:
        """The index set of *e* if it is `a + s * k` for `k` over
        `range(n)`."""
        if not isinstance(e, Add):
            return None
        for start, step in ((e.first, e.second), (e.second, e.first)):
            if isinstance(step, Var):
                d = self.def_use.find_def_from_use(step)
                if isinstance(d, AssignDef) and isinstance(d.site, Assign) and isinstance(d.site.expr, Mul):
                    # `s * k` bound to a name, as statement form binds it
                    step = d.site.expr
            pairs = [(step.first, step.second), (step.second, step.first)] \
                if isinstance(step, Mul) else [(None, step)]
            a = self._part_key(start)
            for s, k in pairs:
                if not isinstance(k, Var) or a is None or self._trip is None:
                    continue
                if self.def_use.find_def_from_use(k) is not self._trip[0]:
                    continue
                b = 1 if s is None else self._part_key(s)
                if b is not None:
                    return _Elts(a, b, self._trip[1])
        return None

    def _at_index(self, lst: Var, idx: Expr) -> Terms | None:
        """*lst*'s element terms at *idx*: an index set (:meth:`_at_index_set`),
        a constant `k`, the set ``range(k, k + 1)``, or `a + s * k` written
        inline."""
        if isinstance(idx, Var):
            return self._at_index_set(lst, idx)
        k = self.fixed.int_value(idx)
        if k is not None:
            return self._instance(lst, _Range(k, k + 1))
        key = self._elt_key_of(idx)
        return None if key is None else self._instance(lst, key, self._trip_binder())

    def _at_index_set(self, lst: Var, idx: Var) -> Terms | None:
        """*lst*'s element terms restricted to the index set *idx* covers:
        the enclosing loop's range, or `a + s * k` over a trip count
        (:meth:`_elt_key`); ``None`` where there is no such set.

        A bound the part builds -- a ``max`` over it -- says nothing about
        the rest, so the part gets variables of its own and the store replays
        onto them every fact that holds at every index.  Two parts are
        related exactly when their loops run over the same range, which is
        what the key is for: one renaming per index set, so ``es`` and
        ``prods`` gathered over the evens keep their pairing.
        """
        d_idx = self.def_use.find_def_from_use(idx)
        key: _Range | _Elts | None = self._elt_key(d_idx)
        if key is None:
            if self._gather is None or d_idx is not self._gather[1]:
                return None
            key = self._gather[0]
            return self._instance(lst, key, self._index_binder.get(d_idx))
        return self._instance(lst, key, self._trip_binder())

    def _trip_binder(self) -> Key | None:
        """The binder of the trip count an `a + s * k` index counts by."""
        return None if self._trip is None else self._index_binder.get(self._trip[0])

    def _enumerated(self, key: _Range | _Elts, binder: Key | None) -> _Range | _Elts | _Apart:
        """The index set *key*, as *binder* enumerates it: one with the binders
        that enumerate it already, where *binder* corresponds with theirs --
        both run over it in order, so their indices are one -- else one apart."""
        if binder is None:
            return key
        firsts = self._enumerators.setdefault(key, [])
        n = next((n for n, b in enumerate(firsts) if b == binder or self.store.spaces.correspond(binder, b)), None)
        if n is None:
            n = len(firsts)
            firsts.append(binder)
        return key if n == 0 else _Apart(key, n)

    def _instance(self, lst: Var, key: _Range | _Elts, binder: Key | None = None) -> Terms:
        """*lst*'s element terms renamed for the index set *key*, as *binder*
        enumerates it; see :meth:`_at_index_set`."""
        d_lst = self.def_use.find_def_from_use(lst)
        src = self._def(d_lst)
        if src.value is None:
            # the part is what a rounding position is built from, and the
            # whole list's value is minted lazily, so force it here
            src.value = self._def_value(d_lst)
        return self._copy(src, (self._elements(d_lst),), self._enumerated(key, binder))

    def _witness(self, e: AMax | AMin | Sum) -> Term | None:
        """The `msb` of the worst element of the list *e* reduces: a copy of
        its element at an index of *e*'s own, so two aggregates over one list
        need not share their worst element."""
        src = self.out.by_expr.get(e.arg)
        if src is None or src.msb is None:
            return None
        return self._copy(src, (self._elements(e.arg),), _Witness(id(e))).msb

    def _copy(
        self,
        src: Terms,
        elements: Iterable[Key],
        key: _IndexKey,
        binders: tuple[Key, ...] | None = None,
    ) -> Terms:
        """*src* renamed onto the index set *key*: at another index of
        *elements*' spaces, varying with *binders* (by default, the walk's)."""
        fields = (src.msb, src.lsb, src.value)
        spaces = self.store.spaces
        elements = set(elements)
        classes = {spaces.find(k) for k in elements}
        insts = self._index_sets.setdefault(key, [])
        inst = next((i for i in insts if {spaces.find(k) for k in i.elements} == classes), None)
        if inst is None:
            inst = _IndexSet(
                f'@{sum(map(len, self._index_sets.values()))}',
                self._binders if binders is None else binders)
            insts.append(inst)
        inst.elements.update(elements)
        # a variable that does not vary with the index is the part's too
        for t in fields:
            for v, _ in (t.coeffs if t is not None else ()):
                if spaces.signature(v.index) & classes:
                    if v.index not in inst.subst:
                        inst.subst[v.index] = self.store.var(v.name + inst.tag)
                    # read as a term now, so its constraints are replayed too
                    inst.through_literal.discard(v.index)
        self._replay(inst)
        return Terms(*(None if t is None else t.rename(inst.subst) for t in fields))

    def _replay_all(self) -> None:
        """Every index set's facts stated since, its callees' included: a
        caller states some after the call returns."""
        for insts in self._index_sets.values():
            for inst in insts:
                self._replay(inst)
        for walk in self._callees.values():
            walk._replay_all()

    def _replay(self, inst: _IndexSet) -> None:
        """Every fact stated since *inst* was last replayed, renamed onto it."""
        spaces = self.store.spaces
        classes = {spaces.find(k) for k in inst.elements}
        self.store.instance(classes, inst.subst, inst.literals, inst.done, inst.through_literal, inst.tag)
        for old, new in list(inst.subst.items())[inst.minted:]:
            for v, _ in new.coeffs:
                spaces.copy(v.index, old, classes)
                spaces.mint(v.index, inst.binders)
        inst.minted = len(inst.subst)

    def _counts(self, loop: ForStmt, idx: Expr) -> bool:
        """Does *idx* count *loop*'s iterations: a phi of it entering at 0 and
        stepping by 1?"""
        d = self.def_use.find_def_from_use(idx) if isinstance(idx, Var) else None
        if not isinstance(d, PhiDef) or d not in self.def_use.phis.get(loop, ()):
            return False
        if self.fixed.int_value(self.def_use.defs[d.lhs]) != 0:
            return False
        # the step, through any names it is copied by
        step = self.def_use.defs[d.rhs].site
        while isinstance(step, Assign) and isinstance(step.expr, Var):
            step = self.def_use.find_def_from_use(step.expr).site
        if not isinstance(step, Assign) or not isinstance(step.expr, Add):
            return False
        add = step.expr
        return any(isinstance(a, Var) and self.def_use.find_def_from_use(a) is d and self.fixed.int_value(b) == 1
                   for a, b in ((add.first, add.second), (add.second, add.first)))

    def _bind_elt(self, target: NamedId, site: ListComp | ForStmt, source: Var, binder: Key) -> None:
        d_src = self.def_use.find_def_from_use(source)
        d = self.def_use.find_def_from_site(target, site)
        self._unify_elements(d, d_src, 1)    # a row: the list's inner indices
        if self._is_unvalued(d_src):
            t = self._def(d)
            for v, _ in (t.lsb.coeffs if t.lsb is not None else ()):
                self.store.spaces.bound(v.index, self._def_binders(d))
            self._summary_reads.append((t, d, self._inner_region(source)))
            return
        self._share(d, self._element(d_src, binder))

    def _bind_iter(self, target: Id | TupleBinding, iterable: Expr, site: ListComp | ForStmt, binder: Key) -> None:
        """What iterating *iterable* as *target* binds, at *site*: shared by a
        comprehension and the loop it lowers to."""
        if isinstance(target, TupleBinding) and isinstance(iterable, Var):
            fields = self._fields_at(self.def_use.find_def_from_use(iterable), binder)
            if fields is not None:
                self._share_fields(site, target, fields)
            return
        if not isinstance(target, NamedId):
            return
        d = self.def_use.find_def_from_site(target, site)
        match iterable:
            case Var():
                # iterating a list directly binds the target to its element
                self._bind_elt(target, site, iterable, binder)
            case Range1():
                # ... while `range(len(xs))` makes the target an index.  Only
                # `Range1`: a range with a start or a step does not visit
                # every index from zero, and covering is the claim that it
                # does ...
                self._index_binder[d] = binder
                n = self._len_of(iterable)
                if n is not None:
                    self._loop_index[d] = n
                # ... and a trip count, whose `a + s * k` the body may index by
                trip = self._part_key(iterable.arg)
                if trip is not None:
                    self._trip = (d, trip)
            case Range2() | Range3():
                # ... it visits a *part*, which `_at_index_set` gives
                # variables of its own.
                self._index_binder[d] = binder
                key = self._range_key(iterable)
                if key is not None:
                    self._gather = (key, d)
            case _:
                pass    # anything else binds the target to nothing

    def _visit_list_comp(self, e: ListComp, ctx: Any) -> None:
        with self._scoped():
            self._trip = None
            clauses = tuple(self._binder(e, k) for k in range(len(e.targets)))
            for k, c in enumerate(clauses):
                self.store.spaces.open(c, (*self._binders, *clauses[:k]))
            for target, iterable, binder in zip(e.targets, e.iterables, clauses):
                self._visit_expr(iterable, ctx)
                # a `zip` has no counterpart in the lowered loop, so it stays here
                if isinstance(target, TupleBinding) and isinstance(iterable, Zip):
                    for sub, part in zip(target.elts, iterable.args):
                        if isinstance(sub, NamedId) and isinstance(part, Var):
                            self._bind_elt(sub, e, part, binder)
                else:
                    self._bind_iter(target, iterable, e, binder)
            with self._scoped():
                self._binders = (*self._binders, *clauses)
                self._visit_expr(e.elt, ctx)

    def _visit_for(self, stmt: ForStmt, ctx: Any) -> None:
        self._visit_expr(stmt.iterable, ctx)
        with self._scoped():
            self._trip = None
            b = self._binder(stmt)
            self.store.spaces.open(b, self._binders)
            self._bind_iter(stmt.target, stmt.iterable, stmt, b)
            # a built list's element is the iteration that wrote it
            built = {r: self.store.spaces.correspond(b, self._elements(alloc))
                     for r, (loop, alloc, _) in self._builders.items() if loop is stmt}
            with self._scoped():
                self._loops, self._binders = (*self._loops, stmt), (*self._binders, b)
                tops = self._carried_values(stmt)
                self._visit_block(stmt.body, ctx)
        for r, paired in built.items():
            self._build(r, stmt, paired)
        length = self._len_of(stmt.iterable)
        runs = length is not None and length > 0
        # A carried value starts an iteration as the pre-loop value or the
        # iteration before's, and leaves the loop as the last iteration's (or
        # the pre-loop one, where it never runs).  A list's phi states nothing:
        # a built list's shares its terms, and any other is a region summary.
        for phi in self.def_use.phis[stmt]:
            if isinstance(self._type_of(phi), ListType):
                continue
            body = self.out.by_def.get(self.def_use.defs[phi.rhs])
            pre = self.out.by_def.get(self.def_use.defs[phi.lhs])
            terms = Terms()
            self._fresh_interval(terms, phi, f'x{len(self.out.by_def)}')
            if body is not None and pre is not None:
                self._bracket(self._def(phi), phi, [pre, self._copy(body, (b,), _Witness(id(stmt)), (*self._binders, b))])
                self._bracket(terms, phi, [pre, self._copy(body, (b,), _Last(id(stmt)))])
            if phi in tops:
                self._carry(phi, tops[phi], terms, runs)
            self.out.by_def[phi] = terms

    def _build(self, r: Region, loop: ForStmt, paired: bool) -> None:
        """The list *loop* builds into region *r*: element `k` is what
        iteration `k` leaves it -- or, where the invariant refuses the loop the
        list's index, what some iteration does."""
        stores = self._built_stores.get(r, [])
        if len(stores) == 1:
            # a list of booleans has no terms, but zero paths read its element
            self._built_expr[r] = stores[0].expr
            if paired and isinstance(stores[0].expr, TupleExpr):
                # a list of tuples has no element term of its own: its fields
                self._built_fields[r] = tuple(self.out.by_expr.get(el) for el in stores[0].expr.elts)
        terms = self._built_terms(r)
        phi = self._builders[r][2]
        left = self.def_use.defs[phi.rhs]
        src = self.out.by_def.get(left) if left in self._in_build else None
        if src is None or src.msb is None:
            return      # no path writes, or nothing bounds what one does
        src = replace(src, value=self._def_value(left))
        alloc = self._builders[r][1]
        if not paired:
            # each element is what some iteration wrote: a witness of its own
            src = self._copy(src, (self._binder(loop),), _Witness((id(loop), id(alloc))),
                             (*self._binders, *self._all_elements(alloc)))
        if src.value is not None:
            terms.value = self._var(f'VB{len(self._built)}')
            self._mark_elt(alloc, terms.value)
        assert src.msb is not None and terms.msb is not None
        self._one_of(terms, [src], ())
        self._implied_high(terms.msb, [src.msb])
        if paired:
            self.store.ge(terms.msb, src.msb)
            self._implied_high(src.msb, [terms.msb])

    def _visit_assign(self, stmt: Assign, ctx: Any) -> None:
        self._visit_expr(stmt.expr, ctx)
        if isinstance(stmt.target, TupleBinding):
            fields = self._fields.get(stmt.expr)
            if fields is None and isinstance(stmt.expr, ListRef) and isinstance(stmt.expr.value, Var):
                fields = self._read_fields(stmt.expr)
            if fields is not None:
                self._share_fields(stmt, stmt.target, fields)
                return
            # Unpacking an element of a materialized `zip` is what puts the
            # names back in touch with the lists they came from -- comprehension
            # elimination leaves exactly this behind.
            self._unpack_elt(stmt, stmt.target)
            return
        if not isinstance(stmt.target, NamedId):
            return
        d = self.def_use.find_def_from_site(stmt.target, stmt)
        self._alias_fields(d, stmt.expr)
        if isinstance(stmt.expr, Zip):
            # a `zip`'s element `k` holds each operand's element `k`
            for a in stmt.expr.args:
                if isinstance(a, Var):
                    self._unify_elements(d, self.def_use.find_def_from_use(a))
        match stmt.expr:
            case ListRef(value=Var() as lst, index=Var() as idx) if self._covers(
                idx, self._len_of(lst)
            ) and not self._is_unvalued(self.def_use.find_def_from_use(lst)) and not self._mid_build(stmt.expr):
                # a region summary's read, or one mid-build, is bounded as an expression
                d_src = self.def_use.find_def_from_use(lst)
                if isinstance(d_src.site, Assign) and isinstance(d_src.site.expr, Range1):
                    # `range(n)[i] == i`, so indexing a materialized range with
                    # a full index yields another one.  Comprehension
                    # elimination emits exactly this for a `zip`.
                    d_idx = self.def_use.find_def_from_use(idx)
                    self._loop_index[d] = self._loop_index[d_idx]
                    self._index_binder[d] = self._index_binder[d_idx]
                else:
                    self._share(d, self._element(d_src, self._index_of(idx)))
            case _:
                src = self.out.by_expr.get(stmt.expr)
                if src is None:
                    return
                terms = self._def(d)
                self._unify_elements(d, stmt.expr)
                (src,) = self._aligned(d, [src])
                # One-directional: `_def` bounds *d* by its path-refined
                # format, and an equality would export that bound to every
                # use of the expression.
                if terms.msb is not None and src.msb is not None:
                    self.store.le(terms.msb, src.msb)
                    self._implied_high(src.msb, [terms.msb])
                    self._implied_high(terms.msb, [src.msb])
                if terms.lsb is not None and src.lsb is not None:
                    self._grid_ge(terms.lsb, src.lsb)
                terms.value = terms.value if terms.value is not None else src.value

    def _read_fields(self, e: ListRef) -> tuple[Terms | None, ...] | None:
        """The fields of the element *e* reads: at the index a covering read
        names, or, where they do not vary with the list's elements, at any."""
        assert isinstance(e.value, Var)
        d_lst = self.def_use.find_def_from_use(e.value)
        if self._mid_build(e) or self._is_unvalued(d_lst):
            return None
        if isinstance(e.index, Var) and self._covers(e.index, self._len_of(e.value)):
            return self._fields_at(d_lst, self._index_of(e.index))
        fields = self._elt_fields.get(d_lst)
        own = self.store.spaces.find(self._elements(d_lst))
        if fields is None or any(
            own in {self.store.spaces.find(k) for k in self._varies(t)}
            for f in fields if f is not None for t in (f.msb, f.lsb, f.value) if t is not None
        ):
            return None
        return fields

    def _zip_fields(self, d: Definition) -> tuple[Terms | None, ...] | None:
        """A `zip`'s element field by field, each an element of one operand.

        The same list reaches the walk both as a `zip` and, once comprehension
        elimination has run, as one materialized by a loop.
        """
        if not isinstance(d.site, Assign) or not isinstance(d.site.expr, Zip):
            return None
        # a field is its operand's element only where the two are one index
        own = self.store.spaces.find(self._elements(d))
        fields: list[Terms | None] = []
        for a in d.site.expr.args:
            field = None
            if isinstance(a, Var):
                d_a = self.def_use.find_def_from_use(a)
                if not self._is_unvalued(d_a) and self.store.spaces.find(self._elements(d_a)) == own:
                    field = self._def(d_a)
            fields.append(field)
        return tuple(fields)

    def _unpack_elt(self, stmt: Assign, target: TupleBinding) -> None:
        match stmt.expr:
            case ListRef(value=Var() as lst, index=Var() as idx) if self._covers(
                idx, self._len_of(lst)
            ):
                d_lst = self.def_use.find_def_from_use(lst)
                binder = self._index_of(idx)
            case _:
                return
        if self._is_unvalued(d_lst):
            return      # a region summary: its fields are format-bounded alone
        r = self._built_region(d_lst)
        fields = (self._built_fields.get(r) if r is not None else None) or self._zip_fields(d_lst)
        if fields is None:
            return
        here = self._reads_summary(d_lst, binder)
        for sub, part in zip(target.elts, fields):
            if isinstance(sub, NamedId) and part is not None:
                if not here:
                    assert binder is not None
                    part = self._read_apart(part, d_lst, binder)
                self._share(self.def_use.find_def_from_site(sub, stmt), part)

    def _visit_indexed_assign(self, stmt: IndexedAssign, ctx: Any) -> None:
        for s in stmt.indices:
            self._visit_expr(s, ctx)
        self._visit_expr(stmt.expr, ctx)
        r = self._built_of(self.def_use.find_def_from_use(stmt))
        if r is None:
            return      # a region summary's store: an entry of its region (`_region_entries`)
        d = self.def_use.find_def_from_site(stmt.var, stmt)
        self._unify_elements(stmt.expr, d, 1)    # a row stored whole
        # at the builder's index, the list is the value stored
        src = self.out.by_expr.get(stmt.expr)
        if src is not None:
            self._share(d, Terms(src.msb, src.lsb, self.value_of(stmt.expr)))
        self._built_stores.setdefault(r, []).append(stmt)

    def _visit_return(self, stmt: ReturnStmt, ctx: Any) -> None:
        self._visit_expr(stmt.expr, ctx)
        # A caller can use the result as a rounding position, and `value_of`
        # is lazy, so the value has to be named before the walk leaves.
        self.value_of(stmt.expr)
        t = self.out.by_expr.get(stmt.expr) or Terms()
        # the result is this return's value at the iterations it ran at,
        # which do not vary with the binders it ran in
        inner = self._binders[len(self.params.outer):]
        fields = self._fields.get(stmt.expr)
        if inner:
            t = self._copy(t, inner, _Witness(id(stmt)), self.params.outer)
            if fields is not None:
                fields = tuple(None if f is None else self._copy(f, inner, _Witness(id(stmt)), self.params.outer)
                               for f in fields)
        self._returns.append((stmt.expr, t))
        self._return_fields.append(fields)

    def _merge_returns(self) -> Terms:
        """The result is one of the returns: as far as the widest reaches, no
        finer than the coarsest, and valued as one of them.  A return reached
        only where some definition is non-finite is not taken where it is
        finite, so the rest bound the result there too
        (:meth:`_skip_non_finite`)."""
        if len(self._returns) <= 1:
            return replace(self._returns[0][1]) if self._returns else Terms()
        tag = len(self.out.by_expr)
        terms = [t for _, t in self._returns]
        if any(isinstance(self._type_of(e), ListType) for e, _ in self._returns):
            # several lists, at one index only where they are one
            terms = self._aligned(self.func, terms, self._merged_elements())
        merged = Terms()
        msbs = _all(t.msb for t in terms)
        lsbs = _all(t.lsb for t in terms)
        values = _all(t.value for t in terms)
        if msbs is not None:
            merged.msb = self._var(f'msbR{tag}')
            self.store.le_max(merged.msb, msbs)
            self._implied_high(merged.msb, msbs)
        if lsbs is not None:
            merged.lsb = self._var(f'lsbR{tag}')
            self._lsb_vars.update(v.index for v, _ in merged.lsb.coeffs)
            self._grid_ge(merged.lsb, *lsbs)
        if values is not None:
            merged.value = self._var(f'VR{tag}')
            self.store.le_max(merged.value, values)
            self.store.ge_min(merged.value, values)
        self._skip_non_finite(merged, msbs, lsbs, values)
        for d in self._non_finite_defs():
            taken = [t for e, t in self._returns
                     if self._classes.class_at(d, e) & (ValueClass.ZERO | ValueClass.FINITE)]
            if taken and len(taken) < len(terms):
                for literal in self._finite_lits(d):
                    self._one_of(merged, taken, (literal,))
        return merged

    def _merge_return_fields(self) -> tuple[Terms | None, ...] | None:
        """The result's fields, where every return is a tuple with them: one
        return's, or each field one of the returns' (:meth:`_merge_returns`
        does the rest for the whole)."""
        each = _all(self._return_fields)
        if not each:
            return None
        if len(each) == 1:
            return each[0]
        out: list[Terms | None] = []
        for k, srcs in enumerate(zip(*each, strict=True)):
            known = _all(srcs)
            if known is None:
                out.append(None)
                continue
            tag = f'{len(self.out.by_expr)}F{k}'
            merged = Terms(
                self._var(f'msbF{tag}') if _all(t.msb for t in known) is not None else None,
                self._var(f'lsbF{tag}') if _all(t.lsb for t in known) is not None else None,
                self._var(f'VF{tag}') if _all(t.value for t in known) is not None else None,
            )
            if merged.lsb is not None:
                self._lsb_vars.update(v.index for v, _ in merged.lsb.coeffs)
            self._one_of(merged, known, ())
            out.append(merged)
        return tuple(out)

    def _skip_non_finite(
        self, merged: Terms,
        msbs: list[Term] | None, lsbs: list[Term] | None, values: list[Term] | None,
    ) -> None:
        """Where a return has no finite value, the rest bound *merged* where it
        is finite.  Each return stands in by a term at most its own and, where
        it has no finite value, short of *merged*'s, so a bound over the
        stand-ins skips it, and holds of none where every one is skipped."""
        gone = [(_Fact.NO_FINITE, e) for e, _ in self._returns]
        if merged.msb is not None and msbs is not None:
            high = self.store.high(merged.msb)
            self.store.le_max(merged.msb, [self._stand_in(m, merged.msb - 1, g) for g, m in zip(gone, msbs)], guard=high)
            for i, m in enumerate(msbs):
                # where every other return has no finite value, this one is the result
                others = tuple(self._fact(*g) for j, g in enumerate(gone) if j != i)
                self._implied_high(m, [merged.msb], others)
            if merged.lsb is not None and lsbs is not None:
                stand = [self._stand_in(t, merged.lsb + 1, g, below=True) for g, t in zip(gone, lsbs)]
                self.store.ge_min(merged.lsb, stand, guard=high)
        if merged.value is not None and values is not None:
            finite = self.store.finite(merged.value)
            above = [self._stand_in(v, merged.value - 1, g) for g, v in zip(gone, values)]
            under = [self._stand_in(v, merged.value + 1, g, below=True) for g, v in zip(gone, values)]
            self.store.le_max(merged.value, above, guard=finite)
            self.store.ge_min(merged.value, under, guard=finite)

    def _stand_in(
        self, t: Term, beyond: Term, gone: tuple[_Fact, Expr], *, below: bool = False,
    ) -> Term:
        """A term at most *t* (at least, *below*), and at most *beyond* (at
        least) once *gone* holds.  It varies as *t* does."""
        d = self._var(f'S{len(self.out.by_expr)}')
        for v, _ in d.coeffs:
            self.store.spaces.bound(v.index, self._varies(t))
        if below:
            self.store.ge(d, t)
            self._when((gone,), lambda guard: self.store.ge(d, beyond, guard=guard))
        else:
            self.store.le(d, t)
            self._when((gone,), lambda guard: self.store.le(d, beyond, guard=guard))
        return d

    def _merged_elements(self) -> tuple[Key, ...]:
        """The element spaces of the list several returns merge into, each one
        with each return's where it can be."""
        keys = tuple(self._elements(self.func, k) for k in range(self._depth(self._returns[0][0])))
        for e, _ in self._returns:
            for k, key in enumerate(keys):
                self.store.spaces.correspond(key, self._elements(e, k))
        return keys

    def _return_elements(self) -> tuple[Key, ...]:
        """The element spaces of the list the function returns: one return's,
        or, for several, their merge's."""
        lists = [e for e, _ in self._returns if isinstance(self._type_of(e), ListType)]
        if not lists:
            return ()
        if len(self._returns) == 1:
            return self._all_elements(lists[0])
        keys = self._merged_elements()
        ret = self.out.ret
        for t in (ret.msb, ret.value):
            for v, _ in (t.coeffs if t is not None else ()):
                self.store.spaces.bound(v.index, keys)
        return keys

    def _non_finite_defs(self) -> list[Definition]:
        """Every definition some arm is reached only where it is non-finite."""
        return list(dict.fromkeys(
            d for arms in self._classes.arm_facts.values()
            for facts in arms for d, cls in facts
            if not cls & (ValueClass.ZERO | ValueClass.FINITE)
        ))

    def _one_of(self, dst: Terms, srcs: list[Terms], guard: tuple[int, ...]) -> None:
        """*dst* is one of *srcs* wherever *guard* holds."""
        msbs = _all(t.msb for t in srcs)
        lsbs = _all(t.lsb for t in srcs)
        values = _all(t.value for t in srcs)
        if dst.msb is not None and msbs is not None:
            self.store.le_max(dst.msb, msbs, guard=guard)
        if dst.lsb is not None and lsbs is not None:
            self._grid_ge(dst.lsb, *lsbs, guard=guard)
        if dst.value is not None and values is not None:
            self.store.le_max(dst.value, values, guard=guard)
            self.store.ge_min(dst.value, values, guard=guard)

    def _visit_call(self, e: Call, ctx: Any) -> None:
        for arg in e.args:
            self._visit_expr(arg, ctx)
        for _, kwarg in e.kwargs:
            self._visit_expr(kwarg, ctx)
        view = self.view.view_of_call(e)
        if not isinstance(e.fn, Function) or view is None:
            return
        # The callee shares this store, so its rounding can cancel against a
        # position built here.  A rounding position is an argument like any
        # other, so `value_of` here is what threads one across the edge.
        args = tuple(
            Terms(self._msb_of(a), self._lsb_of(a), self.value_of(a))
            for a in e.args
        )
        elements = tuple(self._all_elements(a) for a in e.args)
        walk = _DigitBoundInferInstance(
            e.fn.ast, view, DigitBoundParams(self.store, args, outer=self._binders, elements=elements),
            outer=lambda: self._assumed(e),
        )
        sub = walk.analyze()
        assert e not in self._callees, f'call walked twice: {e.format()}'
        self._callees[e] = walk
        self.out.by_call[e] = sub
        if sub.ret_fields is not None:
            self._fields[e] = sub.ret_fields
        if sub.ret.msb is not None or sub.ret.value is not None:
            # The result's terms are the callee's, so a bound this site knows
            # and the callee does not -- a branch refined away here -- is
            # stated on them.  Only on a term the callee *minted*, though: a
            # callee that returns an argument verbatim hands back the
            # caller's own variable, shared by every use of that name, and
            # this site's bound may hold only on the path reaching the call.
            passed = {a.msb for a in args if a.msb is not None}
            if sub.ret.msb is not None and sub.ret.msb not in passed:
                self._format_bound(sub.ret.msb, e, _BoundKind.LOGB_UPPER)
            self.out.by_expr[e] = Terms(sub.ret.msb, sub.ret.lsb, sub.ret.value)
            for k, key in enumerate(sub.ret_elements):
                # the result is the returned list, element for element
                self.store.spaces.unify(self._elements(e, k), key)


class DigitBoundInfer:
    """Digit-bound inference.

    Walks once, its terms bounded by format inference's first round; each
    later round consumes the precisions derived here and hands its formats
    back through :attr:`DigitBoundAnalysis.refine`.
    """

    @staticmethod
    def analyze(
        func: FuncDef,
        view: FormatView,
        params: DigitBoundParams | None = None,
        classes: ValueClassAnalysis | None = None,
    ) -> DigitBoundAnalysis:
        """Infer digit-bound relations for *func*, its terms bounded by *view*.

        *params* continues a caller's constraint system instead of starting
        a fresh one; see :class:`DigitBoundParams`.  *classes* is *func*'s
        value classes, where the caller has them with escape summaries --
        without, a list handed to a call has no element facts.
        """
        if not isinstance(func, FuncDef):
            raise TypeError(f'Expected \'FuncDef\', got {type(func)} for {func}')
        if params is None:
            params = DigitBoundParams(DigitBoundStore(), ())
        walk = _DigitBoundInferInstance(func, view, params, classes)
        out = walk.analyze()
        walk._bound_merges_below()
        walk._bound_carried()
        return out
