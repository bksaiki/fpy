"""
Array size inference.

Tracks the static size of list-valued expressions and propagates
sizes through control-flow merges.  Mirrors the structure of
:mod:`fpy2.analysis.format_infer`: the lattice value attached to each
expression / definition is a structural type that mirrors the basic-type
shape, and joins are performed at phi nodes.

Indexed assignment (``xs[i] = e``) is handled via the SSA-fresh-def
treatment that ``reaching_defs`` provides — semantically a functional
update ``xs = update(xs, [i], e)``.  ``_visit_indexed_assign`` reads
the pre-mutation bound from the use def, widens the element bound at
depth ``len(indices)``, and writes the result to the fresh def.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from itertools import pairwise
from math import gcd

from ..ast.fpyast import *
from ..ast.visitor import DefaultVisitor
from ..function import Function
from ..number import INTEGER, REAL, Context, Float, MPFixedContext
from ..types import ListType, TupleType, Type
from ..utils import Gensym, NamedId, Unionfind
from .context_use import ContextUse, ContextUseAnalysis, ContextUseSite
from .define_use import AssignDef, DefineUseAnalysis, Definition, DefSite, PhiDef
from .memo import memoized
from .partial_eval import PartialEval, PartialEvalAnalysis, Value
from .type_infer import TypeAnalysis, TypeInfer

__all__ = [
    'ArraySize',
    'ArraySizeAnalysis',
    'ArraySizeBound',
    'ArraySizeInfer',
    'ListSize',
    'TupleSize',
    'concrete_size',
    'is_size_eq',
    'size_eq',
    'static_trip_count',
    'trip_count',
]


#####################################################################
# Array-size lattice

type ArraySize = int | NamedId | None
"""
Static size of a list-valued expression — a flat lattice:

- a concrete ``int`` — a known, compile-time-constant length;
- a :class:`NamedId` *size variable* — an unknown-but-definite length,
  tracked so equalities (``len(ys) == len(xs)``, strict ``zip``) survive:
  in the resolved result, two equal variables denote equal lengths;
- ``None`` — top: no tracked information.  Arises from a join of
  disagreeing sizes *or* from an unknown we don't bother tracking; either
  way it is never equal to anything, even another ``None``.

Any two distinct atoms (``int``s / variable classes) join to ``None``.
During analysis the variables live in a union-find; :class:`ArraySizeInfer`
returns a result **resolved** to representatives (see :meth:`_resolve`), so
afterwards a size is known iff it is an ``int`` and provable equality is
just ``==`` (via :func:`is_size_eq`).  Variables are minted per run and are
not meaningful across functions.
"""

type SizeUnionfind = Unionfind[NamedId | int]
"""Internal: equivalence classes of size variables (and the concrete
``int``s they are pinned to), used *during* analysis.  A concrete ``int``
is always the class representative, so resolving a variable is a ``find``
that lands on an ``int`` when known.  It is resolved away before the
result is returned (see :meth:`_ArraySizeInferInstance._resolve`), so
consumers never see it."""


def _repr_size(size: ArraySize, uf: SizeUnionfind) -> int | NamedId | None:
    """The representative of *size*'s class: an ``int`` if the class is
    pinned to a constant, else the size variable itself (``None`` stays
    ``None``)."""
    if isinstance(size, NamedId):
        return uf.get(size, size)
    return size


def concrete_size(size: ArraySize) -> int | None:
    """The concrete ``int`` *size* denotes, or ``None`` if unknown.
    Assumes *size* comes from a resolved :class:`ArraySizeAnalysis`."""
    return size if isinstance(size, int) else None


def list_depth(bound: 'ArraySizeBound') -> int:
    """Number of nested list dimensions in *bound* (== ``dim``)."""
    depth = 0
    while isinstance(bound, ListSize):
        depth += 1
        bound = bound.elt
    return depth


def size_eq(a: ArraySize, b: ArraySize) -> bool:
    """Are two (resolved) sizes provably equal — identical and not an
    untracked unknown (``None`` is never equal, even to itself)?

    One size; :func:`is_size_eq` compares two whole bounds, element bounds and
    all."""
    return a is not None and a == b


@dataclass(frozen=True)
class ListSize:
    """Array-size info for a list-valued expression."""
    elt: 'ArraySizeBound'
    size: ArraySize


@dataclass(frozen=True)
class TupleSize:
    """Array-size info for a tuple-valued expression."""
    elts: tuple['ArraySizeBound', ...]


type ArraySizeBound = None | ListSize | TupleSize
"""
Inferred array-size info for an expression or variable definition.

- ``None`` — scalar / non-list / non-tuple value (no array-size info).
- :class:`ListSize` — list-valued expression with an element bound and
  an :class:`ArraySize`.
- :class:`TupleSize` — heterogeneous tuple, per-element bounds preserved.
"""

def _concrete_sizes(bound: ArraySizeBound) -> ArraySizeBound:
    """*bound* (resolved) with every non-concrete size dropped to ``None``.

    A size variable means nothing outside the run that minted it, so dropping
    them is what makes the bound a stable key for a callee's memo.
    """
    match bound:
        case ListSize():
            size = bound.size if isinstance(bound.size, int) else None
            return ListSize(_concrete_sizes(bound.elt), size)
        case TupleSize():
            return TupleSize(tuple(_concrete_sizes(e) for e in bound.elts))
        case _:
            return None


def is_size_eq(b1: ArraySizeBound, b2: ArraySizeBound) -> bool:
    """Structurally compare two (resolved) bounds, treating equal sizes
    at each level as equal."""
    match b1, b2:
        case ListSize(), ListSize():
            return size_eq(b1.size, b2.size) and is_size_eq(b1.elt, b2.elt)
        case TupleSize(), TupleSize():
            return (len(b1.elts) == len(b2.elts)
                    and all(is_size_eq(a, b) for a, b in zip(b1.elts, b2.elts)))
        case None, None:
            return True
        case _:
            return False


#####################################################################
# Analysis result

@dataclass
class ArraySizeAnalysis:
    """
    Result of array-size analysis for an FPy function.

    Maps each variable definition site and expression to its inferred
    :data:`ArraySizeBound`.  ``ret_size`` is the inferred bound of the
    function's return value (if list-shaped).
    """
    by_expr: dict[Expr, ArraySizeBound]
    """the bound of each expression"""
    by_def: dict[Definition, ArraySizeBound]
    """the bound of each definition"""
    ret_size: ArraySizeBound
    """the bound of the return value"""
    alignment: dict[ListSlice, int]
    """a number each slice's start is a multiple of; `0` for a start of `0`"""
    func: FuncDef
    """the function analyzed"""
    partial_eval: PartialEvalAnalysis
    """the partial evaluation it was computed from"""
    type_info: TypeAnalysis
    """the type analysis it was computed from"""
    arg_sizes: tuple[ArraySizeBound, ...] | None
    """the parameter bounds it was seeded with; `None` for none"""
    seed_from_asserts: bool
    """whether assertions constrained sizes"""

    @property
    def def_use(self) -> DefineUseAnalysis:
        """the def-use analysis it was computed from"""
        return self.partial_eval.def_use


def trip_count(iterable: Expr, sizes: ArraySizeAnalysis) -> ArraySize:
    """How many times a ``for`` over *iterable* runs.

    ``range(len(v))`` gives ``v``'s size and ``range(32)`` the integer, so a
    consumer asking whether a loop covers a list gets the same answer either
    side of monomorphization, which rewrites the first spelling into the
    second.  Top for anything else, and top is never equal to anything.
    """
    if not isinstance(iterable, Range1):
        return None
    stop = sizes.def_use.defining_expr(iterable.arg)
    if isinstance(stop, Integer):
        return max(stop.val, 0)     # a negative stop runs zero times
    if not isinstance(stop, Len):
        return None
    bound = sizes.by_expr.get(stop.arg)
    return bound.size if isinstance(bound, ListSize) else None


def static_trip_count(iterable: Expr, sizes: ArraySizeAnalysis) -> int | None:
    """How many times a ``for`` over *iterable* runs, if its inferred length
    is a constant; ``None`` otherwise."""
    bound = sizes.by_expr.get(iterable)
    if isinstance(bound, ListSize) and isinstance(bound.size, int):
        return bound.size
    return None


#####################################################################
# Internal analysis visitor

type _CalleeSignature = tuple[FuncDef, tuple[ArraySizeBound, ...]]

type _Affine = tuple[Expr | None, int, int]
"""``(base, scale, offset)``, standing for ``base * scale + offset``."""


class _CalleeCache:
    """Shared by an analysis and every callee analysis under it.

    Both keys are run-independent -- the structural pre-analyses are a property
    of the callee, and a signature holds only concrete sizes -- so sharing keeps
    a diamond-shaped call graph from re-analyzing a callee on every path to it.
    """

    pre: dict[FuncDef, tuple[PartialEvalAnalysis, TypeAnalysis]]
    ret: dict[_CalleeSignature, ArraySizeBound]

    def __init__(self) -> None:
        self.pre = {}
        self.ret = {}

    def analyses(self, func: FuncDef) -> tuple[PartialEvalAnalysis, TypeAnalysis]:
        if func not in self.pre:
            partial_eval = PartialEval.apply(func)
            type_info = TypeInfer.check(func, def_use=partial_eval.def_use)
            self.pre[func] = (partial_eval, type_info)
        return self.pre[func]


class _ArraySizeInferInstance(DefaultVisitor):
    """Single-use visitor that performs array-size inference."""

    func: FuncDef
    partial_eval: PartialEvalAnalysis
    type_info: TypeAnalysis

    by_expr: dict[Expr, ArraySizeBound]
    by_def: dict[Definition, ArraySizeBound]
    ret_size: ArraySizeBound
    alignment: dict[ListSlice, int]
    uf: SizeUnionfind
    gensym: Gensym
    _uf_changes: int
    _cond_depth: int
    _seed_from_asserts: bool
    _arg_sizes: tuple[ArraySizeBound, ...] | None
    _cache: _CalleeCache
    _ctx_use_cache: ContextUseAnalysis | None

    def __init__(
        self,
        func: FuncDef,
        partial_eval: PartialEvalAnalysis,
        type_info: TypeAnalysis,
        arg_sizes: tuple[ArraySizeBound, ...] | None = None,
        cache: _CalleeCache | None = None,
        seed_from_asserts: bool = True,
    ) -> None:
        self.func = func
        self.partial_eval = partial_eval
        self.type_info = type_info
        self._seed_from_asserts = seed_from_asserts
        self._arg_sizes = arg_sizes
        self.by_expr = {}
        self.by_def = {}
        self.ret_size = None
        self.alignment = {}
        self.uf = Unionfind()
        self.gensym = Gensym()
        # Counts unions; lets the loop fixpoint detect progress when a
        # merge changes equivalences without changing any stored bound.
        self._uf_changes = 0
        # Nesting depth in conditionally-executed regions (if / loop
        # bodies); only depth-0 asserts hold on every execution.
        self._cond_depth = 0
        self._cache = _CalleeCache() if cache is None else cache
        self._ctx_use_cache = None

    @contextmanager
    def _branch(self) -> Iterator[None]:
        """Mark the enclosed block as conditionally executed."""
        self._cond_depth += 1
        try:
            yield
        finally:
            self._cond_depth -= 1

    def _fresh_size(self) -> NamedId:
        """Mint a fresh size variable (only ever for arguments / free
        vars, which are bound once before any fixpoint — so no AST-keyed
        memoization is needed)."""
        s = self.gensym.fresh('n')
        self.uf.add(s)
        return s

    def _pin_size(self, sym: NamedId, n: int) -> None:
        """Constrain *sym*'s class to the concrete length *n*, making the
        ``int`` the class representative."""
        self.uf.add(n)
        if self.uf.find(sym) != self.uf.find(n):
            self.uf.union(n, sym)   # ``int`` first => it leads
            self._uf_changes += 1

    def _merge_sizes(self, a: NamedId, b: NamedId) -> None:
        """Prove two size variables equal (e.g. via strict ``zip``),
        keeping a concrete ``int`` as the representative if either class
        already has one."""
        ra, rb = self.uf.get(a, a), self.uf.get(b, b)
        if ra == rb:
            return
        if isinstance(rb, int):
            ra, rb = rb, ra          # keep the concrete as leader
        self.uf.union(ra, rb)
        self._uf_changes += 1

    @property
    def def_use(self) -> DefineUseAnalysis:
        return self.partial_eval.def_use

    @property
    def _ctx_use(self) -> ContextUseAnalysis:
        # Lazy: only symbolic-offset slices need it.  Reuses partial_eval.
        if self._ctx_use_cache is None:
            self._ctx_use_cache = ContextUse.analyze(
                self.func, partial_eval=self.partial_eval
            )
        return self._ctx_use_cache

    def analyze(self) -> ArraySizeAnalysis:
        self._visit_function(self.func, None)
        # Resolve every size to its representative so the result is
        # self-contained (cf. type inference's ``_resolve_type``).
        by_expr = {e: self._resolve(b) for e, b in self.by_expr.items()}
        by_def = {d: self._resolve(b) for d, b in self.by_def.items()}
        ret_size = self._resolve(self.ret_size)
        return ArraySizeAnalysis(
            by_expr, by_def, ret_size, self.alignment, self.func,
            self.partial_eval, self.type_info, self._arg_sizes, self._seed_from_asserts,
        )

    def _resolve(self, bound: ArraySizeBound) -> ArraySizeBound:
        """Replace every size variable in *bound* with its union-find
        representative (an ``int`` if pinned, else the canonical var)."""
        match bound:
            case ListSize():
                return ListSize(self._resolve(bound.elt), _repr_size(bound.size, self.uf))
            case TupleSize():
                return TupleSize(tuple(self._resolve(e) for e in bound.elts))
            case _:
                return None

    def _annotated_size(self, length: int | NamedId | None) -> ArraySize:
        """The array-size seeded by a :class:`ListType`'s optional length:
        a concrete ``int``; a symbolic ``NamedId`` (registered in the
        union-find, so equal dim names share a class); or ``None`` when the
        annotation gives no size."""
        if isinstance(length, NamedId):
            self.uf.add(length)
        return length

    def _cvt_type(self, ty: Type) -> ArraySizeBound:
        match ty:
            case ListType():
                elt = self._cvt_type(ty.elt)
                return ListSize(elt, self._annotated_size(ty.length))
            case TupleType():
                elts = tuple(self._cvt_type(e) for e in ty.elts)
                return TupleSize(elts)
            case _:
                return None

    def _arg_bound(self, ty: Type) -> ArraySizeBound:
        """Like :meth:`_cvt_type`, but a list parameter's *outer* length,
        when the annotation gives none, gets a fresh size variable (its
        length is fixed per call, just unknown), so equalities such as
        ``ys = xs`` are tracked."""
        match ty:
            case ListType():
                size = self._annotated_size(ty.length)
                if size is None:
                    size = self._fresh_size()
                return ListSize(self._cvt_type(ty.elt), size)
            case TupleType():
                return TupleSize(tuple(self._arg_bound(e) for e in ty.elts))
            case _:
                return None

    def _join_size(self, a: ArraySize, b: ArraySize) -> ArraySize:
        """Lattice join: equal sizes (same int, or co-representative size
        variables) survive as their representative — concrete when the
        class is pinned; everything else goes to ``None``."""
        ra = _repr_size(a, self.uf)
        return ra if ra is not None and ra == _repr_size(b, self.uf) else None

    def _unify(self, t1: ArraySizeBound, t2: ArraySizeBound) -> ArraySizeBound:
        match t1, t2:
            case ListSize(), ListSize():
                elt = self._unify(t1.elt, t2.elt)
                size = self._join_size(t1.size, t2.size)
                return ListSize(elt, size)
            case TupleSize(), TupleSize():
                elts = tuple(self._unify(e1, e2) for e1, e2 in zip(t1.elts, t2.elts, strict=True))
                return TupleSize(elts)
            case None, None:
                return None
            case _:
                raise TypeError(f'Cannot unify types: {t1} and {t2}')

    def _visit_binding(self, site: DefSite, target: Id | TupleBinding, ty: ArraySizeBound) -> None:
        match target:
            case NamedId():
                d = self.def_use.find_def_from_site(target, site)
                self.by_def[d] = ty
            case TupleBinding():
                assert isinstance(ty, TupleSize), f'Expected tuple type for tuple binding, got {ty} for {target}'
                for elt, s in zip(target.elts, ty.elts, strict=True):
                    self._visit_binding(site, elt, s)
            case _:
                pass

    def _visit_var(self, e: Var, ctx: None) -> ArraySizeBound:
        d = self.def_use.find_def_from_use(e)
        return self.by_def[d]

    def _visit_unaryop(self, e: UnaryOp, ctx: None) -> ArraySizeBound:
        ty = self._visit_expr(e.arg, ctx)
        match e:
            case Range1():
                # ``range(stop)`` -> ``max(0, stop)`` for a known ``stop``
                # (``_const_int`` also resolves ``len(xs)``).
                n = self._const_int(e.arg)
                if n is not None:
                    return ListSize(None, max(0, n))
                # ``range(len(xs))`` is as long as ``xs``, known or not
                return ListSize(None, self._len_size(e.arg))
            case Enumerate():
                assert isinstance(ty, ListSize)
                return ListSize(TupleSize((None, ty.elt)), ty.size)
            case Fst():
                # tuple head — the first element's bound (if tracked).
                if isinstance(ty, TupleSize) and len(ty.elts) >= 1:
                    return ty.elts[0]
                return None
            case Snd():
                # tuple tail — the second element's bound for a pair, else
                # the bounds of the remaining elements.
                if isinstance(ty, TupleSize) and len(ty.elts) >= 2:
                    rest = ty.elts[1:]
                    return rest[0] if len(rest) == 1 else TupleSize(rest)
                return None
            case _:
                return None

    def _visit_binaryop(self, e: BinaryOp, ctx: None) -> ArraySizeBound:
        self._visit_expr(e.first, ctx)
        self._visit_expr(e.second, ctx)
        match e:
            case Range2():
                # ``range(start, stop)`` -> ``max(0, stop - start)`` when
                # the difference is constant (see ``_affine_diff``).
                diff = self._affine_diff(
                    self._affine(e.first), self._affine(e.second)
                )
                if diff is not None:
                    return ListSize(None, max(0, diff))
                return ListSize(None, None)
            case _:
                return None

    def _visit_ternaryop(self, e: TernaryOp, ctx: None) -> ArraySizeBound:
        self._visit_expr(e.first, ctx)
        self._visit_expr(e.second, ctx)
        self._visit_expr(e.third, ctx)
        match e:
            case Range3():
                # ``len(range(a, b, s)) == len(range(0, b - a, s))``, so a
                # constant span plus a concrete non-zero step suffices.
                span = self._affine_diff(
                    self._affine(e.first), self._affine(e.second)
                )
                step = self._const_int(e.third)
                if span is not None and step is not None and step != 0:
                    return ListSize(None, len(range(0, span, step)))
                return ListSize(None, None)
            case _:
                return None

    def _visit_naryop(self, e: NaryOp, ctx: None) -> ArraySizeBound:
        tys = [self._visit_expr(arg, ctx) for arg in e.args]
        match e:
            case Zip():
                if len(e.args) == 0:
                    return ListSize(None, 0)

                # ``zip`` is *strict*: it raises unless every input has the
                # same length, so the result length equals them all.  A
                # concrete input fixes the size (and pins the rest); else
                # the unknowns are merged; any ``None`` input -> unknown.
                elt_tys: list[ArraySizeBound] = []
                sizes: list[ArraySize] = []
                for ty in tys:
                    assert isinstance(ty, ListSize)
                    elt_tys.append(ty.elt)
                    sizes.append(ty.size)

                reprs = [_repr_size(s, self.uf) for s in sizes]
                concretes = {r for r in reprs if isinstance(r, int)}
                symbols = [s for s in sizes if isinstance(s, NamedId)]

                # Only an *unconditional* zip may constrain its inputs' sizes
                # globally (cf. ``_visit_assert``): on an execution that never
                # reaches it the inputs' lengths owe it nothing, and a false
                # global pin becomes a wrong ``std::array`` length in the cpp
                # backend.  The result keeps the joined size either way -- it
                # only exists where the zip ran.
                if any(s is None for s in sizes):
                    size: ArraySize = None
                elif concretes:
                    # all inputs must equal the concrete length(s)
                    size = next(iter(concretes)) if len(concretes) == 1 else None
                    if size is not None and self._cond_depth == 0:
                        for s in symbols:
                            self._pin_size(s, size)
                elif self._cond_depth == 0:
                    # all symbolic: strict zip proves them equal
                    rep = symbols[0]
                    for s in symbols[1:]:
                        self._merge_sizes(rep, s)
                    size = self.uf.find(rep)
                else:
                    # conditionally executed: equal where the zip runs, so
                    # the result matches its first input there, but no
                    # global merge.
                    size = self.uf.find(symbols[0])

                return ListSize(TupleSize(tuple(elt_tys)), size)

            case Empty():
                # Nest dimension sizes from the inside out; each dim is its
                # concrete ``int`` if known, else ``None``.
                arg_rev = list(reversed(e.args))
                elt_ty = self._cvt_type(self.type_info.by_expr[e])
                for _ in arg_rev:
                    assert isinstance(elt_ty, ListSize)
                    elt_ty = elt_ty.elt

                acc: ArraySizeBound = elt_ty
                for arg in arg_rev:
                    acc = ListSize(acc, self._size_of(arg))
                return acc

            case _:
                return None

    def _visit_list_expr(self, e: ListExpr, ctx: None) -> ListSize:
        elt_sizes = [self._visit_expr(elt, ctx) for elt in e.elts]
        if elt_sizes:
            # Unify so conflicting inner sizes widen (``[[1.0], [1.0, 2.0]]``
            # collapses the inner size to ``None``).
            elt_size = reduce(self._unify, elt_sizes)
        else:
            # Empty literal: shape the element bound from its declared type
            # (avoids indexing ``elt_sizes[0]`` and handles nested ``[]``).
            list_ty = self.type_info.by_expr[e]
            assert isinstance(list_ty, ListType)
            elt_size = self._cvt_type(list_ty.elt)
        return ListSize(elt_size, len(e.elts))

    def _visit_list_comp(self, e: ListComp, ctx: None) -> ListSize:
        iter_tys: list[ListSize] = []
        for target, iterable in zip(e.targets, e.iterables, strict=True):
            ty = self._visit_expr(iterable, ctx)
            assert isinstance(ty, ListSize)
            self._visit_binding(e, target, ty.elt)
            iter_tys.append(ty)
        # The element expression runs zero times over an empty iterable, so
        # it is conditional for the same reason a branch body is.
        with self._branch():
            elt_ty = self._visit_expr(e.elt, ctx)

        # One iterable: same length (propagates a symbolic size, so
        # ``[f(x) for x in xs]`` stays length-linked to ``xs``).
        if len(iter_tys) == 1:
            return ListSize(elt_ty, iter_tys[0].size)

        # Several iterables: cartesian product, known only if all concrete.
        size = 1
        for ty in iter_tys:
            if not isinstance(ty.size, int):
                return ListSize(elt_ty, None)
            size *= ty.size

        return ListSize(elt_ty, size)

    def _visit_list_ref(self, e: ListRef, ctx: None) -> ArraySizeBound:
        ty = self._visit_expr(e.value, ctx)
        self._visit_expr(e.index, ctx)
        assert isinstance(ty, ListSize)
        return ty.elt

    def _visit_list_slice(self, e: ListSlice, ctx: None) -> ListSize:
        ty = self._visit_expr(e.value, ctx)
        assert isinstance(ty, ListSize)
        if e.start is not None:
            self._visit_expr(e.start, ctx)
        if e.stop is not None:
            self._visit_expr(e.stop, ctx)

        start: _Affine
        start = (None, 1, 0) if e.start is None else self._affine(e.start)
        self.alignment[e] = self._alignment(start)

        # ``xs[:]`` spans the whole list — propagate its (possibly
        # symbolic) size verbatim.
        if e.start is None and e.stop is None:
            return ListSize(ty.elt, ty.size)

        # Size is ``stop - start`` when that difference is a compile-time
        # constant (``x[1:3]`` -> 2, or ``x[i:i+16]`` where the base
        # cancels; see ``_affine``).  An omitted ``stop`` is the list's own
        # size, usable only when concrete.
        stop: _Affine | None
        if e.stop is None:
            stop = (None, 1, ty.size) if isinstance(ty.size, int) else None
        else:
            stop = self._affine(e.stop)

        slice_size: int | None = None
        if stop is not None:
            diff = self._affine_diff(start, stop)
            # Slicing is strict: an inverted/out-of-range slice raises, so a
            # negative difference stays unknown rather than a bogus size.
            if diff is not None and diff >= 0:
                slice_size = diff

        return ListSize(ty.elt, slice_size)

    def _affine(self, e: Expr) -> _Affine:
        """Decompose *e* into ``(base, scale, offset)`` with
        ``e == base * scale + offset``, where *scale* and *offset* are
        compile-time integers and *base* is the residual expression (``None``
        when *e* is a pure constant).

        Only descends through ``+`` / ``-`` / ``*`` that do not round: under
        ``REAL``, or on integers under a context holding every integer
        (:meth:`_is_int_op`).  Otherwise ``(i + 16) - i`` need not be ``16``.
        Falls back to ``(e, 1, 0)`` when nothing can be peeled off — sound, just
        less precise.

        The scale is what a group index needs: ``g * G`` and ``(g + 1) * G``
        share a base and a scale, so their difference is ``G`` whatever ``g``
        is.
        """
        c = self._const_int(e)
        if c is not None:
            return (None, 1, c)

        # through a name: `t = i + 32; xs[i:t]` sizes like `xs[i:i+32]`; a name
        # bound to anything else stays the base, compared by its definition
        d = self.def_use.defining_expr(e)
        if not (isinstance(d, Add | Sub | Mul) and (self._is_exact(d) or self._is_int_op(d))):
            return (e, 1, 0)
        e = d
        match e:
            case Add():
                for rest, const in ((e.first, e.second), (e.second, e.first)):
                    c = self._const_int(const)
                    if c is not None:
                        base, scale, off = self._affine(rest)
                        return (base, scale, off + c)
            case Sub():
                c = self._const_int(e.second)
                if c is not None:
                    base, scale, off = self._affine(e.first)
                    return (base, scale, off - c)
            case Mul():
                for rest, const in ((e.first, e.second), (e.second, e.first)):
                    k = self._const_int(const)
                    if k is None:
                        continue
                    if k == 0:
                        return (None, 1, 0)
                    base, scale, off = self._affine(rest)
                    return (base, scale * k, off * k)
            case _:
                raise RuntimeError(f'unreachable: {e}')

        return (e, 1, 0)

    def _alignment(self, a: _Affine) -> int:
        """A number *a* is a multiple of, `0` when *a* is `0`."""
        base, scale, off = a
        if base is None:
            return abs(off)
        if not self._is_int_valued(base):
            return 1
        # a `range(start, stop, step)` target is a multiple of `gcd(start, step)`
        m = 1
        d = self.def_use.use_to_def.get(base) if isinstance(base, Var) else None
        if isinstance(d, AssignDef) and isinstance(d.site, ForStmt) and isinstance(d.site.iterable, Range3):
            start = self._const_int(d.site.iterable.first)
            step = self._const_int(d.site.iterable.third)
            if start is not None and step is not None:
                m = gcd(start, step)
        return gcd(scale * m, off)

    def _affine_diff(self, lo: _Affine, hi: _Affine) -> int | None:
        """``hi - lo`` as a compile-time constant, or ``None``.

        Constant exactly when the two forms share a base *and* a scale — both
        pure constants, or one variable with one *definition*.  Definitions, not
        names: :meth:`_affine` follows a name to what it was assigned, so the two
        bases may come from different program points, where a structural
        comparison would match ``a + b`` against a later ``a + b`` that reads a
        reassigned ``a``.
        """
        (lbase, lscale, loff), (hbase, hscale, hoff) = lo, hi
        if lbase is None and hbase is None:
            return hoff - loff
        if not (isinstance(lbase, Var) and isinstance(hbase, Var)):
            return None
        if lscale != hscale:
            return None
        ldef = self.def_use.find_def_from_use(lbase)
        if ldef is not self.def_use.find_def_from_use(hbase):
            return None
        return hoff - loff

    def _const_int(self, e: Expr) -> int | None:
        """The integer value *e* statically evaluates to, or ``None``.

        Covers partial-eval constants, the integer-valued list queries
        ``len(xs)`` / ``size(xs, d)`` / ``dim(xs)`` when the queried size is
        statically known (``dim`` always is — it's the nesting depth), and
        ``+`` / ``-`` / ``*`` over those.
        """
        val = self.partial_eval.by_expr.get(e)
        if isinstance(val, Float | Fraction):
            return int(INTEGER.round(val))
        # through a name: a size query bound to one is still that query
        e = self.def_use.defining_expr(e)
        match e:
            case Len():
                bound = self.by_expr.get(e.arg)
                if isinstance(bound, ListSize) and isinstance(bound.size, int):
                    return bound.size
            case Dim():
                bound = self.by_expr.get(e.arg)
                if isinstance(bound, ListSize):
                    return list_depth(bound)
            case Size():
                d = self._const_int(e.second)
                if d is None:
                    return None
                bound = self.by_expr.get(e.first)
                for _ in range(d):
                    if not isinstance(bound, ListSize):
                        return None
                    bound = bound.elt
                if isinstance(bound, ListSize) and isinstance(bound.size, int):
                    return bound.size
            case Add() | Sub() | Mul():
                lhs = self._const_int(e.first)
                rhs = self._const_int(e.second)
                if lhs is None or rhs is None:
                    return None
                match e:
                    case Add():
                        folded = lhs + rhs
                    case Sub():
                        folded = lhs - rhs
                    case _:
                        folded = lhs * rhs
                return folded if self._holds_int(e, folded) else None
            case _:
                return None
        return None

    def _size_of(self, e: Expr) -> ArraySize:
        """:meth:`_const_int`, but also answering with a size *symbol*.

        A dimension is commonly ``len(xs)``, and an unannotated list parameter
        carries a fresh symbol rather than a concrete length, so insisting on
        an ``int`` loses the one fact that relates the allocation to what it
        was sized from.  Separate from `_const_int` because that one's other
        callers do arithmetic on the result.
        """
        n = self._const_int(e)
        if n is not None:
            return n
        d = self.def_use.defining_expr(e)
        if isinstance(d, Len):
            bound = self.by_expr.get(d.arg)
            if isinstance(bound, ListSize) and isinstance(bound.size, NamedId):
                return self.uf.find(bound.size)
        return None

    def _holds_int(self, e: ContextUseSite, value: int) -> bool:
        """Whether *e*'s rounding leaves the integer *value* alone.

        :meth:`_is_exact` asks whether the operation rounds *at all*, which
        takes a ``REAL`` scope; an integer result needs only that the active
        context represent it.  That is what carries a length through
        ``integer_ctx``, which the loop rewrites wrap their index arithmetic in.

        Checking the result alone is enough because the operands are
        compile-time constants -- a static length, or a partial-eval value --
        so nothing below *e* rounds.
        """
        scope = self._ctx_use.use_to_scope.get(e)
        if scope is None or not isinstance(scope.ctx, Context):
            return False
        return scope.ctx.representable_under(Float.from_int(value, ctx=INTEGER))

    def _is_exact(self, e: ContextUseSite) -> bool:
        """True iff *e* is evaluated under the exact (``REAL``) rounding
        context, so its arithmetic introduces no rounding.  Only called on
        arithmetic nodes (always context-use sites), so the lookup is safe
        even though ``e`` is typed wider than the map's key."""
        scope = self._ctx_use.use_to_scope.get(e)
        return scope is not None and scope.ctx == REAL

    def _is_int_valued(self, e: Expr) -> bool:
        """Whether *e* is provably an integer: an integral constant, a size
        query, a ``range`` target, or :meth:`_is_int_op` arithmetic."""
        val = self.partial_eval.by_expr.get(e)
        if isinstance(val, Float | Fraction):
            return val.is_integer()
        e = self.def_use.defining_expr(e)
        match e:
            case Len() | Dim() | Size():
                return True
            case Var():
                d = self.def_use.use_to_def.get(e)
                return (
                    isinstance(d, AssignDef)
                    and isinstance(d.site, ForStmt)
                    and isinstance(d.site.iterable, Range1 | Range2 | Range3)
                )
            case Add() | Sub() | Mul():
                return self._is_int_op(e)
            case _:
                return False

    def _is_int_op(self, e: Add | Sub | Mul) -> bool:
        """True iff *e*'s operands are integers and its context holds every
        integer (``REAL``, or an unbounded fixed-point no coarser than
        ``INTEGER``), so it does not round.  A float context may: ``FP32``
        rounds ``2**24 + 1``."""
        scope = self._ctx_use.use_to_scope.get(e)
        ctx = None if scope is None else scope.ctx
        if not (self._is_exact(e) or isinstance(ctx, MPFixedContext) and ctx.nmin < 0):
            return False
        return self._is_int_valued(e.first) and self._is_int_valued(e.second)

    def _visit_tuple_expr(self, e: TupleExpr, ctx: None) -> TupleSize:
        return TupleSize(tuple(self._visit_expr(elt, ctx) for elt in e.elts))

    def _visit_if_expr(self, e: IfExpr, ctx: None) -> ArraySizeBound:
        self._visit_expr(e.cond, ctx)
        # Each arm executes conditionally -- a strict ``zip`` inside one
        # must not pin sizes globally.
        with self._branch():
            ift = self._visit_expr(e.ift, ctx)
            iff = self._visit_expr(e.iff, ctx)
        return self._unify(ift, iff)

    def _visit_call(self, e: Call, ctx: None) -> ArraySizeBound:
        for arg in e.args:
            self._visit_expr(arg, ctx)
        # Take the call's type shape, then overlay the size the callee's own
        # return-size analysis proves for these arguments.
        shape = self._cvt_type(self.type_info.by_expr[e])
        return self._refine_sizes(shape, self._callee_ret_size(e))

    def _callee_ret_size(self, e: Call) -> ArraySizeBound:
        """The callee's inferred return-size bound at *this* call site, or
        ``None`` when the call target isn't an analyzable FPy function
        (primitive, context constructor, or unbound call).

        The argument sizes go in with it: a callee returning ``len(xs) +
        len(ys)`` has no size to state without them.
        """
        if not isinstance(e.fn, Function):
            return None
        callee = e.fn.ast
        arg_sizes = tuple(
            _concrete_sizes(self._resolve(self.by_expr.get(arg))) for arg in e.args
        )
        key = (callee, arg_sizes)
        if key not in self._cache.ret:
            # The call graph is acyclic (enforced by ``TypeInfer.check``,
            # which has already run), so this recursion terminates.
            partial_eval, type_info = self._cache.analyses(callee)
            self._cache.ret[key] = _ArraySizeInferInstance(
                callee, partial_eval, type_info, arg_sizes, self._cache,
            ).analyze().ret_size
        return self._cache.ret[key]

    def _refine_sizes(self, shape: ArraySizeBound, src: ArraySizeBound) -> ArraySizeBound:
        """Overlay concrete sizes from *src* onto the structural *shape*.

        Where the two shapes agree, *src*'s concrete size wins; on any mismatch
        *shape* is kept, since a generic callee monomorphized at one site can
        have a different element shape there.

        Only *concrete* ``int`` sizes are adopted: a size variable belongs to
        the run that minted it and must not cross a call in either direction --
        a callee's ``ret_size`` coming out, a call site's argument going in.
        """
        match shape, src:
            case ListSize(), ListSize():
                elt = self._refine_sizes(shape.elt, src.elt)
                size = src.size if isinstance(src.size, int) else shape.size
                return ListSize(elt, size)
            case TupleSize(), TupleSize() if len(shape.elts) == len(src.elts):
                elts = tuple(
                    self._refine_sizes(a, b)
                    for a, b in zip(shape.elts, src.elts)
                )
                return TupleSize(elts)
            case _:
                return shape

    def _visit_assign(self, stmt: Assign, ctx: None) -> None:
        ty = self._visit_expr(stmt.expr, ctx)
        self._visit_binding(stmt, stmt.target, ty)

    def _visit_indexed_assign(self, stmt: IndexedAssign, ctx: None) -> None:
        # ``xs[i1]…[iN] = expr`` is a functional update: read the
        # pre-mutation bound off the use, then write the fresh def with the
        # inserted value joined into the element bound at depth N.
        d_use = self.def_use.find_def_from_use(stmt)
        target_ty = self.by_def[d_use]

        def recur(indices: tuple[Expr, ...], target_ty: ArraySizeBound) -> ArraySizeBound:
            if len(indices) == 0:
                ty = self._visit_expr(stmt.expr, ctx)
                return self._unify(target_ty, ty)
            else:
                self._visit_expr(indices[0], ctx)
                assert isinstance(target_ty, ListSize), f'Expected list type for indexed assignment, got {target_ty} for {stmt}'
                elt_ty = recur(indices[1:], target_ty.elt)
                return ListSize(elt_ty, target_ty.size)

        new_ty = recur(stmt.indices, target_ty)
        d_def = self.def_use.find_def_from_site(stmt.var, stmt)
        self.by_def[d_def] = new_ty


    def _merge_phis(self, stmt: If1Stmt | IfStmt) -> None:
        """Sizes each phi after *stmt* as its unified operands."""
        for phi in self.def_use.phis[stmt]:
            lhs = self.by_def[self.def_use.defs[phi.lhs]]
            rhs = self.by_def[self.def_use.defs[phi.rhs]]
            self.by_def[phi] = self._unify(lhs, rhs)

    def _visit_if1(self, stmt: If1Stmt, ctx: None) -> None:
        self._visit_expr(stmt.cond, ctx)
        with self._branch():
            self._visit_block(stmt.body, ctx)

        self._merge_phis(stmt)

    def _visit_if(self, stmt: IfStmt, ctx: None) -> None:
        self._visit_expr(stmt.cond, ctx)
        with self._branch():
            self._visit_block(stmt.ift, ctx)
            self._visit_block(stmt.iff, ctx)

        self._merge_phis(stmt)

    def _iterate_to_fixpoint(self, phis: set[PhiDef], run_body: Callable[[], None]) -> None:
        """
        Drive a loop's phi-bound fixpoint to convergence: seed each phi
        from its pre-loop value, then run the body and unify the post-body
        value into each phi until both the phis and the union-find are
        stable.  The UF check is needed because a body merge (e.g. a
        ``zip``) can change equivalences without moving any stored phi.
        Terminates: finite-height lattice and monotone UF merges.
        """
        for phi in phis:
            self.by_def[phi] = self.by_def[self.def_use.defs[phi.lhs]]
        while True:
            prev = {phi: self.by_def[phi] for phi in phis}
            prev_changes = self._uf_changes
            run_body()
            for phi in phis:
                lhs = self.by_def[self.def_use.defs[phi.lhs]]
                rhs = self.by_def[self.def_use.defs[phi.rhs]]
                self.by_def[phi] = self._unify(lhs, rhs)
            if (self._uf_changes == prev_changes
                    and all(self.by_def[phi] == prev[phi] for phi in phis)):
                break

    def _visit_while(self, stmt: WhileStmt, ctx: None) -> None:
        def body() -> None:
            self._visit_expr(stmt.cond, ctx)
            self._visit_block(stmt.body, ctx)

        with self._branch():
            self._iterate_to_fixpoint(self.def_use.phis[stmt], body)

    def _visit_for(self, stmt: ForStmt, ctx: None) -> None:
        # iterable + target bound once, before the fixpoint
        iter_ty = self._visit_expr(stmt.iterable, ctx)
        assert isinstance(iter_ty, ListSize)
        self._visit_binding(stmt, stmt.target, iter_ty.elt)

        with self._branch():
            self._iterate_to_fixpoint(
                self.def_use.phis[stmt], lambda: self._visit_block(stmt.body, ctx)
            )

    def _visit_context(self, stmt: ContextStmt, ctx: None) -> None:
        ty = self._visit_expr(stmt.ctx, ctx)
        if isinstance(stmt.target, NamedId):
            d = self.def_use.find_def_from_site(stmt.target, stmt)
            self.by_def[d] = ty
        self._visit_block(stmt.body, ctx)

    def _visit_return(self, stmt: ReturnStmt, ctx: None) -> None:
        ret_size = self._visit_expr(stmt.expr, ctx)
        if not isinstance(ret_size, ListSize):
            return
        # Across multiple returns, unify: concrete iff all paths agree.
        if self.ret_size is None:
            self.ret_size = ret_size
        else:
            self.ret_size = self._unify(self.ret_size, ret_size)

    def _visit_assert(self, stmt: AssertStmt, ctx: None) -> None:
        self._visit_expr(stmt.test, ctx)
        # Only an *unconditional* assert holds on every execution, so only
        # then may it constrain sizes globally (cf. strict ``zip``).
        if self._cond_depth == 0 and self._seed_from_asserts:
            self._seed_from_assert(stmt.test)

    def _seed_from_assert(self, test: Expr) -> None:
        """Learn size equalities from ``len(a) == len(b)`` / ``len(a) == N``
        (and chained ``==``) — pins or merges the size variables."""
        match test:
            case And():
                for arg in test.args:
                    self._seed_from_assert(arg)
            case Compare():
                for op, (lhs, rhs) in zip(test.ops, pairwise(test.args)):
                    if op == CompareOp.EQ:
                        self._relate_sizes(self._len_size(lhs), self._len_size(rhs))
            case _:
                pass

    def _len_size(self, e: Expr) -> ArraySize:
        """The size ``e`` constrains: the list's size for ``len(xs)``, the
        constant for an integer expression, else ``None`` (not relatable)."""
        # through a name: `n = len(xs); assert n == 4` pins what
        # `assert len(xs) == 4` does
        src = self.def_use.defining_expr(e)
        if isinstance(src, Len):
            bound = self.by_expr.get(src.arg)
            return bound.size if isinstance(bound, ListSize) else None
        return self._const_int(e)

    def _relate_sizes(self, a: ArraySize, b: ArraySize) -> None:
        """Record that two sizes are equal: merge two variables, or pin a
        variable to a concrete length."""
        match a, b:
            case NamedId(), NamedId():
                self._merge_sizes(a, b)
            case NamedId(), int():
                self._pin_size(a, b)
            case int(), NamedId():
                self._pin_size(b, a)
            case _:
                pass  # both concrete (already constrained) or unknown

    def _visit_expr(self, expr: Expr, ctx: None) -> ArraySizeBound:
        ty = super()._visit_expr(expr, ctx)
        self.by_expr[expr] = ty
        return ty

    def _visit_function(self, func: FuncDef, ctx: None) -> None:
        # arguments and free variables: a list param gets the length its call
        # site states, else a fresh size var
        given = self._arg_sizes or ()
        for i, (arg, ty) in enumerate(zip(func.args, self.type_info.arg_types)):
            if isinstance(arg.name, NamedId):
                d = self.def_use.find_def_from_site(arg.name, arg)
                bound = self._arg_bound(ty)
                if i < len(given):
                    bound = self._refine_sizes(bound, given[i])
                self.by_def[d] = bound
        for fv in func.free_vars:
            d = self.def_use.find_def_from_site(fv, func)
            ty = self.type_info.by_def[d]
            self.by_def[d] = self._arg_bound(ty)

        self._visit_block(func.body, ctx)


#####################################################################
# Public API

class ArraySizeInfer:
    """Array size inference."""

    @staticmethod
    def analyze(
        func: FuncDef,
        *,
        partial_eval: PartialEvalAnalysis | None = None,
        type_info: TypeAnalysis | None = None,
        arg_sizes: tuple[ArraySizeBound, ...] | None = None,
        seed_from_asserts: bool = True,
    ) -> ArraySizeAnalysis:
        """Analyze a function definition to infer array sizes.

        Args:
            func: Function definition to analyze.
            partial_eval: Optional pre-computed partial-evaluation info.
            type_info: Optional pre-computed type analysis.
            arg_sizes: Optional per-parameter bounds from a call site; their
                concrete lengths seed the parameters.
            seed_from_asserts: Whether an unconditional ``assert len(a) ==
                len(b)`` may constrain sizes.  ``False`` asks what the program
                proves without its assertions, which is what a consumer about
                to rewrite one away needs in order not to delete what it carried.
        """
        if not isinstance(func, FuncDef):
            raise TypeError(f'Expected `FuncDef`, got {type(func)} for {func}')

        def compute() -> ArraySizeAnalysis:
            pe = PartialEval.apply(func) if partial_eval is None else partial_eval
            types = TypeInfer.check(func, def_use=pe.def_use) if type_info is None else type_info
            return _ArraySizeInferInstance(
                func, pe, types, arg_sizes, seed_from_asserts=seed_from_asserts,
            ).analyze()

        return memoized(func, ArraySizeAnalysis, (arg_sizes, seed_from_asserts), compute)
