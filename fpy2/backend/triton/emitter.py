"""
Triton backend: emitting kernel source.

Transliterates the normal form into a `@triton.jit` kernel, deciding only
what the FPy AST leaves open: each value's storage and the casts between
them, the `mask=` on each access, how a literal is spelled, which op-table
signature applies, and how a list is held -- behind a kernel argument's
pointer, as a register tile, or as one value per element.  Operands are cast
into a signature's storage before the operation, since Triton computes
`fp16 * fp16` in fp16.  A lossy cast or a missing signature is refused, never
a fallback.
"""

import math
import re
import struct
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from itertools import pairwise

from ... import ops as fpy_ops
from ...analysis import (
    ArraySizeAnalysis,
    ArraySizeInfer,
    AssignDef,
    ContextUse,
    ContextUseAnalysis,
    DefineUse,
    DefineUseAnalysis,
    Definition,
    FormatAnalysis,
    FormatInfer,
    LiveVars,
    TypeAnalysis,
    TypeInfer,
    ValueClassAnalysis,
    ValueClassInfer,
)
from ...analysis.array_size import ListSize, static_trip_count
from ...analysis.format_infer import (
    FormatBound,
    ListFormat,
    is_bottom,
    rounds_exactly,
    to_abstract,
)
from ...analysis.format_infer.format import AbstractFormat
from ...analysis.reaching_defs import def_classes
from ...analysis.storage_infer import StorageSelectionError, join, of_bound
from ...ast import (
    Add,
    AllOf,
    AMax,
    AMin,
    And,
    AnyOf,
    AssertStmt,
    Assign,
    Attribute,
    BinaryOp,
    BoolVal,
    Call,
    Cast,
    Compare,
    ConstInf,
    ConstNan,
    ContextStmt,
    Decnum,
    Digits,
    Div,
    EffectStmt,
    Empty,
    Expr,
    Fma,
    ForeignVal,
    ForStmt,
    FuncDef,
    Hexnum,
    Id,
    If1Stmt,
    IfExpr,
    IfStmt,
    IndexedAssign,
    Integer,
    IsFinite,
    IsInf,
    IsNan,
    Len,
    ListComp,
    ListExpr,
    ListRef,
    ListSlice,
    ListTypeAnn,
    Logb,
    Max,
    Min,
    Mul,
    NamedId,
    NaryOp,
    Not,
    NullaryOp,
    Or,
    PassStmt,
    Pow,
    Range1,
    Range3,
    Rational,
    RationalVal,
    ReturnStmt,
    Round,
    Signbit,
    Sqrt,
    StmtBlock,
    Sub,
    Sum,
    TernaryOp,
    TupleBinding,
    TupleExpr,
    UnaryOp,
    UnderscoreId,
    Var,
    WhileStmt,
)
from ...ast.accessors import names_in, subblocks, subexprs
from ...ast.visitor import Visitor
from ...number import (
    INTEGER,
    REAL,
    Context,
    Float,
    RealFloat,
    RoundingMode,
)
from ...number.context.mp_fixed import MPFixedContext
from ...transform.path import walk_exprs, walk_stmts
from ...transform.simplify_if import _size
from ...types import BoolType, ListType, RealType
from ..backend import CompileError
from ..storage import INT_CTXS
from .storage import (
    DOMAIN,
    bound_fits_in_scalar,
    choose_storage_scalar,
    index_scalar,
    scalar_fits_in,
    scalar_sup,
    to_triton,
)
from .target import (
    ScalarOpTable,
    TritonOp,
    directed_cast,
    is_native_ctx,
    make_op_table,
)
from .types import TritonScalar
from .vectorize import carried_scalars

__all__ = ['KernelSource', 'TritonEmitError', 'emit_block', 'emit_expr', 'emit_kernel']


class TritonEmitError(CompileError):
    """A program this backend declines to emit."""


def _reads_name(code: str, names: set[str]) -> bool:
    """Whether *code* mentions any of *names* as an identifier."""
    return any(re.search(rf'\b{re.escape(n)}\b', code) for n in names)


_SPECIALS: dict[str, float] = {
    "float('nan')": math.nan,
    "float('inf')": math.inf,
    "(-float('inf'))": -math.inf,
}
"""How `fp.nan()` and `fp.inf()` are spelled: Python floats, so weakly typed."""

_NUMBER = re.compile(r'-?\d[\w.+-]*')


def _as_literal(code: str) -> float | None:
    """*code* as a number, if that is all it is."""
    if not _NUMBER.fullmatch(code):
        return None
    try:
        return float(code)
    except ValueError:
        return None


def _as_number(code: str) -> int | float | bool | None:
    """*code* as the Python number Triton sees, if that is all it is."""
    if code in _SPECIALS:
        return _SPECIALS[code]
    if code in ('True', 'False'):
        return code == 'True'
    n = _literal_int(code)
    return n if n is not None else _as_literal(code)


def _fp32_exact(v: float) -> bool:
    """Whether Triton types the Python float *v* as an `fp32` holding it: it
    takes `fp32` for a zero, a special or an `fp32` normal, else `fp64`."""
    if math.isnan(v) or v == 0 or math.isinf(v):
        return True
    return (2.0 ** -126 <= abs(v) <= 3.4028234663852886e38
            and struct.unpack('f', struct.pack('f', v))[0] == v)


def _literal_int(code: str) -> int | None:
    """*code* as an integer, if that is all it is."""
    try:
        return int(code)
    except ValueError:
        return None


_ASSIGN = re.compile(r'(\w+) = (.*)')
_FOR = re.compile(r'for (\w+) in .*:')
_IDENT = re.compile(r'\b\w+\b')


def _unwrap(code: str) -> str:
    """*code* without the parentheses that enclose all of it."""
    while code.startswith('(') and code.endswith(')'):
        depth = 0
        for ch in code[1:-1]:
            depth += (ch == '(') - (ch == ')')
            if depth < 0:
                return code
        code = code[1:-1]
    return code


def _split_and(code: str) -> tuple[str, str] | None:
    """*code* as the two sides of its top-level `&`, if it has one."""
    depth = 0
    for i, ch in enumerate(code):
        depth += (ch == '(') - (ch == ')')
        if depth == 0 and code.startswith(' & ', i):
            return code[:i], code[i + 3:]
    return None


def _conjuncts(mask: str | None) -> frozenset[str]:
    """The conjuncts of *mask*, a broadcast `[:, None]` distributed over them."""
    out: set[str] = set()
    todo = [] if mask is None else [(mask, '')]
    while todo:
        m, suffix = todo.pop()
        m = _unwrap(m)
        sides = _split_and(m)
        if m.endswith('[:, None]') and (m[:-9].endswith(')') or _split_and(m[:-9])):
            todo.append((m[:-9], suffix + '[:, None]'))
        elif sides is not None:
            todo += [(side, suffix) for side in sides]
        else:
            out.add(f'({m}){suffix}' if suffix else m)
    return frozenset(out)


class _IndentedWriter:
    """Line-oriented Triton source builder, tracking the shape each line
    binds."""

    _lines: list[str]
    _depth: int
    axes: frozenset[str]
    """The tile axes in force, each by the name of its index."""
    along: dict[str, frozenset[str]]
    """The names holding a row value, by the axes it varies along: a line
    reading another one, or broadcast to the tile's shape (every axis)."""
    wide: set[str]
    """The names holding a `[rows, lanes]` tile: a line reading one, or
    broadcasting across the lanes."""
    _loads: list[tuple[bool, dict[str, tuple[str, frozenset[str], frozenset[str]]]]]
    """Per open block, whether it is a loop body, and the loads it bound: by
    canonical address, the name holding it, its mask's conjuncts, and the
    names it reads."""
    _assigned: list[set[str]]
    """Per open block, the names it assigns, whose known values are dropped
    when it closes."""
    _new: list[set[str]]
    """Per open block, the names first assigned in it: Triton scopes them to
    it."""
    _visible: set[str]
    """The names assigned in the open blocks or before them."""
    _value: dict[str, tuple[str, frozenset[str]]]
    """What each name bound to a pure expression holds, its own names
    expanded, and the names that reads: equal texts are equal values."""
    _readers: defaultdict[str, set[str]]
    """The value holders and load addresses that may read each name, so a
    rebinding finds them without a scan; an entry is dropped only where it
    still reads the name."""

    def __init__(self) -> None:
        self._lines = []
        self._depth = 0
        self.axes = frozenset()
        self.along = {}
        self.wide = set()
        self._loads = [(False, {})]
        self._assigned = [set()]
        self._new = [set()]
        self._visible = set()
        self._value = {}
        self._readers = defaultdict(set)

    def along_of(self, code: str) -> frozenset[str]:
        """The axes *code* varies along, by the names it reads."""
        return frozenset().union(*(self.along.get(n, ()) for n in _IDENT.findall(code)))

    def add_line(self, line: str = '', shape: str | frozenset[str] | None = None) -> None:
        """*line*; *shape* ('wide', 'row' or 'scalar', or the axes of a row)
        says what it binds where reading it off the line would not."""
        self._lines.append('    ' * self._depth + line if line else '')
        if 'tl.store(' in line:
            # the store may alias any pointer loaded from
            for _, loads in self._loads:
                loads.clear()
        for_m = _FOR.fullmatch(line)
        assign_m = _ASSIGN.fullmatch(line)
        if for_m is not None:
            # the target is a scalar, whatever it held before
            name = for_m.group(1)
            self._rebind(name)
            self.wide.discard(name)
            self.along.pop(name, None)
        elif assign_m is not None:
            name, code = assign_m.groups()
            self._rebind(name)
            idents = set(_IDENT.findall(code))
            if 'tl.load(' not in code and name not in idents:
                canon = self.canonical(code)
                self._value[name] = (canon, self._read_by(name, canon))
            along = self.along_of(code)
            if shape is None:
                if '[None, :]' in code or '[:, None]' in code or self.wide & idents:
                    shape = 'wide'
                elif 'tl.arange(' in code:
                    shape = 'row'
                elif along:
                    shape = along
            self.wide.discard(name)
            self.along.pop(name, None)
            if shape == 'wide':
                self.wide.add(name)
            elif shape == 'row':
                self.along[name] = self.axes
            elif isinstance(shape, frozenset):
                self.along[name] = shape

    def _rebind(self, name: str) -> None:
        """Drop what is known of *name*'s old value (its own, and the loads
        and values reading it); record it assigned in the open block."""
        self._drop_readers({name})
        self._value.pop(name, None)
        self._assigned[-1].add(name)
        if name not in self._visible:
            self._visible.add(name)
            self._new[-1].add(name)

    def _read_by(self, key: str, *codes: str) -> frozenset[str]:
        """The names *codes* read, each indexed as read by *key*."""
        names = frozenset(n for c in codes for n in _IDENT.findall(c))
        for n in names:
            self._readers[n].add(key)
        return names

    def _drop_readers(self, names: set[str]) -> None:
        """Drop the values and loads reading any of *names*."""
        for n in names:
            for key in self._readers.pop(n, ()):
                v = self._value.get(key)
                if v is not None and n in v[1]:
                    del self._value[key]
                for _, loads in self._loads:
                    hit = loads.get(key)
                    if hit is not None and n in hit[2]:
                        del loads[key]

    def indent(self) -> None:
        self._depth += 1
        header = self._lines[-1].lstrip() if self._lines else ''
        self._loads.append((header.startswith(('for ', 'while ')), {}))
        self._assigned.append(set())
        self._new.append(set())

    def dedent(self) -> None:
        self._depth -= 1
        self._loads.pop()
        gone, new = self._assigned.pop(), self._new.pop()
        self._assigned[-1] |= gone - new
        self._visible -= new
        self.forget(gone)

    def forget(self, names: set[str]) -> None:
        """Drop the values known of *names* and of what reads them: a loop
        body's carried names hold something else on a later iteration."""
        self._drop_readers(names)
        for n in names:
            self._value.pop(n, None)

    def mark(self) -> int:
        """Where the next line goes, for :meth:`insert`."""
        return len(self._lines)

    def defined(self) -> set[str]:
        """Every name in scope: assigned in an open block or before it."""
        return set(self._visible)

    def reassigned(self) -> set[str]:
        """The names the open block has assigned."""
        return set(self._assigned[-1])

    def insert(self, at: int, lines: list[str]) -> None:
        """*lines* at *at*, at the current depth: bindings a later block needs
        in front of it, whose shape it decided."""
        self._lines[at:at] = ['    ' * self._depth + line for line in lines]

    def canonical(self, code: str) -> str:
        """*code* with each name bound to a pure expression replaced by it."""
        return _IDENT.sub(lambda m: f'({self._value[m[0]][0]})'
                          if m[0] in self._value else m[0], code)

    def load(self, addr: str, mask: str | None) -> str | None:
        """A name in scope already holding a load of *addr* under a mask that
        *mask* implies.  A loop body sees none from outside it: a later
        iteration may have stored over them."""
        addr, want = self._key(addr, mask)
        for loop, loads in reversed(self._loads):
            hit = loads.get(addr)
            if hit is not None and hit[1] <= want:
                return hit[0]
            if loop:
                return None
        return None

    def loaded(self, addr: str, mask: str | None, name: str) -> None:
        """*name* holds a load of *addr* under *mask*."""
        addr, conj = self._key(addr, mask)
        self._loads[-1][1][addr] = (name, conj, self._read_by(addr, name, addr, *conj))

    def _key(self, addr: str, mask: str | None) -> tuple[str, frozenset[str]]:
        """A load's address and mask conjuncts, each name bound to a pure
        expression replaced by it."""
        return self.canonical(addr), _conjuncts(None if mask is None else self.canonical(mask))

    def render(self) -> str:
        return '\n'.join(self._lines)


_INT_ROUND: dict[RoundingMode, str] = {
    RoundingMode.RTZ: 'libdevice.trunc',
    RoundingMode.RTN: 'libdevice.floor',
    RoundingMode.RTP: 'libdevice.ceil',
    RoundingMode.RNE: 'libdevice.nearbyint',
    RoundingMode.RNA: 'libdevice.round',
}
"""Rounding to the integers, by mode.

`nearbyint` is ties-to-even and C's `round` is ties-away, which is what
separates ``RNE`` from ``RNA``.  The modes with no C function -- ``RAZ``,
``RTO``, ``RTE`` -- are absent, so they refuse rather than round differently.
"""


def _integral_round(ctx: Context) -> str | None:
    """How to round to *ctx*, where it is the integers, or `None`.

    A bounded fixed-point context is not matched: its overflow aborts, which
    a kernel cannot.
    """
    if not isinstance(ctx, MPFixedContext) or ctx.nmin != -1:
        return None
    return _INT_ROUND.get(ctx.rm)


_SKIP_SIZE = 64
"""The size, in AST nodes, from which an arm is worth the reduction and branch
that skip it where no row takes it."""


_TO_ZERO_OR_NEAREST = frozenset({RoundingMode.RTZ, RoundingMode.RNE, RoundingMode.RNA})
"""Rounding modes that send anything below one half to zero."""


_LOGB: dict[TritonScalar, tuple[int, int, int, float, int, str]] = {
    TritonScalar.F16: (15, 10, 0x1F, 2.0 ** -14, 11, 'tl.int16'),
    TritonScalar.F32: (127, 23, 0xFF, 2.0 ** -126, 24, 'tl.int32'),
    TritonScalar.F64: (1023, 52, 0x7FF, 2.0 ** -1022, 53, 'tl.int64'),
}
"""Per format: (bias, mantissa bits, exponent mask, smallest normal, the
power of two a subnormal is scaled by, the integer to bitcast through).

The scale is chosen so the *smallest* subnormal becomes normal: fp32's is
`2**-149`, and `2**-149 * 2**24` is `2**-125`.
"""


def _pow2_exponent(e: Expr) -> Expr | None:
    """`n` where *e* is ``2 ** n``, else `None`."""
    if (isinstance(e, Pow) and isinstance(e.args[0], RationalVal)
            and e.args[0].as_rational() == 2):
        return e.args[1]
    return None


def _scaled(e: Mul) -> tuple[Expr, Expr] | None:
    """*e* as ``(n, x)`` where it is ``2 ** n * x``, else `None`."""
    for scale, value in ((e.first, e.second), (e.second, e.first)):
        n = _pow2_exponent(scale)
        if n is not None:
            return n, value
    return None


def _least(bound: FormatBound | None) -> float:
    """The least finite value *bound* admits; `-inf` where unknown."""
    af = to_abstract(bound)
    if af is None or not isinstance(af.neg_bound, RealFloat):
        return -math.inf
    return float(af.neg_bound)


def _magnitude(af: AbstractFormat | None) -> float:
    """The largest finite magnitude *af* admits; infinite where unknown."""
    if af is None or not all(isinstance(b, RealFloat) for b in (af.pos_bound, af.neg_bound)):
        return math.inf
    return float(max(abs(af.pos_bound), abs(af.neg_bound)))


def _joined(bounds: list[FormatBound]) -> TritonScalar | None:
    """`StorageInfer`'s join of *bounds*, or `None` where no storage holds
    it: an empty list's bottom constrains nothing."""
    kept = [b for b in bounds if not is_bottom(b)] or bounds
    try:
        return to_triton(join(DOMAIN, [of_bound(DOMAIN, b) for b in kept]))
    except StorageSelectionError:
        return None


class _Emitter(Visitor):
    """Produces Triton source.

    Dispatch is the framework's, so every node this backend cannot spell has
    a named refusal.  It walks the MRO: `Round` and `Cast` arrive at
    :meth:`_visit_unaryop`.
    """

    func: FuncDef
    def_use: DefineUseAnalysis
    format_info: FormatAnalysis
    types: TypeAnalysis
    ctx_use: ContextUseAnalysis
    classes: ValueClassAnalysis
    sizes: ArraySizeAnalysis
    op_table: ScalarOpTable
    drop_asserts: bool
    """Whether an `assert` is dropped rather than refused."""
    tiled: Sequence[ForStmt]
    """The loops carrying a tile, as `tile_loops` reported them; matched by
    identity, not shape."""
    guards: Sequence[If1Stmt]
    """The tiles' `j < n` guards: a mask, where any other `if` is a branch."""
    lane_loops: Sequence[ForStmt]
    """The loops across a tile's lanes."""
    grid_loops: Sequence[ForStmt]
    """The loop the grid's second axis takes."""
    block_m: str | None
    """The `tl.constexpr` tiling the grid's second axis, where its loop is a
    tile of rows rather than one program per iteration."""
    tiles: dict[NamedId, tuple[int, int, TritonScalar]]
    """Local lists of static length, as (width, tail length, element storage).

    A list of `N` is a `[rows, P]` tile, `P` the largest power of two in `N`,
    and a tail of the `N - P` elements past it, each a row value named
    `{list}_t{k}`.  A write rebinds the tile to a select into a new one.
    """
    ranges: dict[NamedId, tuple[str, str]]
    """Names bound to a `range`, as (start, step): `t[j]` is
    `start + j * step`, not an access."""
    consts: dict[str, int]
    """Names bound to an integer constant, for reading a grid extent back."""
    copies: dict[str, str]
    """Names bound to another name, so a tile's width resolves back to the
    `tl.constexpr` it came from."""
    rows: dict[NamedId, tuple[NamedId, list[Expr | str]]]
    """Names bound to a row of a pointer-backed list, as (base, prefix).  The
    binding is not emitted: `A = Ass[r]; A[i]` is one load off `Ass_ptr`."""
    slices: dict[NamedId, tuple[NamedId, list[Expr | str], str]]
    """Names bound to a slice of a pointer-backed list, as
    (base, prefix, start): an address, like a row."""
    seqs: dict[NamedId, list[str]]
    """Names bound to a list literal, as one code per element: every access
    resolves here."""
    subst: dict[NamedId, str]
    """Names bound to a code: a lane loop's target, on a tail element."""
    grid_extent: int | str | None
    """How far the grid's first axis runs, as :class:`KernelSource` has it."""
    grid_outer: int | str | None
    """How far the grid's second axis runs, likewise."""
    written: set[str]
    """The pointer parameters a store goes through."""
    mask: str | None
    """The guard in force, as a Triton predicate; `None` where nothing
    encloses the access.

    Code under a guard runs everywhere, and the guard becomes the `mask=` of
    each load and store.  So **a masked-off element may compute garbage**,
    provided it is masked off before it is observed: by the mask on an
    access, or by the `tl.where` that merges a branch.  Nothing emitted under
    a mask may trap or be undefined on garbage -- float overflow is `inf`,
    and integers wrap.
    """
    size_params: dict[NamedId, str]
    """Each unproven length a list argument has, by its size variable, to
    the kernel parameter the launcher fills it from."""
    _out: _IndentedWriter
    _lane: tuple[NamedId, int] | None
    """The lane loop's target and width, while its body is emitted."""
    _tile: str | None
    """The tiled loop's index, while its body is emitted."""
    _row_width: str
    """How many rows a tile holds: the tiled loop's width inside one."""
    _axes: list[tuple[str, str]]
    """The tile axes in force, outermost first: each index's name and width."""
    _axis_guards: dict[str, str]
    """Each tile axis's guard, by its index's name: the rows past its end."""
    _guard_mask: str | None
    """The tiles' own guards in force, conjoined: the rows past each end, and
    no branch."""
    _carried: dict[str, TritonScalar]
    """The names a runtime loop in a tile carries as rows, by storage: its
    scalars, and the tails of the lists it writes."""
    _class_of: dict[Definition, Definition]
    """Each definition's class: the definitions a phi joins, as
    `StorageInfer` coalesces them."""
    _members: dict[Definition, list[Definition]]
    _class_ty: dict[Definition, TritonScalar | None]
    """Each class's storage, chosen on demand: every read of a scalar name is
    in it and every assignment is cast into it, so a merge or a loop needs no
    cast."""
    _once: set[str]
    """The names assigned exactly once."""
    _taken: set[str]
    """The names the function defines, which a temporary must avoid."""
    _next_tmp: int
    _branches: int
    """How many flattened branches enclose the statement being emitted."""
    _merging: set[NamedId]
    """The lists those branches merge."""
    _logb_floor: dict[int, float]
    """For a `logb` under a `max`, by `id`, the least value the `max`'s other
    operands hold: at or above the storage's least normal exponent, a zero or
    subnormal reads as those whatever `logb` gives it."""
    _fused: dict[int, tuple[Expr, Expr, TritonScalar]]
    """Rounds of a scale-in `2 ** n * x`, by `id`, lowered as one operation in
    `x`'s storage: `(n, x, storage)`; see :meth:`_fuse_rounds`."""
    _unmaterialized: set[Definition]
    """The scale-ins those rounds compute themselves."""
    _fixed: dict[NamedId, bool]
    """Which local lists :meth:`_fixed_indices` holds element by element."""
    _locals: set[NamedId]
    """The local lists, allocated or sliced from one: held in registers,
    though not yet in :attr:`tiles` where a loop around them starts."""
    _origin: dict[str, tuple[NamedId, tuple[str, ...], str | None, int, str]]
    """Tail elements holding a copy of an element of a pointer-backed list:
    its base, row prefix, slice offset and index, and the name loading it."""

    def __init__(
        self,
        func: FuncDef,
        tiled: Sequence[ForStmt] = (),
        drop_asserts: bool = False,
        guards: Sequence[If1Stmt] = (),
        lanes: Sequence[ForStmt] = (),
        grid: Sequence[ForStmt] = (),
        block_m: str | None = None,
    ) -> None:
        self.func = func
        self.def_use = DefineUse.analyze(func)
        self.types = TypeInfer.check(func)
        self.ctx_use = ContextUse.analyze(func, def_use=self.def_use)
        self.classes = ValueClassInfer.analyze(
            func, def_use=self.def_use, type_info=self.types, ctx_use=self.ctx_use)
        # not `ctx_use`: format inference resolves scopes after partial evaluation
        self.format_info = FormatInfer.analyze(
            func, def_use=self.def_use, type_info=self.types,
            use_digit_bounds=True, value_classes=self.classes)
        self.sizes = ArraySizeInfer.analyze(func)
        self.op_table = make_op_table()
        self.drop_asserts = drop_asserts
        self.tiled = tiled
        self.guards = guards
        self.lane_loops = lanes
        self.grid_loops = grid
        self.block_m = block_m
        self.tiles = {}
        self.ranges = {}
        self.consts = {}
        self.copies = {}
        self.rows = {}
        self.slices = {}
        self.seqs = {}
        self.subst = {}
        self.grid_extent = None
        self.grid_outer = None
        self.written = set()
        self.mask = None
        self.size_params = {}
        self._out = _IndentedWriter()
        self._lane = None
        self._tile = None
        self._row_width = '1'
        self._axes = []
        self._axis_guards = {}
        self._guard_mask = None
        self._carried = {}
        self._class_of = def_classes(self.def_use.defs)
        self._members = defaultdict(list)
        for d, c in self._class_of.items():
            self._members[c].append(d)
        self._class_ty = {}
        counts: dict[str, int] = defaultdict(int)
        for n, ds in self.def_use.name_to_defs.items():
            counts[str(n)] += len(ds)
        self._once = {n for n, c in counts.items() if c == 1}
        self._taken = set(counts)
        self._next_tmp = 0
        self._branches = 0
        self._merging = set()
        self._fused, self._unmaterialized = {}, set()
        self._logb_floor = {}
        self._fixed = {}
        self._locals = set()
        for _, st in walk_stmts(func):
            if isinstance(st, Assign) and isinstance(st.target, NamedId) and (
                    isinstance(st.expr, Empty) or isinstance(st.expr, ListSlice)
                    and isinstance(st.expr.value, Var) and st.expr.value.name in self._locals):
                self._locals.add(st.target)
        self._origin = {}
        self._fuse_rounds()

    # -- storage and context -------------------------------------------

    def _storage(self, e: Expr) -> TritonScalar:
        """The scalar storage the pipeline chose for *e*: the type says
        whether it is a boolean or a real, and for a real the format says
        which width."""
        ty = self.types.by_expr.get(e)
        if isinstance(ty, BoolType):
            return TritonScalar.BOOL
        if not isinstance(ty, RealType):
            raise TritonEmitError(
                f'a `{type(ty).__name__ if ty else "?"}` has no Triton '
                f'storage, so `{type(e).__name__}` cannot be held'
            )
        tile = self._tile_of(e.value) if isinstance(e, ListRef) else None
        if tile:
            return self.tiles[tile][2]
        d = self.def_use.use_to_def.get(e) if isinstance(e, Var) else None
        if d:
            # the class's storage, not the read's refined format
            held = self._class_storage(d)
            if held is not None:
                return held
        bound = self.format_info.by_expr.get(e)
        if bound is None:
            raise TritonEmitError(
                f'no inferred format for `{type(e).__name__}`, so its storage '
                'is unknown'
            )
        return choose_storage_scalar(bound)

    def _active_ctx(self, e: Expr) -> Context:
        """The rounding context *e* is evaluated under."""
        try:
            scope = self.ctx_use.find_scope_from_use(e)
        except KeyError:
            raise TritonEmitError(
                f'the context of `{type(e).__name__}` does not resolve'
            ) from None
        if not isinstance(scope.ctx, Context):
            raise TritonEmitError(
                f'the context of `{type(e).__name__}` is not concrete'
            )
        return scope.ctx

    # -- casts ---------------------------------------------------------

    def _maybe_cast(
        self, code: str, have: TritonScalar, want: TritonScalar,
        bound: FormatBound = None,
    ) -> str:
        """*code*, in *want*'s storage, or a refusal where the cast may lose
        information.  *bound* is the value's proven format, which may fit
        *want* where *have* does not (see :meth:`_value_fits`)."""
        if have == want:
            return code
        if not self._value_fits(bound, have, want):
            raise TritonEmitError(
                f'emitting this would narrow {have.format()} to '
                f'{want.format()} implicitly, which rounds'
            )
        return self._explicit_cast(code, want)

    def _emit_as(self, e: Expr, want: TritonScalar) -> str:
        """*e*, emitted into *want*'s storage."""
        return self._maybe_cast(self.emit(e), self._storage(e), want,
                                self.format_info.by_expr.get(e))

    def _value_fits(
        self, bound: FormatBound, have: TritonScalar, want: TritonScalar,
    ) -> bool:
        """Whether a value bounded by *bound*, held as *have*, fits *want*:
        the storages nest, or the value does."""
        return scalar_fits_in(have, want) or bound_fits_in_scalar(bound, want)

    def _explicit_cast(self, code: str, want: TritonScalar) -> str:
        """*code* cast to *want* by `tl.cast`, which, unlike `.to`, takes a
        Python number (a traced `static_range` target).  A literal is
        respelled instead."""
        if code in _SPECIALS:
            return code     # a Python float, typed where it is used
        literal = _as_literal(code)
        if literal is not None:
            return f'{float(literal)}' if want.is_float() else f'{int(literal)}'
        return f'tl.cast({code}, {want.format()})'

    def _index(self, e: Expr) -> str:
        """*e* as an integer: as is in integer storage; held as a float, cast
        to :func:`index_scalar`'s storage for its format, else refused."""
        code = self.emit(e)
        if not self._storage(e).is_float():
            return code
        want = index_scalar(self.format_info.by_expr.get(e))
        if want is None:
            raise TritonEmitError(
                f'`{type(e).__name__}` is an index, and its values are not '
                'proven integers'
            )
        return self._explicit_cast(code, want)

    def _typed(self, code: str, want: TritonScalar, force: bool = False) -> str:
        """*code* as a *want* tensor where it is a Python number no tensor
        operand types: Triton makes a float `fp32`, rounding it.  An integer
        is left to Triton, which holds it; *force* types any number."""
        v = _as_number(code)
        if v is None or not (force or want.is_float()):
            return code
        if (not force and want is TritonScalar.F32 and isinstance(v, float)
                and _fp32_exact(v)):
            return code
        return f'tl.full((), {code}, dtype={want.format()})'

    def _weak(self, codes: list[str], wants: Sequence[TritonScalar]) -> list[str]:
        """*codes*, typed where every one is a Python number, so no tensor
        among them types the rest.  Integers stay Python's, whose arithmetic
        is exact."""
        if all(_as_number(c) is not None for c in codes):
            return [self._typed(c, w, w.is_float()) for c, w in zip(codes, wants)]
        return codes

    # -- dispatch ------------------------------------------------------

    def _dispatch(
        self,
        e: UnaryOp | BinaryOp | TernaryOp,
        table: dict,
        operands: Sequence[tuple[str, Expr]],
    ) -> str:
        """Emit *e* through the op table: a signature matching the operands'
        storage; else one whose slots are all the active context's, each
        operand cast into it losslessly; else, under ``REAL``,
        :meth:`_try_widen`.  The result is cast into *e*'s storage, which
        format inference may narrow."""
        sigs = table.get(type(e))
        if not sigs:
            raise TritonEmitError(
                f'no signatures for op: {type(e).__name__}'
            )
        codes = [code for code, _ in operands]
        storages = tuple(self._storage(src) for _, src in operands)
        bounds = [self.format_info.by_expr.get(src) for _, src in operands]
        active = self._active_ctx(e)
        target, result = self._storage(e), self.format_info.by_expr.get(e)

        if active.rounding_mode() is RoundingMode.RTO and not _odd_in_range(e, bounds, active):
            raise TritonEmitError(
                f'`{type(e).__name__}` rounds to odd, which is exact here only '
                'where its result is proven inside the format\'s range')

        for sig in sigs:
            if sig.matches(storages, active):
                out = sig.format(*self._weak(codes, storages))
                return self._maybe_cast(out, sig.in_tys[0], target, result)

        for sig in sigs:
            if (sig.out_ctx == active and len(sig.in_tys) == len(codes)
                    and len(set(sig.in_tys)) == 1):
                out = sig.format(*self._weak([
                    self._maybe_cast(code, have, sig.in_tys[0], bound)
                    for code, have, bound in zip(codes, storages, bounds)
                ], sig.in_tys))
                return self._maybe_cast(out, sig.in_tys[0], target, result)

        if active is REAL:
            widened = self._try_widen(sigs, codes, storages, bounds, target, result)
            if widened is not None:
                return widened

        raise TritonEmitError(
            f'no matching signature for {type(e).__name__} under context '
            f'`{active}`: {[s.format() for s in storages]}'
        )

    def _try_widen(
        self,
        sigs: list[TritonOp],
        codes: list[str],
        storages: tuple[TritonScalar, ...],
        bounds: list[FormatBound],
        target: TritonScalar,
        result: FormatBound,
    ) -> str | None:
        """Under ``REAL``, compute at a width that holds the exact result.

        The *target* storage holds the unrounded *result*, so the operation at
        that width is exact: an fp16 product computed in `tl.float32`.  Any
        width holding the operands and the result will do, the result's own
        first, then the narrowest; the exact result is then cast into
        *target*.
        """
        slots = sorted(
            {sig.in_tys[0] for sig in sigs
             if len(sig.in_tys) == len(codes) and len(set(sig.in_tys)) == 1},
            # the result's own first: it needs no cast back
            key=lambda t: (t != target, t.float_bits() or t.int_bits() or 0),
        )
        for slot in slots:
            if slot != target and not self._value_fits(result, target, slot):
                continue
            if not all(self._value_fits(b, h, slot) for h, b in zip(storages, bounds)):
                continue
            sig = next(g for g in sigs if g.in_tys == (slot,) * len(codes))
            out = sig.format(*self._weak([
                self._maybe_cast(code, have, slot, bound)
                for code, have, bound in zip(codes, storages, bounds)
            ], sig.in_tys))
            return out if slot == target else self._explicit_cast(out, target)
        return None

    # -- memory --------------------------------------------------------

    def _is_list(self, e: Expr) -> bool:
        """Whether *e* is a sequence rather than a scalar."""
        return isinstance(self.sizes.by_expr.get(e), ListSize)

    def _flatten(self, e: ListRef) -> tuple[NamedId, list[Expr | str], str | None]:
        """A subscript chain as its base, indices (outermost first), and any
        slice offset, resolved as :meth:`_resolve` does."""
        indices: list[Expr | str] = []
        cur: Expr = e
        while isinstance(cur, ListRef):
            indices.append(cur.index)
            cur = cur.value
        if not isinstance(cur, Var):
            raise TritonEmitError(
                'a subscript of something other than a name has no Triton '
                'spelling'
            )
        indices.reverse()
        return self._resolve(cur.name, indices)

    def _resolve(
        self, name: NamedId, indices: list[Expr | str],
    ) -> tuple[NamedId, list[Expr | str], str | None]:
        """*name* followed through the rows and slices that bound it: the
        base, its indices, and the slices' offset as code (address arithmetic,
        not an op-table operation)."""
        seen: set[NamedId] = set()
        extra: list[str] = []
        while name not in seen:
            seen.add(name)
            if name in self.rows:
                name, prefix = self.rows[name]
                indices = prefix + indices
            elif name in self.slices:
                name, prefix, start = self.slices[name]
                indices = prefix + indices
                extra.append(start)
            else:
                break
        root = self._root(str(name))
        # any other list is a tile or a literal's elements by now
        if not any(str(a.name) == root and isinstance(a.type, ListTypeAnn)
                   for a in self.func.args):
            raise TritonEmitError(
                f'`{name}` is subscripted but is not a kernel argument, so '
                'there is no pointer to load from'
            )
        return name, indices, ' + '.join(extra) if extra else None

    def _slice_base(
        self, e: ListSlice,
    ) -> tuple[NamedId, list[Expr | str], str] | None:
        """*e* as (base, prefix, start) where it slices a pointer-backed list,
        else `None`."""
        if not isinstance(e.value, (Var, ListRef)):
            return None
        try:
            if isinstance(e.value, Var):
                base, prefix, extra = self._resolve(e.value.name, [])
            else:
                base, prefix, extra = self._flatten(e.value)
        except TritonEmitError:
            return None
        start = '0' if e.start is None else self._index(e.start)
        depth, rank = len(prefix), len(self._dims(base))
        if depth + 1 < rank:
            # a start along an outer dimension moves by that dimension's stride
            start = _times(f'({start})' if ' ' in start else start, self._strides(base, rank)[depth])
        if extra is not None:
            # a slice of a slice starts at the sum of their starts
            start = _plus(extra, start)
        return base, self._pinned(prefix), self._pin(start)

    def _pin(self, code: str) -> str:
        """*code*, bound to a temporary unless it is a number or a name
        assigned once, since a recorded binding is re-emitted at each use.  In
        a tile the temporary is a row, as its source need not be one on every
        iteration of a loop."""
        if _as_number(code) is not None or code in self._once:
            return code
        if self._axes and not self._out.wide & set(_IDENT.findall(code)):
            return self._bind(f'tl.broadcast_to({code}, {self._shape(self._out.axes)})', 'row')
        return self._bind(code)

    def _pinned(self, indices: list[Expr | str]) -> list[Expr | str]:
        """*indices*, each emitted and pinned."""
        return [i if isinstance(i, str) else self._pin(self._index(i)) for i in indices]

    def _size_code(self, size: object) -> str | None:
        """A length as code: a constant, or the kernel parameter holding it."""
        if isinstance(size, int):
            return str(size)
        if isinstance(size, NamedId):
            return self.size_params.get(size)
        return None

    def _dims(self, base: NamedId) -> list[str | None]:
        """*base*'s dimensions, outermost first, as code; `None` where unproven."""
        bound = next(
            (b for defn, b in self.sizes.by_def.items() if defn.name == base),
            None,
        )
        dims: list[str | None] = []
        while isinstance(bound, ListSize):
            dims.append(self._size_code(bound.size))
            bound = bound.elt
        return dims

    def _strides(self, base: NamedId, rank: int) -> list[str]:
        """Row-major strides for *base*, as code: from its proven shape, or a
        size the kernel takes as a parameter."""
        dims = self._dims(base)
        if len(dims) < rank:
            raise TritonEmitError(
                f'`{base}` is subscripted {rank} deep but only {len(dims)} '
                'dimensions are proven'
            )
        strides = ['1'] * rank
        for i in range(rank - 2, -1, -1):
            dim = dims[i + 1]
            if dim is None:
                raise TritonEmitError(
                    f'`{base}` has no proven length at depth {i + 1}, so its '
                    'offsets cannot be computed'
                )
            strides[i] = _times(strides[i + 1], dim)
        return strides

    def _offset(
        self, base: NamedId, indices: list[Expr | str], extra: str | None = None,
    ) -> str:
        """The flat element offset, row-major, plus any slice start."""
        strides = self._strides(base, len(indices))
        # a pinned row index, as a column against a lane loop's tile
        codes = [
            self._fixed_index(i) if not isinstance(i, str)
            else f'{i}[:, None]' if self._lane is not None and i in self._out.along
            else i
            for i in indices
        ]
        terms = [
            code if st == '1' else f'{code} * {st}'
            for code, st in zip(codes, strides)
        ]
        if extra is not None:
            terms.append(extra if self._lane is None else self._as_col(extra))
        terms = [t for t in terms if t != '0']
        return ' + '.join(terms) if terms else '0'

    # -- tiles ---------------------------------------------------------

    def _tile_of(self, e: Expr) -> NamedId | None:
        """The local list *e* names, or `None`."""
        return e.name if isinstance(e, Var) and e.name in self.tiles else None

    def _as_col(self, code: str) -> str:
        """*code* broadcastable against a tile: a row value as a column."""
        if not _IDENT.fullmatch(code):
            code = self._bind(code)
        return f'{code}[:, None]' if code in self._out.along else code

    @staticmethod
    def _lane_vec(width: int) -> str:
        """The lane indices of a tile *width* wide, as a `[1, width]` row."""
        return f'tl.arange(0, {width})[None, :]'

    def _at_lane(self, tile: NamedId, idx: Expr) -> bool:
        """Whether *idx* is the lane loop's own index, into a tile its
        width."""
        if self._lane is None or not (
            isinstance(idx, Var) and idx.name == self._lane[0]
        ):
            return False
        if self.tiles[tile][0] != self._lane[1]:
            raise TritonEmitError(
                f'`{tile}` is {self.tiles[tile][0]} lanes wide and its loop '
                f'{self._lane[1]}; tiles of different widths do not combine'
            )
        return True

    def _gather(self, tile: NamedId, index: Expr, idx: str) -> str:
        """*tile* read at a lane loop's index *index*, which varies across
        the lanes.  Where it is `a + s * lane`, `s` a power of two, `a < s`
        and the tile `s` times the loop's width, it is a column of the tile
        reshaped to `s`-wide rows: a `split` per bit of `s`.  Otherwise each
        lane selects its element by a one-hot reduction."""
        assert self._lane is not None
        self._require_lanes(tile)
        width, tail, elt = self.tiles[tile]
        lanes = self._lane[1]
        if not self._within(index, width + tail - 1):
            raise TritonEmitError(
                f'`{tile}` is read at an index not proven within its '
                f'{width + tail} elements'
            )
        affine = self._affine_lane(index)
        if affine is not None:
            a, step = affine
            if step > 1 and step & (step - 1) == 0 and a < step and width == step * lanes:
                code = f'tl.reshape({tile}, ({self._row_width}, {lanes}' \
                       + ', 2' * (step.bit_length() - 1) + '))'
                for b in range(step.bit_length() - 1):
                    code = f'tl.split({code})[{(a >> b) & 1}]'
                return self._bind(code, 'wide')
        at = f'(tl.arange(0, {width})[None, None, :] == ({idx})[:, :, None])'
        src = f'{tile}[:, None, :]'
        if elt is TritonScalar.BOOL:
            code = f'(tl.max(tl.where({at}, {src}, False).to(tl.int32), axis=2) != 0)'
        else:
            zero = f'(-tl.zeros(({self._row_width}, {lanes}, {width}), dtype={elt.format()}))'
            code = f'tl.sum(tl.where({at}, {src}, {zero}), axis=2).to({elt.format()})'
        for j in reversed(range(tail)):
            code = f'tl.where(({idx}) == {width + j}, {tile}_t{j}[:, None], {code})'
        return self._bind(code, 'wide')

    def _require_lanes(self, tile: NamedId) -> None:
        """Refuse selecting into *tile* where it is all tail: every index
        was to be fixed here."""
        if self.tiles[tile][0] == 0:
            raise TritonEmitError(
                f'`{tile}` is held element by element, and an index into it '
                'is not fixed when emitted'
            )

    def _affine_lane(self, e: Expr) -> tuple[int, int] | None:
        """*e* as `(a, s)` where it is `a + s * lane`, through the names the
        normal form binds, `a` and `s` integers."""
        assert self._lane is not None
        lane = self._lane[0]
        while isinstance(e, Var) and e.name != lane:
            d = self.def_use.use_to_def.get(e)
            if not isinstance(d, AssignDef) or not isinstance(d.site, Assign):
                return None
            e = d.site.expr
        match e:
            case Var():
                return 0, 1
            case Add() | Mul():
                for c, rest in ((e.first, e.second), (e.second, e.first)):
                    if not isinstance(c, Integer):
                        continue
                    r = self._affine_lane(rest)
                    if r is not None:
                        a, st = r
                        return (c.val + a, st) if isinstance(e, Add) else (c.val * a, c.val * st)
                return None
            case _:
                return None

    def _extract(self, tile: NamedId, idx: str) -> str:
        """Element *idx* of *tile*, a row value: one lane, selected by a
        reduction whose other lanes are the identity.  For a float that is
        `-0.0`, spelled as a negated zero tile since Triton folds a `-0.0`
        literal to `+0.0`."""
        width, tail, elt = self.tiles[tile]
        k = _literal_int(idx)
        if k is not None and k >= width:
            return f'{tile}_t{k - width}'
        self._require_lanes(tile)
        at = f'({self._lane_vec(width)} == {self._as_col(idx)})'
        if elt is TritonScalar.BOOL:
            code = (f'(tl.max(tl.where({at}, {tile}, False).to(tl.int32), '
                    'axis=1) != 0)')
        else:
            zero = f'(-tl.zeros_like({tile}))' if elt.is_float() else '0'
            code = (f'tl.sum(tl.where({at}, {tile}, {zero}), axis=1)'
                    f'.to({elt.format()})')
        code = self._bind(code, 'row')
        if k is None:
            for j in reversed(range(tail)):
                code = f'tl.where({idx} == {width + j}, {tile}_t{j}, {code})'
        return code

    def _insert(self, tile: NamedId, idx: str, v: str) -> None:
        """*tile* with element *idx* set to *v*, under any branch."""
        width, tail, _ = self.tiles[tile]
        mask = self.mask if self._branches else None
        k = _literal_int(idx)
        if k is None or k < width:
            self._require_lanes(tile)
            at = f'({self._lane_vec(width)} == {self._as_col(idx)})'
            if mask is not None:
                at = f'({at} & {self._as_col(mask)})'
            self._out.add_line(
                f'{tile} = tl.where({at}, {self._as_col(v)}, {tile})', 'wide')
        for j in range(tail):
            if k is not None and k != width + j:
                continue
            name = f'{tile}_t{j}'
            self._origin.pop(name, None)
            held = self._carried.get(name)
            val = v if held is None else self._as_row(v, held)
            cond = None if k is not None else f'({idx} == {width + j})'
            if mask is not None:
                cond = mask if cond is None else f'({cond} & {mask})'
            self._out.add_line(
                f'{name} = {val}' if cond is None
                else f'{name} = tl.where({cond}, {val}, {name})')

    def _elt_storage(self, stmt: Assign) -> TritonScalar:
        """The storage every element of the list *stmt* allocates is held
        in: its class's elements, joined."""
        assert isinstance(stmt.target, NamedId)
        d = self.def_use.find_def_from_site(stmt.target, stmt)
        ty = self.types.by_def.get(d)
        if isinstance(ty, ListType) and isinstance(ty.elt, BoolType):
            return TritonScalar.BOOL
        held = _joined([
            b.elt for b in (self.format_info.by_def.get(m) for m in self._members[self._class_of[d]])
            if isinstance(b, ListFormat)
        ])
        if held is None:
            raise TritonEmitError(
                f'no storage holds every element `{stmt.target}` is assigned'
            )
        return held

    def _allocate(self, stmt: Assign, ctx: _IndentedWriter) -> None:
        """`fp.empty(n)` of a static length, as a tile and its tail."""
        assert isinstance(stmt.target, NamedId)
        self._no_branch(stmt.target)
        bound = self.sizes.by_expr.get(stmt.expr)
        if not (isinstance(bound, ListSize) and isinstance(bound.size, int)
                and bound.size > 0 and not isinstance(bound.elt, ListSize)):
            raise TritonEmitError(
                'a local list needs one dimension of static, nonzero length '
                'to be held in registers'
            )
        self._new_list(stmt.target, bound.size, self._elt_storage(stmt), ctx)

    def _new_list(self, name: NamedId, n: int, elt: TritonScalar, ctx: _IndentedWriter) -> None:
        """A local list of *n* zeros: all tail where every index into it is
        fixed here (:meth:`_fixed_indices`), else a tile and its tail."""
        width = 0 if self._fixed_indices(name) else 1 << (n.bit_length() - 1)
        self.tiles[name] = (width, n - width, elt)
        if width:
            ctx.add_line(
                f'{name} = tl.zeros(({self._row_width}, {width}), '
                f'dtype={elt.format()})', 'wide')
        zero = 'False' if elt is TritonScalar.BOOL else '0.0' if elt.is_float() else '0'
        for j in range(n - width):
            self._origin.pop(f'{name}_t{j}', None)
            ctx.add_line(f'{name}_t{j} = {self._typed(zero, elt)}')

    def _fixed_indices(self, name: NamedId) -> bool:
        """Whether *name* is only indexed, sliced and measured, at indices
        fixed when emitted, as in a loop unrolled here: then each element is
        a name, and an access a rename rather than a select."""
        if name in self._fixed:
            return self._fixed[name]

        def fixed(e: Expr | None) -> bool:
            return e is None or self._static_int(e, self._unrollable_start) is not None

        self._fixed[name] = False
        uses = 0
        for _, e in walk_exprs(self.func):
            match e:
                case Var() if e.name == name:
                    uses -= 1
                case ListRef(value=Var(name=n), index=i) if n == name:
                    if not fixed(i):
                        return False
                    uses += 1
                case ListSlice(value=Var(name=n)) if n == name:
                    if not (fixed(e.start) and fixed(e.stop)):
                        return False
                    uses += 1
                case Len(arg=Var(name=n)) if n == name:
                    uses += 1
        self._fixed[name] = uses == 0 and all(
            fixed(i) for _, st in walk_stmts(self.func)
            if isinstance(st, IndexedAssign) and st.var == name for i in st.indices)
        return self._fixed[name]

    def _written(self, name: NamedId) -> bool:
        """Whether an indexed assignment writes *name*."""
        return any(isinstance(st, IndexedAssign) and st.var == name
                   for _, st in walk_stmts(self.func))

    def _static_int(self, e: Expr, target: Callable[[ForStmt], int | None]) -> int | None:
        """*e* as an integer fixed when emitted: from literals and the loop
        targets *target* values, through the assignments reaching them, each
        step exact in its context; else `None`."""
        match e:
            case Integer():
                return e.val
            case Var():
                d = self.def_use.use_to_def.get(e)
                if isinstance(d, AssignDef) and isinstance(d.site, ForStmt):
                    return target(d.site)
                if isinstance(d, AssignDef) and isinstance(d.site, Assign):
                    return self._static_int(d.site.expr, target)
                return None
            case Add() | Sub() | Mul():
                a = self._static_int(e.first, target)
                b = self._static_int(e.second, target)
                if a is None or b is None:
                    return None
                v = a + b if isinstance(e, Add) else a - b if isinstance(e, Sub) else a * b
                try:
                    self._active_ctx(e).round(v, exact=True)
                except ValueError:
                    return None
                return v
            case _:
                return None

    def _unrollable_start(self, loop: ForStmt) -> int | None:
        """Where *loop*'s target starts, if `_visit_for` may unroll it with
        every value fixed; else `None`."""
        if any(loop is s for s in (*self.tiled, *self.lane_loops, *self.grid_loops)):
            return None
        if static_trip_count(loop.iterable, self.sizes) is None:
            return None
        match loop.iterable:
            case Range1():
                return 0
            case Range3() if self._static_int(loop.iterable.third, self._unrollable_start) is not None:
                return self._static_int(loop.iterable.first, self._unrollable_start)
            case _:
                return None

    def _unrolled(self, loop: ForStmt) -> int | None:
        """*loop*'s target, where the copy of its body being emitted fixes it."""
        bound = self.subst.get(loop.target) if isinstance(loop.target, NamedId) else None
        return None if bound is None else _literal_int(bound)

    def _fixed_index(self, e: Expr) -> str:
        """*e* as an index: a literal where fixed here."""
        k = self._static_int(e, self._unrolled)
        return self._index(e) if k is None else str(k)

    def _no_branch(self, name: NamedId) -> None:
        """Refuse rebinding a list a branch merges: a tile merges by its
        masked writes alone."""
        if name in self._merging:
            raise TritonEmitError(
                f'`{name}` is a list held in registers, rebound under a branch '
                'it is merged out of'
            )

    def _aligned_block(self, e: ListSlice, width: int) -> str | None:
        """*e*'s start as `k` where it is `k * width`, else `None`."""
        if self.sizes.alignment.get(e, 1) % width != 0:
            return None
        if e.start is None:
            return '0'
        k = self._static_int(e.start, self._unrolled)
        if k is not None:
            return str(k // width)
        return f'({self.emit(e.start)} // {width})'

    def _within(self, e: Expr | None, hi: int) -> bool:
        """Whether *e* is proven in `[0, hi]`; `None` is `0`."""
        if e is None:
            return True
        af = to_abstract(self.format_info.by_expr.get(e))
        return (af is not None
                and isinstance(af.neg_bound, RealFloat) and af.neg_bound >= 0
                and isinstance(af.pos_bound, RealFloat) and af.pos_bound <= hi)

    def _slice_tile(self, stmt: Assign, tile: NamedId, ctx: _IndentedWriter) -> None:
        """`xs[k * W:(k + 1) * W]` of a tile, as a tile of its own: block `k`
        of its lanes, selected like an extract by a sum whose other blocks are
        `-0.0`."""
        assert isinstance(stmt.target, NamedId) and isinstance(stmt.expr, ListSlice)
        self._no_branch(stmt.target)
        width, tail, elt = self.tiles[tile]
        bound = self.sizes.by_expr.get(stmt.expr)
        w = bound.size if isinstance(bound, ListSize) else None
        if width == 0:
            # its elements, copied by name
            s = 0 if stmt.expr.start is None else self._static_int(stmt.expr.start, self._unrolled)
            if s is None or not isinstance(w, int) or not 0 <= s <= tail - w:
                raise TritonEmitError(
                    f'a slice of `{tile}` is held only where its start and '
                    'length are fixed and it lies inside'
                )
            copied = self._copied_slice(tile, s, w)
            if copied is not None and not self._written(stmt.target):
                # read from the list they were copied from
                self.slices[stmt.target] = copied
                return
            self._new_list(stmt.target, w, elt, ctx)
            for j in range(w):
                self._insert(stmt.target, str(j), f'{tile}_t{s + j}')
            return
        k = None
        if isinstance(w, int) and w > 0 and width % w == 0:
            k = self._aligned_block(stmt.expr, w)
        if k is None or not isinstance(w, int):
            raise TritonEmitError(
                f'a slice of `{tile}` is a tile only where it is a power of two '
                'wide and starts at a multiple of that'
            )
        if not self._within(stmt.expr.start, width - w):
            raise TritonEmitError(
                f'a slice of `{tile}` is a tile only where it is proven to lie '
                f'in its first {width} elements'
            )
        self.tiles[stmt.target] = (w, 0, elt)
        if w == width:
            ctx.add_line(f'{stmt.target} = {tile}', 'wide')
            return
        nblocks = width // w
        shape = f'({self._row_width}, {nblocks}, {w})'
        blocks = f'tl.reshape({tile}, {shape})'
        at = f'(tl.arange(0, {nblocks})[None, :, None] == {k})'
        if elt is TritonScalar.BOOL:
            code = f'(tl.max(tl.where({at}, {blocks}, False).to(tl.int32), axis=1) != 0)'
        else:
            zero = f'(-tl.zeros({shape}, dtype={elt.format()}))' if elt.is_float() else '0'
            code = f'tl.sum(tl.where({at}, {blocks}, {zero}), axis=1).to({elt.format()})'
        ctx.add_line(f'{stmt.target} = {code}', 'wide')

    def _emit_lanes(self, stmt: ForStmt, ctx: _IndentedWriter) -> None:
        """A lane loop: its body once across the lanes of a tile, then once
        per element of the tail, each at its own index."""
        n = static_trip_count(stmt.iterable, self.sizes)
        target = stmt.target
        if not (isinstance(stmt.iterable, Range1) and isinstance(n, int)
                and n > 0 and isinstance(target, NamedId)):
            raise TritonEmitError(
                'a lane loop should count a static, nonzero `range`'
            )
        width = 1 << (n.bit_length() - 1)
        prev = (self.mask, self._guard_mask, self._lane)
        if self.mask is not None:
            col = self._as_col(self.mask)
            if self._guard_mask == self.mask:
                self._guard_mask = col
            self.mask = col
        self._lane = (target, width)
        ctx.add_line(f'{target} = {self._lane_vec(width)}', 'wide')
        self._visit_block(stmt.body, ctx)
        self.mask, self._guard_mask, self._lane = prev
        for k in range(width, n):
            self.subst[target] = str(k)
            self._visit_block(stmt.body, ctx)
            del self.subst[target]

    def _range_index(self, e: ListRef) -> str | None:
        """*e* as index arithmetic, if it subscripts a `range`."""
        if not isinstance(e.value, Var):
            return None
        bounds = self.ranges.get(e.value.name)
        if bounds is None:
            return None
        start, step = bounds
        idx = self._index(e.index)
        term = idx if step == '1' else f'{idx} * {step}'
        return term if start == '0' else f'({start} + {term})'

    def _elements(self, e: Expr) -> list[str] | None:
        """*e* as one code per element, where it is a list literal or a name
        bound to one; else `None`."""
        match e:
            case Var() if e.name in self.seqs:
                return list(self.seqs[e.name])
            case ListExpr():
                return [self.emit(elt) for elt in e.elts]
            case _:
                return None

    def _masked_load(self, addr: str) -> str:
        """`tl.load` at *addr* under the guard in force, bound to a name, or a
        name already holding it (:meth:`_IndentedWriter.load`).

        Triton rejects a tensor mask on a scalar address, so under a branch a
        scalar address is broadcast to the tile.  Under the tiles' own guards
        alone it takes those of the axes it varies along: every launched
        program has a live index along each, so the load is safe.
        """
        mask = self.mask
        if mask is not None and self._axes and not self._out.wide & set(_IDENT.findall(addr)):
            along = self._out.along_of(addr)
            if mask == self._guard_mask and (self._lane is None or not along):
                guards = [self._axis_guards[a] for a, _ in self._axes
                          if a in along and a in self._axis_guards]
                mask = reduce(lambda x, y: f'({x} & {y})', guards) if guards else None
            elif not along:
                addr = f'{addr} + tl.zeros_like({self._axes[-1][0]})'
        held = self._out.load(addr, mask)
        if held is not None:
            return held
        name = self._bind(f'tl.load({addr})' if mask is None
                          else f'tl.load({addr}, mask={mask}, other=0.0)')
        self._out.loaded(addr, mask, name)
        return name

    def _visit_list_ref(self, e: ListRef, ctx: None) -> str:
        """A subscript: range arithmetic, an element of a tile or a literal,
        or a masked `tl.load`, whose ``other=0.0`` reaches only masked-off
        rows."""

        direct = self._range_index(e)
        if direct is not None:
            return direct
        tile = self._tile_of(e.value)
        if tile is not None:
            if self._at_lane(tile, e.index):
                return str(tile)
            idx = self._fixed_index(e.index)
            if self._out.wide & set(_IDENT.findall(idx)):
                return self._gather(tile, e.index, idx)
            code = self._extract(tile, idx)
            return code if self._lane is None else self._as_col(code)
        elems = self._elements(e.value)
        if elems is not None:
            idx = self._index(e.index)
            if self._lane is not None:
                elems = [self._as_col(c) for c in elems]
            i = _literal_int(idx)
            if i is None:
                # a computed index: a select over the elements
                code = elems[-1]
                for j in reversed(range(len(elems) - 1)):
                    code = f'tl.where({idx} == {j}, {elems[j]}, {code})'
                return code
            if not 0 <= i < len(elems):
                raise TritonEmitError(
                    f'index {i} is outside a sequence of {len(elems)}'
                )
            return elems[i]
        base, indices, extra = self._flatten(e)
        return self._masked_load(
            f'{base}_ptr + {self._offset(base, indices, extra)}')

    def _emit_len(self, e: Len) -> str:
        """A length: a proven constant, or the size parameter holding it."""
        if isinstance(e.arg, Var) and e.arg.name in self.seqs:
            return str(len(self.seqs[e.arg.name]))
        bound = self.sizes.by_expr.get(e.arg)
        code = self._size_code(bound.size) if isinstance(bound, ListSize) else None
        if code is None:
            raise TritonEmitError(
                'a length neither proven nor a size parameter has no Triton '
                'spelling'
            )
        return code

    def _emit_round(self, e: Round | Cast) -> str:
        """An explicit `fp.round` / `fp.cast`: a cast, not an op-table
        operation.

        An exact round emits nothing, and a literal is rounded here.  Rounding
        to the integers (`RescaleFixed`'s output) is a C integral rounding;
        otherwise the context must be a hardware conversion, native or
        directed.
        """
        if isinstance(e, Round):
            fused = self._fused.get(id(e))
            if fused is not None:
                return self._emit_fused_round(e, *fused)
        arg = self.emit(e.arg)
        ctx = self._active_ctx(e)
        if rounds_exactly(e, self.format_info.by_expr, ctx):
            # nothing to round, but the result is held in its own storage
            return self._maybe_cast(arg, self._storage(e.arg), self._storage(e),
                                    self.format_info.by_expr.get(e))
        if isinstance(e, Cast) and not self.drop_asserts:
            raise TritonEmitError(
                '`fp.cast` asserts its result is exact, which is not proven '
                'here and a kernel cannot check.  Pass `drop_asserts` to round '
                'without the check'
            )
        v = _as_number(arg)
        if v is not None and not isinstance(v, bool):
            return self._emit_rounded(e, v, ctx)
        if _integral_round(ctx) is not None:
            return self._integral(e, arg, self._storage(e.arg))
        if not is_native_ctx(ctx):
            return self._emit_downcast(e, arg, ctx)
        if ctx is not INTEGER and ctx in INT_CTXS and self._storage(e.arg).is_float():
            raise TritonEmitError(
                f'a cast from a float into `{ctx}` saturates where the context wraps'
            )
        return self._explicit_cast(arg, self._storage(e))

    def _fuse_rounds(self) -> None:
        """Find the integral rounds of a `2 ** n * x` scale-in, as
        `RescaleFixed` splits off, to lower as one operation in `x`'s float
        storage `S`.

        A round-to-zero or -nearest ignores anything below one half, and above
        it `2 ** n * x` is exact in `S` unless it overflows.  So each round
        must use such a mode with `|result| < 2 ** bias_S`, and `n` must be a
        finite integer with `|n| <= 2 * (bias_S - 1)`, which keeps both
        factors of :meth:`_scale_by_halves` normal.  The scale-in is not
        materialized, so what it reads must reach each round unchanged; nor is
        a `2 ** n` binding only such scale-ins use."""
        stmt_of = {id(s.expr): s for _, s in walk_stmts(self.func) if isinstance(s, Assign)}
        round_of = {
            id(e.arg): e for _, e in walk_exprs(self.func)
            if isinstance(e, Round) and isinstance(e.arg, Var) and id(e) in stmt_of
        }
        # each `2 ** n` binding's uses that are fused scale-ins
        fused: dict[AssignDef, set[int]] = {}
        # a phi reads its operands without a use to show for it
        joined = {i for ps in self.def_use.phis.values() for p in ps for i in (p.lhs, p.rhs)}
        for d in self.def_use.defs:
            site = d.site
            if (not isinstance(site, Assign) or not isinstance(site.expr, Mul)
                    or self.def_use.def_to_idx[d] in joined):
                continue
            parts = self._scale_in(site.expr)
            uses = self.def_use.uses.get(d, set())
            if parts is None or not uses or any(id(u) not in round_of for u in uses):
                continue
            n, x, bound, var = parts
            rounds = [round_of[id(u)] for u in uses]
            try:
                # libdevice has no `f16` integral round, and widening is exact
                held = self._storage(x)
                held = TritonScalar.F32 if held == TritonScalar.F16 else held
                exact = self._active_ctx(site.expr) is REAL
                ctxs = [self._active_ctx(r) for r in rounds]
            except (TritonEmitError, StorageSelectionError):
                continue
            if not exact or held not in _LOGB:
                continue
            bias = _LOGB[held][0]
            span = self.format_info.int_range(n)
            if (span is None or max(-span[0], span[1]) > 2 * (bias - 1)
                    or not self.classes.is_finite(n)):
                continue
            # re-emitted at each round: the reaching defs at each operand's
            # site and the names it reads, none a list a store may change
            reads = [(self.def_use.reach[site], names_in(x) | (set() if bound else names_in(n)))]
            if bound is not None:
                assert isinstance(bound.site, Assign)
                reads.append((self.def_use.reach[bound.site], names_in(n)))
            if any(dv is not None and isinstance(self.types.by_def.get(dv), ListType)
                   for dv in (at.get(v) for at, read in reads for v in read)):
                continue
            if all(
                isinstance(c, MPFixedContext) and _integral_round(c) is not None
                and c.rm in _TO_ZERO_OR_NEAREST
                and _magnitude(to_abstract(self.format_info.by_expr.get(r))) < 2 ** bias
                and all(self.def_use.reach[stmt_of[id(r)]].get(v) is at.get(v)
                        for at, read in reads for v in read)
                for r, c in zip(rounds, ctxs)
            ):
                self._unmaterialized.add(d)
                for r in rounds:
                    self._fused[id(r)] = (n, x, held)
                if bound is not None:
                    fused.setdefault(bound, set()).add(id(var))
        for p, ids in fused.items():
            if (self.def_use.def_to_idx[p] not in joined
                    and {id(u) for u in self.def_use.uses.get(p, set())} <= ids):
                self._unmaterialized.add(p)

    def _scale_in(self, e: Mul) -> tuple[Expr, Expr, AssignDef | None, Var | None] | None:
        """*e* as ``(n, x, binding, name)`` where it is ``2 ** n * x``, the
        power of two inline or a name bound to one it is exactly."""
        parts = _scaled(e)
        if parts is not None:
            return (*parts, None, None)
        for scale, x in ((e.first, e.second), (e.second, e.first)):
            if not isinstance(scale, Var):
                continue
            d = self.def_use.find_def_from_use(scale)
            if not (isinstance(d, AssignDef) and isinstance(d.site, Assign)):
                continue
            pow2 = d.site.expr
            n = _pow2_exponent(pow2)
            if n is not None and self._rounds_exactly(pow2):
                return n, x, d, scale
        return None

    def _rounds_exactly(self, e: Expr) -> bool:
        """Whether *e*'s context leaves it unrounded."""
        try:
            active = self._active_ctx(e)
        except TritonEmitError:
            return False
        return active is REAL or rounds_exactly(e, self.format_info.by_expr, active)

    def _emit_fused_round(self, e: Round, n: Expr, x: Expr, held: TritonScalar) -> str:
        """``round(2 ** n * x)`` in `x`'s storage; :meth:`_fuse_rounds` says
        when."""
        return self._integral(e, self._scale_by_halves(self._emit_as(x, held), self.emit(n), held), held)

    def _integral(self, e: Round | Cast, arg: str, have: TritonScalar) -> str:
        """*e*, a rounding to the integers, of *arg* held in *have*."""
        ctx = self._active_ctx(e)
        integral = _integral_round(ctx)
        assert isinstance(ctx, MPFixedContext) and integral is not None
        if have is TritonScalar.F16:
            # libdevice has no FP16 roundings; FP32 holds every FP16 value and its integer exactly
            arg, have = f'{arg}.to(tl.float32)', TritonScalar.F32
        code = f'{integral}({arg})'
        want = self._storage(e)
        if want.is_float() and not ctx.enable_neg_zero:
            code = f'({code} + 0.0)'    # `-0` is not an integer
        return self._maybe_cast(code, have, want, self.format_info.by_expr.get(e))

    def _scale_by_halves(self, x: str, n: str, held: TritonScalar) -> str:
        """``x * 2 ** n`` as two multiplies by powers of two built from their
        bits, where one power of two would not be normal.  Both scale the same
        way, so the product between them lies between `x` and the result:
        it is exact wherever the result is."""
        bias, mbits, _, _, _, ity = _LOGB[held]
        t = self._bind(f'{n}.to({ity})')
        h = self._bind(f'({t} >> 1)')

        def pow2(k: str) -> str:
            return f'(({bias} + {k}) << {mbits}).to({held.format()}, bitcast=True)'
        return f'({x} * {pow2(h)} * {pow2(f"({t} - {h})")})'

    def _emit_rounded(self, e: Round | Cast, v: float, ctx: Context) -> str:
        """A literal rounded, folded here: Triton would retype it rather than
        round it."""
        try:
            r = ctx.round(v)
        except ValueError as exc:
            raise TritonEmitError(f'rounding `{v}` aborts: {exc}') from None
        if r.isnan:
            return "float('nan')"
        if r.isinf:
            return "(-float('inf'))" if r.s else "float('inf')"
        if r.is_zero() and r.s:
            return f'(-tl.zeros((), {self._storage(e).format()}))'
        return self._emit_numeric_literal(r.as_rational())

    def _emit_downcast(self, e: Round | Cast, arg: str, ctx: Context) -> str:
        """A `round` Triton spells as a conversion under a directed rounding;
        :func:`directed_cast` says which."""
        cast = directed_cast(ctx, self._storage(e.arg))
        if cast is None:
            raise TritonEmitError(
                f'`{type(e).__name__.lower()}` to `{ctx}` is not a hardware '
                'conversion, so it has no cast spelling'
            )
        spell, clear = cast
        code = spell.format(arg)
        if not clear:
            return code
        t = self._bind(code)
        bits = f'({t}.to(tl.int32, bitcast=True) & {-(1 << clear)}).to(tl.float32, bitcast=True)'
        return f'tl.where({t} != {t}, {t}, {bits})'    # a NaN keeps its payload

    def _visit_compare(self, e: Compare, ctx: None) -> str:
        """A comparison, which rounds nothing and so is not in the op table.

        A chain's links join with `&`, which is elementwise where `and` is
        not.  Floats against floats, or integers against integers, Triton
        promotes exactly, and an integer literal every side holds takes the
        others' type; a mix is cast into one storage holding each, since
        Triton would compare an `int32` against a float in `fp32`.
        """
        codes = [self.emit(a) for a in e.args]
        try:
            haves = [self._storage(a) for a in e.args]
        except StorageSelectionError as exc:
            raise TritonEmitError(f'a compared value has no storage: {exc}') from None
        bounds = [self.format_info.by_expr.get(a) for a in e.args]
        kinds = {
            h.is_float() for c, h, b in zip(codes, haves, bounds)
            if _literal_int(c) is None
            or not all(self._value_fits(b, h, w) for w in haves)
        }
        if len(kinds) <= 1:
            return self._chain(e, self._weak(codes, haves))
        want = next((w for w in haves if all(
            self._value_fits(b, h, w) for h, b in zip(haves, bounds))), None)
        if want is None:
            try:
                want = scalar_sup(haves)
            except StorageSelectionError:
                raise TritonEmitError(
                    'no storage holds both sides of a comparison'
                ) from None
        return self._chain(e, self._weak([
            self._maybe_cast(c, h, want, b)
            for c, h, b in zip(codes, haves, bounds)
        ], [want] * len(haves)))

    @staticmethod
    def _chain(e: Compare, codes: list[str]) -> str:
        """The links of *e* over *codes*, joined with `&`."""
        links = [f'({a} {op.symbol()} {b})' for op, (a, b) in zip(e.ops, pairwise(codes))]
        return links[0] if len(links) == 1 else '(' + ' & '.join(links) + ')'

    def _emit_connective(self, e: And | Or) -> str:
        """`and` / `or` as `&` / `|`, which are elementwise where Python's
        keywords are not.  Every operand is evaluated, as for `tl.where`."""
        op = '&' if isinstance(e, And) else '|'
        return '(' + f' {op} '.join(self.emit(a) for a in e.args) + ')'

    def _emit_predicate(self, e: UnaryOp) -> str:
        """A classification predicate, spelled from comparisons, each false
        for a NaN where it should be: `isnan(x)` is `x != x`, `isinf(x)` is
        `|x| == inf`, `isfinite(x)` is `|x| < inf`.

        `signbit` must separate `-0.0` from `0.0`, which no float comparison
        does, so it bitcasts to the same-width integer and tests for negative.
        A NaN's sign is unspecified: FPy does not distinguish one.
        """
        arg = self.emit(e.arg)
        if isinstance(e, IsNan):
            return f'({arg} != {arg})'
        if isinstance(e, IsInf):
            return f"(tl.abs({arg}) == float('inf'))"
        if isinstance(e, IsFinite):
            return f"(tl.abs({arg}) < float('inf'))"
        if isinstance(e, Signbit):
            have = self._storage(e.arg)
            if have.is_integer():
                return f'({arg} < 0)'
            if have not in _LOGB:
                raise TritonEmitError(
                    f'`signbit` needs an integer the width of {have.format()} '
                    'to read the sign bit from, and there is none'
                )
            *_, ity = _LOGB[have]
            return f'({arg}.to({ity}, bitcast=True) < 0)'
        raise TritonEmitError(
            f'no Triton spelling for `{type(e).__name__}`'
        )

    def _emit_pow2(self, e: Expr) -> str | None:
        """``2 ** n``, `n` a bounded integer, from the exponent bits of the
        narrowest float at least as wide as the storage whose normal range
        holds it, then converted; or `None`.  A NaN or infinite `n` is selected
        apart unless value classes prove it finite."""
        n = _pow2_exponent(e)
        if n is None or not self._rounds_exactly(e):
            return None
        try:
            held = self._storage(e)
        except StorageSelectionError:
            return None
        span = self.format_info.int_range(n)
        if held not in _LOGB or span is None:
            return None
        lo, hi = span
        wide = next((w for w in _LOGB if _LOGB[w][0] >= _LOGB[held][0]
                     and 1 - _LOGB[w][0] <= lo and hi <= _LOGB[w][0]), None)
        if wide is None:
            return None
        bias, mbits, *_, ity = _LOGB[wide]
        finite = self.classes.is_finite(n)
        k = self.emit(n) if finite else self._bind(self.emit(n))
        bits = f'(({bias} + {k}.to({ity})) << {mbits}).to({wide.format()}, bitcast=True)'
        if wide is not held:
            bits = f'{bits}.to({held.format()})'
        if finite:
            return bits
        inf = "float('inf')"
        return (f"tl.where({k} != {k}, float('nan'), tl.where({k} == {inf}, {inf}, "
                f'tl.where({k} == -{inf}, 0.0, {bits})))')

    def _emit_ldexp(self, e: Mul) -> str | None:
        """``2 ** n * v`` as ``libdevice.ldexp(v, n)``, or `None`.

        `ldexp` scales exactly, where the product rests on `exp2` returning
        `2 ** n` exactly, which IEEE 754 only recommends.  This is the shape
        `RescaleFixed` emits for a runtime fixed-point scale.  Since `ldexp`
        is exact, it replaces the product only where the context does not
        round it.
        """
        parts = _scaled(e)
        if parts is not None:
            exp, value = parts
            active = self._active_ctx(e)
            if active is not REAL and not rounds_exactly(
                e, self.format_info.by_expr, active,
            ):
                return None
            n = self.emit(exp)
            held = self._storage(exp)
            if held.is_integer() and held != TritonScalar.S32:
                n = self._maybe_cast(
                    n, held, TritonScalar.S32,
                    self.format_info.by_expr.get(exp))
            elif held.is_float():
                # `ldexp` takes an `int32`: exact where every finite value
                # is an integer it holds; a special one is on a masked-off row
                span = self.format_info.int_range(exp)
                if span is None or max(-span[0], span[1]) >= 2 ** 31:
                    return None
                n = f'{n}.to(tl.int32)'
            # `ldexp` computes in its argument's type: the product's storage,
            # else (unbounded) the operand's
            try:
                want = self._storage(e)
            except StorageSelectionError:
                want = self._storage(value)
            if want != TritonScalar.F16:
                return f'libdevice.ldexp({self._emit_as(value, want)}, {n})'
            # no `fp16` ldexp: scale exactly in `fp32`, then narrow (exact, the result fits `fp16`)
            wide = f'libdevice.ldexp({self._emit_as(value, TritonScalar.F32)}, {n})'
            return self._explicit_cast(wide, want)
        return None

    def _emit_logb(self, e: Logb) -> str:
        """IEEE 754 `logB`: the exponent of *x*, read from its bits.

        A subnormal is first scaled exactly by `2**k` into the normals, and
        `k` taken back off.  The specials are `logB`'s own: `+/-0` is `-inf`,
        `+/-inf` is `+inf`, a NaN is a NaN.  Under a `max` with another
        operand at least `emin` (:attr:`_logb_floor`), a zero or subnormal
        reads its raw field, `emin - 1`, which the `max` discards; where value
        classes prove *x* finite, there are no infinities or NaN to answer
        for.
        """
        have = self._storage(e.arg)
        spec = _LOGB.get(have)
        if spec is None:
            raise TritonEmitError(
                f'`logb` reads an exponent field, and {have.format()} has '
                'none to read'
            )
        want = self._storage(e)
        if want.is_integer():
            # `logb(0)` is `-inf`, which an integer cannot hold: the program
            # aborts there and a kernel cannot
            raise TritonEmitError(
                f'`logb` gives `-inf` at zero, which {want.format()} cannot '
                'hold'
            )
        bias, mant, mask, min_normal, scale, ity = spec
        x = self.emit(e.arg)
        fty = want.format()
        if self._logb_floor.get(id(e), -math.inf) >= 1 - bias:
            finite = f'(((({x}).to({ity}, bitcast=True) >> {mant}) & {mask}) - {bias}).to({fty})'
        else:
            sub = f'(tl.abs({x}) < {min_normal!r})'
            scaled = f'tl.where({sub}, {x} * {float(2 ** scale)!r}, {x})'
            bits = f'({scaled}).to({ity}, bitcast=True)'
            exp = f'((({bits} >> {mant}) & {mask}) - {bias})'
            adj = f'tl.where({sub}, {exp} - {scale}, {exp}).to({fty})'
            finite = f"tl.where(tl.abs({x}) == 0.0, float('-inf'), {adj})"
        if self.classes.is_finite(e.arg):
            return finite
        at_inf = f"tl.where(tl.abs({x}) == float('inf'), float('inf'), {finite})"
        return f"tl.where({x} != {x}, float('nan'), {at_inf})"

    def _emit_reduction(self, e: UnaryOp) -> str:
        """`max`, `min`, `any`, `all` or `sum` over a sequence.

        Over a tile, a reduction across its lanes and then its tail, where
        the grouping cannot be seen (:meth:`_reduce_tile`).  Otherwise a left
        fold over the elements, as FPy's `sum` is.
        """
        elems: list[str] | None
        tile = self._tile_of(e.arg)
        if tile is not None:
            reduced = self._reduce_tile(e, tile)
            if reduced is not None:
                return reduced
            width, tail, _ = self.tiles[tile]
            elems = [self._extract(tile, str(k)) for k in range(width + tail)]
        else:
            elems = self._elements(e.arg)
        if elems is None:
            raise TritonEmitError(
                f'`{type(e).__name__.lower()}` folds over a list held in '
                'registers or a literal one, and this is neither'
            )
        if isinstance(e, (AnyOf, AllOf)):
            # elementwise, as in `_emit_connective`; empty is the identity
            if not elems:
                return 'False' if isinstance(e, AnyOf) else 'True'
            op = '|' if isinstance(e, AnyOf) else '&'
            return '(' + f' {op} '.join(elems) + ')'
        name = 'tl.maximum' if isinstance(e, AMax) else 'tl.minimum'
        if isinstance(e, Sum):
            if not elems:
                # FPy's empty sum is an exact `+0`
                return self._emit_numeric_literal(Fraction(0))
            ctx = self._active_ctx(e)
            try:
                want: TritonScalar | None = self._storage(e)
            except StorageSelectionError:
                want = None
            seq = self.format_info.by_expr.get(e.arg)
            fits = want is not None and isinstance(seq, ListFormat) and (
                bound_fits_in_scalar(seq.elt, want))
            # under `REAL`, every partial sum lies in the sum's own format,
            # so its storage holds each exactly; under a native context, an
            # add in its storage is its rounding
            if ctx is not REAL and not (fits and is_native_ctx(ctx)):
                raise TritonEmitError(
                    f'`sum` under `{ctx}` rounds each partial sum, which needs '
                    "every element held exactly in that context's storage"
                )
            if want is None or not fits:
                raise TritonEmitError(
                    '`sum` is exact, and no storage holds its elements and '
                    'partial sums'
                )
            elems = self._weak([self._explicit_cast(c, want) for c in elems],
                               [want] * len(elems))
            acc = elems[0]
            for rhs in elems[1:]:
                acc = f'({acc} + {rhs})'
            return acc
        if not elems:
            # FPy raises `ValueError` here, so there is nothing to emit
            raise TritonEmitError(
                f'`{name}` of an empty sequence has no value'
            )
        return self._fold_select(name, elems)

    def _reduce_tile(self, e: UnaryOp, tile: NamedId) -> str | None:
        """*e* across *tile*'s lanes, then its tail in order; `None` for a
        `sum` whose grouping could be seen.

        `tl.max` and `tl.min` order `-0.0` below `+0.0` in any grouping, as
        the pairwise fold does, and differ from it only in dropping a NaN,
        which is tested for apart.  A `sum` regroups only under `REAL`, in a
        storage holding its elements and its result, whose format covers every
        partial sum, and so every sub-sum.
        """
        _, tail, elt = self.tiles[tile]
        tails = [f'{tile}_t{j}' for j in range(tail)]
        if isinstance(e, (AnyOf, AllOf)):
            red, op = ('tl.max', '|') if isinstance(e, AnyOf) else ('tl.min', '&')
            code = self._bind(
                f'({red}({tile}.to(tl.int32), axis=1) != 0)', 'row')
            return code if not tails else '(' + f' {op} '.join([code, *tails]) + ')'
        if isinstance(e, (AMax, AMin)):
            red, name = (('tl.max', 'tl.maximum') if isinstance(e, AMax)
                         else ('tl.min', 'tl.minimum'))
            code = f'{red}({tile}, axis=1)'
            if elt.is_float():
                nan = f'(tl.max(({tile} != {tile}).to(tl.int32), axis=1) != 0)'
                code = f"tl.where({nan}, float('nan'), {code})"
            return self._fold_select(name, [self._bind(code, 'row'), *tails])
        if not isinstance(e, Sum):
            return None
        try:
            want = self._storage(e)
        except StorageSelectionError:
            return None
        seq = self.format_info.by_expr.get(e.arg)
        if not (self._active_ctx(e) is REAL
                and isinstance(seq, ListFormat)
                and bound_fits_in_scalar(seq.elt, want)
                and bound_fits_in_scalar(self.format_info.by_expr.get(e), want)):
            return None
        def cast(code: str) -> str:
            return self._maybe_cast(code, elt, want, seq.elt)

        acc = self._bind(f'tl.sum({cast(str(tile))}, axis=1)', 'row')
        for t in tails:
            acc = f'({acc} + {cast(t)})'
        return acc

    def _fold_select(self, name: str, args: list[str]) -> str:
        """A `max`/`min` fold, NaN-propagating; sound pairwise, since both
        are associative and exact."""
        acc = args[0]
        for rhs in args[1:]:
            acc = f'{name}({acc}, {rhs}, propagate_nan=tl.PropagateNan.ALL)'
        return acc

    def _emit_select_op(self, e: Max | Min) -> str:
        """`max` / `min`, folded pairwise.  FPy's propagates a NaN (IEEE
        754-2019 `maximum`), where Triton's default returns the other
        operand."""
        name = 'tl.maximum' if isinstance(e, Max) else 'tl.minimum'
        want = self._storage(e)
        if isinstance(e, Max):
            for a in e.args:
                if isinstance(a, Logb):
                    self._logb_floor[id(a)] = max(
                        (_least(self.format_info.by_expr.get(b)) for b in e.args if b is not a),
                        default=-math.inf)
        args = self._weak([self._emit_as(a, want) for a in e.args],
                          [want] * len(e.args))
        if not args:
            raise TritonEmitError(f'`{name}` needs at least one operand')
        return self._fold_select(name, args)

    def _visit_if_expr(self, e: IfExpr, ctx: None) -> str:
        """``tl.where``, with both arms in the result's storage.  Both arms
        are evaluated, which is sound: expressions are effect-free and the
        GPU does not trap."""
        want = self._storage(e)
        arms = self._weak([self._emit_as(e.ift, want), self._emit_as(e.iff, want)],
                          [want, want])
        return f'tl.where({self.emit(e.cond)}, {arms[0]}, {arms[1]})'

    # -- expressions ---------------------------------------------------

    def emit(self, e: Expr) -> str:
        """*e* as Triton source."""
        return self._visit_expr(e, None)

    def _visit_var(self, e: Var, ctx: None) -> str:
        bound = self.subst.get(e.name)
        if bound is not None:
            return bound
        if self._tile_of(e) is not None:
            raise TritonEmitError(
                f'`{e.name}` is a list held in registers, which has a value '
                'only element by element'
            )
        if self._lane is not None and str(e.name) in self._out.along:
            return f'{e.name}[:, None]'
        return str(e.name)

    def _visit_bool(self, e: BoolVal, ctx: None) -> str:
        return 'True' if e.val else 'False'

    def _visit_integer(self, e: Integer, ctx: None) -> str:
        return self._emit_numeric_literal(e.as_rational())

    def _visit_decnum(self, e: Decnum, ctx: None) -> str:
        return self._emit_real_literal(e)

    def _visit_hexnum(self, e: Hexnum, ctx: None) -> str:
        return self._emit_real_literal(e)

    def _emit_real_literal(self, e: Decnum | Hexnum) -> str:
        """A negative zero, which no `Fraction` holds, is a `Float`.  Triton
        folds a `-0.0` constant to `+0.0` -- even through `tl.full` -- so it is
        a negated zero tile, which is not folded."""
        r = e.as_real()
        if isinstance(r, Float):
            return f'(-tl.zeros((), {self._storage(e).format()}))'
        return self._emit_numeric_literal(r)

    def _emit_numeric_literal(self, v: Fraction) -> str:
        """An exact literal as itself, where Triton holds it; else a refusal,
        since `num / denom` would be an operation where FPy has a constant."""
        # Triton refuses an integer literal no `int64` holds
        if v.is_integer() and -2 ** 63 <= v.numerator < 2 ** 63:
            return str(v.numerator)
        try:
            exact = float(v)
        except OverflowError:   # past the double range
            exact = None
        if exact is not None and Fraction(exact) == v:
            return repr(exact)
        raise TritonEmitError(
            f'`{v.numerator}/{v.denominator}` is not representable here; '
            'wrap it in `fp.round(...)` to round it to a format that is'
        )

    def _visit_unaryop(self, e: UnaryOp, ctx: None) -> str:
        if isinstance(e, (Round, Cast)):
            return self._emit_round(e)
        if isinstance(e, Not):
            return f'(~{self.emit(e.arg)})'
        if isinstance(e, Len):
            return self._emit_len(e)
        if isinstance(e, (IsNan, IsInf, IsFinite, Signbit)):
            return self._emit_predicate(e)
        if isinstance(e, Logb):
            return self._emit_logb(e)
        if isinstance(e, (AMax, AMin, Sum, AnyOf, AllOf)):
            return self._emit_reduction(e)
        return self._dispatch(
            e, self.op_table.unary, [(self.emit(e.arg), e.arg)],
        )

    def _visit_binaryop(self, e: BinaryOp, ctx: None) -> str:
        if isinstance(e, Mul):
            scaled = self._emit_ldexp(e)
            if scaled is not None:
                return scaled
        bits = self._emit_pow2(e)
        if bits is not None:
            return bits
        return self._dispatch(e, self.op_table.binary, [
            (self.emit(e.first), e.first),
            (self.emit(e.second), e.second),
        ])

    def _visit_ternaryop(self, e: TernaryOp, ctx: None) -> str:
        return self._dispatch(e, self.op_table.ternary, [
            (self.emit(e.first), e.first),
            (self.emit(e.second), e.second),
            (self.emit(e.third), e.third),
        ])

    def _visit_naryop(self, e: NaryOp, ctx: None) -> str:
        if isinstance(e, (And, Or)):
            return self._emit_connective(e)
        if isinstance(e, (Max, Min)):
            return self._emit_select_op(e)
        raise TritonEmitError(f'no Triton spelling for `{type(e).__name__}`')

    def _visit_rational(self, e: Rational, ctx: None) -> str:
        """`FreeVarElim` materializes a captured `2.5` as
        `fp.rational(5, 2)`."""
        return self._emit_numeric_literal(e.as_rational())

    def _visit_digits(self, e: Digits, ctx: None) -> str:
        return self._emit_numeric_literal(e.as_rational())

    def _visit_nullaryop(self, e: NullaryOp, ctx: None) -> str:
        """`nan` and `inf`, as Python floats Triton types where used.

        `fp.nan()` is `C(nan)`: NaN, a value the context substitutes, or an
        abort, which a kernel cannot do, so that is refused.  The other
        constants are transcendental, with no exact value to emit.
        """
        if isinstance(e, (ConstNan, ConstInf)):
            what = 'nan' if isinstance(e, ConstNan) else 'infinity'
            try:
                val = (fpy_ops.nan if isinstance(e, ConstNan) else fpy_ops.inf)(self._active_ctx(e))
            except ValueError as err:
                raise TritonEmitError(
                    f'`{type(e).__name__.lower()}` is `round({what})` under '
                    f'this context, which cannot hold one -- the program '
                    f'aborts there and a kernel cannot'
                ) from err
            if val.isnan:
                return "float('nan')"
            if val.isinf:
                return "float('inf')"
            return self._emit_numeric_literal(val.as_rational())
        raise TritonEmitError(
            f'`{type(e).__name__.lower()}` is not in the op table'
        )

    # -- expressions with no Triton spelling ---------------------------

    def _visit_foreign(self, e: ForeignVal, ctx: None) -> str:
        raise TritonEmitError(
            'a foreign value is not a Triton value; fold it first'
        )

    def _visit_call(self, e: Call, ctx: None) -> str:
        raise TritonEmitError(
            'a call survives only if inlining failed; this backend inlines '
            'everything'
        )

    def _visit_tuple_expr(self, e: TupleExpr, ctx: None) -> str:
        raise TritonEmitError('a tuple has no Triton storage')

    def _visit_list_expr(self, e: ListExpr, ctx: None) -> str:
        raise TritonEmitError(
            'a list literal has no Triton value; only its elements do'
        )

    def _visit_list_comp(self, e: ListComp, ctx: None) -> str:
        raise TritonEmitError(
            'a comprehension has no Triton spelling; lower it to a loop first'
        )

    def _visit_list_slice(self, e: ListSlice, ctx: None) -> str:
        raise TritonEmitError('a slice has no Triton spelling')

    def _visit_attribute(self, e: Attribute, ctx: None) -> str:
        raise TritonEmitError('an attribute has no Triton spelling')

    # -- statements ----------------------------------------------------

    def _visit_assign(self, stmt: Assign, ctx: _IndentedWriter) -> None:
        if isinstance(stmt.target, TupleBinding):
            return self._emit_destructure(stmt, ctx)
        if not isinstance(stmt.target, NamedId):
            raise TritonEmitError(
                f'a `{type(stmt.target).__name__}` assignment target has no '
                'Triton spelling'
            )
        if self.def_use.find_def_from_site(stmt.target, stmt) in self._unmaterialized:
            return      # its rounds compute it
        if isinstance(stmt.expr, Empty):
            return self._allocate(stmt, ctx)
        if isinstance(stmt.expr, ListSlice):
            tile = self._tile_of(stmt.expr.value)
            if tile is not None:
                return self._slice_tile(stmt, tile, ctx)
            bound = self._slice_base(stmt.expr)
            if bound is not None:
                self.slices[stmt.target] = bound
                return
        elems = self._elements(stmt.expr)
        if elems is not None:
            # held as one name per element
            names = []
            for i, code in enumerate(elems):
                name = f'{stmt.target}_{i}'
                ctx.add_line(f'{name} = {code}')
                names.append(name)
            self.seqs[stmt.target] = names
            return
        if isinstance(stmt.expr, ListRef) and self._is_list(stmt.expr):
            base, indices, extra = self._flatten(stmt.expr)
            if extra is not None:
                raise TritonEmitError(
                    f'`{stmt.target}` is a row of a slice, whose offset this '
                    'backend does not keep'
                )
            self.rows[stmt.target] = (base, self._pinned(indices))
            return
        match stmt.expr:
            case Range1():
                self.ranges[stmt.target] = ('0', '1')
                return
            case Range3():
                self.ranges[stmt.target] = (
                    self._pin(self.emit(stmt.expr.first)),
                    self._pin(self.emit(stmt.expr.third)),
                )
                return
            case _:
                pass
        code = self._into_class(stmt.target, stmt, stmt.expr)
        held = self._carried.get(str(stmt.target))
        if held is not None:
            ctx.add_line(f'{stmt.target} = {self._as_row(code, held)}', 'row')
            return
        if code.isdigit():
            self.consts[str(stmt.target)] = int(code)
        elif isinstance(stmt.expr, Var):
            self.copies[str(stmt.target)] = self._root(code)
        ctx.add_line(f'{stmt.target} = {code}')

    def _into_class(self, target: NamedId, stmt: Assign, e: Expr) -> str:
        """*e*, which *stmt* assigns *target*, emitted in its class storage."""
        code = self.emit(e)
        d = self.def_use.find_def_from_site(target, stmt)
        if not isinstance(self.types.by_def.get(d), RealType):
            return code
        want = self._class_storage(d)
        if want is None:
            # a name is held in one storage, as a declaration has one type
            raise TritonEmitError(
                f'no storage holds every value `{target}` is assigned'
            )
        return self._typed(self._maybe_cast(
            code, self._storage(e), want, self.format_info.by_expr.get(e),
        ), want)

    def _emit_destructure(self, stmt: Assign, ctx: _IndentedWriter) -> None:
        """`a, b = (x, y)` of a literal tuple, as one assignment per element;
        through temporaries where a target is read on the right, since the
        assignment is simultaneous."""
        target = stmt.target
        assert isinstance(target, TupleBinding)
        names = [elt for elt in target.elts]
        if not all(isinstance(n, (NamedId, UnderscoreId)) for n in names):
            raise TritonEmitError(
                'a nested destructuring target has no Triton spelling'
            )
        if not isinstance(stmt.expr, TupleExpr):
            raise TritonEmitError(
                f'destructuring a `{type(stmt.expr).__name__}` has no Triton '
                'spelling; only a literal tuple comes apart here'
            )
        if len(names) != len(stmt.expr.elts):
            raise TritonEmitError(
                f'destructuring {len(names)} names from '
                f'{len(stmt.expr.elts)} elements'
            )

        codes = [
            self._into_class(n, stmt, e) if isinstance(n, NamedId)
            else self.emit(e)
            for n, e in zip(names, stmt.expr.elts)
        ]
        bound = {str(n) for n in names if isinstance(n, NamedId)}
        if any(_reads_name(code, bound) for code in codes):
            tmps = []
            for code in codes:
                tmp = self._fresh()
                ctx.add_line(f'{tmp} = {code}')
                tmps.append(tmp)
            codes = tmps
        for name, code in zip(names, codes):
            if isinstance(name, UnderscoreId):
                continue
            ctx.add_line(f'{name} = {code}')

    def _visit_indexed_assign(self, stmt: IndexedAssign, ctx: _IndentedWriter) -> None:
        tile = self._tile_of(Var(stmt.var, None))
        if tile is not None:
            return self._assign_element(tile, stmt, ctx)
        base, indices, extra = self._resolve(stmt.var, list(stmt.indices))
        addr = f'{base}_ptr + {self._offset(base, indices, extra)}'
        val = self.emit(stmt.expr)
        # `tl.store` converts to the pointer's type, which may round
        want = self._arg_storage(self._root(str(base)))
        have, bound = self._storage(stmt.expr), self.format_info.by_expr.get(stmt.expr)
        if not self._value_fits(bound, have, want):
            raise TritonEmitError(
                f'storing {have.format()} through a {want.format()} pointer '
                'would round'
            )
        val = self._typed(self._maybe_cast(val, have, want, bound), want)
        mask = '' if self.mask is None else f', mask={self.mask}'
        ctx.add_line(f'tl.store({addr}, {val}{mask})')
        self.written.add(f'{self._root(str(base))}_ptr')

    def _assign_element(
        self, tile: NamedId, stmt: IndexedAssign, ctx: _IndentedWriter,
    ) -> None:
        """An element of a local list, set: across the lanes at the lane
        loop's own index, else one element selected."""
        if len(stmt.indices) != 1:
            raise TritonEmitError(f'`{tile}` has one dimension')
        idx = stmt.indices[0]
        elt = self.tiles[tile][2]
        val = self._typed(self._emit_as(stmt.expr, elt), elt)
        if self._at_lane(tile, idx):
            mask = self.mask if self._branches else 'True'
            ctx.add_line(f'{tile} = tl.where({mask}, {val}, {tile})', 'wide')
        elif self._lane is not None:
            raise TritonEmitError(
                f'a lane loop writes `{tile}` other than at its own index'
            )
        else:
            k = self._fixed_index(idx)
            self._insert(tile, k, val)
            self._note_copy(tile, k, stmt.expr, val)

    def _note_copy(self, tile: NamedId, k: str, e: Expr, val: str) -> None:
        """Record tail element *k* of *tile*, just set to *val*, as a copy of
        element *e* of a pointer-backed list at a fixed index, for
        :meth:`_copied_slice`."""
        width = self.tiles[tile][0]
        i = _literal_int(k)
        if (self._branches or i is None or i < width or not isinstance(e, ListRef)
                or not _IDENT.fullmatch(val) or self._tile_of(e.value) is not None):
            return
        c = self._static_int(e.index, self._unrolled)
        try:
            base, indices, extra = self._flatten(e)
        except TritonEmitError:
            return
        prefix = indices[:-1]
        if c is None or not all(isinstance(p, str) for p in prefix) or len(prefix) + 1 != len(self._dims(base)):
            return
        self._origin[f'{tile}_t{i - width}'] = (base, tuple(prefix), extra, c, val)

    def _copied_slice(self, tile: NamedId, s: int, w: int) -> tuple[NamedId, list[Expr | str], str] | None:
        """`tile[s:s + w]` as a slice of a pointer-backed list, as
        :attr:`slices` holds one, where its elements are copies of consecutive
        elements of that list (:meth:`_note_copy`) still held where loaded."""
        origins = [self._origin.get(f'{tile}_t{s + j}') for j in range(w)]
        if any(o is None for o in origins):
            return None
        base, prefix, extra, c0, _ = origins[0]
        for j, o in enumerate(origins):
            assert o is not None
            if o[:4] != (base, prefix, extra, c0 + j):
                return None
            addr = f'{base}_ptr + {self._offset(base, [*prefix, str(c0 + j)], extra)}'
            if self._out.load(addr, self.mask) != o[4]:
                return None
        return base, list(prefix), str(c0) if extra is None else _plus(extra, str(c0))

    def _visit_return(self, stmt: ReturnStmt, ctx: _IndentedWriter) -> None:
        if self._branches:
            raise TritonEmitError(
                'a `return` in a branch has no Triton spelling; a flattened '
                'branch runs on every row'
            )
        ctx.add_line(f'return {self.emit(stmt.expr)}')

    def _visit_context(self, stmt: ContextStmt, ctx: _IndentedWriter) -> None:
        # the dispatch reads each expression's context
        self._visit_block(stmt.body, ctx)

    def _visit_if1(self, stmt: If1Stmt, ctx: _IndentedWriter) -> None:
        if not any(stmt is g for g in self.guards):
            return self._emit_branch(stmt, stmt.body, None, ctx)
        # a tile's guard only drops the over-run: nothing merges out of it
        prev, prev_guard = self.mask, self._guard_mask
        cond = self.emit(stmt.cond)
        if self._tile is not None:
            self._axis_guards[self._tile] = cond
        self.mask = self._guard_mask = cond if prev is None else f'({prev} & {cond})'
        self._visit_block(stmt.body, ctx)
        self.mask, self._guard_mask = prev, prev_guard

    def _visit_if(self, stmt: IfStmt, ctx: _IndentedWriter) -> None:
        self._emit_branch(stmt, stmt.ift, stmt.iff, ctx)

    def _fresh(self) -> str:
        """A temporary's name, distinct from every name the function defines."""
        while True:
            name = f'__t{self._next_tmp}'
            self._next_tmp += 1
            if name not in self._taken:
                return name

    def _bind(self, code: str, shape: str | None = None) -> str:
        """*code*, evaluated once into a temporary ahead of the line being
        built; *shape* as for `add_line`."""
        name = self._fresh()
        self._out.add_line(f'{name} = {code}', shape)
        return name

    def _class_storage(self, d: Definition) -> TritonScalar | None:
        """The storage of *d*'s class, or `None` where it holds no scalar or
        no storage holds it."""
        if isinstance(self.types.by_def.get(d), BoolType):
            return TritonScalar.BOOL
        c = self._class_of[d]
        if c not in self._class_ty:
            self._class_ty[c] = _joined(
                [self.format_info.by_def.get(m) for m in self._members[c]])
        return self._class_ty[c]

    def _emit_branch(
        self, stmt: IfStmt | If1Stmt, ift: StmtBlock, iff: StmtBlock | None,
        ctx: _IndentedWriter,
    ) -> None:
        """An `if`, flattened.

        Each arm runs on every row, under the enclosing mask and its guard;
        each name the `if` merges is then chosen by `tl.where`.  The arms are
        emitted with their own names -- the analyses key on nodes, so the AST
        is not renamed -- and a name the first arm overwrites is saved before
        it and restored after, for the second arm and the merge to read.
        """
        # a list behind a pointer or in registers merges by its masked
        # writes alone
        phis = []
        lists = set()
        for p in self.def_use.phis[stmt]:
            if not isinstance(self.types.by_def.get(p), ListType):
                phis.append(p)
            elif p.name in self.seqs:
                raise TritonEmitError(
                    f'`{p.name}` is a list chosen by a branch, which has no '
                    'Triton value'
                )
            else:
                lists.add(p.name)
        merged = {p.name for p in phis}
        named: tuple[dict, ...] = (self.consts, self.copies, self.ranges,
                                   self.rows, self.slices, self.seqs)
        saved_named = [dict(m) for m in named]

        def restore(drop: set[NamedId]) -> None:
            # what an arm bound is gone, and a merged name is no constant
            for m, prev in zip(named, saved_named):
                m.clear()
                m.update(prev)
                for v in drop:
                    m.pop(v, None)
                    m.pop(str(v), None)

        outer = self.mask

        cond = self._bind(self.emit(stmt.cond))
        # what the first arm overwrites that the merge or the second arm reads
        in_ctx = self.def_use.in_defs[ift]
        reads = set() if iff is None else LiveVars.analyze(iff)
        saved = {
            v: self._bind(str(v))
            for v in sorted(self.def_use.mutated_in(ift))
            if v in merged
            or (v in reads and not isinstance(self.types.by_def.get(in_ctx[v]), ListType))
        }
        self._branches += 1
        prev_merging, self._merging = self._merging, self._merging | lists
        self.mask = cond if outer is None else f'({outer} & {cond})'
        skip = self._lane is None and _size(ift.stmts) >= _SKIP_SIZE
        if skip:
            live = self._bind(self.mask)
            at, before = ctx.mark(), ctx.defined()
            shapes = {v: ctx.along.get(v) or ('wide' if v in ctx.wide else 'scalar')
                      for v in before}
            ctx.add_line(f'if tl.max({live}.to(tl.int32)) != 0:' if live in ctx.along
                         else f'if {live}:')
            ctx.indent()
        self._visit_block(ift, ctx)
        taken = {p.name: self._bind(str(p.name)) for p in phis}
        for v, code in saved.items():
            ctx.add_line(f'{v} = {code}')
        if skip:
            # Triton needs one type per name across the `if`: a name the arm
            # reassigns is copied ahead and restored in the arm, a merged name
            # gets a placeholder ahead, and a merged list keeps the arm's
            # writes, its tail elements broadcast ahead
            tails = self._tails(lists)
            written = ctx.reassigned() & before & ({str(v) for v in lists} | set(tails))
            kept = sorted(ctx.reassigned() & before - {str(v) for v in saved} - written)
            copies = {k: self._fresh() for k in kept}
            for k in kept:
                ctx.add_line(f'{k} = {copies[k]}', shapes[k])
            ctx.dedent()
            ctx.insert(at, [f'{copies[k]} = {k}' for k in kept] + [
                f'{v} = {self._as_row(v, tails[v])}' for v in sorted(written & set(tails))
            ] + [
                f'{taken[p.name]} = {self._placeholder(p, taken[p.name])}'
                for p in phis])
        restore(set())
        if iff is not None:
            self.mask = f'(~{cond})' if outer is None else f'({outer} & ~{cond})'
            self._visit_block(iff, ctx)
        self._branches -= 1
        self._merging = prev_merging
        self.mask = outer

        # a phi's sides share its class, so they are in one storage already
        for p in phis:
            ctx.add_line(f'{p.name} = tl.where({cond}, {taken[p.name]}, {p.name})')
        restore(merged)

    def _placeholder(self, p: Definition, name: str) -> str:
        """A value of *name*'s type, for a skipped arm to leave it: no live row
        selects it."""
        held = self._class_storage(p)
        if held is None:
            raise TritonEmitError(f'`{p.name}` has no storage to hold across a skipped arm')
        shape = self._shape(self._out.along.get(name, frozenset()))
        return f'tl.zeros({shape}, dtype={held.format()})'

    def _visit_for(self, stmt: ForStmt, ctx: _IndentedWriter) -> None:
        if any(stmt is t for t in self.tiled):
            return self._emit_tile(stmt, ctx)
        if any(stmt is t for t in self.lane_loops):
            return self._emit_lanes(stmt, ctx)
        if any(stmt is t for t in self.grid_loops):
            return self._emit_grid(stmt, ctx)
        if not isinstance(stmt.target, Id):
            raise TritonEmitError(
                'a destructuring loop target has no Triton spelling'
            )
        # `tl.static_range` yields indices: the loop variable only over a
        # `range`
        if not isinstance(stmt.iterable, (Range1, Range3)):
            raise TritonEmitError(
                f'a `for` over a `{type(stmt.iterable).__name__}` binds an '
                'element, and `tl.static_range` yields an index; iterate a '
                '`range` and subscript instead'
            )
        n = static_trip_count(stmt.iterable, self.sizes)
        if not isinstance(n, int) or not self._indexes_registers(stmt):
            return self._emit_runtime_loop(stmt, ctx)
        # unrolled here, so each copy of the body sees its target fixed
        assert isinstance(stmt.target, NamedId)
        it = stmt.iterable
        start, step = (('0', '1') if isinstance(it, Range1)
                       else (self._pin(self.emit(it.first)), self._pin(self.emit(it.third))))
        for k in range(n):
            at = _plus(start, _times(str(k), step))
            self.subst[stmt.target] = at if _literal_int(at) is not None else f'({at})'
            self._visit_block(stmt.body, ctx)
        self.subst.pop(stmt.target, None)

    def _indexes_registers(self, stmt: ForStmt) -> bool:
        """Whether *stmt*'s body indexes a list held in registers by a value
        depending on its target: only then does unrolling pay, making the
        index a constant."""
        if not isinstance(stmt.target, NamedId):
            return False
        dep = {stmt.target}

        def uses(e: Expr) -> bool:
            return bool(names_in(e) & dep)

        def held(e: Expr) -> bool:
            return isinstance(e, ListExpr) or (isinstance(e, Var) and (
                e.name in self.tiles or e.name in self.seqs or e.name in self._locals))

        def in_expr(e: Expr) -> bool:
            if isinstance(e, ListRef | ListSlice) and held(e.value) and any(
                    uses(x) for f, _, x in subexprs(e) if f != 'value'):
                return True
            return any(in_expr(x) for _, _, x in subexprs(e))

        def in_block(block: StmtBlock) -> bool:
            for st in block.stmts:
                if isinstance(st, Assign) and isinstance(st.target, NamedId) and uses(st.expr):
                    dep.add(st.target)
                if (isinstance(st, IndexedAssign) and (st.var in self.tiles or st.var in self._locals)
                        and any(uses(i) for i in st.indices)):
                    return True
                if any(in_expr(x) for _, _, x in subexprs(st)):
                    return True
                if any(in_block(b) for _, b in subblocks(st)):
                    return True
            return False

        return in_block(stmt.body)

    def _emit_runtime_loop(self, stmt: ForStmt, ctx: _IndentedWriter) -> None:
        """A loop as a runtime `range`: its trip count is unproven, or
        unrolling it would buy nothing (:meth:`_indexes_registers`).

        Triton holds a carried value at one type and shape on every
        iteration.  Each carried name, and each tail of a list the body
        writes, enters cast to its class's storage; in a tile it is also
        broadcast to the tile axes' shape, at entry and at every assignment.
        """
        carried = carried_scalars(stmt, self.def_use)
        entry = self._tails(self.def_use.mutated_in(stmt.body))
        for p in self.def_use.phis.get(stmt, ()):
            if p.name not in carried:
                continue
            held = self._class_storage(p)
            if held is None:
                raise TritonEmitError(
                    f'no storage holds every value `{p.name}` carries'
                )
            entry[str(p.name)] = held
        prev = self._carried
        if self._axes and entry:
            self._carried = entry
        for name, held in entry.items():
            # an untyped literal would enter as Triton's `int32` or `fp32`
            code = self._explicit_cast(name, held)
            if self._axes:
                ctx.add_line(f'{name} = {self._as_row(code, held)}', 'row')
            else:
                ctx.add_line(f'{name} = {code}')
        it = stmt.iterable
        assert isinstance(it, (Range1, Range3))
        args = ([self._index(it.arg)] if isinstance(it, Range1)
                else [self._index(a) for a in (it.first, it.second, it.third)])
        ctx.add_line(f'for {stmt.target} in range({", ".join(args)}):')
        ctx.indent()
        ctx.forget(self._carried_names(stmt))
        self._visit_block(stmt.body, ctx)
        ctx.dedent()
        self._carried = prev

    def _carried_names(self, stmt: ForStmt) -> set[str]:
        """The names *stmt*'s body may find changed from the last iteration:
        its target, what the body assigns, and the tails of lists it
        writes."""
        mutated = self.def_use.mutated_in(stmt.body)
        return {str(stmt.target), *map(str, mutated), *self._tails(mutated)}

    def _tails(self, names: Iterable[NamedId]) -> dict[str, TritonScalar]:
        """The tail elements of the local lists among *names*, by storage."""
        return {f'{v}_t{j}': self.tiles[v][2] for v in names if v in self.tiles
                for j in range(self.tiles[v][1])}

    def _shape(self, along: frozenset[str]) -> str:
        """The shape of a value varying along the tile axes *along*: `()` for
        none, else one dimension per axis the kernel has (two under a tile of
        rows), `1` where it does not vary."""
        if not along:
            return '()'
        dims = [w if a in along else '1' for a, w in self._axes]
        if self.block_m is not None:
            dims += ['1'] * (2 - len(dims))
        return f'({dims[0]},)' if len(dims) == 1 else f'({", ".join(dims)})'

    def _enter_axis(self, index: str, width: str) -> None:
        self._axes.append((index, width))
        self._out.axes = frozenset(a for a, _ in self._axes)

    def _leave_axis(self) -> None:
        index, _ = self._axes.pop()
        self._axis_guards.pop(index, None)
        self._out.axes = frozenset(a for a, _ in self._axes)

    def _as_row(self, code: str, held: TritonScalar) -> str:
        """*code*, broadcast to the tile axes in force.  An integer is
        added to zeros, which also widens a name bound to Triton's `int32`;
        a float is not, as `-0.0 + 0.0` is `+0.0`."""
        shape = self._shape(self._out.axes)
        if held.is_integer():
            return f'({code} + tl.zeros({shape}, dtype={held.format()}))'
        return f'tl.broadcast_to({self._typed(code, held, True)}, {shape})'

    def _arg_storage(self, name: str) -> TritonScalar:
        """The storage of the elements kernel argument *name* points at."""
        arg = next(a for a in self.func.args if str(a.name) == name)
        assert isinstance(arg.name, NamedId)
        d = self.def_use.find_def_from_site(arg.name, arg)
        ty, bound = self.types.by_def.get(d), self.format_info.by_def.get(d)
        while isinstance(ty, ListType):
            ty = ty.elt
        while isinstance(bound, ListFormat):
            bound = bound.elt
        if isinstance(ty, BoolType):
            return TritonScalar.BOOL
        try:
            return choose_storage_scalar(bound)
        except StorageSelectionError:
            raise TritonEmitError(
                f'`{name}` holds no storage Triton has, so it cannot be stored to'
            ) from None

    def _root(self, name: str) -> str:
        """*name* followed through the copies that bound it."""
        seen: set[str] = set()
        while name in self.copies and name not in seen:
            seen.add(name)
            name = self.copies[name]
        return name

    def _emit_tile(self, stmt: ForStmt, ctx: _IndentedWriter) -> None:
        """A tiled loop, as the launch grid plus a tile.

        `tile_loops` leaves `for i in range(0, n, B)` around
        `for j in range(i, i + B)`: the chunk index becomes the program
        instance and the inner index the tile's rows::

            i = tl.program_id(0) * B
            j = i + tl.arange(0, B)

        Under a tile of rows, `j` is a `[1, B]` row.  Any other shape is
        refused.
        """
        outer = stmt.target
        it = stmt.iterable
        if not isinstance(it, Range3) or not isinstance(outer, NamedId):
            raise TritonEmitError(
                'a tiled loop should iterate a three-argument `range`'
            )
        width = self._root(self.emit(it.third))
        inner = next(
            (s for s in stmt.body.stmts if isinstance(s, ForStmt)), None,
        )
        if inner is None or not isinstance(inner.target, NamedId):
            raise TritonEmitError(
                'a tiled loop should hold the tile loop it was split into'
            )
        self.grid_extent = self._extent(it.second)
        # under a tile of rows, the column index takes the second dimension
        cols = '[None, :]' if self._axes else ''
        ctx.add_line(f'{outer} = tl.program_id(0) * {width}')
        self._enter_axis(str(inner.target), width)
        ctx.add_line(f'{inner.target} = {outer} + tl.arange(0, {width}){cols}',
                     frozenset({str(inner.target)}))
        prev = self._tile, self._row_width
        self._tile, self._row_width = str(inner.target), width
        self._visit_block(inner.body, ctx)
        self._tile, self._row_width = prev
        self._leave_axis()

    def _extent(self, stop: Expr) -> int | str | None:
        """How far a grid axis runs: a proven length, or the size parameter
        holding one."""
        if isinstance(stop, Var):
            # a split binds the length to a name; the grid wants the length
            d = self.def_use.find_def_from_use(stop)
            if (isinstance(d, AssignDef) and isinstance(d.site, Assign)
                    and isinstance(d.site.expr, Len)):
                stop = d.site.expr
        bound = self._root(self.emit(stop))
        return (
            int(bound) if bound.isdigit()
            else bound if bound in self.size_params.values()
            else self.consts.get(bound)
        )

    def _emit_grid(self, stmt: ForStmt, ctx: _IndentedWriter) -> None:
        """A loop the grid's second axis takes: one iteration per program, or a
        tile of `block_m` of them."""
        it = stmt.iterable
        if not isinstance(it, Range1) or not isinstance(stmt.target, NamedId):
            raise TritonEmitError('a grid axis should count a `range`')
        self.grid_outer = self._extent(it.arg)
        if self.grid_outer is None:
            raise TritonEmitError('a grid axis needs a length the launcher knows')
        if self.block_m is None:
            ctx.add_line(f'{stmt.target} = tl.program_id(1)')
            self._visit_block(stmt.body, ctx)
            return
        # `block_m` rows per program; the row index is a `[block_m, 1]` column
        i = str(stmt.target)
        self._enter_axis(i, self.block_m)
        ctx.add_line(f'{i} = tl.program_id(1) * {self.block_m} + '
                     f'tl.arange(0, {self.block_m})[:, None]', frozenset({i}))
        live = self._bind(f'({i} < {self.emit(it.arg)})')
        self._axis_guards[i] = live
        prev = self.mask, self._guard_mask
        self.mask = self._guard_mask = live
        self._visit_block(stmt.body, ctx)
        self.mask, self._guard_mask = prev
        self._leave_axis()

    def _visit_block(self, block: StmtBlock, ctx: _IndentedWriter) -> None:
        for stmt in block.stmts:
            self._visit_statement(stmt, ctx)

    # -- statements with no Triton spelling ----------------------------

    def _visit_while(self, stmt: WhileStmt, ctx: _IndentedWriter) -> None:
        raise TritonEmitError('a `while` has no Triton spelling')

    def _visit_assert(self, stmt: AssertStmt, ctx: _IndentedWriter) -> None:
        if self.drop_asserts:
            return
        raise TritonEmitError(
            'an `assert` has no Triton spelling; a kernel cannot raise. '
            'Pass `drop_asserts` to skip it instead'
        )

    def _visit_effect(self, stmt: EffectStmt, ctx: _IndentedWriter) -> None:
        raise TritonEmitError('an effect has no Triton spelling')

    def _visit_pass(self, stmt: PassStmt, ctx: _IndentedWriter) -> None:
        pass

    def _visit_function(self, func: FuncDef, ctx: _IndentedWriter) -> None:
        raise TritonEmitError('a whole function is emitted by `emit_kernel`')


def emit_expr(e: Expr, func: FuncDef) -> str:
    """*e*, as Triton source.

    *func* is the function it belongs to; its analyses decide the storage each
    operand is held in and the context the operation rounds under.
    """
    if not isinstance(e, Expr):
        raise TypeError(f"Expected an 'Expr', got {e}")
    if not isinstance(func, FuncDef):
        raise TypeError(f"Expected a 'FuncDef', got {func}")
    return _Emitter(func).emit(e)


def emit_block(
    block: StmtBlock,
    func: FuncDef,
    tiled: Sequence[ForStmt] = (),
    *,
    drop_asserts: bool = False,
    guards: Sequence[If1Stmt] = (),
    lanes: Sequence[ForStmt] = (),
) -> str:
    """*block*, as Triton source.

    *tiled*, *guards* and *lanes* name the loops carrying a tile, the guards
    on them and the loops across its lanes, as `tile_loops` reported them.
    *drop_asserts* skips an `assert` rather than refusing it.
    """
    if not isinstance(block, StmtBlock):
        raise TypeError(f"Expected a 'StmtBlock', got {block}")
    if not isinstance(func, FuncDef):
        raise TypeError(f"Expected a 'FuncDef', got {func}")
    emitter = _Emitter(func, tiled, drop_asserts, guards, lanes)
    emitter._visit_block(block, emitter._out)
    return emitter._out.render()


@dataclass
class KernelSource:
    """An emitted kernel, and what the launcher has to know to run it."""

    name: str
    source: str
    """The `@triton.jit` function, as text."""

    params: tuple[str, ...]
    """Its parameters in order, `_ptr`-suffixed where the argument is a list."""

    grid_extent: int | str | None
    """How many elements the tiled dimension covers, if one was tiled.

    The launcher needs it to size the grid -- ``cdiv(extent, BLOCK)`` program
    instances: a proven length, or the name of the size parameter holding it.
    ``None`` where nothing was tiled.
    """

    enable_fp_fusion: bool
    """Whether contracting a multiply-add is unobservable: every product is
    exact.  Triton takes it at launch, not in the source."""

    sizes: tuple[tuple[str, int, int], ...] = ()
    """Each size parameter, after the arguments: its name, and the argument
    position and dimension whose length it is."""

    grid_outer: int | str | None = None
    """How many iterations of the loop around the tile the grid's second
    axis covers, as :attr:`grid_extent` is spelled; ``None`` where the grid
    has one axis."""

    block: str | None = None
    """The tile width's parameter, a `tl.constexpr` the launcher picks."""

    block_m: str | None = None
    """The second axis's tile height, likewise, where each program takes
    that many of its iterations; ``None`` where it takes one."""

    writes: tuple[str, ...] = ()
    """The pointer parameters the kernel stores through, which tuning runs
    it on more than once and so has to restore."""

    shapes: tuple[tuple[int, tuple[int | str | None, ...]], ...] = ()
    """Each list argument's position and the shape its offsets assume, row
    major: a proven length, the size parameter holding one, or ``None``."""

    dtypes: tuple[tuple[int, str], ...] = ()
    """Each list argument's position and its elements' Triton dtype."""


def _plus(a: str, b: str) -> str:
    """``a + b`` as code, folded where both are constants."""
    if a.isdigit() and b.isdigit():
        return str(int(a) + int(b))
    return b if a == '0' else a if b == '0' else f'{a} + {b}'


def _times(a: str, b: str) -> str:
    """``a * b`` as code, folded where both are constants."""
    if a.isdigit() and b.isdigit():
        return str(int(a) * int(b))
    return b if a == '1' else a if b == '1' else f'{a} * {b}'


def _odd_in_range(e: Expr, bounds: Sequence[FormatBound], ctx: Context) -> bool:
    """Whether *e*'s exact result provably stays inside *ctx*'s range, where
    the launcher's round to odd is exact.  Bounded from the operands for `+`,
    `-`, `*` and `fma`; `sqrt` and the exact operations never leave it; `/`
    is refused."""
    if isinstance(e, Div):
        return False
    if not isinstance(e, Add | Sub | Mul | Fma):
        return True
    mags = [_magnitude(to_abstract(b)) for b in [*bounds, ctx.format()]]
    if any(math.isinf(x) for x in mags):
        return False
    *m, limit = [Fraction(x) for x in mags]
    if isinstance(e, Mul):
        exact = m[0] * m[1]
    elif isinstance(e, Fma):
        exact = m[0] * m[1] + m[2]
    else:
        exact = m[0] + m[1]
    return exact <= limit


def _products_are_exact(func: FuncDef, emitter: _Emitter) -> bool:
    """Whether every product in *func* is exact, so fusion cannot be seen."""
    for _, e in walk_exprs(func):
        if isinstance(e, Mul):
            try:
                ctx = emitter._active_ctx(e)
            except TritonEmitError:
                return False
            if not rounds_exactly(e, emitter.format_info.by_expr, ctx):
                return False
    return True


def emit_kernel(
    func: FuncDef,
    tiled: Sequence[ForStmt] = (),
    *,
    block: str | None = None,
    drop_asserts: bool = False,
    guards: Sequence[If1Stmt] = (),
    lanes: Sequence[ForStmt] = (),
    grid: Sequence[ForStmt] = (),
) -> KernelSource:
    """*func* as a ``@triton.jit`` kernel.

    A list argument becomes a pointer, *block* becomes a ``tl.constexpr``, and
    a trailing `return` is dropped -- a kernel writes through its pointers and
    returns nothing, which is why the program it is emitted from takes its
    output as an argument.
    """
    if not isinstance(func, FuncDef):
        raise TypeError(f"Expected a 'FuncDef', got {func}")
    # tile the grid's rows too, unless a lane loop needs one row per program
    block_m = f'{block}_M' if grid and not lanes and block is not None else None
    if block_m is not None and any(str(a.name) == block_m for a in func.args):
        raise TritonEmitError(f'`{block_m}` names an argument and the second tile axis')
    emitter = _Emitter(func, tiled, drop_asserts, guards, lanes, grid, block_m)

    params: list[str] = []
    size_params: list[tuple[str, int, int]] = []
    shapes: list[tuple[int, tuple[int | str | None, ...]]] = []
    for pos, arg in enumerate(func.args):
        name = str(arg.name)
        if name == block:
            params.append(f'{name}: tl.constexpr')
            if block_m is not None:
                params.append(f'{block_m}: tl.constexpr')
        elif isinstance(arg.type, ListTypeAnn):
            params.append(f'{name}_ptr')
            assert isinstance(arg.name, NamedId)
            # an unproven length is a size parameter
            bound = emitter.sizes.by_def.get(emitter.def_use.find_def_from_site(arg.name, arg))
            depth = 0
            dims: list[int | str | None] = []
            while isinstance(bound, ListSize):
                if isinstance(bound.size, NamedId) and bound.size not in emitter.size_params:
                    emitter.size_params[bound.size] = f'{name}_n{depth}'
                    size_params.append((f'{name}_n{depth}', pos, depth))
                dims.append(bound.size if isinstance(bound.size, int)
                            else emitter._size_code(bound.size))
                bound, depth = bound.elt, depth + 1
            shapes.append((pos, tuple(dims)))
        else:
            params.append(name)
    params.extend(name for name, _, _ in size_params)

    body = StmtBlock([
        stmt for stmt in func.body.stmts
        if not isinstance(stmt, ReturnStmt)
    ])
    out = emitter._out
    out.add_line('@triton.jit')
    out.add_line(f'def {func.name}({", ".join(params)}):')
    out.indent()
    emitter._visit_block(body, out)
    out.dedent()
    dtypes = tuple(
        (pos, emitter._arg_storage(str(func.args[pos].name)).format())
        for pos, _ in shapes
    )

    return KernelSource(
        name=func.name,
        source=out.render(),
        params=tuple(params),
        grid_extent=emitter.grid_extent,
        grid_outer=emitter.grid_outer,
        block=block,
        block_m=block_m,
        writes=tuple(p for p in params if p in emitter.written),
        shapes=tuple(shapes),
        dtypes=dtypes,
        enable_fp_fusion=_products_are_exact(func, emitter),
        sizes=tuple(size_params),
    )
