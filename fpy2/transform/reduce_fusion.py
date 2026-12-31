"""
Fuse ``any`` / ``all`` over a list comprehension into a single loop,
eliminating the intermediate ``list[bool]``::

    # Before
    r = any([<elt> for <t> in <iter>])

    # After
    acc = False
    for <t> in <iter>:
        b = <elt>
        acc = acc or b
    r = acc

(``all`` seeds ``True`` and combines with ``and``.)

Where the list's length is proven, fusing is a loss (see
``docs/todos/backend-cpp.md``); *sized* says where it is skipped.

``b`` is bound rather than inlined into ``acc or <elt>``, and the bind is
load-bearing: FPy's ``or`` short-circuits, so an inlined element would stop
being evaluated once ``acc`` is ``True``.  Element expressions are not total
(an out-of-bounds ``xs[i]``, a stuck ``fp.cast``), so skipping them is
observable.  Binding forces every element, matching both the unfused program
and CPython — whose ``any`` short-circuits the *iterable*, but is handed an
already-built list.

Only the boolean reductions are fused; for ``Sum`` / ``AMin`` / ``AMax``, see
``docs/todos/backend-cpp.md``.  Multi-stage comprehensions
(``[e for a in xs for b in ys]``) would need nested loops and are left alone.

A reduction is fused only where it is strict (see
:class:`~fpy2.analysis.Hoistability`) -- not in a ternary arm, an ``and``/``or``
tail or a ``while`` condition -- and the operands to its left are named first, so
the loop does not overtake them.  Run :class:`~fpy2.transform.Hoistable` first to
open the positions it lowers.
"""

import dataclasses
from typing import Any

from ..analysis import (
    ArraySizeAnalysis,
    ArraySizeInfer,
    DefineUse,
    DefineUseAnalysis,
    Hoistability,
    SyntaxCheck,
)
from ..analysis.array_size import static_trip_count
from ..analysis.hoistability import force_names
from ..analysis.memo import reuse
from ..ast.fpyast import (
    AllOf,
    And,
    AnyOf,
    Assign,
    BoolVal,
    Expr,
    ForStmt,
    FuncDef,
    ListComp,
    Or,
    Stmt,
    StmtBlock,
    Var,
)
from ..ast.visitor import DefaultTransformVisitor
from ..utils import Gensym
from .utils import name_forced


@dataclasses.dataclass
class _Ctx:
    """Block-walk accumulator: :meth:`_fuse` appends the seed and loop here,
    and :meth:`_visit_block` emits them before the enclosing statement."""
    stmts: list[Stmt]
    force: frozenset[Expr] = frozenset()
    """:func:`~fpy2.analysis.hoistability.force_names` for the statement being
    visited"""

    @staticmethod
    def default() -> '_Ctx':
        return _Ctx(stmts=[])


class _ReduceFusionInstance(DefaultTransformVisitor):
    """Drives the rewrite.  Single-use — one instance per
    :meth:`ReduceFusion.apply` call."""

    func: FuncDef
    gensym: Gensym
    strict: set[Expr]
    sizes: ArraySizeAnalysis | None
    """Where set, a comprehension of proven length is left alone."""

    def __init__(self, func: FuncDef, def_use: DefineUseAnalysis, sized: bool) -> None:
        self.func = func
        self.gensym = Gensym(reserved=def_use.names())
        self.strict = Hoistability.analyze(func).strict
        self.sizes = None if sized else ArraySizeInfer.analyze(func)

    def apply(self) -> FuncDef:
        return self._visit_function(self.func, None)

    # ------------------------------------------------------------------
    # Block walk — the accumulator pattern of ``iter_elim.Ctx``.

    def _visit_block(self, block: StmtBlock, ctx: Any) -> tuple[StmtBlock, Any]:
        block_ctx = _Ctx.default()
        for stmt in block.stmts:
            force = frozenset(force_names(stmt, self._fusable))
            new_stmt, _ = self._visit_statement(stmt, _Ctx(block_ctx.stmts, force))
            block_ctx.stmts.append(new_stmt)
        return StmtBlock(block_ctx.stmts), ctx

    # ------------------------------------------------------------------
    # Expression rewriting

    def _fusable(self, e: Expr) -> bool:
        return (
            e in self.strict
            and isinstance(e, (AnyOf, AllOf))
            and isinstance(e.arg, ListComp)
            # multi-stage comps would need nested loops; leave them alone
            and len(e.arg.targets) == 1
            and (self.sizes is None
                 or static_trip_count(e.arg.iterables[0], self.sizes) is None)
        )

    def _visit_expr(self, e: Expr, ctx: Any) -> Expr:
        if self._fusable(e):
            assert isinstance(e, (AnyOf, AllOf)) and isinstance(e.arg, ListComp)
            return self._fuse(e, e.arg, ctx)
        rebuilt = super()._visit_expr(e, ctx)
        fresh = lambda: self.gensym.fresh('t')
        return name_forced(e, rebuilt, ctx.force, ctx.stmts, fresh)

    def _fuse(self, e: AnyOf | AllOf, comp: ListComp, ctx: _Ctx) -> Expr:
        """Emit the seed + loop into *ctx* and return ``Var(acc)``."""
        is_any = isinstance(e, AnyOf)
        acc = self.gensym.fresh('acc')
        elt = self.gensym.fresh('b')

        # nothing inside is fused: a comprehension's iterable and element are
        # sealed
        iterable = self._visit_expr(comp.iterables[0], ctx)
        target = self._visit_binding(comp.targets[0], ctx)
        elt_expr = self._visit_expr(comp.elt, ctx)

        op = Or if is_any else And
        combine = op([Var(acc, e.loc), Var(elt, e.loc)], e.loc)
        body = StmtBlock([
            # binding `b` preserves the unfused evaluation count -- see the
            # module docstring; folding `elt` inline would short-circuit it
            Assign(elt, None, elt_expr, e.loc),
            Assign(acc, None, combine, e.loc),
        ])

        ctx.stmts.append(Assign(acc, None, BoolVal(not is_any, e.loc), e.loc))
        ctx.stmts.append(ForStmt(target, iterable, body, e.loc))
        return Var(acc, e.loc)


class ReduceFusion:
    """Fuse ``any`` / ``all`` over a list comprehension into a single loop,
    eliminating the intermediate ``list[bool]``.  See the module docstring
    for the rewrite shape and why the element is bound to a temp."""

    @staticmethod
    def apply(func: FuncDef, *, sized: bool = True) -> FuncDef:
        """Apply the transformation to a :class:`FuncDef`.  The input is not
        mutated.

        With *sized* false, a comprehension whose length is statically proven
        is left alone: a backend holding it in a fixed-size array pays more
        for the loop than for the list."""
        if not isinstance(func, FuncDef):
            raise TypeError(f"expected a 'FuncDef', got `{func}`")
        def_use = DefineUse.analyze(func)
        out = _ReduceFusionInstance(func, def_use, sized).apply()
        out = reuse(func, out)
        SyntaxCheck.check(out, ignore_unknown=True)
        return out
