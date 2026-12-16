"""
Partial evaluation.

For each expression and SSA definition, records the statically-known
:data:`Value` (if any) under the active rounding context.  Consumed
by :class:`fpy2.transform.ConstFold` as the single source of truth
for "is this expression a known constant?"; also used by
:class:`fpy2.analysis.ArraySizeInfer`, :class:`fpy2.analysis.ContextUse`,
and :class:`fpy2.transform.LiftContext`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..ast.accessors import operands, rebuild
from ..ast.fpyast import *
from ..ast.visitor import DefaultVisitor
from ..fpc_context import FPCoreContext
from ..function import Function
from ..interpret import Interpreter, Value, get_default_interpreter
from ..interpret.interpreter import expr_to_func
from ..interpret.value import to_value, unwrap_foreign
from ..number import REAL
from .define_use import DefineUse, DefineUseAnalysis, Definition, DefSite
from .memo import memoized


class _TopType:
    """SCCP lattice top — internal sentinel for "def was analyzed; not
    a single foldable value".  Stored only in the analysis instance's
    ``by_def``; stripped from the public :class:`PartialEvalAnalysis`."""

    def __repr__(self) -> str:
        return '_TOP'


_TOP: _TopType = _TopType()

# Internal lattice value: a public :data:`Value`, BOT (absent from
# the map), or the ``_TOP`` sentinel.
type _Lattice = Value | _TopType


def base_env(func: FuncDef) -> dict[NamedId, object]:
    """The free-variable environment an expression of *func* needs to be
    evaluated through the interpreter."""
    return {d: func.env[str(d)] for d in func.free_vars}


def _params(n: int) -> list[Var]:
    """The parameters ``a0, ..., a{n-1}`` a fold's operands are bound to."""
    return [Var(NamedId(f'a{i}'), None) for i in range(n)]


class _Shape:
    """A fold's expression over :func:`_params`, equal to another by
    :meth:`Expr.is_equiv`."""

    __slots__ = ('arity', 'expr')

    expr: Expr
    arity: int

    def __init__(self, expr: Expr, arity: int) -> None:
        self.expr = expr
        self.arity = arity

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Shape) and self.expr.is_equiv(other.expr)

    def __hash__(self) -> int:
        return hash((type(self.expr), self.arity))


_FUNCS: dict[_Shape, Function] = {}
"""The function evaluating each shape; the interpreter compiles each once."""


@dataclass
class PartialEvalAnalysis:
    by_def: dict[Definition, Value]
    """the value of each definition that evaluates statically"""
    by_expr: dict[Expr, Value]
    """the value of each expression that evaluates statically"""
    func: FuncDef
    """the function analyzed"""
    def_use: DefineUseAnalysis
    """the def-use analysis it was computed from"""


class _PartialEvalInstance(DefaultVisitor):
    """
    Partial evaluation instance for a function.
    """

    func: FuncDef
    def_use: DefineUseAnalysis
    rt: Interpreter

    by_def: dict[Definition, _Lattice]
    by_expr: dict[Expr, Value]

    def __init__(
        self,
        func: FuncDef,
        def_use: DefineUseAnalysis,
    ) -> None:
        self.func = func
        self.def_use = def_use
        self.rt = get_default_interpreter()
        self.by_def = {}
        self.by_expr = {}

    def apply(self) -> PartialEvalAnalysis:
        self._visit_function(self.func, None)
        # Strip ``_TOP`` from the public view — consumers see only
        # foldable :data:`Value` entries.
        public_by_def: dict[Definition, Value] = {
            d: v for d, v in self.by_def.items() if not isinstance(v, _TopType)
        }
        return PartialEvalAnalysis(public_by_def, self.by_expr, self.func, self.def_use)

    def _is_value(self, e: Expr) -> bool:
        return e in self.by_expr

    def _visit_expr(self, e: Expr, ctx: Context | None) -> None:
        # Pop any stale entry from a previous pass (matters for the
        # loop fixpoint, which revisits the body — without this, a
        # foldable value from an early iteration sticks around after
        # the phi has promoted to ``_TOP``).
        self.by_expr.pop(e, None)
        super()._visit_expr(e, ctx)

    def _visit_var(self, e: Var, ctx: Context | None) -> None:
        d = self.def_use.find_def_from_use(e)
        if d in self.by_def:
            val = self.by_def[d]
            if not isinstance(val, _TopType):
                self.by_expr[e] = val

    def _meet(self, a: _Lattice, b: _Lattice) -> _Lattice:
        """SCCP meet: :data:`_TOP` is top; anything else is a :data:`Value`."""
        if a is _TOP or b is _TOP:
            return _TOP
        return a if a == b else _TOP

    def _merge_branch_phis(self, stmt: Stmt) -> None:
        """Merge phis after an ``if`` / ``if-else``: both branches are
        visited unconditionally, so absence from ``by_def`` means "we
        visited and couldn't fold" (i.e. ``_TOP``-equivalent) rather
        than "haven't seen yet"."""
        for phi in self.def_use.phis[stmt]:
            lhs = self.by_def.get(self.def_use.defs[phi.lhs], _TOP)
            rhs = self.by_def.get(self.def_use.defs[phi.rhs], _TOP)
            self.by_def[phi] = self._meet(lhs, rhs)

    def _visit_bool(self, e: BoolVal, ctx: Context | None) -> None:
        self.by_expr[e] = e.val

    def _visit_foreign(self, e: ForeignVal, ctx: Context | None) -> None:
        self.by_expr[e] = to_value(e.val)

    def _visit_decnum(self, e: Decnum, ctx: Context | None) -> None:
        # `as_real` (not `as_rational`) so a `-0.0` literal folds to a signed
        # zero rather than collapsing to `+0.0`.
        self.by_expr[e] = e.as_real()

    def _visit_integer(self, e: Integer, ctx: Context | None) -> None:
        self.by_expr[e] = e.as_rational()

    def _visit_hexnum(self, e: Hexnum, ctx: Context | None) -> None:
        self.by_expr[e] = e.as_real()

    def _visit_rational(self, e: Rational, ctx: Context | None) -> None:
        self.by_expr[e] = e.as_rational()

    def _visit_digits(self, e: Digits, ctx: Context | None) -> None:
        self.by_expr[e] = e.as_rational()

    def _try_eval(self, shape: Expr, vals: Sequence[object], ctx: Context) -> Value | None:
        """Evaluates *shape*, an expression over ``_params(len(vals))``, on
        *vals*; ``None`` on any exception (PE is best-effort)."""
        key = _Shape(shape, len(vals))
        fn = _FUNCS.get(key)
        if fn is None:
            names = [p.name for p in _params(len(vals))]
            fn = Function(expr_to_func(shape, names))
            _FUNCS[key] = fn
        try:
            return to_value(self.rt.eval(fn, vals, ctx))
        except Exception:  # noqa: BLE001 -- partial eval is best-effort
            return None

    def _record(self, e: Expr, val: Value | None) -> None:
        if val is not None:
            self.by_expr[e] = val

    def _visit_nullaryop(self, e: NullaryOp, ctx: Context | None) -> None:
        if ctx is not None:
            self._record(e, self._try_eval(e, [], ctx))

    def _fold_op(self, e: UnaryOp | BinaryOp | TernaryOp | NaryOp, ctx: Context | None) -> None:
        """Visits the operation *e*, folding it where every operand is a value."""
        args = operands(e)
        for arg in args:
            self._visit_expr(arg, ctx)
        if ctx is not None and args and all(self._is_value(arg) for arg in args):
            vals = [self.by_expr[arg] for arg in args]
            self._record(e, self._try_eval(rebuild(e, _params(len(vals))), vals, ctx))

    def _visit_unaryop(self, e: UnaryOp, ctx: Context | None) -> None:
        self._fold_op(e, ctx)

    def _visit_binaryop(self, e: BinaryOp, ctx: Context | None) -> None:
        self._fold_op(e, ctx)

    def _visit_ternaryop(self, e: TernaryOp, ctx: Context | None) -> None:
        self._fold_op(e, ctx)

    def _visit_naryop(self, e: NaryOp, ctx: Context | None) -> None:
        if isinstance(e, Empty):
            # ``empty()`` constructs uninitialized values
            for arg in e.args:
                self._visit_expr(arg, ctx)
        else:
            self._fold_op(e, ctx)

    def _visit_compare(self, e: Compare, ctx: Context | None) -> None:
        for arg in e.args:
            self._visit_expr(arg, ctx)
        if ctx is not None and all(self._is_value(arg) for arg in e.args):
            vals = [self.by_expr[arg] for arg in e.args]
            shape = Compare(e.ops, _params(len(vals)), e.loc)
            self._record(e, self._try_eval(shape, vals, ctx))

    def _visit_call(self, e: Call, ctx: Context | None) -> None:
        super()._visit_call(e, ctx)
        if (
            ctx is not None
            and isinstance(e.fn, type)
            and issubclass(e.fn, Context)
            and all(self._is_value(arg) for arg in e.args)
            and all(self._is_value(v) for _, v in e.kwargs)
        ):
            # the callee is `a0`, bound to its class
            exprs = [*e.args, *(v for _, v in e.kwargs)]
            vals = [e.fn, *(self.by_expr[x] for x in exprs)]
            fn, *ps = _params(len(vals))
            kwargs = [(k, p) for (k, _), p in zip(e.kwargs, ps[len(e.args):])]
            shape = Call(fn, e.fn, ps[:len(e.args)], kwargs, e.loc)
            self._record(e, self._try_eval(shape, vals, ctx))

    def _visit_tuple_expr(self, e: TupleExpr, ctx: Context | None) -> None:
        for elt in e.elts:
            self._visit_expr(elt, ctx)
        if all(self._is_value(elt) for elt in e.elts):
            self.by_expr[e] = tuple(self.by_expr[elt] for elt in e.elts)

    def _visit_list_expr(self, e: ListExpr, ctx: Context | None) -> None:
        for elt in e.elts:
            self._visit_expr(elt, ctx)
        if all(self._is_value(elt) for elt in e.elts):
            self.by_expr[e] = [self.by_expr[elt] for elt in e.elts]

    def _visit_list_ref(self, e: ListRef, ctx: Context | None) -> None:
        self._visit_expr(e.value, ctx)
        self._visit_expr(e.index, ctx)
        if (
            ctx is not None
            and self._is_value(e.value)
            and self._is_value(e.index)
        ):
            vals = [self.by_expr[e.value], self.by_expr[e.index]]
            v, i = _params(2)
            shape = ListRef(v, i, e.loc)
            self._record(e, self._try_eval(shape, vals, ctx))

    def _visit_list_slice(self, e: ListSlice, ctx: Context | None) -> None:
        # FPy slicing is stricter than Python's; route through the
        # interpreter rather than slicing natively.
        self._visit_expr(e.value, ctx)
        if e.start is not None:
            self._visit_expr(e.start, ctx)
        if e.stop is not None:
            self._visit_expr(e.stop, ctx)
        if (
            ctx is not None
            and self._is_value(e.value)
            and (e.start is None or self._is_value(e.start))
            and (e.stop is None or self._is_value(e.stop))
        ):
            vals = [self.by_expr[b] for b in (e.value, e.start, e.stop) if b is not None]
            ps = iter(_params(len(vals)))
            v = next(ps)
            s = None if e.start is None else next(ps)
            t = None if e.stop is None else next(ps)
            shape = ListSlice(v, s, t, e.loc)
            self._record(e, self._try_eval(shape, vals, ctx))

    def _visit_if_expr(self, e: IfExpr, ctx: Context | None) -> None:
        # When the condition is statically known, copy the chosen
        # branch's value — the unchosen branch need not be foldable.
        self._visit_expr(e.cond, ctx)
        self._visit_expr(e.ift, ctx)
        self._visit_expr(e.iff, ctx)
        if not self._is_value(e.cond):
            return
        cond_val = self.by_expr[e.cond]
        if not isinstance(cond_val, bool):
            return
        branch = e.ift if cond_val else e.iff
        if self._is_value(branch):
            self.by_expr[e] = self.by_expr[branch]

    def _visit_attribute(self, e: Attribute, ctx: Context | None) -> None:
        self._visit_expr(e.value, ctx)
        if self._is_value(e.value):
            # a missing attribute is not recorded — PE is best-effort
            val = unwrap_foreign(self.by_expr[e.value])
            if isinstance(val, dict):
                if e.attr in val:
                    self.by_expr[e] = to_value(val[e.attr])
            elif hasattr(val, e.attr):
                self.by_expr[e] = to_value(getattr(val, e.attr))

    def _visit_binding(self, site: DefSite, binding: Id | TupleBinding, val: Value) -> None:
        match binding:
            case Id():
                if isinstance(binding, NamedId):
                    d = self.def_use.find_def_from_site(binding, site)
                    self.by_def[d] = val
            case TupleBinding():
                assert isinstance(val, tuple)
                for elt, v in zip(binding.elts, val):
                    self._visit_binding(site, elt, v)
            case _:
                raise RuntimeError(f'unreachable: {binding}')

    def _visit_assign(self, stmt: Assign, ctx: Context | None) -> None:
        self._visit_expr(stmt.expr, ctx)
        if self._is_value(stmt.expr):
            self._visit_binding(stmt, stmt.target, self.by_expr[stmt.expr])
        else:
            # RHS isn't statically foldable — clear any stale by_def
            # entry for the target (matters for loop re-iteration).
            self._clear_binding(stmt, stmt.target)

    def _clear_binding(self, site: DefSite, binding: Id | TupleBinding) -> None:
        match binding:
            case NamedId():
                d = self.def_use.find_def_from_site(binding, site)
                self.by_def.pop(d, None)
            case UnderscoreId():
                pass
            case TupleBinding():
                for elt in binding.elts:
                    self._clear_binding(site, elt)
            case _:
                raise RuntimeError(f'unreachable: {binding}')

    def _visit_if1(self, stmt: If1Stmt, ctx: Context | None) -> None:
        self._visit_expr(stmt.cond, ctx)
        self._visit_block(stmt.body, ctx)
        self._merge_branch_phis(stmt)

    def _visit_if(self, stmt: IfStmt, ctx: Context | None) -> None:
        self._visit_expr(stmt.cond, ctx)
        self._visit_block(stmt.ift, ctx)
        self._visit_block(stmt.iff, ctx)
        self._merge_branch_phis(stmt)

    def _loop_fixpoint(self, stmt: Stmt, run_body: Callable[[], None]) -> None:
        """Drive a loop's header-phis to fixpoint.  Seed each phi from
        its lhs (pre-loop) value, then iterate ``run_body`` until phi
        bounds stop changing.

        Termination: the lattice has height 3 (``None`` → :data:`Value`
        → :data:`_TOP`) and :meth:`_meet` is monotone, so every phi
        transitions at most twice before stabilizing.
        """
        phis = self.def_use.phis.get(stmt, set())
        for phi in phis:
            lhs = self.by_def.get(self.def_use.defs[phi.lhs])
            if lhs is None:
                self.by_def.pop(phi, None)
            else:
                self.by_def[phi] = lhs
        while True:
            run_body()
            changed = False
            for phi in phis:
                lhs = self.by_def.get(self.def_use.defs[phi.lhs], _TOP)
                rhs = self.by_def.get(self.def_use.defs[phi.rhs], _TOP)
                new = self._meet(lhs, rhs)
                old = self.by_def.get(phi)
                if new != old:
                    self.by_def[phi] = new
                    changed = True
            if not changed:
                return

    def _visit_while(self, stmt: WhileStmt, ctx: Context | None) -> None:
        def body() -> None:
            # the condition reads the loop phis, so it is part of each pass
            self._visit_expr(stmt.cond, ctx)
            self._visit_block(stmt.body, ctx)

        self._loop_fixpoint(stmt, body)

    def _visit_for(self, stmt: ForStmt, ctx: Context | None) -> None:
        self._visit_expr(stmt.iterable, ctx)
        # The loop variable is fresh-bound per iteration; we don't
        # analyse it specially, just iterate the body so other phis
        # converge.
        self._loop_fixpoint(stmt, lambda: self._visit_block(stmt.body, ctx))

    def _visit_context(self, stmt: ContextStmt, ctx: Context | None) -> None:
        self._visit_expr(stmt.ctx, REAL)

        new_ctx: Context | None = None
        if self._is_value(stmt.ctx):
            val = self.by_expr[stmt.ctx]
            if isinstance(val, Context):
                new_ctx = val

        self._visit_block(stmt.body, new_ctx)

    def _visit_function(self, func: FuncDef, ctx: None) -> None:
        # extract overriding context
        match func.ctx:
            case None:
                fctx: Context | None = None
            case FPCoreContext():
                fctx = func.ctx.to_context()
            case Context():
                fctx = func.ctx
            case _:
                raise RuntimeError(f'unreachable: {func.ctx}')

        # bind foreign values
        for name in func.free_vars:
            # `free_vars ⊆ env` should always hold; fail loudly if a
            # transform desynced them rather than raising an opaque `KeyError`.
            if str(name) not in func.env:
                raise KeyError(f'free variable `{name}` missing from env')
            d = self.def_use.find_def_from_site(name, func)
            self.by_def[d] = to_value(func.env[str(name)])

        # visit statements
        self._visit_block(func.body, fctx)


class PartialEval:
    """Partial evaluation — records the statically-known
    :data:`Value` of each expression under the active rounding
    context.

    Coverage: literals, free-variable lookups, all operator kinds
    (nullary through n-ary, plus :class:`Compare`), context-constructor
    :class:`Call` s, :class:`Attribute` access, tuple / list literals,
    list indexing / slicing, and SSA definitions via ``Assign``.
    Operators that raise inside the interpreter (e.g. inexact
    :class:`Cast`, division by zero) are silently dropped: PE is
    best-effort and never crashes the analysis for a single edge case.

    A fold runs its operation through the default interpreter, with the
    operands as parameters, so every fold of one shape (``a0 ** a1``)
    shares one function, compiled once.
    """

    @staticmethod
    def apply(func: FuncDef, *, def_use: DefineUseAnalysis | None = None) -> PartialEvalAnalysis:
        """Run partial evaluation on *func* and return the
        :class:`PartialEvalAnalysis`.  Pass an existing ``def_use=`` to
        avoid recomputing the def-use analysis."""
        if not isinstance(func, FuncDef):
            raise TypeError(f'Expected `FuncDef`, got {type(func)} for {func}')
        def compute() -> PartialEvalAnalysis:
            du = DefineUse.analyze(func) if def_use is None else def_use
            return _PartialEvalInstance(func, du).apply()

        return memoized(func, PartialEvalAnalysis, (), compute)
