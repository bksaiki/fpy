"""
Pure function analysis.
"""

from dataclasses import dataclass

from ..ast import *
from ..function import Function
from ..number import Context
from ..primitive import Primitive
from .alias import Alias, AliasAnalysis
from .call_graph import CallGraph
from .define_use import DefineUse, DefineUseAnalysis
from .memo import memoized
from .type_infer import TypeInferError


@dataclass
class PurityAnalysis:
    """Result of :meth:`Purity.analyze` and :meth:`Purity.analyze_expr`."""

    pure: bool
    """Is it free of side effects?"""
    ast: FuncDef | Expr
    """the function or expression analyzed"""
    def_use: DefineUseAnalysis
    """the def-use analysis it was computed from"""


class _ImpureError(Exception):
    """
    Exception raised when an impure exception is detected.
    """


class _Purity(DefaultVisitor):
    """
    Purity analysis visitor.
    """

    ast: FuncDef | Expr
    def_use: DefineUseAnalysis
    alias: AliasAnalysis | None
    """Computed on the first list write: most functions have none."""

    def __init__(self, ast: FuncDef | Expr, def_use: DefineUseAnalysis) -> None:
        self.ast = ast
        self.def_use = def_use
        self.alias = None

    def apply(self) -> bool:
        try:
            match self.ast:
                case FuncDef():
                    self._visit_function(self.ast, None)
                case Expr():
                    self._visit_expr(self.ast, None)
                case _:
                    raise RuntimeError(f'Unexpected AST node `{self.ast}`')
        except _ImpureError:
            return False
        return True

    def _visit_call(self, e: Call, ctx: None) -> None:
        super()._visit_call(e, ctx)
        match e.fn:
            case None:
                # unknown function -> impure by default
                raise _ImpureError(f'Impure: Unknown function call {e}')
            case Function():
                # user-defined function -> recursively check purity
                if not Purity.analyze(e.fn.ast).pure:
                    raise _ImpureError(f'Impure: Call to impure function {e.fn.name}')
            case Primitive():
                # primitive function -> impure unless declared pure
                if not e.fn.pure:
                    raise _ImpureError(f'Impure: call to impure primitive {e.fn.name}')
            case type() if issubclass(e.fn, Context):
                # context constructor -> assume pure
                pass
            case _:
                # any other foreign callable (e.g. `print`) -> impure by default
                raise _ImpureError(f'Impure: call to foreign function {e}')

    def _visit_indexed_assign(self, stmt: IndexedAssign, ctx: None) -> None:
        """A list write is pure only where every list it may write was allocated
        in this call: a list with no allocation site (a free variable's) or a
        parameter's is visible to the caller."""
        super()._visit_indexed_assign(stmt, ctx)
        assert isinstance(self.ast, FuncDef), 'a statement outside a function'
        if self.alias is None:
            try:
                self.alias = Alias.analyze(self.ast, def_use=self.def_use)
            except TypeInferError as exc:
                raise _ImpureError(f'Impure: untyped list write {stmt}') from exc
        region = self.alias.region_of(self.def_use.find_def_from_use(stmt))
        sites = [] if region is None else [
            s for r in self.alias.within(region) for s in self.alias.sites_at(r)
        ]
        if not sites or any(s.kind == 'param' for s in sites):
            raise _ImpureError(f'Impure: writes a list the caller can see: {stmt}')


class Purity:
    """
    Pure function analysis.

    A function is considered pure if it has no side effects.
    """

    @staticmethod
    def analyze(func: FuncDef, def_use: DefineUseAnalysis | None = None) -> PurityAnalysis:
        """Analyze whether the given function is pure."""
        if not isinstance(func, FuncDef):
            raise TypeError(f'Expected `FuncDef`, got {type(func)} for {func}')
        # Guard against recursion: `_visit_call` recurses into callees,
        # which would loop forever on a cyclic call graph.  `CallGraph`
        # raises `CallGraphError` on any cycle reachable from `func`.
        CallGraph.analyze(func)

        def compute() -> PurityAnalysis:
            du = DefineUse.analyze(func) if def_use is None else def_use
            return PurityAnalysis(_Purity(func, du).apply(), func, du)

        return memoized(func, PurityAnalysis, (), compute)

    @staticmethod
    def analyze_expr(expr: Expr, def_use: DefineUseAnalysis) -> PurityAnalysis:
        """Analyze whether the given expression is pure."""
        if not isinstance(expr, Expr):
            raise TypeError(f'Expected `Expr`, got {type(expr)} for {expr}')
        return PurityAnalysis(_Purity(expr, def_use).apply(), expr, def_use)
