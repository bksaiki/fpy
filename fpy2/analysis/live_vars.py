"""Live variable analysis for the FPy AST."""

from dataclasses import dataclass

from ..ast import *
from .memo import memoized

_LiveSet = set[NamedId]


@dataclass
class LiveVarsAnalysis:
    """Result of :meth:`LiveVars.analyze`."""

    live: set[NamedId]
    """The variables live on entry; for a block, with nothing live after it."""

    live_at_join: dict[Stmt, frozenset[NamedId]]
    """The variables live at each join: after an `if`, and at a loop's head."""
    ast: FuncDef | StmtBlock | Expr
    """The program analyzed."""

class LiveVarsInstance(Visitor):
    """Single-use live variable analyzer"""

    ast: FuncDef | StmtBlock | Expr
    live_at_join: dict[Stmt, frozenset[NamedId]]
    """variables live at each join: after an `if`, and at a loop's head"""

    def __init__(self, ast: FuncDef | StmtBlock | Expr) -> None:
        super().__init__()
        self.ast = ast
        self.live_at_join = {}

    def analyze(self) -> _LiveSet:
        match self.ast:
            case FuncDef():
                return self._visit_function(self.ast, set())
            case StmtBlock():
                return self._visit_block(self.ast, set())
            case Expr():
                return self._visit_expr(self.ast, None)
            case _:
                raise RuntimeError(f'unreachable case: {self.ast}')

    def _visit_var(self, e: Var, ctx: None) -> _LiveSet:
        return { e.name }

    def _visit_bool(self, e: BoolVal, ctx: None) -> _LiveSet:
        return set()

    def _visit_foreign(self, e: ForeignVal, ctx: None) -> _LiveSet:
        return set()

    def _visit_decnum(self, e: Decnum, ctx: None) -> _LiveSet:
        return set()

    def _visit_hexnum(self, e: Hexnum, ctx: None) -> _LiveSet:
        return set()

    def _visit_integer(self, e: Integer, ctx: None) -> _LiveSet:
        return set()

    def _visit_rational(self, e: Rational, ctx: None) -> _LiveSet:
        return set()

    def _visit_digits(self, e: Digits, ctx: None) -> _LiveSet:
        return set()

    def _visit_nullaryop(self, e: NullaryOp, ctx: None) -> _LiveSet:
        return set()

    def _visit_unaryop(self, e: UnaryOp, ctx: None) -> _LiveSet:
        return self._visit_expr(e.arg, ctx)

    def _visit_binaryop(self, e: BinaryOp, ctx: None) -> _LiveSet:
        return self._visit_expr(e.first, ctx) | self._visit_expr(e.second, ctx)

    def _visit_ternaryop(self, e: TernaryOp, ctx: None) -> _LiveSet:
        live0 = self._visit_expr(e.first, ctx)
        live1 = self._visit_expr(e.second, ctx)
        live2 = self._visit_expr(e.third, ctx)
        return live0 | live1 | live2

    def _visit_naryop(self, e: NaryOp, ctx: None) -> _LiveSet:
        live: set[NamedId] = set()
        for arg in e.args:
            live |= self._visit_expr(arg, ctx)
        return live

    def _visit_call(self, e: Call, ctx: None) -> _LiveSet:
        live: set[NamedId] = set()
        for arg in e.args:
            live |= self._visit_expr(arg, ctx)
        for _, arg in e.kwargs:
            live |= self._visit_expr(arg, ctx)
        return live

    def _visit_compare(self, e: Compare, ctx: None) -> _LiveSet:
        live: set[NamedId] = set()
        for arg in e.args:
            live |= self._visit_expr(arg, ctx)
        return live

    def _visit_tuple_expr(self, e: TupleExpr, ctx: None) -> _LiveSet:
        live: set[NamedId] = set()
        for arg in e.elts:
            live |= self._visit_expr(arg, ctx)
        return live

    def _visit_list_expr(self, e: ListExpr, ctx: None) -> _LiveSet:
        live: set[NamedId] = set()
        for arg in e.elts:
            live |= self._visit_expr(arg, ctx)
        return live

    def _visit_list_comp(self, e: ListComp, ctx: None) -> _LiveSet:
        live = self._visit_expr(e.elt, ctx)
        for target, iterable in zip(reversed(e.targets), reversed(e.iterables)):
            live -= target.names()
            live |= self._visit_expr(iterable, ctx)
        return live

    def _visit_list_ref(self, e: ListRef, ctx: None) -> _LiveSet:
        live = self._visit_expr(e.value, ctx)
        live |= self._visit_expr(e.index, ctx)
        return live

    def _visit_list_slice(self, e: ListSlice, ctx: None) -> _LiveSet:
        live = self._visit_expr(e.value, ctx)
        if e.start is not None:
            live |= self._visit_expr(e.start, ctx)
        if e.stop is not None:
            live |= self._visit_expr(e.stop, ctx)
        return live

    def _visit_if_expr(self, e: IfExpr, ctx: None) -> _LiveSet:
        cond_live = self._visit_expr(e.cond, ctx)
        ift_live = self._visit_expr(e.ift, ctx)
        iff_live = self._visit_expr(e.iff, ctx)
        return cond_live | ift_live | iff_live

    def _visit_attribute(self, e: Attribute, ctx: None) -> _LiveSet:
        return self._visit_expr(e.value, ctx)

    def _visit_assign(self, stmt: Assign, live: _LiveSet) -> _LiveSet:
        live = set(live)
        live -= stmt.target.names()
        live |= self._visit_expr(stmt.expr, None)
        return live

    def _visit_indexed_assign(self, stmt: IndexedAssign, live: _LiveSet) -> _LiveSet:
        live = set(live)
        live |= self._visit_expr(stmt.expr, None)
        for s in stmt.indices:
            live |= self._visit_expr(s, None)
        live.add(stmt.var)
        return live

    def _visit_if1(self, stmt: If1Stmt, live: _LiveSet) -> _LiveSet:
        self.live_at_join[stmt] = frozenset(live)
        live = set(live)
        live |= self._visit_block(stmt.body, live)
        live |= self._visit_expr(stmt.cond, None)
        return live

    def _visit_if(self, stmt: IfStmt, live: _LiveSet) -> _LiveSet:
        self.live_at_join[stmt] = frozenset(live)
        live = set(live)
        ift_live = self._visit_block(stmt.ift, live)
        iff_live = self._visit_block(stmt.iff, live)
        cond_live = self._visit_expr(stmt.cond, None)
        return (ift_live | iff_live) | cond_live

    # A loop's head is iterated to a fixpoint, as the body's end reaches it: a
    # set inside the body then includes what the next iteration reads.

    def _visit_while(self, stmt: WhileStmt, live: _LiveSet) -> _LiveSet:
        head = live | self._visit_expr(stmt.cond, None)
        while True:
            new = head | self._visit_block(stmt.body, head)
            if new == head:
                break
            head = new
        self.live_at_join[stmt] = frozenset(head)
        return head

    def _visit_for(self, stmt: ForStmt, live: _LiveSet) -> _LiveSet:
        head = set(live)
        while True:
            new = head | (self._visit_block(stmt.body, head) - stmt.target.names())
            if new == head:
                break
            head = new
        self.live_at_join[stmt] = frozenset(head)
        return (head - stmt.target.names()) | self._visit_expr(stmt.iterable, None)

    def _visit_context(self, stmt: ContextStmt, live: _LiveSet) -> _LiveSet:
        live = set(live)
        live = self._visit_block(stmt.body, live)
        live -= stmt.target.names()
        live |= self._visit_expr(stmt.ctx, None)
        return live

    def _visit_assert(self, stmt: AssertStmt, live: _LiveSet) -> _LiveSet:
        live = set(live)
        live |= self._visit_expr(stmt.test, None)
        if stmt.msg is not None:
            live |= self._visit_expr(stmt.msg, None)
        return live

    def _visit_effect(self, stmt: EffectStmt, live: _LiveSet) -> _LiveSet:
        return live | self._visit_expr(stmt.expr, None)

    def _visit_return(self, stmt: ReturnStmt, live: _LiveSet) -> _LiveSet:
        return self._visit_expr(stmt.expr, None)

    def _visit_pass(self, stmt: PassStmt, live: _LiveSet) -> _LiveSet:
        return live

    def _visit_block(self, block: StmtBlock, live: _LiveSet) -> _LiveSet:
        live = set(live)
        for stmt in reversed(block.stmts):
            live = self._visit_statement(stmt, live)
        return live

    def _visit_function(self, func: FuncDef, ctx: _LiveSet) -> _LiveSet:
        live =  self._visit_block(func.body, ctx)
        for arg in func.args:
            if isinstance(arg.name, NamedId):
                live -= { arg.name }
        return live

    # override for typing hint
    def _visit_expr(self, e: Expr, ctx: None) -> _LiveSet:
        return super()._visit_expr(e, ctx)

    # override for typing hint
    def _visit_statement(self, stmt: Stmt, ctx: _LiveSet) -> _LiveSet:
        return super()._visit_statement(stmt, ctx)


class LiveVars:
    """Live variable analysis for the FPy AST."""

    @staticmethod
    def analyze(ast: FuncDef | StmtBlock | Expr) -> LiveVarsAnalysis:
        """Live variables of *ast*."""
        if not isinstance(ast, FuncDef | StmtBlock | Expr):
            raise TypeError(f'expected a \'Function\', \'StmtBlock\' or \'Expr\', got {ast}')
        def compute() -> LiveVarsAnalysis:
            inst = LiveVarsInstance(ast)
            live = inst.analyze()
            return LiveVarsAnalysis(live, inst.live_at_join, ast)

        return memoized(ast, LiveVarsAnalysis, (), compute)
