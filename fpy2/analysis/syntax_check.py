"""Syntax checking for the FPy AST."""

from dataclasses import dataclass
from typing import Self

from ..ast.fpyast import *
from ..ast.visitor import Visitor
from .memo import memoized


class FPySyntaxError(Exception):
    """Syntax error for FPy programs."""


class _Env:
    """Bound variables in the current scope.

    The ``terminated`` flag marks an env produced by a control-flow
    path that returns (or otherwise can't reach the surrounding
    merge point).  Terminated envs are *absorbing* in :meth:`merge`
    — merging with a terminated env yields the other env unchanged,
    because the terminated path contributes no constraints to "what
    must be defined" downstream.
    """
    env: dict[NamedId, bool]
    terminated: bool

    def __init__(
        self,
        env: dict[NamedId, bool] | None = None,
        *,
        terminated: bool = False,
    ) -> None:
        if env is None:
            self.env = {}
        else:
            self.env = env.copy()
        self.terminated = terminated

    def __contains__(self, key: NamedId) -> bool:
        return key in self.env

    def __getitem__(self, key: NamedId) -> bool:
        return self.env[key]

    def extend(self, var: NamedId) -> '_Env':
        copy = _Env(self.env, terminated=self.terminated)
        copy.env[var] = True
        return copy

    def remove(self, vars: set[NamedId]) -> '_Env':
        copy = _Env(self.env, terminated=self.terminated)
        for var in vars:
            copy.env.pop(var, None)
        return copy

    def merge(self, other: Self) -> '_Env':
        # Terminated paths don't reach the merge point.  If one
        # side terminates, the other is the only path; if both
        # terminate, the merge point itself is unreachable.
        if self.terminated and other.terminated:
            return _Env(terminated=True)
        if self.terminated:
            return _Env(other.env)
        if other.terminated:
            return _Env(self.env)
        copy = _Env()
        for key in self.env.keys() | other.env.keys():
            copy.env[key] = self.env.get(key, False) and other.env.get(key, False)
        return copy


@dataclass
class SyntaxCheckAnalysis:
    """Result of :meth:`SyntaxCheck.check`."""

    free_vars: set[NamedId]
    """The free variables given that the function references."""
    func: FuncDef
    """the function checked"""


@dataclass
class _Ctx:
    """Visitor context while syntax checking"""

    env: _Env
    """mapping from variable to whether the variable is bound on all paths"""

    within_call: bool
    """are we checking the function part of a call?"""

    @staticmethod
    def default() -> '_Ctx':
        return _Ctx(_Env(), False)


class SyntaxCheckInstance(Visitor):
    """Single-use instance of syntax checking"""
    func: FuncDef
    free_vars: set[NamedId]
    ignore_unknown: bool
    allow_wildcard: bool
    free_var_args: set[NamedId]

    def __init__(
        self,
        func: FuncDef,
        free_vars: set[NamedId],
        ignore_unknown: bool,
        allow_wildcard: bool
    ) -> None:
        self.func = func
        self.free_vars = free_vars
        self.ignore_unknown = ignore_unknown
        self.allow_wildcard = allow_wildcard
        self.free_var_args = set()

    def analyze(self) -> set[NamedId]:
        self._visit_function(self.func, _Ctx.default())
        return self.free_var_args

    def _mark_use(
        self,
        name: NamedId,
        env: _Env,
        *,
        ignore_missing: bool = False
    ) -> None:
        if not ignore_missing:
            if name not in env:
                raise FPySyntaxError(f'unbound variable `{name}`')
            if not env[name]:
                raise FPySyntaxError(f'variable `{name}` not defined along all paths')
        # A reference counts as a free-variable use purely by name membership,
        # with no check that a local rebinding shadows the free var at this
        # point.  That is exact for the decorator flow (a rebound name is a
        # Python local, so it never enters `free_vars`); for a hand-built
        # `free_vars` (transforms) it is a safe over-approximation.
        if name in self.free_vars:
            self.free_var_args.add(name)

    def _visit_var(self, e: Var, ctx: _Ctx) -> None:
        env = ctx.env
        match e.name:
            case NamedId():
                self._mark_use(e.name, env)
            case UnderscoreId():
                if not self.allow_wildcard:
                    raise FPySyntaxError('wildcard `_` not allowed in this context')
            case _:
                raise FPySyntaxError(f'expected a NamedId, got {e.name}')

    def _visit_bool(self, e: BoolVal, ctx: _Ctx) -> None:
        pass

    def _visit_foreign(self, e: ForeignVal, ctx: _Ctx) -> None:
        pass

    def _visit_decnum(self, e: Decnum, ctx: _Ctx) -> None:
        pass

    @staticmethod
    def _check_op_nameable(
        e: Hexnum | Rational | Digits | NullaryOp | NamedUnaryOp | NamedBinaryOp | NamedTernaryOp | NamedNaryOp
    ) -> None:
        """A synthesized operator (`func is None`) must have a canonical
        name, or the pretty-printer cannot render it."""
        if e.func is None and type(e) not in CANONICAL_OP_NAMES:
            raise FPySyntaxError(
                f'operator `{type(e).__name__}` has no surface reference '
                f'and no entry in CANONICAL_OP_NAMES'
            )

    def _visit_hexnum(self, e: Hexnum, ctx: _Ctx) -> None:
        self._check_op_nameable(e)

    def _visit_integer(self, e: Integer, ctx: _Ctx) -> None:
        pass

    def _visit_rational(self, e: Rational, ctx: _Ctx) -> None:
        self._check_op_nameable(e)

    def _visit_digits(self, e: Digits, ctx: _Ctx) -> None:
        self._check_op_nameable(e)

    def _visit_nullaryop(self, e: NullaryOp, ctx: _Ctx) -> None:
        self._check_op_nameable(e)

    def _visit_unaryop(self, e: UnaryOp, ctx: _Ctx) -> None:
        if isinstance(e, NamedUnaryOp):
            self._check_op_nameable(e)
        self._visit_expr(e.arg, ctx)

    def _visit_binaryop(self, e: BinaryOp, ctx: _Ctx) -> None:
        if isinstance(e, NamedBinaryOp):
            self._check_op_nameable(e)
        self._visit_expr(e.first, ctx)
        self._visit_expr(e.second, ctx)

    def _visit_ternaryop(self, e: TernaryOp, ctx: _Ctx) -> None:
        if isinstance(e, NamedTernaryOp):
            self._check_op_nameable(e)
        self._visit_expr(e.first, ctx)
        self._visit_expr(e.second, ctx)
        self._visit_expr(e.third, ctx)

    def _visit_naryop(self, e: NaryOp, ctx: _Ctx) -> None:
        if isinstance(e, NamedNaryOp):
            self._check_op_nameable(e)
        for c in e.args:
            self._visit_expr(c, ctx)

    def _visit_compare(self, e: Compare, ctx: _Ctx) -> None:
        for c in e.args:
            self._visit_expr(c, ctx)

    def _visit_call(self, e: Call, ctx: _Ctx) -> None:
        match e.func:
            case Var():
                self._mark_use(e.func.name, ctx.env, ignore_missing=self.ignore_unknown)
            case Attribute():
                self._visit_attribute(e.func, _Ctx(ctx.env, True))
            case _:
                raise RuntimeError('unreachable', e.func)
        for arg in e.args:
            self._visit_expr(arg, ctx)
        for _, arg in e.kwargs:
            self._visit_expr(arg, ctx)

    def _visit_tuple_expr(self, e: TupleExpr, ctx: _Ctx) -> None:
        for c in e.elts:
            self._visit_expr(c, ctx)

    def _visit_list_expr(self, e: ListExpr, ctx: _Ctx) -> None:
        for c in e.elts:
            self._visit_expr(c, ctx)

    def _visit_list_comp(self, e: ListComp, ctx: _Ctx) -> None:
        for target, iterable in zip(e.targets, e.iterables):
            self._visit_expr(iterable, ctx)
            env = self._visit_binding(target, ctx.env, fresh=True)
            ctx = _Ctx(env, ctx.within_call)
        self._visit_expr(e.elt, _Ctx(env, ctx.within_call))

    def _visit_list_ref(self, e: ListRef, ctx: _Ctx) -> None:
        self._visit_expr(e.value, ctx)
        self._visit_expr(e.index, ctx)

    def _visit_list_slice(self, e: ListSlice, ctx: _Ctx) -> None:
        self._visit_expr(e.value, ctx)
        if e.start is not None:
            self._visit_expr(e.start, ctx)
        if e.stop is not None:
            self._visit_expr(e.stop, ctx)

    def _visit_if_expr(self, e: IfExpr, ctx: _Ctx) -> None:
        self._visit_expr(e.cond, ctx)
        self._visit_expr(e.ift, ctx)
        self._visit_expr(e.iff, ctx)

    def _visit_attribute(self, e: Attribute, ctx: _Ctx) -> None:
        if ctx.within_call and not isinstance(e.value, Var | Attribute):
            raise FPySyntaxError('attribute base in function position must be either a variable or another attribute')
        self._visit_expr(e.value, ctx)

    def _visit_binding(
        self,
        binding: Id | TupleBinding,
        env: _Env,
        bound: set[NamedId] | None = None,
        *,
        fresh: bool = False
    ) -> _Env:
        # `bound` accumulates the names of this binding alone: a name may
        # shadow an outer definition (unless `fresh`), but never repeat
        # within the same binding.
        if bound is None:
            bound = set()
        match binding:
            case NamedId():
                if binding in bound:
                    raise FPySyntaxError(f'duplicate identifier `{binding}` in binding')
                # a name bound on only some paths (an earlier loop's temp,
                # one `if` arm) cannot be read here, so it is not a definition
                # this target could shadow
                if fresh and binding in env and env[binding]:
                    raise FPySyntaxError(
                        f'iteration variable `{binding}` shadows an existing definition'
                    )
                bound.add(binding)
                env = env.extend(binding)
            case UnderscoreId():
                pass
            case TupleBinding():
                for elt in binding.elts:
                    env = self._visit_binding(elt, env, bound, fresh=fresh)
            case _:
                raise RuntimeError('unreachable', binding)
        return env

    def _visit_assign(self, stmt: Assign, ctx: _Ctx) -> _Env:
        env = ctx.env
        self._visit_expr(stmt.expr, ctx)
        return self._visit_binding(stmt.target, env)

    def _visit_indexed_assign(self, stmt: IndexedAssign, ctx: _Ctx) -> _Env:
        env = ctx.env
        self._mark_use(stmt.var, env)
        for s in stmt.indices:
            self._visit_expr(s, ctx)
        self._visit_expr(stmt.expr, ctx)
        return env

    def _visit_if1(self, stmt: If1Stmt, ctx: _Ctx) -> _Env:
        env = ctx.env
        self._visit_expr(stmt.cond, ctx)
        ift_env = self._visit_block(stmt.body, ctx)
        return env.merge(ift_env)

    def _visit_if(self, stmt: IfStmt, ctx: _Ctx) -> _Env:
        self._visit_expr(stmt.cond, ctx)
        ift_env = self._visit_block(stmt.ift, ctx)
        iff_env = self._visit_block(stmt.iff, ctx)
        return ift_env.merge(iff_env)

    def _visit_while(self, stmt: WhileStmt, ctx: _Ctx) -> _Env:
        env = ctx.env
        body_env = self._visit_block(stmt.body, ctx)
        env = env.merge(body_env)
        self._visit_expr(stmt.cond, _Ctx(env, False))
        return env

    def _visit_for(self, stmt: ForStmt, ctx: _Ctx) -> _Env:
        env = ctx.env
        self._visit_expr(stmt.iterable, ctx)
        body_env = self._visit_block(
            stmt.body,
            _Ctx(self._visit_binding(stmt.target, env, fresh=True), False)
        )
        # the target is scoped to the loop: it neither shadows an outer
        # definition (`fresh`) nor escapes past the loop
        return env.merge(body_env).remove(stmt.target.names())

    def _visit_context(self, stmt: ContextStmt, ctx: _Ctx) -> _Env:
        env = ctx.env
        self._visit_expr(stmt.ctx, ctx)
        if isinstance(stmt.target, NamedId):
            env = env.extend(stmt.target)
        body_env = self._visit_block(stmt.body, _Ctx(env, False))
        return body_env # no merge

    def _visit_assert(self, stmt: AssertStmt, ctx: _Ctx) -> _Env:
        env = ctx.env
        self._visit_expr(stmt.test, ctx)
        if stmt.msg is not None:
            self._visit_expr(stmt.msg, ctx)
        return env

    def _visit_effect(self, stmt: EffectStmt, ctx: _Ctx) -> _Env:
        env = ctx.env
        self._visit_expr(stmt.expr, ctx)
        return env

    def _visit_return(self, stmt: ReturnStmt, ctx: _Ctx) -> _Env:
        self._visit_expr(stmt.expr, ctx)
        # The control-flow path doesn't continue past a return —
        # mark the resulting env terminated so sibling-branch
        # merges drop it cleanly (see :meth:`_Env.merge`).
        return _Env(terminated=True)

    def _visit_pass(self, stmt: PassStmt, ctx: _Ctx) -> _Env:
        return ctx.env

    def _visit_block(self, block: StmtBlock, ctx: _Ctx) -> _Env:
        env = ctx.env
        for stmt in block.stmts:
            env = self._visit_statement(stmt, _Ctx(env, False))
        return env

    def _visit_function(self, func: FuncDef, ctx: _Ctx) -> _Env:
        env = ctx.env
        for var in self.free_vars:
            env = env.extend(var)
        for arg in func.args:
            if isinstance(arg.name, NamedId):
                env = env.extend(arg.name)
        return self._visit_block(func.body, _Ctx(env, False))

    # override to get typing hint
    def _visit_statement(self, stmt: Stmt, ctx: _Ctx) -> _Env:
        return super()._visit_statement(stmt, ctx)

    # override to get typing hint
    def _visit_expr(self, e: Expr, ctx: _Ctx) -> None:
        return super()._visit_expr(e, ctx)


class SyntaxCheck:
    """
    Syntax checker for the FPy AST.

    Basic syntax check to eliminate malformed FPy programs
    that the parser can't detect.

    Rules enforced:

    Variables:

    - any variables must be defined before it is used;
    - a single binding must not bind the same name twice,
      e.g., `x, x = e` is invalid;
    - a `for` loop or list comprehension target must introduce fresh
      names and is scoped to its loop: it may neither shadow a
      definition already in scope nor be referenced after the loop;

    If statements:

    - any variable must be defined along both branches when
      used after the `if` statement

    Function calls:

    - the function part of a call must be either a variable
      or an attribute access (e.g., `obj.method`)
    """

    @staticmethod
    def check(
        func: FuncDef,
        *,
        free_vars: set[NamedId] | None = None,
        ignore_unknown: bool = True,
        allow_wildcard: bool = False
    ) -> SyntaxCheckAnalysis:
        """
        Analyzes the function for syntax errors, collecting the subset of
        `free_vars` it references.
        """

        if not isinstance(func, FuncDef):
            raise TypeError(f'expected a Function, got {func}')

        def compute(names: set[NamedId]) -> SyntaxCheckAnalysis:
            inst = SyntaxCheckInstance(func, names, ignore_unknown, allow_wildcard)
            return SyntaxCheckAnalysis(inst.analyze(), func)

        if free_vars is not None:
            # the decorator establishes the set before `env` is attached
            return compute(free_vars)

        # Validating an assembled function (how transforms call `check`): its
        # `free_vars` and `env` must agree.  Catches a transform that desynced
        # the two (e.g. renamed a free var without updating `env`) here rather
        # than as an opaque failure downstream.
        names = set(func.free_vars)
        missing = sorted(str(v) for v in names if str(v) not in func.env)
        if missing:
            raise FPySyntaxError(
                f'free variables {missing} have no value in the function '
                f'environment; `free_vars` and `env` are out of sync'
            )
        return memoized(
            func, SyntaxCheckAnalysis, (ignore_unknown, allow_wildcard), lambda: compute(names)
        )
