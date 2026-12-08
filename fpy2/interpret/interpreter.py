"""
Defines the abstract base class for FPy interpreters.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from ..ast.fpyast import (
    AnyTypeAnn,
    Argument,
    Expr,
    FuncDef,
    FuncMeta,
    NamedId,
    ReturnStmt,
    StmtBlock,
)
from ..env import ForeignEnv
from ..fpc_context import FPCoreContext
from ..function import Function, set_default_function_call
from ..number import FP64, Context


class Interpreter(ABC):
    """Abstract base class for FPy interpreters."""

    ctx: Context | None = None
    """optionaly overriding context"""

    def __init__(self, ctx: Context | None = None) -> None:
        self.ctx = ctx

    @abstractmethod
    def eval(
        self, func: Function, args: Sequence[Any], ctx: Context | None = None,
        *, convert: bool = True,
    ) -> Any:
        """
        Evaluates a function `func` on arguments `args` under
        a rounding context `ctx`. If `ctx` is None, the rounding
        context is the native Python floating-point context.

        `convert` applies the Python-boundary conversions that normalise
        argument and result representations. Pass `False` when calling one FPy
        function from another: those conversions rebuild lists and tuples,
        which would break the object identity FPy's list sharing relies on.
        """
        ...

    @abstractmethod
    def eval_expr(self, expr: Expr, env: dict[NamedId, Any], ctx: Context) -> Any:
        """
        Evaluates an expression `expr` under an environment `env` and
        rounding context `ctx`. Unlike `eval`, this method requires and
        explicit rounding context.
        """
        ...

    def _func_ctx(self, func: FuncDef, ctx: Context | None = None) -> Context:
        """
        Computes the context to use during evaluation.

        If `func` specifies a context, it will be used.
        Otherwise, the provided context `ctx` will be used.
        """
        match func.ctx:
            case None:
                return FP64 if ctx is None else ctx
            case Context():
                return func.ctx
            case FPCoreContext():
                return func.ctx.to_context()
            case _:
                raise RuntimeError('unreachable', func.ctx)

def expr_to_func(expr: Expr, names: Sequence[NamedId]) -> FuncDef:
    """A function of *names* returning *expr*."""
    loc = expr.loc
    args = [Argument(name, AnyTypeAnn(loc), loc) for name in names]
    body = StmtBlock([ReturnStmt(expr, loc)])
    meta = FuncMeta(set(), None, None, None, {}, ForeignEnv.default())
    return FuncDef(name='<expr>', args=args, body=body, meta=meta, loc=loc)

###########################################################
# Default interpreter

_default_interpreter: Interpreter | None = None

def get_default_interpreter() -> Interpreter:
    """Get the default FPy interpreter."""
    if _default_interpreter is None:
        raise RuntimeError('no default interpreter available')
    return _default_interpreter

def set_default_interpreter(rt: Interpreter) -> None:
    """Sets the default FPy interpreter"""
    global _default_interpreter
    if not isinstance(rt, Interpreter):
        raise TypeError(f'expected \'Interpreter\', got {rt}')
    _default_interpreter = rt

###########################################################
# Default function call

def _default_function_call(fn: Function, *args: Any, ctx: Context | None = None) -> Any:
    """Default function call."""
    if fn.runtime is None:
        rt = get_default_interpreter()
    else:
        rt = fn.runtime
    return rt.eval(fn, args, ctx)


set_default_function_call(_default_function_call)
