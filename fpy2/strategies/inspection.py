"""
Scheduling language: inspection
"""

from ..analysis import (
    ContextUse,
    DefineUse,
    FormatInfer,
    PartialContext,
    ValueClass,
    ValueClassInfer,
)
from ..analysis.format_infer import FormatBound
from ..ast import ContextStmt, FuncDef
from ..function import Function
from ..number import REAL, Context
from ..transform import Cursor, ExprCursor, ExprPath, StmtPath
from ..transform.path import SubBlock, resolve_stmt


def _forward(func: Function, where: Cursor) -> ExprCursor:
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")
    if not isinstance(where, ExprCursor):
        raise TypeError(f"Expected an 'ExprCursor', got {where}")
    cursor = func.forward(where)
    assert isinstance(cursor, ExprCursor)
    return cursor


def context_at(func: Function, where: Cursor) -> Context | PartialContext | None:
    """
    The rounding context the expression at `where` evaluates under.

    Every expression has one, whether or not it rounds: the context of the
    innermost ``with`` around it, or the function's.  A ``with``'s own context
    expression evaluates under ``fp.REAL``.

    Parameters
    ----------
    func : Function
        The function to inspect; `where` is forwarded to it.
    where : Cursor
        The expression, as an :class:`fpy2.strategies.ExprCursor`.

    Returns
    -------
    Context | PartialContext | None
        The context; a :class:`fpy2.strategies.PartialContext` where its
        constructor has arguments known only at run time, such as
        ``fp.MPFixedContext(n)``; ``None`` where it is a variable, as in a
        function with no ``ctx`` or under ``with ctx:``.

    Raises
    ------
    TypeError
        If `where` is not an expression cursor.
    TransformReferenceError
        If `where` cannot be forwarded to `func`.
    """
    # the statement holding the expression, and the field it sits in
    path = _forward(func, where).path
    ast = func.ast
    while isinstance(path.parent, ExprPath):
        path = path.parent
    stmt_path: StmtPath = path.parent
    if path.field == 'ctx' and isinstance(resolve_stmt(ast, stmt_path), ContextStmt):
        return REAL

    # the innermost `with` whose body holds the statement
    target: FuncDef | ContextStmt = ast
    block = stmt_path.parent
    while isinstance(block, SubBlock):
        stmt = resolve_stmt(ast, block.parent)
        if isinstance(stmt, ContextStmt):
            target = stmt
            break
        block = block.parent.parent

    use = ContextUse.analyze(ast, def_use=DefineUse.analyze(ast))
    for scope in use.scopes:
        if scope.site is target:
            ctx = scope.ctx
            return ctx if isinstance(ctx, Context | PartialContext) else None
    raise RuntimeError(f'unreachable: no scope opened at {target}')


def format_at(
    func: Function, where: Cursor, *, digit_bounds: bool = False
) -> FormatBound:
    """
    The inferred format of the expression at `where`.

    An operation's format is its context's; ask about an operand with
    :meth:`fpy2.strategies.ExprCursor.children`.  Arguments carrying no context
    have no format to infer from, so run :func:`fpy2.strategies.monomorphize`
    first.

    The result is format inference's own bound: a :class:`fpy2.Format`; a
    ``SetFormat``, the finite set of values the expression can take; a
    ``TupleFormat`` or ``ListFormat`` for a tuple or list; a ``VarFormat``
    where the kind is unresolved; or ``None`` for a non-numeric expression.
    The forms beyond ``Format`` live in :mod:`fpy2.analysis.format_infer`.

    Parameters
    ----------
    func : Function
        The function to inspect; `where` is forwarded to it.
    where : Cursor
        The expression, as an :class:`fpy2.strategies.ExprCursor`.
    digit_bounds : bool
        Run digit-bound inference, which can tighten a format at many times
        the cost.  `False` by default.

    Returns
    -------
    FormatBound
        The expression's format.

    Raises
    ------
    TypeError
        If `where` is not an expression cursor.
    TransformReferenceError
        If `where` cannot be forwarded to `func`.
    """
    e = _forward(func, where).resolve()
    return FormatInfer.analyze(func.ast, use_digit_bounds=digit_bounds).by_expr.get(e)


def value_class_at(func: Function, where: Cursor) -> ValueClass | None:
    """
    Which of NaN, infinity, zero and finite non-zero the expression at
    `where` can evaluate to.

    Refined by the branches that dominate it: under ``if not fp.isnan(x)``,
    `x` is not NaN.

    Parameters
    ----------
    func : Function
        The function to inspect; `where` is forwarded to it.
    where : Cursor
        The expression, as an :class:`fpy2.strategies.ExprCursor`.

    Returns
    -------
    ValueClass | None
        The classes, as a :class:`fpy2.strategies.ValueClass` flag; ``None``
        for a non-real expression.

    Raises
    ------
    TypeError
        If `where` is not an expression cursor.
    TransformReferenceError
        If `where` cannot be forwarded to `func`.
    """
    e = _forward(func, where).resolve()
    return ValueClassInfer.analyze(func.ast).by_expr.get(e)
