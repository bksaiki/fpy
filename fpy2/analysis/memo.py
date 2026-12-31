"""
Memoized analyses.

An AST is immutable once built, so each :class:`FuncDef` holds its analysis
results, keyed by analysis and parameters, and frees them with it (a weak map
would not: every result refers to its function).  A function's free variables
are treated as frozen once it is analyzed; after rebinding one, rebuild the
function or use :func:`disabled`.
"""

from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import cast

from ..ast import Ast, FuncDef

__all__ = ['disabled', 'memoized', 'reuse', 'same_program']

_enabled: ContextVar[bool] = ContextVar('_enabled', default=True)


@contextmanager
def disabled() -> Generator[None]:
    """Run every analysis afresh within the block."""
    token = _enabled.set(False)
    try:
        yield
    finally:
        _enabled.reset(token)


def memoized[T](ast: Ast, kind: type[T], params: Hashable, compute: Callable[[], T]) -> T:
    """*compute*'s result for *ast*, reused for the same *kind* (the result
    class) and *params* (its settings).  Only a ``FuncDef`` holds results."""
    if not isinstance(ast, FuncDef) or not _enabled.get():
        return compute()
    table = ast._memo
    key = (kind, params)
    if key not in table:
        table[key] = compute()
    # every entry under `kind` is a `kind`
    return cast(T, table[key])


def same_program(a: FuncDef, b: FuncDef) -> bool:
    """Whether *a* and *b* are one program: structurally equal, metadata included."""
    return a is b or (a.is_equiv(b) and a.meta == b.meta)


def reuse(source: FuncDef, result: FuncDef) -> FuncDef:
    """*source* if a pass's *result* is the same program, so the results
    memoized for it still serve; else *result*."""
    return source if same_program(source, result) else result
