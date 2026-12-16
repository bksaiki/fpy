"""
Memoized analyses.

An AST is immutable once built, so an analysis result computed for a
:class:`FuncDef` stays valid for that object's lifetime.  Each ``FuncDef``
holds its results, keyed by analysis and parameters, and they are freed with
it.  The table lives on the ``FuncDef`` rather than in a weak map because
every result refers to its function, which would keep a weak key alive.
"""

from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import cast

from ..ast import Ast, FuncDef

__all__ = ['disabled', 'memoized']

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
    """*compute*'s result for *ast*, reused for the same *params*.

    *kind*, the result class, names the analysis; *params* are the settings
    its result depends on.  Only a ``FuncDef`` holds results; anything else is
    computed afresh.
    """
    if not isinstance(ast, FuncDef) or not _enabled.get():
        return compute()
    table = ast._memo
    key = (kind, params)
    if key not in table:
        table[key] = compute()
    # only this function writes the table, and it stores a `kind` under `kind`
    return cast(T, table[key])
