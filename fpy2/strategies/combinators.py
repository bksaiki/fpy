"""
Scheduling language: combinators
"""

from collections.abc import Callable, Iterable
from itertools import count
from typing import Concatenate

from ..analysis.memo import same_program
from ..function import Function
from ..transform import Cursor, TransformDeclined

type Strategy[**P] = Callable[Concatenate[Function, P], Function]
"""A strategy: a function to rewrite, then the strategy's own parameters."""


def attempt[**P](op: Strategy[P]) -> Strategy[P]:
    """
    `op`, or the function unchanged if `op` declines.

    Only :class:`fpy2.strategies.TransformDeclined` counts as declining.  A
    :class:`fpy2.strategies.TransformReferenceError` propagates: the schedule
    named no such place, which an integer `where` past the admitted sites also
    does.  Aim with a cursor to have a refusal caught.

    Parameters
    ----------
    op : Strategy
        The strategy to try.

    Returns
    -------
    Strategy
        A strategy with `op`'s parameters.
    """

    def run(func: Function, *args: P.args, **kwargs: P.kwargs) -> Function:
        try:
            return op(func, *args, **kwargs)
        except TransformDeclined:
            return func

    return run


def repeat[**P](op: Strategy[P], at_most: int | None = None) -> Strategy[P]:
    """
    `op` until the function stops changing or `op` declines.

    A pass that leaves the function structurally unchanged ends the loop:
    ``repeat(seq(simplify_if, simplify))`` simplifies to a fixed point.  The
    step runs on the whole function: a `where` would name a site the first
    pass consumes.

    Parameters
    ----------
    op : Strategy
        The strategy to repeat.
    at_most : int | None
        The most passes to run; ``None`` for no bound.  Bound a strategy
        that may never stop changing the function:
        :func:`fpy2.strategies.split_round` with a round-to-odd intermediate
        splits again on every pass.

    Returns
    -------
    Strategy
        A strategy with `op`'s parameters.

    Raises
    ------
    TypeError
        If the call passes a `where`.
    """

    def run(func: Function, *args: P.args, **kwargs: P.kwargs) -> Function:
        if kwargs.get('where') is not None:
            raise TypeError('repeat runs on the whole function; it takes no `where`')
        passes = count() if at_most is None else range(at_most)
        for _ in passes:
            try:
                out = op(func, *args, **kwargs)
            except TransformDeclined:
                return func
            if same_program(out.ast, func.ast):
                return func
            func = out
        return func

    return run


def predicate[**P](
    op: Strategy[P], pred: Callable[Concatenate[Function, P], bool]
) -> Strategy[P]:
    """
    `op` where `pred` holds, otherwise the function unchanged.

    `pred` receives the arguments `op` would, so under :func:`foreach` it sees
    each site's `where` and filters sites.

    Parameters
    ----------
    op : Strategy
        The strategy to guard.
    pred : Callable
        The condition, called with `op`'s arguments.

    Returns
    -------
    Strategy
        A strategy with `op`'s parameters.
    """

    def run(func: Function, *args: P.args, **kwargs: P.kwargs) -> Function:
        if pred(func, *args, **kwargs):
            return op(func, *args, **kwargs)
        return func

    return run


def foreach[**P](
    op: Strategy[P],
) -> Callable[Concatenate[Function, Iterable[Cursor], P], Function]:
    """
    `op` at each of a list of cursors, in order.

    Cursors are forwarded through each step, so a listing taken once, such as
    ``sites(op, func)``, aims every step.  A cursor inside a statement that an
    earlier step rewrote cannot be forwarded and raises
    :class:`fpy2.strategies.TransformReferenceError`; run
    :func:`fpy2.strategies.to_anf` first to put each operation in its own
    statement.

    Parameters
    ----------
    op : Strategy
        The strategy to apply; it must take `where`, which `foreach` passes.

    Returns
    -------
    Callable
        A strategy taking the function, the cursors, then `op`'s other
        parameters.

    Raises
    ------
    TypeError
        If the call passes `where`.
    """

    def run(
        func: Function, cursors: Iterable[Cursor], *args: P.args, **kwargs: P.kwargs
    ) -> Function:
        if 'where' in kwargs:
            raise TypeError('foreach passes `where` itself')
        for cursor in cursors:
            func = op(func, *args, where=cursor, **kwargs)  # type: ignore[arg-type]
        return func

    return run


def seq(*steps: Callable[[Function], Function]) -> Callable[[Function], Function]:
    """
    Each step in turn.

    Consecutive statements already sequence; `seq` makes a sequence one step
    for another combinator: ``attempt(seq(a, b))`` returns the function from
    before `a` if `b` declines.

    Parameters
    ----------
    *steps : Callable
        The steps, each taking and returning a function.

    Returns
    -------
    Callable
        A step running them in order.
    """

    def run(func: Function) -> Function:
        for step in steps:
            func = step(func)
        return func

    return run


def first(*steps: Callable[[Function], Function]) -> Callable[[Function], Function]:
    """
    The first step that does not decline.

    Parameters
    ----------
    *steps : Callable
        The steps, each taking and returning a function.

    Returns
    -------
    Callable
        A step running the first that succeeds.

    Raises
    ------
    TransformDeclined
        If every step declines, chained to the last refusal.
    """

    def run(func: Function) -> Function:
        last: TransformDeclined | None = None
        for step in steps:
            try:
                return step(func)
            except TransformDeclined as e:
                last = e
        raise TransformDeclined('first: every step declined') from last

    return run
