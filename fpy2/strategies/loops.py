"""
Scheduling language: loop structure
"""

from ..ast import Expr, Integer, NamedId, Var
from ..function import Function
from ..transform import (
    CompToLoop,
    Cursor,
    EnumerateElim,
    ForUnroll,
    ForUnrollStrategy,
    HoistInvariant,
    ReduceFusion,
    SplitLoop,
    SplitLoopStrategy,
    UnfoldEnumerate,
    UnfoldZip,
    WhileUnroll,
    ZipElim,
)


def split(
    func: Function,
    factor: int | str,
    where: int | Cursor | None = None,
    *,
    strategy: SplitLoopStrategy = SplitLoopStrategy.PEEL,
    use_fmod: bool = True,
    temp_id: str = 't',
    outer_id: str = 'i',
    inner_id: str = 'j'
) -> Function:
    """
    Split ``for`` loops in `func` into nested loops over chunks of
    `factor` elements (Halide's ``split``).

    Parameters
    ----------
    func : Function
        The function to transform.
    factor : int | str
        The chunk size — a positive constant, or the name of a free
        variable of the function holding it (a variable factor is
        guarded by a runtime ``assert factor >= 1``).
    where : int | Cursor | None
        Which `for` loop to split: an index counting `for` loops in visit
        order, outermost-first, or a cursor or region, which takes every loop at
        or beneath it. If `None`, split every `for` loop.
    strategy : SplitLoopStrategy
        How to handle a length that is not a multiple of `factor`.
        Defaults to ``PEEL``, which runs the remainder in a residual
        loop and is correct for any length; ``STRICT`` instead requires
        divisibility — rejected at transform time when provably
        violated, else asserted at runtime.  ``MASK`` is also correct
        for any length and emits the body *once*: it chunks a length
        rounded up to a multiple of `factor`, so every chunk is full
        width, and guards the body with ``j < len`` so the over-run
        does nothing.  That is the shape a vectorizing consumer wants,
        where a residual loop is a second body to lower and a constant
        chunk width is what a tile needs.
    use_fmod : bool
        Spell the synthesized remainder with ``fp.fmod`` (the default)
        rather than ``%``.  The two agree on every value emitted here —
        they part only on a negative dividend, and none arises — so the
        choice is which one the consuming backend can lower.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    ValueError
        If `factor` is a non-positive constant, or ``STRICT`` is used
        on an iterable whose statically-known length is not a multiple
        of a constant `factor`.
    TransformReferenceError
        If `where` does not correspond to a `for` loop.

    Examples
    --------
    ::

        @fp.fpy
        def total(xs: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x in xs:
                acc = acc + x
            return acc

    ``split(total, 2)`` yields (the default ``PEEL`` strategy runs any
    remainder in a residual loop)::

        @fp.fpy
        def total(xs):
            acc = 0
            t = xs
            with fp.INTEGER:
                t3 = 2
                assert t3 >= 1
                t4 = len(t)
                t5 = (t4 - fp.fmod(t4, t3))
            for i in range(0, t5, t3):
                with fp.INTEGER:
                    t6 = (i + t3)
                for j in range(i, t6, 1):
                    x = t[j]
                    acc = (acc + x)
            for j7 in range(t5, t4, 1):
                x = t[j7]
                acc = (acc + x)
            return acc

    ``split(total, 2, strategy=SplitLoopStrategy.MASK)`` yields one loop
    nest instead, with the tail as a guard::

        @fp.fpy
        def total(xs):
            acc = 0
            t = xs
            with fp.INTEGER:
                t3 = 2
                assert t3 >= 1
                t4 = len(t)
            for i in range(0, t4, t3):
                with fp.INTEGER:
                    t6 = (i + t3)
                for j in range(i, t6, 1):
                    if j < t4:
                        x = t[j]
                        acc = (acc + x)
            return acc
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    if isinstance(factor, int):
        if factor < 1:
            raise ValueError(f"Expected a positive integer for factor, got {factor}")
        factor_e: Expr = Integer(factor, None)
    elif isinstance(factor, str):
        factor_e = Var(NamedId(factor), None)
    else:
        raise TypeError(f"Expected an \'int\' or \'str\' for factor, got {factor}")

    log = SplitLoop.apply_with_edits(
        func.ast, factor_e, func.rebase(where), strategy,
        temp_id=NamedId(temp_id), outer_id=NamedId(outer_id),
        inner_id=NamedId(inner_id), use_fmod=use_fmod
    )

    return func.with_edits(log)


def unroll_while(
    func: Function, where: int | Cursor | None = None, times: int = 1
) -> Function:
    """
    Unroll `while` loops in the function.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which `while` loop to unroll: an index counting `while` loops in visit
        order, outermost-first, or a cursor or region, which takes every loop at
        or beneath it. If `None`, unroll every `while` loop.
    times : int
        The number of times to unroll the loop.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    ValueError
        If `times` is not positive.
    TransformReferenceError
        If `where` does not correspond to a `while` loop.

    Examples
    --------
    ::

        @fp.fpy
        def countdown(x: fp.Real) -> fp.Real:
            while x > 0.0:
                x = x - 1.0
            return x

    ``unroll_while(countdown, times=1)`` yields::

        @fp.fpy
        def countdown(x):
            if x > 0:
                x = (x - 1)
                while x > 0:
                    x = (x - 1)
            return x
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")
    if not isinstance(times, int):
        raise TypeError(f"Expected an \'int\' for times, got {times}")
    if times < 1:
        raise ValueError(f"Expected a positive integer for times, got {times}")

    return func.with_edits(
        WhileUnroll.apply_with_edits(func.ast, func.rebase(where), times)
    )

def unroll_for(
    func: Function,
    where: int | Cursor | None = None,
    times: int = 1,
    *,
    strategy: ForUnrollStrategy = ForUnrollStrategy.PEEL,
    use_fmod: bool = True,
    temp_id: str = 't',
    len_id: str = 'n',
    idx_id: str = 'i'
) -> Function:
    """
    Unroll `for` loops in the function.

    Parameters
    ----------
    where : int | Cursor | None
        Which `for` loop to unroll: an index counting `for` loops in visit
        order, outermost-first, or a cursor or region, which takes every loop at
        or beneath it. If `None`, unroll every `for` loop.
    times : int
        The number of times to unroll the loop; the rewritten loop
        consumes ``times + 1`` consecutive elements per iteration.
    use_fmod : bool
        Spell the synthesized remainder with ``fp.fmod`` (the default)
        rather than ``%``.  The two agree on every value emitted here,
        so the choice is which one the consuming backend can lower.
        Matches :func:`split`'s flag of the same name — a pipeline
        running both should pass the same value, since a program that
        spells a remainder two ways can be lowered by neither backend.

    Raises
    ------
    ValueError
        If `times` is not positive.
    TransformReferenceError
        If `where` does not correspond to a `for` loop.

    Examples
    --------
    ::

        @fp.fpy
        def total(xs: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x in xs:
                acc = acc + x
            return acc

    ``unroll_for(total, times=1)`` yields (the default ``PEEL`` strategy
    runs any odd remainder in a residual loop)::

        @fp.fpy
        def total(xs):
            acc = 0
            t = xs
            with fp.INTEGER:
                n = len(t)
                m = (n - fp.fmod(n, 2))
            for i in range(0, m, 2):
                with fp.INTEGER:
                    i3 = (i + 1)
                x = t[i]
                acc = (acc + x)
                x = t[i3]
                acc = (acc + x)
            for i4 in range(m, n, 1):
                x = t[i4]
                acc = (acc + x)
            return acc
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")
    if not isinstance(times, int):
        raise TypeError(f"Expected an \'int\' for times, got {times}")
    if times < 1:
        raise ValueError(f"Expected a positive integer for times, got {times}")

    log = ForUnroll.apply_with_edits(
         func.ast, func.rebase(where), times, strategy,
         temp_id=NamedId(temp_id), len_id=NamedId(len_id),
         idx_id=NamedId(idx_id), use_fmod=use_fmod
    )

    return func.with_edits(log)


def comp_to_loop(
    func: Function,
    where: int | Cursor | None = None,
    *,
    temp_id: str = 't',
    dependent: bool = True,
) -> Function:
    """
    Lower a list comprehension in `func` into an allocation and a loop.

    A comprehension is the only *expression* in FPy that binds names, and that
    binding is why no other rewrite can reach inside one: a pass that needs to
    emit a statement has nowhere to put it, so
    :func:`fpy2.strategies.elim_round` and :func:`fpy2.strategies.insert_round`
    both leave a comprehension's element alone.  Lowering it to a loop is what
    makes that code schedulable.

    Several clauses are a cartesian product, so they become nested loops over
    the original targets with a running write index.  The allocation's length is
    the product of the clause lengths -- except for a *dependent* clause list,
    one whose later iterable mentions an earlier target, as in
    ``[b for a in xs for b in a]``.  Its length is a sum, so that one is built a
    row at a time and flattened, at the cost of a materialised row per outer
    element; ``dependent=False`` leaves it alone instead.

    This lowers what it can and leaves the rest as it was; it never raises over a
    comprehension it cannot lower, and :func:`fpy2.strategies.refusals` names
    each one.  The result is not guaranteed comprehension-free: one nested in
    another gets its statement slot only once the outer is lowered, so applying
    this to a fixpoint clears those.

    Run :func:`fpy2.strategies.simplify` afterwards to fold away the temporaries
    the rewrite introduces.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which comprehension to lower: an index counting the comprehensions this
        rewrite acts on, in visit order, outermost-first, or a cursor, which
        names one exactly, or a statement cursor or region, which takes every one
        at or beneath it. If `None`, lower them all. A comprehension this rewrite
        leaves alone is not one of them and takes no index; naming it with a
        cursor says why it was left.
    temp_id : str
        The prefix for every name the rewrite mints, `t` by default. Freshened
        against the program, so it never shadows.
    dependent : bool
        Whether to lower a dependent clause list, whose length is a sum rather
        than a product. `True` by default; `False` declines it, for a consumer
        with a better lowering of its own.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a comprehension this rewrite leaves alone,
        or a region whose every candidate it leaves; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate comprehension, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    A scaled copy of a list::

        @fp.fpy(
            ctx=fp.FP64,
        )
        def scale(xs, k):
            return [(k * x) for x in xs]

    ``comp_to_loop(scale)`` allocates the result and fills it::

        @fp.fpy(
            ctx=fp.FP64,
        )
        def scale(xs, k):
            t = xs
            t3 = fp.empty(len(t))
            for t4 in range(len(t)):
                x = t[t4]
                t3[t4] = (k * x)
            return t3

    The element is now an ordinary statement, so a rounding rewrite can reach it.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(CompToLoop.apply_with_edits(
        func.ast, where=func.rebase(where), temp_id=NamedId(temp_id),
        dependent=dependent,
    ))


def elim_iter(
    func: Function, *,
    enable_enumerate: bool = True,
    enable_zip: bool = True
) -> Function:
    """
    Rewrite ``enumerate(...)`` and ``zip(...)`` iterables in `func` into
    indexed loops over their sources, so no intermediate list of tuples
    is ever materialized.

    Run this *before* loop operators such as
    :func:`fpy2.strategies.split` and :func:`fpy2.strategies.unroll_for`:
    they materialize the loop's iterable into a temporary, which for a
    derived iterable builds exactly the tuple list this pass avoids —
    and their target rewrites defeat this pass's patterns.

    Patterns that do not match are left unchanged; see
    :class:`fpy2.transform.EnumerateElim` and
    :class:`fpy2.transform.ZipElim` for what is recognized
    (``enumerate(zip(...))`` collapses both intermediates at once).

    Cursors do not forward across this pass: it rewrites at sites it does
    not report.

    Parameters
    ----------
    func : Function
        The function to transform.
    enable_enumerate : bool
        Rewrite ``enumerate(...)`` iterables (default `True`). This
        handles ``enumerate(zip(...))`` as a unit, so the ``zip`` inside
        is eliminated regardless of `enable_zip`.
    enable_zip : bool
        Rewrite ``zip(...)`` iterables (default `True`).

    Returns
    -------
    Function
        The transformed function.

    .. note::
        The rewrites take the loop bound from the first source. Iterating
        over a mismatched-length ``zip`` is undefined behavior in FPy, so
        for such programs the rewritten function may observably differ
        from the original (silently truncating, or failing with a
        different error).

    Examples
    --------
    ::

        @fp.fpy
        def dot(xs: list[fp.Real], ys: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x, y in zip(xs, ys):
                acc = acc + x * y
            return acc

    ``elim_iter(dot)`` yields::

        @fp.fpy
        def dot(xs, ys):
            acc = 0
            src = xs
            src5 = ys
            for i in range(len(src)):
                x = src[i]
                y = src5[i]
                acc = (acc + (x * y))
            return acc
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    # EnumerateElim first: it recognizes ``enumerate(zip(...))`` itself,
    # and after its rewrite a ``zip`` sits on an assignment RHS, out of
    # ZipElim's reach.
    ast = func.ast
    if enable_enumerate:
        ast = EnumerateElim.apply(ast)
    if enable_zip:
        ast = ZipElim.apply(ast)

    return func.with_ast(ast)


def _unfold(
    cls: type[UnfoldZip] | type[UnfoldEnumerate],
    func: Function,
    where: int | Cursor | None,
    temp_id: NamedId | None,
) -> Function:
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")
    return func.with_edits(cls.apply_with_edits(
        func.ast, where=func.rebase(where), temp_id=temp_id,
    ))


def unfold_zip(
    func: Function,
    where: int | Cursor | None = None,
    *,
    temp_id: NamedId | None = None,
) -> Function:
    """
    State a ``zip`` in `func` as the comprehension it stands for.

    ``zip(xs1, ..., xsk)`` takes ``len(xs1)`` elements and asserts that every
    other iterable is that long, so the unfolding is that assertion followed by
    ``[(xs1[i], ..., xsk[i]) for i in range(len(xs1))]``.  The assertion is a
    *claim*: unequal lengths are undefined in FPy, so it says what a
    well-defined program already guarantees rather than adding a check.  It is
    also what carries the node's strictness —
    :class:`fpy2.analysis.ArraySizeInfer` pins an unconditional ``zip``'s
    iterables to one length and reads an assert the same way, so without it a
    proven length on one iterable stops reaching the others.

    :func:`fpy2.strategies.elim_iter` is the opposite trade: it fuses the
    ``zip`` into an indexed loop so no list of tuples is built at all. Unfold
    where you want one form to reason about; fuse where you want the loop.

    An argument that is not already a name is bound above the comprehension
    first, since the rewrite reads it twice. That needs a statement slot, so a
    ``zip`` in a comprehension element or a ``while`` condition is refused;
    :func:`fpy2.strategies.to_hoistable` gives every position one.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which ``zip`` to unfold: an index counting them in visit order,
        outermost-first, or a cursor naming one exactly, or a statement cursor
        or region taking every one at or beneath it. If `None`, unfold them
        all. :func:`fpy2.strategies.sites` lists them.
    temp_id : NamedId | None
        The name every temporary this rewrite mints is a refresh of.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a ``zip`` this rewrite refuses, or a
        region whose every candidate it refuses.
    TransformReferenceError
        If an explicit `where` names no ``zip``, or a cursor of a program this
        one was not derived from.

    Examples
    --------
    ::

        @fp.fpy
        def dot(xs: list[fp.Real], ys: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x, y in zip(xs, ys):
                acc = acc + x * y
            return acc

    ``unfold_zip(dot)`` yields::

        @fp.fpy
        def dot(xs, ys):
            acc = 0
            assert len(ys) == len(xs)
            for x, y in [(xs[t], ys[t]) for t in range(len(xs))]:
                acc = (acc + (x * y))
            return acc
    """
    return _unfold(UnfoldZip, func, where, temp_id)


def unfold_enumerate(
    func: Function,
    where: int | Cursor | None = None,
    *,
    temp_id: NamedId | None = None,
) -> Function:
    """
    State an ``enumerate`` in `func` as the comprehension it stands for.

    ``enumerate(xs)`` is ``[(i, xs[i]) for i in range(len(xs))]``. Unlike
    :func:`fpy2.strategies.unfold_zip` this has nothing to carry: the index's
    format is ``INTEGER`` either way and the length comes from the same list.

    The argument is bound above the comprehension where it is not already a
    name, so it is built once; that needs a statement slot, which
    :func:`fpy2.strategies.to_hoistable` gives every position.
    ``enumerate(zip(...))`` therefore unfolds in either order — the inner form
    ends up on an assignment of its own.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which ``enumerate`` to unfold: an index counting them in visit order,
        outermost-first, or a cursor naming one exactly, or a statement cursor
        or region taking every one at or beneath it. If `None`, unfold them
        all. :func:`fpy2.strategies.sites` lists them.
    temp_id : NamedId | None
        The name every temporary this rewrite mints is a refresh of.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names an ``enumerate`` this rewrite refuses, or
        a region whose every candidate it refuses.
    TransformReferenceError
        If an explicit `where` names no ``enumerate``, or a cursor of a program
        this one was not derived from.

    Examples
    --------
    ::

        @fp.fpy
        def total(xs: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for i, x in enumerate(xs):
                acc = acc + x
            return acc

    ``unfold_enumerate(total)`` yields::

        @fp.fpy
        def total(xs):
            acc = 0
            for i, x in [(t, xs[t]) for t in range(len(xs))]:
                acc = (acc + x)
            return acc
    """
    return _unfold(UnfoldEnumerate, func, where, temp_id)


def fuse(func: Function) -> Function:
    """
    Fuse ``any`` / ``all`` reductions over list comprehensions in `func`
    into single loops, eliminating the intermediate list.

    Cursors do not forward across this pass: it rewrites at sites it does
    not report.

    Parameters
    ----------
    func : Function
        The function to transform.

    Returns
    -------
    Function
        The transformed function.

    Examples
    --------
    ::

        @fp.fpy
        def any_small(xs: list[fp.Real]) -> bool:
            return any([abs(x) < 1e-6 for x in xs])

    ``fuse(any_small)`` yields::

        @fp.fpy
        def any_small(xs):
            acc = False
            for x in xs:
                b = abs(x) < 1e-06
                acc = acc or b
            return acc
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    ast = ReduceFusion.apply(func.ast)
    return func.with_ast(ast)


def hoist_invariant(
    func: Function,
    where: int | Cursor | None = None,
) -> Function:
    """:class:`fpy2.transform.HoistInvariant` over *func*: work in a loop body
    whose result cannot change from one iteration to the next is done once,
    above the loop.

    Relocation, not re-association, so it holds under any rounding context --
    unlike the algebraic rewrites, which need an exact one.  Only a *direct*
    child of the body is considered, which is what keeps the destination in the
    scope the work was already written in: neither loop form opens a context
    scope, and nor does any expression, so a statement one level down and every
    subexpression of it are already in the scope they land in.  A binding under
    a ``with`` inside the body therefore stays.

    A whole binding moves when its expression is pure, every name it reads was
    bound before the loop, its own name is bound just once in the body, and no
    *other* definition of that name is ever read.  The last of those covers two
    readers that would otherwise see the hoisted value: one after a loop that
    runs zero times, which should see whatever reached the loop, and one
    earlier in the body, which reads through the loop's phi and so should see
    the previous iteration's value.  Hoisting *does* make the expression
    evaluate where it previously would not have, which FPy permits -- the value
    the function returns is unchanged.

    Where the binding is pinned, its invariant *subexpressions* still move,
    each bound to a fresh name above the loop.  That is what reaches an operand
    which was never a statement -- ``(2 ** -k) * x`` keeps the multiply in the
    body and takes the power out -- and it applies to a pinned binding's whole
    right-hand side too, since what pins the name says nothing about the work.
    A bare name is left alone, as is an expression that reads nothing, which is
    :func:`fpy2.strategies.simplify`'s to fold rather than this pass's to move.
    So is a position that is not evaluated every time its statement is reached
    -- an ``and``/``or`` operand after the first, a ternary arm, a
    comprehension element -- since moving one of those runs it where the
    original may never have, and the guard in front of it is often the point.

    A loop body that writes into a list in place pins every read of a list:
    reaching definitions model ``zs[i] = v`` as a definition of ``zs`` alone,
    so a read of an aliased ``ys`` would otherwise look invariant.

    Idempotent: a second application finds only names and non-invariant
    expressions where the first left them.

    One pass.  A chain comes out together, each hoisted binding counting as
    invariant for the ones after it, but a binding freed by hoisting out of an
    *inner* loop needs another -- apply the strategy again where a schedule
    wants that.  :func:`fpy2.strategies.simplify` does *not* run this pass:
    moving a computation is not a simplification, and nothing downstream
    depends on it having happened.

    Cursors forward across this pass, except an expression cursor inside a
    statement a subexpression was lifted out of: that statement's expressions
    were rewritten, so the cursor no longer names what it named.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which loop to hoist out of: an index counting the loops this rewrite
        acts on, in visit order, outermost-first, or a cursor or region, which
        takes every one at or beneath it. If `None`, hoist out of them all. A
        loop with nothing to hoist is not one of them and takes no index;
        naming it with a cursor says why each of its statements stayed.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a loop with nothing to hoist; the message
        says why each statement stayed.
    TransformReferenceError
        If an explicit `where` names no such loop, or a cursor of a program
        this one was not derived from.

    Examples
    --------
    ::

        @fp.fpy(ctx=fp.REAL)
        def scaled_sum(xs: list[fp.Real]) -> fp.Real:
            n = len(xs)
            acc = 0.0
            for x in xs:
                c = n + 1
                acc = acc + c * x
            return acc

    ``hoist_invariant(scaled_sum)`` yields::

        @fp.fpy(
            ctx=fp.REAL,
        )
        def scaled_sum(xs):
            n = len(xs)
            acc = 0
            c = (n + 1)
            for x in xs:
                acc = (acc + (c * x))
            return acc
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(
        HoistInvariant.apply_with_edits(func.ast, func.rebase(where))
    )
