"""
Scheduling language: normal forms and whole-program cleanup
"""

from collections.abc import Collection, Iterable

from ..function import Function
from ..number import Context
from ..transform import (
    ANF,
    AssertElim,
    Cursor,
    FreeVarElim,
    FuncInline,
    Hoistable,
    LiftContext,
    Monomorphize,
    Simplify,
    SimplifyIf,
    SingleExit,
)
from ..types import Type


def to_anf(func: Function) -> Function:
    """
    Rewrite `func` into administrative normal form: every proper subexpression
    of a statement becomes a name, a literal or a nullary constant.

    Takes no `where`: normal form is not a per-site decision, so this rewrites
    the whole function.

    **Requires hoistable form.**  A name has to go in a statement slot running
    exactly as often, and under exactly the same condition, as the expression it
    replaces.  A ternary arm, an ``and``/``or`` tail and a ``while`` condition
    have no such slot, so where one of those holds something needing a statement
    this raises :class:`~fpy2.strategies.TransformError` rather than return a
    program that looks normalized and is not.
    :func:`fpy2.strategies.to_hoistable` is what gives those positions a slot;
    run it first.  The gate is narrow -- it asks what *this* pass would have to
    name -- so a ternary over pure arithmetic is accepted and left nested, where
    ``to_hoistable`` would flatten it.

    **What it leaves.**  Only scalars are bound: a name holding a list is a
    second *place*, which decides whether the C++ backend can drop the list's
    shared handle.  So a chain of subscripts is named at its outermost scalar
    and the aggregate spine stays inline.  A comprehension's element and
    iterables keep whatever nesting they had -- that is not a precondition
    failure, and :meth:`fpy2.transform.ANF.refusals` reports each with the
    reason.

    Cursors do not forward across this pass.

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
        def f(x: fp.Real) -> fp.Real:
            with fp.FP64:
                return fp.sqrt(x * x) + 1.0

    ``to_anf(f)`` yields::

        @fp.fpy
        def f(x):
            with fp.FP64:
                t = (x * x)
                t2 = fp.sqrt(t)
                return (t2 + 1)
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_ast(ANF.apply(func.ast))


def to_hoistable(func: Function) -> Function:
    """
    Rewrite `func` so that a statement may be inserted above any expression:
    every expression node ends up evaluated exactly once, unconditionally,
    whenever its enclosing statement is reached.

    Takes no `where`: normal form is not a per-site decision, so this rewrites
    the whole function.

    **Why a schedule wants it.**  A rewrite needing to emit a statement has
    nowhere to put one inside an expression, so it declines to enter a
    conditionally- or repeatedly-evaluated position:
    :func:`fpy2.strategies.elim_round` and :func:`fpy2.strategies.insert_round`
    both leave a ternary arm alone.  This pass gives each such position a
    statement slot -- a ternary becomes an ``if``/``else``, an ``and``/``or``
    tail becomes guarded statements, and a ``while`` loop is rotated so its
    condition is evaluated once before the loop and once at the end of the body.
    :func:`fpy2.strategies.comp_to_loop` is the same move for a comprehension,
    and must run *first*: the loop body it generates is the slot a
    comprehension's element lacked.

    **Weaker than** :func:`fpy2.strategies.to_anf`, which requires this and
    additionally binds every nameable subexpression to a name -- what a backend
    needs and a rewrite does not.  This names an expression only where a lowering
    to its right would otherwise be hoisted above it and change the order of
    evaluation.

    **What it leaves.**  A comprehension, which nothing raises about;
    An ``assert``'s message is the same -- evaluated only on failure, with no
    slot that runs then.  :meth:`fpy2.transform.Hoistable.refusals` reports both,
    and is empty exactly when the whole function is hoistable.

    One thing to know: a rotated condition exists in *two* places, so a later
    rewrite aimed at one copy must be aimed at the other too.

    Cursors do not forward across this pass.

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
        def f(a: fp.Real, b: fp.Real, c: bool) -> fp.Real:
            with fp.FP64:
                y = (a * b) + (a - b)
                return y if c else fp.sqrt(y)

    ``to_hoistable(f)`` yields::

        @fp.fpy
        def f(a, b, c):
            with fp.FP64:
                y = ((a * b) + (a - b))
                if c:
                    t = y
                else:
                    t = fp.sqrt(y)
                return t

    The ternary is lowered because its second arm is not an atom; ``y``'s
    right-hand side is left exactly as written, where
    :func:`fpy2.strategies.to_anf` would name both products.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_ast(Hoistable.apply(func.ast))


def single_exit(func: Function) -> Function:
    """
    Rewrite `func` to end in exactly one `return`.

    An early return becomes an assignment to one result name, and the
    statements that would have followed move into the branch that falls
    through.  Nothing is duplicated: an arm that returns cannot reach what
    follows it.

    Takes no `where`: a function has one exit structure, not one per return, so
    this is not a per-site decision.

    **Why a schedule wants it.**  Three consumers cannot express an early exit.
    :class:`fpy2.backend.FPCoreCompiler` rejects multiple returns outright;
    :func:`fpy2.strategies.inline` refuses a callee with more than one, so a
    caller cannot be flattened; and :func:`fpy2.strategies.simplify_if` refuses
    a `return` inside a branch, so the function cannot be put in expression
    form.  Running this first removes the shape all three decline.

    **What it refuses.**  A `return` inside a loop -- rewriting one needs a flag
    suppressing the rest of the body and every later iteration, since FPy has no
    `break`.  Such a loop unrolls away where its trip count is known
    (:func:`fpy2.strategies.unroll_for`), after `Specialize` has fixed the
    length.  A `return` under a `with` whose body only *sometimes* returns is
    refused too: moving the continuation inside would change its rounding
    context.

    Cursors do not forward across this pass.

    Parameters
    ----------
    func : Function
        The function to transform.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If a `return` cannot be moved.

    Examples
    --------
    ::

        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            if x > 0:
                return 1.0
            y = x * 2
            return y

    ``single_exit(f)`` yields::

        @fp.fpy
        def f(x):
            if x > 0:
                r = 1
            else:
                y = (x * 2)
                r = y
            return r
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_ast(SingleExit.apply(func.ast))


def simplify(
    func: Function, *,
    enable_const_fold: bool = True,
    enable_const_fold_context: bool = False,
    enable_const_fold_op: bool = True,
    enable_copy_prop: bool = True,
    enable_dead_code_elim: bool = True
) -> Function:
    """:class:`fpy2.transform.Simplify` over *func*: constant folding, copy
    propagation and dead-code elimination to a fixpoint.

    The two ``enable_const_fold_*`` flags forward to
    :class:`ConstFold`'s ``enable_context`` / ``enable_op`` knobs
    (ignored when ``enable_const_fold=False``).  Context folding is off by
    default: it replaces a ``with``-block's expression with the resolved
    :class:`~fpy2.Context` object, whose ``repr`` is not FPy source for
    anything but the named formats, so the result no longer re-parses.  Pass
    ``enable_const_fold_context=True`` where an opaque context is wanted --
    a consumer that needs a resolved value folds it itself, as the FPCore
    backend does.

    Cursors do not forward across this pass: it rewrites at sites it does
    not report.

    Examples
    --------
    ::

        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            with fp.FP64:
                a = 1.0 + 2.0
                y = x
                if False:
                    return -1.0
                return a * y

    ``simplify(f)`` yields::

        @fp.fpy
        def f(x):
            with fp.FP64:
                return (3 * x)
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_ast(Simplify.apply(
        func.ast,
        enable_const_fold=enable_const_fold,
        enable_const_fold_context=enable_const_fold_context,
        enable_const_fold_op=enable_const_fold_op,
        enable_copy_prop=enable_copy_prop,
        enable_dead_code_elim=enable_dead_code_elim,
    ))


def simplify_if(
    func: Function,
    where: int | Cursor | None = None,
    *,
    strict: bool = False,
) -> Function:
    """:class:`fpy2.transform.SimplifyIf` over *func*: every `if` statement
    becomes an `if` expression, with each merged variable made explicit.

    An arm whose statements are all plain assignments is reduced to one
    expression per name and placed *inside* the `IfExpr`, which is lazy, so it
    keeps its guard.  An arm that cannot be reduced -- a loop, a list write, a
    nested `if` left unrewritten by ``where`` -- is hoisted into the enclosing
    block and runs unconditionally.

    Refusals are judged on the arm as written, before it is known to inline, so
    an arm that would have inlined can still be declined.  A construct that
    could change which value the function produces, or that aborts where the
    program asked to, is declined under every mode: `return`, `assert`, an
    effect, a list write, `while`, `for`, `fp.cast`, a call to another FPy
    function, and any operation under an `ASSERT` overflow context.  That last
    is keyed on whether an operation consults the rounding context, not on its
    node class, so `x * x` overflows there exactly as `fp.round(x)` would.  A
    declined `if` is no site: it is left in place, and :func:`refusals` says
    why.  A cursor naming one raises :class:`~fpy2.transform.TransformDeclined`.

    ``where`` names one site: an index counting `if` statements in visit
    order, or a cursor or region, which takes the sites at or beneath it.
    ``None`` rewrites every one.  A nested `if` left behind is sound: it
    becomes unconditional, but a branch body is effect-free by this pass's own
    refusals, so the value it computes is discarded by the enclosing
    `IfExpr`.

    ``strict`` also declines what cannot be *shown* to be preserved: an
    out-of-range subscript, an operation under an unresolved context, and one
    whose context cannot hold an infinity or NaN it might produce
    (`fp.logb(0)` under `fp.INTEGER`).  The default admits all three, so
    ``strict`` is conservative in an unannotated function and most useful
    after :func:`monomorphize`, which makes contexts concrete.

    Cursors forward across this pass.  A rewritten `if` forwards to the region
    that replaced it; a cursor naming a statement *inside* a branch does not,
    since that subtree was rebuilt and renamed.

    Examples
    --------
    ::

        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            if x > 0:
                y = x * 2
            else:
                y = -x
            return y

    ``simplify_if(f)`` yields::

        @fp.fpy
        def f(x):
            cond = x > 0
            y = ((x * 2) if cond else -x)
            return y
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(
        SimplifyIf.apply_with_edits(func.ast, func.rebase(where), strict=strict)
    )


def close(func: Function) -> Function:
    """
    Close `func` over its captured *data* values, materializing each as
    a leading assignment ``x = <value>``.

    Only values with an FPy literal form — numbers, booleans, and
    tuples/lists thereof — are bound. Captures with no literal form
    (a called function, a module, a rounding context) are left free
    for their own resolving machinery.

    Baking the captured values in makes the result self-contained and
    visible to later passes; the bound values are those at the time of
    the call, so subsequent changes to the captured globals no longer
    affect the function.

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

        SCALE = 2.0

        @fp.fpy
        def scaled(x: fp.Real) -> fp.Real:
            return SCALE * x

    ``close(scaled)`` yields::

        @fp.fpy
        def scaled(x):
            SCALE = 2
            return (SCALE * x)
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(FreeVarElim.apply_with_edits(func.ast))


def monomorphize(
    func: Function,
    ctx: Context | None = None,
    args: Collection[Type | None] | None = None
) -> Function:
    """
    Specialize `func` to a rounding context and/or argument types.

    Pinning a context or concrete argument formats is what lets later
    passes act on them, e.g. :func:`fpy2.strategies.simplify` folding
    the context and eliminating rounding operations that the
    pinned formats make identities.

    Parameters
    ----------
    func : Function
        The function to transform.
    ctx : Context | None
        The rounding context to pin as the function's caller context.
        If the function already pins a context (``@fp.fpy(ctx=...)``),
        the pin wins, so requesting a non-equivalent context raises
        rather than silently doing nothing. If `None`, the context is
        unchanged.
    args : Collection[Type | None] | None
        One entry per parameter (e.g. ``fpy2.types.RealType(fp.FP32)``);
        a `None` entry leaves that parameter's annotation unchanged.
        Each entry must be consistent with the inferred parameter type.
        If `None`, all annotations are unchanged.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    ValueError
        If `args` has the wrong arity, or an entry (or `ctx`) conflicts
        with the function's inferred types.

    Examples
    --------
    ::

        from fpy2.types import RealType

        @fp.fpy
        def prod3(x: fp.Real, y: fp.Real, z: fp.Real) -> fp.Real:
            return (x * y) * z

    ``monomorphize(prod3, fp.FP64, [RealType(fp.FP32)] * 3)`` pins the
    caller context and every argument format::

        @fp.fpy(
            ctx=fp.FP64,
        )
        def prod3(x, y, z):
            return ((x * y) * z)
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    # `Monomorphize` silently keeps a pinned function context; fail
    # rather than silently no-op (an `FPCoreContext` pin is replaced,
    # so only a `Context` pin can conflict).
    if (
        ctx is not None
        and isinstance(func.ast.ctx, Context)
        and not func.ast.ctx.is_equiv(ctx)
    ):
        raise ValueError(
            f'function `{func.name}` already pins context {func.ast.ctx}, '
            f'which is not equivalent to {ctx}'
        )

    return func.with_edits(Monomorphize.apply_with_edits(func.ast, ctx, args))


def inline(
    func: Function,
    where: int | Cursor | None = None,
    *,
    funcs: Iterable[Function] | None = None,
    recursive: bool = True
) -> Function:
    """
    Inline calls to FPy functions in `func`.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which call site to inline, among the candidates -- calls to FPy
        functions that pass the `funcs` filter. An
        :class:`fpy2.strategies.ExprCursor` names one call exactly, since the
        candidates *are* expressions; an index counts them in visit order,
        outermost-first; and a statement cursor or region takes every candidate
        call at or beneath it, which is coarser -- a statement holding two
        candidate calls names both. If `None`, inline every candidate site.
    funcs : Iterable[Function] | None
        Restrict inlining to calls to these functions.
        If `None`, every call to an FPy function is a candidate.
    recursive : bool
        If `True` (the default), inlined callee bodies are themselves
        fully inlined before being spliced into `func`, so an inlined
        site leaves no user-function calls behind. If `False`, only one
        level of calls is inlined.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    CallGraphError
        If the call graph reachable from `func` contains a cycle
        (FPy forbids recursion; inlining a recursive call would not
        terminate).
    TransformReferenceError
        If `where` does not correspond to a candidate call site.
    RuntimeError
        If a callee cannot be inlined: its body must end in exactly
        one trailing `return` statement, its free variables must not
        conflict with the caller's, and the call must not be in a
        `while` condition (the spliced body would be evaluated only
        once, before the loop).

    Examples
    --------
    ::

        @fp.fpy
        def sq(x: fp.Real) -> fp.Real:
            return x * x

        @fp.fpy
        def hypot2(x: fp.Real, y: fp.Real) -> fp.Real:
            return sq(x) + sq(y)

    ``inline(hypot2)`` yields::

        @fp.fpy
        def hypot2(x, y):
            x3 = x
            t = (x3 * x3)
            x4 = y
            t5 = (x4 * x4)
            return (t + t5)

    while ``inline(hypot2, 0)`` inlines only the ``sq(x)`` site and
    keeps the ``sq(y)`` call.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")
    if funcs is not None:
        funcs = tuple(funcs)
        for f in funcs:
            if not isinstance(f, Function):
                raise TypeError(f"Expected a 'Function', got {f}")

    return func.with_edits(FuncInline.apply_with_edits(
        func.ast, funcs=funcs, recursive=recursive, where=func.rebase(where)
    ))


def lift_context(func: Function) -> Function:
    """
    Lift statically-known context expressions in `func` to the
    top level.

    Every expression that provably evaluates to a rounding context
    (e.g. a ``fp.IEEEContext(11, 64)`` constructor call) is hoisted to
    a leading ``ctxN = ...`` assignment and its use sites become
    variable references. In particular, a context constructed inside a
    loop body is built once, before the loop, instead of once per
    iteration.

    Context expressions that cannot be statically evaluated (e.g. built
    from an argument) are left in place. The pass is idempotent.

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
        def accum(xs: list[fp.Real]) -> fp.Real:
            acc = 0.0
            for x in xs:
                with fp.IEEEContext(8, 32):
                    acc = acc + x
            return acc

    ``lift_context(accum)`` builds the context once, before the loop::

        @fp.fpy
        def accum(xs):
            ctx = fp.IEEEContext(8, 32)
            acc = 0
            for x in xs:
                with ctx:
                    acc = (acc + x)
            return acc
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(LiftContext.apply_with_edits(func.ast))


def drop_asserts(func: Function) -> Function:
    """
    Remove every ``assert`` from `func`.

    **This changes what the program does.** The other strategies preserve a
    function's result; this one does not. An input that made `func` abort
    makes the result return whatever the unasserted code computes for it.

    It is for a target that cannot spell an assertion, where the choice is
    between declining the program and compiling the rest of it.

    FPy admits no empty block, so a statement whose body held only assertions
    is removed with them, and a two-armed ``if`` that loses one arm becomes a
    one-armed one over the other.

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
        def recip(x: fp.Real) -> fp.Real:
            assert x != 0, 'nonzero'
            return 1 / x

    ``drop_asserts(recip)`` yields::

        @fp.fpy
        def recip(x):
            return (1 / x)

    where ``recip(0)`` raised before and is now the target's own answer for
    dividing by zero.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_ast(AssertElim.apply(func.ast))
