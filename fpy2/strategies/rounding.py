"""
Scheduling language: rounding and its lowering
"""

from ..function import Function
from ..number import Context
from ..transform import (
    Cursor,
    FloatToFixed,
    HoistScale,
    RescaleFixed,
    RoundElim,
    RoundInsert,
    SplitRound,
    UnfoldNegZero,
    UnfoldOverflow,
    UnfoldSpecial,
)


def insert_round(
    func: Function, ctx: Context, where: int | Cursor | None = None
) -> Function:
    """
    Give an exact operation in `func` a format, where the rounding does nothing.

    Wherever an operation's real result already lies in the target format,
    rounding it is the identity.  This gives such an operation under
    ``fp.REAL`` a format it can be lowered onto; :func:`fpy2.strategies.elim_round`
    does the reverse, dropping a rounding no one can observe.

    The sites are individual operations.  Each is lifted into a block of its
    own, each operand not already a variable first bound under the original
    scope, so the rest of its statement stays exact.  The inserted rounding
    changes no value, so operations can be given formats one at a time and in
    any order.

    An operation whose scope already rounds is not a site, and neither is one
    with nowhere to put the block: a loop condition, a comprehension, a
    conditional branch.

    Run :func:`fpy2.strategies.simplify` afterwards to fold away the
    temporaries the rewrite introduces.

    Parameters
    ----------
    func : Function
        The function to transform.
    ctx : Context
        The format to round to. The rewrite is refused wherever rounding to it
        would change the result.
    where : int | Cursor | None
        Which operation to round: an index counting the operations this rewrite
        would round to `ctx`, in visit order, outermost-first; a cursor naming
        one exactly; or a statement cursor or region, taking every one at or
        beneath it. If `None`, round them all. Refused operations take no
        index; naming one with a cursor says why it was refused.
        :func:`fpy2.strategies.sites` lists them, and needs the same `ctx`.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a candidate this rewrite refuses, or a
        region whose every candidate it refuses; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate operation, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    A sum of squares computed exactly, with FP32 arguments::

        @fp.fpy(
            ctx=fp.FP64,
        )
        def sum_sq(x, y):
            with fp.REAL:
                t = ((x * x) + (y * y))
            return t

    ``insert_round(sum_sq, fp.FP64)`` gives each multiply a format, since the
    48-digit product of two FP32 values fits FP64's 53 exactly::

        @fp.fpy(
            ctx=fp.FP64,
        )
        def sum_sq(x, y):
            with fp.REAL:
                with fp.FP64:
                    t4 = (x * x)
                with fp.FP64:
                    t5 = (y * y)
                t = (t4 + t5)
            return t

    The add is left exact: the exact sum of two 48-digit products needs far
    more than 53 digits, so rounding it would change the result.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(RoundInsert.apply_with_edits(
        func.ast, ctx, where=func.rebase(where)
    ))


def elim_round(func: Function) -> Function:
    """
    Eliminate rounding operations in `func` that are provably identities
    under the active rounding context.

    Arithmetic operations whose unrounded result already fits the active
    context are hoisted into ``with fp.REAL:`` blocks; explicit rounds
    and casts whose argument already fits the target context collapse to
    their argument. Expressions are left unchanged when identity cannot
    be proven.

    Typically run after :func:`fpy2.strategies.monomorphize` pins a
    context and concrete argument formats; run
    :func:`fpy2.strategies.simplify` afterwards to clean up the temporaries.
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
    With ``prod3`` monomorphized to FP32 arguments under an FP64
    context::

        pinned = monomorphize(prod3, fp.FP64, [RealType(fp.FP32)] * 3)

    ``elim_round(pinned)`` proves the inner multiply exact (FP32 * FP32
    fits in FP64) and unrounds it::

        @fp.fpy(
            ctx=fp.FP64,
        )
        def prod3(x, y, z):
            with fp.REAL:
                t = (x * y)
            return (t * z)
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_ast(RoundElim.apply(func.ast))


def split_round(
    func: Function, ctx: Context, where: int | Cursor | None = None
) -> Function:
    """
    Expand one rounding in `func` into two that compose to the same answer.

    Where the pair of formats and modes satisfies the correct-double-rounding
    table, a single rounding equals a rounding to an intermediate followed by
    a rounding to the target, so either may replace the other.

    `ctx` is the **intermediate**, not the target: the target is whatever format
    the operation already rounds to.
    :func:`fpy2.analysis.format_infer.derive_intermediate` computes a suitable
    intermediate for a target; pass it an `op` to get one sized for that
    operation's own rule instead of a round-to-odd one.

    The sites are individual rounded operations (:func:`fpy2.strategies.insert_round`
    takes the exact ones).  Each is lifted into a block of the intermediate,
    with an explicit rounding back to the target in the enclosing block.

    Most pairs are refused.  The one rule that holds for arbitrary reals covers
    nine mode pairs of sixty-four, and **round-to-nearest over round-to-nearest
    is not among them** at any width.  Two narrower rules depend on *which
    operation* is split: either the intermediate represents the operation's
    exact result, and then the modes do not matter, or the operation is ``+``,
    ``-``, ``/`` or ``sqrt``, both contexts round to nearest, and the
    intermediate is wide enough for that rule.

    Both need the operand formats, so run
    :func:`fpy2.strategies.monomorphize` first where the arguments carry no
    context; otherwise every site is refused.  Also refused: a scope that rounds
    exactly or is symbolic, a stochastic context, an intermediate missing a
    special the target has, and an operation with nowhere to put the block.
    :func:`fpy2.strategies.refusals` gives each reason.

    Not idempotent: round-to-odd over round-to-odd is itself admissible, so
    applying it again splits again.  Run :func:`fpy2.strategies.simplify`
    afterwards to fold away the temporaries.

    Parameters
    ----------
    func : Function
        The function to transform.
    ctx : Context
        The intermediate to round through, carrying both its format and its
        rounding mode.
    where : int | Cursor | None
        Which operation to split: an index counting the operations this rewrite
        would split through `ctx`, in visit order, outermost-first; a cursor
        naming one exactly; or a statement cursor or region, taking every one
        at or beneath it. If `None`, split them all. Refused operations take no
        index; naming one with a cursor says why it was refused.
        :func:`fpy2.strategies.sites` lists them, and needs the same `ctx`.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a candidate this rewrite refuses, or a
        region whose every candidate it refuses; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate operation, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    An FP32 product::

        @fp.fpy(
            ctx=fp.FP32,
        )
        def scale(x, y):
            return (x * y)

    With ``via = derive_intermediate(fp.FP32)``, 26 digits under round-to-odd,
    ``split_round(scale, via)`` computes the product there and re-rounds::

        @fp.fpy(
            ctx=fp.FP32,
        )
        def scale(x, y):
            with MPBFloatContext(pmax=26, ..., rm=RoundingMode.RTO):
                t = (x * y)
            return fp.round(t)
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(SplitRound.apply_with_edits(
        func.ast, ctx, where=func.rebase(where)
    ))


def unfold_special(func: Function, where: int | Cursor | None = None) -> Function:
    """
    Take the special values out of `func`'s rounding contexts and state them
    as program text.

    A format's answer for NaN, an infinity and a zero is a constant, so each
    becomes a branch on the operand.  The rounding left in the final branch
    sees only finite, non-zero operands, under the context less any rule the
    branches took over; a format free of NaN is one an integer type can store.

    Stating a special and *shedding* its rule from the format are separate.
    Stating one needs only a statically-known context.  Shedding needs a
    format that states the rule as a parameter (``enable_nan``/``enable_inf``,
    ``nan_value``/``inf_value``) *and* an agreement check against the source,
    so a format whose overflow *produces* an infinity keeps that rule while
    its branch is still emitted, and a float format is stated but never shed.
    A special the format refuses is neither stated nor shed, so a format that
    refuses both is left unchanged, as is ``REAL``, which rounds exactly.

    Branches are decided per operand, so a class the operand cannot hold gets
    none, which makes the rewrite idempotent.  A ``fp.cast`` is a site as
    well, and so is a stochastic rounding.  See :mod:`fpy2.strategies` for
    what a rounding site is.

    Run :func:`fpy2.strategies.rescale_fixed` afterwards; it declines a format
    whose ``nan_value``/``inf_value`` is finite unless this pass has taken
    those out of the context.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rewrite: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, taking
        every one at or beneath it. If `None`, rewrite them all. Refused blocks
        take no index; naming one with a cursor says why it was refused.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a candidate this rewrite refuses, or a
        region whose every candidate it refuses; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate block, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    A quantizer that rounds into a fixed-point format that represents NaN
    and the infinities::

        @fp.fpy(ctx=fp.REAL)
        def quantize(x):
            with fp.MPFixedContext(-8, enable_nan=True, enable_inf=True):
                y = fp.round(x)
            return y

    ``unfold_special(quantize)`` states each rule as a branch::

        @fp.fpy(
            ctx=fp.REAL,
        )
        def quantize(x):
            with fp.MPFixedContext(-8, enable_nan=True, enable_inf=True):
                with fp.REAL:
                    if fp.isnan(x):
                        y = (-fp.nan() if fp.signbit(x) else fp.nan())
                    elif fp.isinf(x):
                        y = (-fp.inf() if fp.signbit(x) else fp.inf())
                    elif x == 0:
                        y = (-0.0 if fp.signbit(x) else 0)
                    else:
                        with fp.MPFixedContext(-8):
                            y = fp.round(x)
            return y

    :func:`fpy2.strategies.simplify` drops the block, which no longer rounds.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(UnfoldSpecial.apply_with_edits(
        func.ast, where=func.rebase(where)
    ))


def unfold_overflow(
    func: Function, where: int | Cursor | None = None
) -> Function:
    """
    Take the bound out of `func`'s rounding contexts and state it as program text.

    Following IEEE 754, for a bounded context ``C`` with unbounded counterpart
    ``U``, and a finite ``x``,

    ``round_C(x) = overflow(sign x)`` when ``|round_U(x)| > maxval``, and
    ``round_U(x)`` otherwise.

    The rewrite turns the bound into an exact comparison on the operand, and
    rounds an operand within it under ``U``.  What overflow produces, and what
    the format makes of NaN and the infinities, are asked of the source
    context; a special value gets a branch only where the rewrite would
    otherwise disagree with it.  A bounded fixed-point format's counterpart is
    :class:`fpy2.MPFixedContext` at the same digit position.

    Applies to a bounded format that rounds deterministically and whose
    overflow is a constant of its own, so neither a wrapping format nor an
    unsigned one is rewritten.  Other contexts are left unchanged, and a
    ``fp.cast`` is not a site: it asserts exactness, which the rewrite would
    not preserve.  See :mod:`fpy2.strategies` for what a rounding site is.

    Run :func:`fpy2.strategies.float_to_fixed` afterwards to lower the
    rounding through its unbounded path.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rewrite: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, taking
        every one at or beneath it. If `None`, rewrite them all. Refused blocks
        take no index; naming one with a cursor says why it was refused.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a candidate this rewrite refuses, or a
        region whose every candidate it refuses; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate block, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    A quantizer that rounds into a bounded float format::

        @fp.fpy(ctx=fp.REAL)
        def quantize(x):
            with fp.FP16:
                y = fp.round(x)
            return y

    ``unfold_overflow(quantize)`` compares, then rounds under the unbounded
    format::

        @fp.fpy(
            ctx=fp.REAL,
        )
        def quantize(x):
            with fp.FP16:
                with fp.REAL:
                    if x >= 65520:
                        y = fp.inf()
                    elif x <= -65520:
                        y = -fp.inf()
                    else:
                        with fp.MPSFloatContext(11, -14):
                            t = fp.round(x)
                        y = t
            return y

    The threshold is not ``maxval``: under ``RNE``, ``65519`` rounds down to
    ``65504``, while the tie at ``65520`` rounds to the even ``65536``.

    :func:`fpy2.strategies.simplify` drops the block, which no longer rounds.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(UnfoldOverflow.apply_with_edits(
        func.ast, where=func.rebase(where)
    ))


def unfold_neg_zero(func: Function, where: int | Cursor | None = None) -> Function:
    """
    Take the signed zero out of `func`'s rounding contexts and state it as
    program text.

    A fixed-point format with ``enable_neg_zero`` keeps the sign of a value
    that rounds to zero.  The rewrite rounds under the same context with
    ``enable_neg_zero=False`` and, where the result is zero, copies the
    operand's sign onto it.  C++ has no integer type with a signed zero, so
    anything targeting integer arithmetic needs the sign out of the format.

    Applies to :class:`fpy2.MPFixedContext` and :class:`fpy2.MPBFixedContext`
    roundings whose format keeps a signed zero and whose behavior the emitted
    program reproduces exactly; others are left unchanged.  Wrapping overflow
    is the common decliner, since a negative operand can wrap to ``+0.0``.
    :class:`fpy2.SMFixedContext` has its signed zero by construction, so it is
    rebuilt as the :class:`fpy2.MPBFixedContext` it derives from;
    :class:`fpy2.FixedContext` has a single zero and is never a candidate.
    A ``fp.cast`` is not a site.  See :mod:`fpy2.strategies` for what a
    rounding site is.

    Run :func:`fpy2.strategies.unfold_overflow` afterwards to state the bound,
    the only edge rule left.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rewrite: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, taking
        every one at or beneath it. If `None`, rewrite them all. Refused blocks
        take no index; naming one with a cursor says why it was refused.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a candidate this rewrite refuses, or a
        region whose every candidate it refuses; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate block, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    A quantizer that rounds into a fixed-point format with a signed zero::

        @fp.fpy(ctx=fp.REAL)
        def quantize(x):
            with fp.MPFixedContext(-8):
                y = fp.round(x)
            return y

    ``unfold_neg_zero(quantize)`` rounds without the signed zero and restores
    the sign::

        @fp.fpy(
            ctx=fp.REAL,
        )
        def quantize(x):
            with fp.MPFixedContext(-8):
                with fp.REAL:
                    with fp.MPFixedContext(-8, enable_neg_zero=False):
                        t = fp.round(x)
                    if t == 0:
                        y = fp.copysign(t, x)
                    else:
                        y = t
            return y

    :func:`fpy2.strategies.simplify` drops the block, which no longer rounds.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(UnfoldNegZero.apply_with_edits(
        func.ast, where=func.rebase(where)
    ))


def float_to_fixed(func: Function, where: int | Cursor | None = None) -> Function:
    """
    Express floating-point rounding in `func` as fixed-point rounding.

    A float format rounds at a digit position that depends on the value.  For
    a format with precision ``P``, subnormal position ``EXP``, largest exponent
    ``EMAX``, and bound ``B``,

    ``round_F(x) = round_A(inf, n, B)(x)``, where
    ``n = clamp(logb(x) - P + 1, EXP, EMAX - P + 1)``.

    The rewrite computes that position under ``fp.REAL`` and rounds under a
    fixed-point context built at it; the value is never scaled.  Values below
    ``emin`` get their own branch with a constant context; NaN, infinities,
    and zeros get another, which assigns what the format makes of each.

    Applies to a float format that rounds deterministically and whose overflow
    a fixed-point round can reproduce; other contexts are left unchanged, and a
    ``fp.cast`` is not a site: it asserts exactness, which the lowering would
    not preserve.  See :mod:`fpy2.strategies` for what a rounding site is.

    Run :func:`fpy2.strategies.rescale_fixed` afterwards to shift the resulting
    fixed-point rounding to digit position zero, where its values are integers.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to lower: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, taking
        every one at or beneath it. If `None`, lower them all. Refused blocks
        take no index; naming one with a cursor says why it was refused.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a candidate this rewrite refuses, or a
        region whose every candidate it refuses; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate block, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    A quantizer that rounds into a float format::

        @fp.fpy(ctx=fp.REAL)
        def quantize(x):
            with fp.FP16:
                y = fp.round(x)
            return y

    ``float_to_fixed(quantize)`` replaces the float rounding with a
    fixed-point one at a computed position::

        @fp.fpy(
            ctx=fp.REAL,
        )
        def quantize(x):
            with fp.FP16:
                with fp.REAL:
                    if fp.isnan(x):
                        y = fp.nan()
                    elif fp.isinf(x):
                        y = (-fp.inf() if fp.signbit(x) else fp.inf())
                    elif x == 0:
                        y = (-0.0 if fp.signbit(x) else 0)
                    else:
                        e = fp.logb(x)
                        if e < -14:
                            with fp.MPBFixedContext(-25, 65504, overflow=fp.OverflowMode.OVERFLOW, enable_inf=True):
                                y = fp.round(x)
                        else:
                            exp = min(max((e - 10), -24), 5)
                            with fp.MPBFixedContext((exp - 1), 65504, overflow=fp.OverflowMode.OVERFLOW, enable_inf=True):
                                y = fp.round(x)
            return y

    :func:`fpy2.strategies.simplify` drops the block, which no longer rounds.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(FloatToFixed.apply_with_edits(
        func.ast, where=func.rebase(where)
    ))


def rescale_fixed(func: Function, where: int | Cursor | None = None) -> Function:
    """
    Rescale fixed-point rounding in `func` to digit position zero.

    A fixed-point context with scale ``n`` represents ``A(inf, n, maxval)``.
    Scaling by ``2**k`` shifts it to
    ``A(inf, n + k, maxval * 2**k)``, and rounding commutes with the shift
    since a power of two is exact.  Each rounding under a fixed-point
    context becomes: scale the operand up under ``fp.REAL``, round under the
    same format at position zero, then scale the result back down under
    ``fp.REAL``.

    Applies to every fixed-point context: :class:`fpy2.FixedContext` and
    :class:`fpy2.SMFixedContext`, which name their position ``scale``, and
    :class:`fpy2.MPFixedContext` and :class:`fpy2.MPBFixedContext`, which
    name it ``nmin``, one position below the scale.  A ``fp.cast`` is a site
    as well; arithmetic never is.  See :mod:`fpy2.strategies` for what a
    rounding site is.

    Declined: a format that substitutes a *finite* value for NaN or an
    infinity (run :func:`fpy2.strategies.unfold_special` first, which takes
    those rules out of the context), and a context whose position is known
    only at run time when the rounding's scope states no constructor call for
    it, such as the function's own annotation.

    Run :func:`fpy2.strategies.simplify` afterwards to fold the scale
    constants into the surrounding expressions.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rescale: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, taking
        every one at or beneath it. If `None`, rescale them all. Refused blocks
        take no index; naming one with a cursor says why it was refused.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a candidate this rewrite refuses, or a
        region whose every candidate it refuses; the message says why.
    TransformReferenceError
        If an explicit `where` names no candidate block, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    A quantizer that rounds into a fixed-point format::

        @fp.fpy(ctx=fp.REAL)
        def quantize(a):
            with fp.FixedContext(True, -16, 32):
                aq = fp.round(a)
            return aq

    ``rescale_fixed(quantize)`` moves the format to position zero, where its
    values are integers, and scales around the round::

        @fp.fpy(
            ctx=fp.REAL,
        )
        def quantize(a):
            with fp.FixedContext(True, -16, 32):
                with fp.FixedContext(True, 0, 32):
                    with fp.REAL:
                        t = (65536 * a)
                    t3 = fp.round(t)
                    with fp.REAL:
                        aq = (fp.rational(1, 65536) * t3)
            return aq

    :func:`fpy2.strategies.simplify` drops the block, which no longer rounds.
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(RescaleFixed.apply_with_edits(
        func.ast, where=func.rebase(where)
    ))


def hoist_scale(
    func: Function,
    where: int | Cursor | None = None,
) -> Function:
    """:class:`fpy2.transform.HoistScale` over *func*: where every element of a
    reduction is scaled by the same factor, the scaling becomes one multiply
    after the reduction instead of one per element.  `sum`, `max` and `min`
    are all reductions for this purpose, under different conditions.

    The reduction is either a comprehension::

        sum([c * e for x in xs])  ->  c * sum([e for x in xs])

    or a loop filling a list, the form after
    :func:`fpy2.strategies.comp_to_loop`, which
    :func:`fpy2.strategies.rescale_fixed` requires.

    The scope must be **exact**, since under a rounding one the partial sums
    round and the two orders disagree.  This is decided per site, so one
    reduction of a function may be rewritten while another is refused.

    The factor must be:

    - **pure**, since it goes from once per element to once;
    - **invariant**: it may not read what the comprehension or the loop binds
      per element;
    - **non-negative**, since a negative factor reorders a selection and signs
      a zero a sum never signed (`sum([])` is `+0.0`, `c * sum([])` is
      `-0.0`);
    - for a selection (`max` or `min`), **non-zero** as well as finite, since
      `0 * inf` is a NaN a selection propagates from any element while
      `c * max(xs)` only computes the selected one.

    Sign is established syntactically: the factor must be a power with a
    positive literal base, which is what `rescale_fixed` emits.  A correct
    factor of another shape is declined.

    Over a list a loop filled, the loop must also write **every** element, and
    the list must be read by nothing but the reduction.  Coverage holds for a
    symbolic length as much as a concrete one.

    Cursors forward across this pass, except an expression cursor inside a
    statement it rewrote: the reduction's own statement, and the one binding
    the product.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which reduction to rewrite: an index counting the reductions this
        rewrite acts on, in visit order, or a cursor or region, taking every
        one at or beneath it. If `None`, rewrite them all. Refused reductions
        take no index; naming one with a cursor says which condition failed.

    Returns
    -------
    Function
        The transformed function.

    Raises
    ------
    TransformDeclined
        If an explicit `where` names a reduction this rewrite refuses; the
        message says why.
    TransformReferenceError
        If an explicit `where` names no such reduction, or a cursor of a
        program this one was not derived from.

    Examples
    --------
    ::

        @fp.fpy(ctx=fp.REAL)
        def scaled_sum(xs: list[fp.Real], k: fp.Real) -> fp.Real:
            if fp.isfinite(k):
                return sum([(2 ** k) * x for x in xs])
            else:
                return 0.0

    ``hoist_scale(scaled_sum)`` yields::

        @fp.fpy(
            ctx=fp.REAL,
        )
        def scaled_sum(xs, k):
            if fp.isfinite(k):
                return ((2 ** k) * sum([x for x in xs]))
            else:
                return 0
    """
    if not isinstance(func, Function):
        raise TypeError(f"Expected a 'Function', got {func}")

    return func.with_edits(
        HoistScale.apply_with_edits(func.ast, func.rebase(where))
    )
