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

    A correctly-rounded operation is a real computation followed by a rounding,
    so wherever the real result already lies in the target format the two are
    the same function.  :func:`fpy2.strategies.elim_round` reads that identity
    one way, dropping a rounding no one can observe; this reads it the other,
    giving an operation under ``fp.REAL`` a format it can be lowered onto.

    The point is not to add work.  An operation under ``fp.REAL`` names no
    format, so no environment's arithmetic implements it; the same operation
    under ``fp.FP64`` is a hardware multiply.  Inserting the rounding is what
    makes a real-valued specification implementable.

    The sites are individual operations.  A context applies to every operation
    in its block, so an operation is given a format of its own by being lifted
    into a block alone, each operand that is not already a variable bound under
    the original scope first.  One operation therefore gains a rounding and the
    rest of its statement stays exact — and since the inserted rounding is
    verified an identity, it changes no value, so operations can be given
    formats one at a time and in any order.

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
        would round to `ctx`, in visit order, outermost-first, or a cursor,
        which names one exactly, or a statement cursor or region, which takes
        every one at or beneath it. If `None`, round them all. An operation this
        rewrite refuses is not one of them and takes no index; naming it with a
        cursor says why it was refused.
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

    The add is left exact, and `where=0` naming it is declined: the exact sum
    of two 48-digit products needs far more than 53 digits, so rounding it
    would change the result.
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
    context and concrete argument formats, which is what makes rounding
    provably redundant; run :func:`fpy2.strategies.simplify` afterwards
    to clean up the temporaries the rewrite introduces.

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

    ast = RoundElim.apply(func.ast)
    return func.with_ast(ast)


def split_round(
    func: Function, ctx: Context, where: int | Cursor | None = None
) -> Function:
    """
    Expand one rounding in `func` into two that compose to the same answer.

    A correctly-rounded operation is a real computation followed by a rounding.
    Where the pair of formats and modes satisfies the correct-double-rounding
    table, that single rounding equals a rounding to an intermediate followed by
    a rounding to the target, so either may replace the other.
    :func:`fpy2.strategies.elim_round` and :func:`fpy2.strategies.insert_round`
    trade one rounding against none; this trades one against two.

    The point is to implement an operation the environment does not have.  A
    library with no FP32 multiply can compute the product wide under round-to-odd
    and re-round to FP32, and get exactly what the FP32 multiply would have
    given.  That is the recipe this operator is one step of.

    `ctx` is the **intermediate**, not the target: the target is whatever format
    the operation already rounds to, read from the program.
    :func:`fpy2.analysis.format_infer.derive_intermediate` computes a suitable
    intermediate for a target, so a caller need not work out the extra precision
    by hand; pass it an `op` to get one sized for that operation's own rule
    instead of a round-to-odd one.

    The sites are individual rounded operations — the complement of
    :func:`fpy2.strategies.insert_round`'s, which takes the exact ones.  An
    operation is split by being lifted into a block of the intermediate, with an
    explicit rounding back to the target in the enclosing block, since an
    assignment rounds nothing in FPy.

    Most pairs are unsound and refused.  The one rule that holds for arbitrary
    reals covers nine mode pairs of sixty-four, and **round-to-nearest over
    round-to-nearest is not among them** at any width — so a program written in
    ``fp.FP*`` contexts throughout needs one of two narrower rules, each
    depending on *which operation* is split: either the intermediate represents
    the operation's exact result, and then the modes do not matter, or the
    operation is ``+``, ``-``, ``/`` or ``sqrt``, both contexts round to nearest,
    and the intermediate is wide enough for that rule.

    Both need the operand formats, so run
    :func:`fpy2.strategies.monomorphize` first where the arguments carry no
    context — otherwise every site is refused.  Also refused: a scope that rounds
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
        rounding mode. The rewrite is refused wherever the composition would not
        equal the single rounding it replaces.
    where : int | Cursor | None
        Which operation to split: an index counting the operations this rewrite
        would split through `ctx`, in visit order, outermost-first, or a cursor,
        which names one exactly, or a statement cursor or region, which takes
        every one at or beneath it. If `None`, split them all. An operation this
        rewrite refuses is not one of them and takes no index; naming it with a
        cursor says why it was refused.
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

    With ``via = derive_intermediate(fp.FP32)`` — 26 digits under round-to-odd —
    ``split_round(scale, via)`` computes the product there and re-rounds::

        @fp.fpy(
            ctx=fp.FP32,
        )
        def scale(x, y):
            with MPBFloatContext(pmax=26, ..., rm=RoundingMode.RTO):
                t = (x * y)
            return fp.round(t)

    Passing ``fp.FP64`` works too, for a different reason: the exact FP32 product
    is 48 digits, which FP64 holds, so the intermediate rounding is the identity
    and both contexts keep their own round-to-nearest.  So do ``x + y``,
    ``x / y`` and ``fp.sqrt(x)``, by those operations' rules.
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

    A format's answer for NaN, an infinity and a zero is a constant, since a
    special operand is the only way a special reaches the rounding.  So each
    becomes a branch on the operand::

        if fp.isnan(x):
            r = v                 # what the format made of NaN
        elif fp.isinf(x):
            r = w
        elif x == 0:
            r = -0.0 if fp.signbit(x) else 0
        else:
            with C_:              # C, less any rule the branches took over
                r = fp.round(x)

    The surviving rounding is then left an operand that is finite *and*
    non-zero — structure a value-class analysis reads to discharge the guards
    below it, and a format free of NaN is one an integer type can store.

    Stating a special and *shedding* its rule from the format are separate.
    Stating one needs only a statically-known context, since the branch
    assigns what the rounding would have returned.  Shedding needs a format
    that states the rule as a parameter (``enable_nan``/``enable_inf``,
    ``nan_value``/``inf_value``) *and* an agreement check against the source,
    so a format whose overflow *produces* an infinity keeps that rule while
    its branch is still emitted, and a float format is stated but never shed.
    A refusal is neither: a branch cannot refuse a value, and leaving it to
    the rounding refuses it identically — so a format that refuses both
    specials is left unchanged, as is ``REAL``, which rounds exactly.

    Which branches appear is decided per operand, so a class the operand
    cannot hold gets none — which also makes the rewrite idempotent.  A
    ``fp.cast`` is a site as well, substituting a special exactly as a round
    does, and so is a stochastic rounding, since a special never reaches the
    random draw.  See :mod:`fpy2.strategies` for what a rounding site is.

    Run :func:`fpy2.strategies.rescale_fixed` afterwards: a substituted
    constant does not commute with scaling, so the rescale declines a format
    whose ``nan_value``/``inf_value`` is finite — unless this pass has
    already taken those out of the context.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rewrite: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, which takes
        every one at or beneath it. If `None`, rewrite them all. A block this
        rewrite refuses is not one of them and takes no index; naming it with a
        cursor says why it was refused.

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

    A bounded format decides two things at once: which values it represents, and
    what becomes of a value too large for it.  IEEE 754 defines the second in terms
    of the first — round with an unbounded exponent range, then see whether the
    result fits — so for a bounded context ``C`` with unbounded counterpart
    ``U``, and a finite ``x``,

    ``round_C(x) = overflow(sign x)`` when ``|round_U(x)| > maxval``, and
    ``round_U(x)`` otherwise.

    The rewrite turns the bound into an exact comparison on the operand, and
    rounds an operand within it under ``U``.  What
    overflow produces, and what the format makes of NaN and the infinities, are
    asked of the source context rather than assumed; a special value gets a
    branch only where the rewrite would otherwise disagree with it.

    A bounded *fixed-point* format unfolds the same way, its counterpart
    being :class:`fpy2.MPFixedContext` at the same digit position.

    Applies to a bounded format that rounds deterministically and whose
    overflow is a constant of its own: wrapping gives a different answer at
    every magnitude, and an unsigned format states no bound below zero, so
    neither is rewritten.  Other contexts are left unchanged, and a ``fp.cast``
    is not a site: it asserts exactness, which the rewrite would not preserve.
    See :mod:`fpy2.strategies` for what a rounding site is.

    Run :func:`fpy2.strategies.float_to_fixed` afterwards: with no bound left in
    the context, it lowers the rounding through its unbounded path.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rewrite: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, which takes
        every one at or beneath it. If `None`, rewrite them all. A block this
        rewrite refuses is not one of them and takes no index; naming it with a
        cursor says why it was refused.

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
    that rounds to zero: rounding ``-1e-30`` gives ``-0.0``, not ``+0.0``.
    Stated as program text, that rule is the same rounding without the flag,
    plus a sign restoration from the operand::

        with C_:                  # C with enable_neg_zero=False
            t = fp.round(x)
        if t == 0:
            r = fp.copysign(t, x)
        else:
            r = t

    C++ has no integer type with a signed zero, so this one flag decides
    whether a rounding reaches integer storage; anything targeting integer
    arithmetic needs the sign out of the format.

    Applies to :class:`fpy2.MPFixedContext` and :class:`fpy2.MPBFixedContext`
    roundings whose format keeps a signed zero and whose behavior the emitted
    program reproduces exactly; a format it cannot reproduce is left
    unchanged.  Wrapping overflow is the common decliner — it wraps by ordinal
    over the full signed range, so a negative operand can land on ``+0.0``,
    which no sign restoration from the operand gives back.
    :class:`fpy2.SMFixedContext` has its signed zero by construction, so it is
    rebuilt as the :class:`fpy2.MPBFixedContext` it derives from;
    :class:`fpy2.FixedContext` (two's complement) already has a single zero
    and is never a candidate.  A ``fp.cast`` is not a site: it asserts
    exactness, and an exact result never rounds to zero from anything but
    zero.  See :mod:`fpy2.strategies` for what a rounding site is.

    Run :func:`fpy2.strategies.unfold_overflow` afterwards: with the sign rule
    out of the context, the bound is the only edge rule left to state.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rewrite: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, which takes
        every one at or beneath it. If `None`, rewrite them all. A block this
        rewrite refuses is not one of them and takes no index; naming it with a
        cursor says why it was refused.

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

    A float format rounds at a digit position that depends on the value, since
    its values thin out as the magnitude grows.  Once that position is
    computed, the rounding is a fixed-point one: for a format with precision
    ``P``, subnormal position ``EXP``, largest exponent ``EMAX``, and bound
    ``B``,

    ``round_F(x) = round_A(inf, n, B)(x)``, where
    ``n = clamp(logb(x) - P + 1, EXP, EMAX - P + 1)``.

    The rewrite computes that position under ``fp.REAL`` and rounds under a
    fixed-point context built at it.  The value is never scaled and the bound
    is the format's own.  Values below ``emin`` get their own branch, where the
    format is fixed-point already and the context is a constant; NaN,
    infinities, and zeros get another, since ``logb`` is undefined for them —
    each of those is a constant, so the branch assigns what the format makes
    of it.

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
        on, in visit order, outermost-first, or a cursor or region, which takes
        every one at or beneath it. If `None`, lower them all. A block this
        rewrite refuses is not one of them and takes no index; naming it with a
        cursor says why it was refused.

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

    A fixed-point context with scale ``n`` represents the format
    ``A(inf, n, maxval)``.  Scaling by ``2**k`` shifts that format to
    ``A(inf, n + k, maxval * 2**k)``, and rounding commutes with the shift
    since a power of two is exact.  Each rounding under a fixed-point
    context therefore becomes: scale the operand up under ``fp.REAL``,
    round under the same format at position zero, then scale the result
    back down under ``fp.REAL``.

    Applies to every fixed-point context — :class:`fpy2.FixedContext` and
    :class:`fpy2.SMFixedContext`, which name their position ``scale``, and
    :class:`fpy2.MPFixedContext` and :class:`fpy2.MPBFixedContext`, which
    name it ``nmin``, one position below the scale.

    A ``fp.cast`` is a site as well; arithmetic never is, since it does not
    commute with the shift.  See :mod:`fpy2.strategies` for what a rounding
    site is.  A format that substitutes a *finite* value for NaN or an
    infinity is declined — the substitute would have to shift along with the
    format.  Run :func:`fpy2.strategies.unfold_special` first, which takes
    those rules out of the context.

    A context whose position is only known at run time is shifted by editing
    the constructor call it is written as, so a rounding whose scope states no
    such call — the function's own annotation — is declined.

    Run :func:`fpy2.strategies.simplify` afterwards to fold the scale
    constants into the surrounding expressions.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which block to rescale: an index counting the blocks this rewrite acts
        on, in visit order, outermost-first, or a cursor or region, which takes
        every one at or beneath it. If `None`, rescale them all. A block this
        rewrite refuses is not one of them and takes no index; naming it with a
        cursor says why it was refused.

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

    Two shapes, the same rewrite.  A comprehension is the one a program is
    written in::

        sum([c * e for x in xs])  ->  c * sum([e for x in xs])

    and a loop filling a list is what it becomes after
    :func:`fpy2.strategies.comp_to_loop`, which
    :func:`fpy2.strategies.rescale_fixed` requires.

    Algebra, not relocation, so unlike :func:`fpy2.strategies.hoist_invariant`
    it needs an **exact** scope: under a rounding one the partial sums round
    and the two orders disagree -- `sum([3 * x for x in [1e20, 1.0, -1e20]])`
    is `0` under `fp.FP32` and `6.01226e12` the other way round.  It is a
    per-site question, so one reduction of a function may be rewritten while
    another is refused.

    A **selection** -- `max` or `min` -- needs that too, and one thing more.
    It may look as though it should not, since it picks an element rather than
    accumulating and so does not round.  But the *multiply* rounds, and
    `c * x` makes a NaN out of `0 * inf`, which a selection propagates from any
    element while `c * max(xs)` only ever computes the selected one.  So the
    factor must be **non-zero** as well as finite.

    Whichever the reduction, the factor must be:

    - **pure**, since it goes from once per element to once;
    - **invariant** -- it may not read what the comprehension or the loop binds
      per element;
    - **non-negative**.  A negative factor reorders a selection outright, and
      signs a zero a sum never signed: `sum([])` is `+0.0` and `c * sum([])`
      is `-0.0`.

    Sign is established syntactically: the factor must be a power with a
    positive literal base, which is what `rescale_fixed` emits.  A correct
    factor of another shape is declined rather than accepted -- incomplete,
    not unsound.

    Over a list a loop filled there are two further conditions, neither of
    which a comprehension raises: the loop must write **every** element, or an
    unwritten one would be scaled too, and the list must be read by nothing but
    the reduction.  Coverage is decided by the size union-find, so it holds for
    a symbolic length as much as a concrete one.

    Cursors forward across this pass, except an expression cursor inside a
    statement it rewrote -- the reduction's own statement, and the one binding
    the product.

    Parameters
    ----------
    func : Function
        The function to transform.
    where : int | Cursor | None
        Which reduction to rewrite: an index counting the reductions this
        rewrite acts on, in visit order, or a cursor or region, which takes
        every one at or beneath it. If `None`, rewrite them all. A reduction
        this rewrite refuses is not one of them and takes no index; naming it
        with a cursor says which condition failed.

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
