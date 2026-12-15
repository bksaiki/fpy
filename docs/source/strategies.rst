Scheduling
===================

FPy's scheduling language allows users to transform FPy functions using
various small and reusable strategies. These strategies can be combined
to create more complex transformations.

An explicit ``where`` that names a site a strategy refuses raises
:class:`~fpy2.strategies.TransformDeclined` with the reason, and one that
names no site raises :class:`~fpy2.strategies.TransformReferenceError`;
``where=None`` rewrites every site the strategy can and skips the rest.

.. autoexception:: fpy2.strategies.TransformError

.. autoexception:: fpy2.strategies.TransformDeclined

.. autoexception:: fpy2.strategies.TransformReferenceError

Cursors
-------

A ``where`` may also be a *cursor*: a location that survives the rewrites
around it, so a schedule pins a program point once and aims a whole sequence
of strategies at it. A cursor from an earlier program is forwarded to the
current one on arrival, and one that no longer names anything raises
:class:`~fpy2.strategies.TransformReferenceError` rather than landing
somewhere else.

.. autoclass:: fpy2.strategies.StmtCursor
   :members:

.. autoclass:: fpy2.strategies.BlockCursor
   :members:

.. autoclass:: fpy2.strategies.ExprCursor
   :members:

:func:`~fpy2.strategies.sites` is how a cursor is obtained:

.. autofunction:: fpy2.strategies.sites

.. autofunction:: fpy2.strategies.refusals

A pattern is the other way: :func:`fpy2.rewrite.find` names a location by what
it looks like rather than by counting candidates. See :doc:`rewrite`.

Inspection
----------

A query asks what an expression cursor names: the rounding context it
evaluates under, its inferred format, or the special values it can take.
Each re-runs its analysis on the program it is given, so a schedule can
choose among the cursors :func:`~fpy2.strategies.sites` returns:

.. code-block:: python

    site = sites(split_round, f, ctx=fp.FP64)[0]
    ops = [format_at(f, c) for c in site.children()]

.. autofunction:: fpy2.strategies.context_at

.. autofunction:: fpy2.strategies.format_at

.. autofunction:: fpy2.strategies.value_class_at

Strategies
----------

The available strategies are found in the :mod:`fpy2.strategies` module.

Normal forms
~~~~~~~~~~~~

.. autofunction:: fpy2.strategies.close

.. autofunction:: fpy2.strategies.drop_asserts

.. autofunction:: fpy2.strategies.inline

.. autofunction:: fpy2.strategies.lift_context

.. autofunction:: fpy2.strategies.monomorphize

.. autofunction:: fpy2.strategies.simplify

.. autofunction:: fpy2.strategies.simplify_if

.. autofunction:: fpy2.strategies.single_exit

.. autofunction:: fpy2.strategies.to_anf

.. autofunction:: fpy2.strategies.to_hoistable

Loops
~~~~~

.. autofunction:: fpy2.strategies.comp_to_loop

.. autofunction:: fpy2.strategies.elim_iter

.. autofunction:: fpy2.strategies.fuse

.. autofunction:: fpy2.strategies.hoist_invariant

.. autofunction:: fpy2.strategies.split

.. autofunction:: fpy2.strategies.unfold_enumerate

.. autofunction:: fpy2.strategies.unfold_zip

.. autofunction:: fpy2.strategies.unroll_for

.. autofunction:: fpy2.strategies.unroll_while

Rounding
~~~~~~~~

.. autofunction:: fpy2.strategies.elim_round

.. autofunction:: fpy2.strategies.float_to_fixed

.. autofunction:: fpy2.strategies.hoist_scale

.. autofunction:: fpy2.strategies.insert_round

.. autofunction:: fpy2.strategies.rescale_fixed

.. autofunction:: fpy2.strategies.split_round

.. autofunction:: fpy2.strategies.unfold_neg_zero

.. autofunction:: fpy2.strategies.unfold_overflow

.. autofunction:: fpy2.strategies.unfold_special

Combinators
-----------

A combinator takes a strategy and returns one with the same parameters, so a
schedule tries, repeats or guards a step without writing the loop or the
``try`` itself:

.. code-block:: python

    f = attempt(split_round)(f, fp.FP32, where=c)
    f = repeat(seq(simplify_if, simplify))(f)
    f = foreach(unfold_overflow)(f, sites(unfold_overflow, f))

Declining means raising :class:`~fpy2.strategies.TransformDeclined`; a
:class:`~fpy2.strategies.TransformReferenceError` always propagates.

.. autofunction:: fpy2.strategies.attempt

.. autofunction:: fpy2.strategies.repeat

.. autofunction:: fpy2.strategies.predicate

.. autofunction:: fpy2.strategies.foreach

.. autofunction:: fpy2.strategies.seq

.. autofunction:: fpy2.strategies.first
