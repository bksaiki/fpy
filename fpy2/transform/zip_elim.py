"""
Rewrite ``zip(...)`` iterables into indexed loops over the source
vectors, removing the need for any backend to materialize an
intermediate list of tuples.

.. code-block:: python

   for a, b in zip(xs, ys):
       BODY

is rewritten to::

   src0 = xs
   src1 = ys
   for i in range(len(src0)):
       a = src0[i]
       b = src1[i]
       BODY

Ordering note: run :class:`ZipElim` *before*
:class:`fpy2.transform.ForUnpack`.  ``ForUnpack`` rewrites
``for (a, b) in iter:`` into ``for t in iter: a, b = t``, which
turns the ``ForStmt``'s target into a :class:`NamedId` and thereby
defeats this transform's guard.

See :mod:`fpy2.transform.iter_elim` for the machinery this shares with
:class:`fpy2.transform.EnumerateElim`, which handles the analogous
``enumerate(...)`` patterns.
"""

from ..analysis import DefineUse, SyntaxCheck
from ..analysis.memo import reuse
from ..ast.fpyast import Expr, FuncDef, UnderscoreId, Zip
from ..utils import Id
from .iter_elim import IterElimInstance, Plan, Slot, plan_for_zip


class _ZipElimInstance(IterElimInstance):
    def _match(self, target: Slot, iterable: Expr) -> tuple[Id, Plan] | None:
        """Fires iff *iterable* is a :class:`Zip` whose element *target* can
        read by indexing the ``zip``'s own arguments: see
        :func:`fpy2.transform.iter_elim.plan_for_zip`."""
        if not isinstance(iterable, Zip):
            return None
        plan = plan_for_zip(list(iterable.args), target)
        return None if plan is None else (UnderscoreId(), plan)


class ZipElim:
    """Rewrite ``zip(...)`` iterables into indexed loops over the
    source vectors.  See the module docstring for the patterns
    recognized and the ordering constraint with
    :class:`fpy2.transform.ForUnpack`."""

    @staticmethod
    def apply(func: FuncDef) -> FuncDef:
        """Apply the transformation to a :class:`FuncDef`.  The input is not
        mutated."""
        if not isinstance(func, FuncDef):
            raise TypeError(f"expected a 'FuncDef', got `{func}`")
        def_use = DefineUse.analyze(func)
        out = _ZipElimInstance(func, def_use).apply()
        out = reuse(func, out)
        SyntaxCheck.check(out, ignore_unknown=True)
        return out
