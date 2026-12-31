"""
Unit tests for ``Ast.is_equiv`` — structural equivalence of AST nodes.

``is_equiv`` is load-bearing beyond its own tests: every transform suite uses
it to assert "this pass left the function alone", so a node that compares
sloppily silently weakens those assertions.  Two shapes have gone wrong here:

- comparing an optional sub-expression with ``==``, which is *identity* for an
  ``Expr`` and so reports structurally-equal nodes as different (a false
  negative — the pass looks like it changed something when it didn't); and
- forgetting a field entirely, which reports different nodes as equivalent (a
  false positive — the more dangerous direction, since a negative test then
  passes even when a pass mangled that field).

Both are covered below.  See ``_opt_is_equiv`` in ``fpy2/ast/fpyast.py``.
"""

import fpy2 as fp

from fpy2.ast import ForeignVal
from fpy2.ast.visitor import DefaultTransformVisitor


def _last_expr(f: fp.Function):
    """The expression returned by *f*'s final statement."""
    return f.ast.body.stmts[-1].expr


def _first_stmt(f: fp.Function):
    return f.ast.body.stmts[0]


class TestListSliceIsEquiv:
    """A slice compares on *both* bounds.

    ``stop`` used to be skipped: the method returned inside the ``start``
    match, so ``xs[1:3]`` reported equivalent to ``xs[1:5]`` and to ``xs[1:]``.
    """

    def test_differing_stop_is_not_equivalent(self):
        @fp.fpy
        def a(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[1:3]

        @fp.fpy
        def b(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[1:5]

        assert not _last_expr(a).is_equiv(_last_expr(b))

    def test_absent_stop_is_not_equivalent_to_present(self):
        @fp.fpy
        def a(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[1:3]

        @fp.fpy
        def b(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[1:]

        assert not _last_expr(a).is_equiv(_last_expr(b))
        assert not _last_expr(b).is_equiv(_last_expr(a))

    def test_absent_start_is_not_equivalent_to_present(self):
        @fp.fpy
        def a(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[1:3]

        @fp.fpy
        def b(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[:3]

        assert not _last_expr(a).is_equiv(_last_expr(b))
        assert not _last_expr(b).is_equiv(_last_expr(a))

    def test_both_bounds_absent_are_equivalent(self):
        @fp.fpy
        def a(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[:]

        @fp.fpy
        def b(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[:]

        assert _last_expr(a).is_equiv(_last_expr(b))

    def test_survives_a_no_op_rebuild(self):
        @fp.fpy
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            return xs[1:3]

        rebuilt = DefaultTransformVisitor()._visit_function(f.ast, None)
        assert rebuilt.is_equiv(f.ast)


class TestNaryOpIsEquiv:
    """An n-ary operation compares its argument count: ``zip`` stops at the
    shorter argument list, so ``max(x, y)`` reported equivalent to
    ``max(x, y, z)``."""

    def test_differing_arity_is_not_equivalent(self):
        @fp.fpy
        def a(x: fp.Real, y: fp.Real, z: fp.Real) -> fp.Real:
            return max(x, y)

        @fp.fpy
        def b(x: fp.Real, y: fp.Real, z: fp.Real) -> fp.Real:
            return max(x, y, z)

        assert not _last_expr(a).is_equiv(_last_expr(b))
        assert not _last_expr(b).is_equiv(_last_expr(a))


class TestAssertStmtIsEquiv:
    """An assertion compares its message structurally, not by identity.

    ``self.msg == other.msg`` on an ``Expr`` is an identity check, so any
    ``DefaultTransformVisitor`` pass — which rebuilds every node — reported a
    message-carrying assert as changed even when it was untouched.
    """

    def test_survives_a_no_op_rebuild(self):
        @fp.fpy
        def f():
            assert 0 == 0, "a message"
            return 0

        rebuilt = DefaultTransformVisitor()._visit_function(f.ast, None)
        assert rebuilt.is_equiv(f.ast)

    def test_differing_messages_are_not_equivalent(self):
        @fp.fpy
        def f():
            assert 0 == 0, "one"
            return 0

        @fp.fpy
        def g():
            assert 0 == 0, "two"
            return 0

        assert not _first_stmt(f).is_equiv(_first_stmt(g))

    def test_message_and_no_message_are_not_equivalent(self):
        @fp.fpy
        def f():
            assert 0 == 0, "a message"
            return 0

        @fp.fpy
        def g():
            assert 0 == 0
            return 0

        assert not _first_stmt(f).is_equiv(_first_stmt(g))
        assert not _first_stmt(g).is_equiv(_first_stmt(f))

    def test_no_messages_are_equivalent(self):
        @fp.fpy
        def f():
            assert 0 == 0
            return 0

        rebuilt = DefaultTransformVisitor()._visit_function(f.ast, None)
        assert rebuilt.is_equiv(f.ast)


class TestAssignIsEquiv:
    """An assignment compares its type annotation: one that differs only
    there was reported equivalent."""

    def test_differing_annotations_are_not_equivalent(self):
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            y: fp.Real = x
            return y

        @fp.fpy
        def g(x: fp.Real) -> fp.Real:
            y = x
            return y

        assert not _first_stmt(f).is_equiv(_first_stmt(g))
        assert not _first_stmt(g).is_equiv(_first_stmt(f))

    def test_survives_a_no_op_rebuild(self):
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            y: fp.Real = x
            return y

        rebuilt = DefaultTransformVisitor()._visit_function(f.ast, None)
        assert rebuilt.is_equiv(f.ast)


class TestForeignValIsEquiv:
    """A host value compares by type as well as by ``==``, under which ``1``,
    ``1.0`` and ``True`` are equal."""

    def test_equal_values_of_different_types_are_not_equivalent(self):
        one, one_float, true = (ForeignVal(v, None) for v in (1, 1.0, True))
        assert not one.is_equiv(one_float)
        assert not one.is_equiv(true)
        assert not one_float.is_equiv(true)

    def test_equal_values_of_one_type_are_equivalent(self):
        assert ForeignVal(1, None).is_equiv(ForeignVal(1, None))
        assert ForeignVal(fp.FP32, None).is_equiv(ForeignVal(fp.FP32, None))
