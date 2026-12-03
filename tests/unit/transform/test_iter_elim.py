"""Unit tests for the :class:`fpy2.transform.IterElim` transform."""

import fpy2 as fp

from fpy2.ast.fpyast import Assign, ForStmt, Len, ListRef, Range1
from fpy2.transform import IterElim


def _loop(ast: fp.ast.FuncDef) -> ForStmt:
    return next(s for s in ast.body.stmts if isinstance(s, ForStmt))


class TestIterElim:

    def test_a_for_is_indexed(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            acc = 0
            for x in xs:
                acc = acc + x
            return acc

        out = IterElim.apply(f.ast)
        loop = _loop(out)
        assert isinstance(loop.iterable, Range1) and isinstance(loop.iterable.arg, Len)
        head = loop.body.stmts[0]
        assert isinstance(head, Assign) and isinstance(head.expr, ListRef)
        xs = [1.0, 2.0, 3.0]
        assert f.with_ast(out)(xs) == f(xs)

    def test_a_destructuring_target_reads_the_element(self):
        @fp.fpy(ctx=fp.FP64)
        def f(ps: list[tuple[fp.Real, fp.Real]]) -> fp.Real:
            acc = 0
            for a, b in ps:
                acc = acc + a * b
            return acc

        out = IterElim.apply(f.ast)
        assert isinstance(_loop(out).iterable, Range1)
        ps = [(1.0, 2.0), (3.0, 4.0)]
        assert f.with_ast(out)(ps) == f(ps)

    def test_a_range_is_unchanged(self):
        @fp.fpy(ctx=fp.FP64)
        def f(n: fp.Real) -> fp.Real:
            acc = 0
            for i in range(n):
                acc = acc + i
            return acc

        assert IterElim.apply(f.ast).is_equiv(f.ast)

    def test_a_body_writing_the_source_is_unchanged(self):
        """The loop iterates the list as it was; indexing it would see the
        write."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            acc = 0
            for x in xs:
                xs[0] = x + 1
                acc = acc + x
            return acc

        assert IterElim.apply(f.ast).is_equiv(f.ast)

    def test_a_comprehension_is_unchanged(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            return [x + 1 for x in xs]

        assert IterElim.apply(f.ast).is_equiv(f.ast)
