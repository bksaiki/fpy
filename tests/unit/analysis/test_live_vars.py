"""
Unit tests for `LiveVars`: the variables read before they are written.
"""

import math

import fpy2 as fp
from fpy2.analysis import LiveVars
from fpy2.ast import ForStmt, IfStmt, If1Stmt, NamedId, ReturnStmt, WhileStmt

K = 3


@fp.fpy
def _g(x: fp.Real):
    return x + 1


def _names(live: set[NamedId] | frozenset[NamedId]) -> set[str]:
    return {str(n) for n in live}


def _live(f: fp.Function) -> set[str]:
    return _names(LiveVars.analyze(f.ast).live)


def _live_in_body(f: fp.Function) -> set[str]:
    return _names(LiveVars.analyze(f.ast.body).live)


def _live_in_return(f: fp.Function) -> set[str]:
    (ret,) = [s for s in f.ast.body.stmts if isinstance(s, ReturnStmt)]
    return _names(LiveVars.analyze(ret.expr).live)


class TestFunction:
    def test_arguments_are_not_live_in(self):
        @fp.fpy
        def f(x: fp.Real, y: fp.Real):
            return x + y * K
        assert _live(f) == {'K'}

    def test_a_block_keeps_what_it_reads_first(self):
        @fp.fpy
        def f(x: fp.Real, y: fp.Real):
            z = x + y
            return z
        assert _live_in_body(f) == {'x', 'y'}

    def test_a_dead_store_still_reads(self):
        @fp.fpy
        def f(x: fp.Real):
            y = x
            y = 1
            return y
        assert _live_in_body(f) == {'x'}


class TestExpression:
    def test_operands(self):
        @fp.fpy
        def f(x: fp.Real, y: fp.Real):
            return fp.sqrt(x) + y
        assert _live_in_return(f) == {'x', 'y'}

    def test_list_operations(self):
        @fp.fpy
        def f(xs: list[fp.Real], i: fp.Real, j: fp.Real):
            return xs[i] + len(xs[:j])
        assert _live_in_return(f) == {'xs', 'i', 'j'}

    def test_a_comprehension_binds_its_targets(self):
        @fp.fpy
        def f(xs: list[fp.Real], y: fp.Real):
            return [x + y for x in xs]
        assert _live_in_return(f) == {'xs', 'y'}

    def test_a_later_clause_reads_an_earlier_target(self):
        @fp.fpy
        def f(xss: list[list[fp.Real]]):
            return [a for xs in xss for a in xs]
        assert _live_in_return(f) == {'xss'}

    def test_an_attribute_base_is_read(self):
        @fp.fpy
        def f(x: fp.Real):
            return x + math.pi
        assert _live_in_return(f) == {'x', 'math'}

    def test_a_callee_is_not_read(self):
        @fp.fpy
        def f(x: fp.Real):
            return _g(x)
        assert _live_in_return(f) == {'x'}


class TestStatements:
    def test_an_indexed_assignment_reads_the_list(self):
        @fp.fpy
        def f(xs: list[fp.Real], i: fp.Real, v: fp.Real):
            xs[i] = v
            return 0
        assert _live_in_body(f) == {'xs', 'i', 'v'}

    def test_if_without_else_keeps_what_follows(self):
        @fp.fpy
        def f(c: bool, y: fp.Real):
            if c:
                y = 1
            return y
        assert _live_in_body(f) == {'c', 'y'}

    def test_if_with_else_assigning_both_arms(self):
        @fp.fpy
        def f(c: bool, a: fp.Real, b: fp.Real):
            if c:
                y = a
            else:
                y = b
            return y
        assert _live_in_body(f) == {'c', 'a', 'b'}

    def test_for_reads_its_iterable_not_its_target(self):
        @fp.fpy
        def f(xs: list[fp.Real]):
            s = 0
            for x in xs:
                s = s + x
            return s
        assert _live_in_body(f) == {'xs'}

    def test_a_value_carried_to_the_next_iteration_is_live(self):
        @fp.fpy
        def f(xs: list[fp.Real], s: fp.Real):
            t = 0
            for x in xs:
                t = s
                s = x
            return t
        assert _live_in_body(f) == {'xs', 's'}

    def test_while_reads_its_condition(self):
        @fp.fpy
        def f(n: fp.Real):
            i = 0
            while i < n:
                i = i + 1
            return i
        assert _live_in_body(f) == {'n'}

    def test_a_context_reads_its_expression(self):
        @fp.fpy
        def f(x: fp.Real, n: fp.Real):
            with fp.MPFixedContext(n):
                y = fp.round(x)
            return y
        assert _live_in_body(f) == {'x', 'n'}

    def test_an_assert_reads_its_test(self):
        @fp.fpy
        def f(x: fp.Real, y: fp.Real):
            assert x > 0
            return y
        assert _live_in_body(f) == {'x', 'y'}


class TestJoins:
    """What is live at each join: after an `if`, and at a loop's head."""

    def test_after_an_if(self):
        @fp.fpy
        def f(c: bool, x: fp.Real, z: fp.Real):
            y = x
            if c:
                y = 1
            return y + z
        joins = LiveVars.analyze(f.ast).live_at_join
        (stmt,) = [s for s in f.ast.body.stmts if isinstance(s, If1Stmt)]
        assert _names(joins[stmt]) == {'y', 'z'}

    def test_after_an_if_else(self):
        @fp.fpy
        def f(c: bool, x: fp.Real, z: fp.Real):
            if c:
                y = x
            else:
                y = 1
            return y * z
        joins = LiveVars.analyze(f.ast).live_at_join
        (stmt,) = [s for s in f.ast.body.stmts if isinstance(s, IfStmt)]
        assert _names(joins[stmt]) == {'y', 'z'}

    def test_at_a_for_head(self):
        @fp.fpy
        def f(xs: list[fp.Real], z: fp.Real):
            s = 0
            for x in xs:
                s = s + x
            return s * z
        joins = LiveVars.analyze(f.ast).live_at_join
        (stmt,) = [s for s in f.ast.body.stmts if isinstance(s, ForStmt)]
        assert _names(joins[stmt]) == {'s', 'z'}

    def test_at_a_while_head(self):
        @fp.fpy
        def f(n: fp.Real, z: fp.Real):
            i = 0
            while i < n:
                i = i + 1
            return i * z
        joins = LiveVars.analyze(f.ast).live_at_join
        (stmt,) = [s for s in f.ast.body.stmts if isinstance(s, WhileStmt)]
        assert _names(joins[stmt]) == {'i', 'n', 'z'}

    def test_only_joins_are_recorded(self):
        @fp.fpy
        def f(x: fp.Real):
            y = x + 1
            return y
        assert LiveVars.analyze(f.ast).live_at_join == {}

    def test_an_expression_has_none(self):
        @fp.fpy
        def f(c: bool, x: fp.Real):
            return x if c else 0
        (ret,) = f.ast.body.stmts
        assert LiveVars.analyze(ret.expr).live_at_join == {}
