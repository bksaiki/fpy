"""
Unit tests for `SyntaxCheck`.

- ``TestDuplicateBinding``: a single binding may not bind the same name twice.
- ``TestTargetScope``: `for`/comprehension targets are fresh and loop-scoped.
- ``TestFreeVars``: the free variables given that the function references.
"""

import math

import fpy2 as fp
import pytest

from fpy2.analysis import SyntaxCheck
from fpy2.analysis.syntax_check import FPySyntaxError
from fpy2.utils import NamedId

K = 3
J = 4


@fp.fpy
def _g(x: fp.Real):
    return x + 1


class TestDuplicateBinding:
    def test_duplicate_tuple_assign(self):
        with pytest.raises(FPySyntaxError, match='duplicate identifier'):
            @fp.fpy
            def f(t: tuple[fp.Real, fp.Real]):
                x, x = t
                return x

    def test_duplicate_nested_tuple_assign(self):
        with pytest.raises(FPySyntaxError, match='duplicate identifier'):
            @fp.fpy
            def f(t: tuple[fp.Real, tuple[fp.Real, fp.Real]]):
                a, (b, a) = t
                return a

    def test_duplicate_for_target(self):
        with pytest.raises(FPySyntaxError, match='duplicate identifier'):
            @fp.fpy
            def f(xs: list[tuple[fp.Real, fp.Real]]):
                s = 0
                for a, a in xs:
                    s = s + a
                return s

    def test_duplicate_comprehension_target(self):
        with pytest.raises(FPySyntaxError, match='duplicate identifier'):
            @fp.fpy
            def f(xs: list[tuple[fp.Real, fp.Real]]):
                return [a for a, a in xs]

    def test_repeated_wildcard_allowed(self):
        @fp.fpy
        def f(t: tuple[fp.Real, fp.Real]):
            _, _ = t
            return 1

        assert f((1, 2)) == 1

    def test_rebinding_across_assignments_allowed(self):
        @fp.fpy
        def f(t: tuple[fp.Real, fp.Real]):
            x, y = t
            x, z = t
            return x + y + z

        assert f((1, 2)) == 5


class TestTargetScope:
    """A `for`/comprehension target must be fresh and does not escape its loop."""

    def test_target_shadowing_argument(self):
        with pytest.raises(FPySyntaxError, match='shadows an existing definition'):
            @fp.fpy
            def f(x: fp.Real, xs: list[fp.Real]):
                for x in xs:
                    x = x + 1
                return x

    def test_target_shadowing_assignment(self):
        with pytest.raises(FPySyntaxError, match='shadows an existing definition'):
            @fp.fpy
            def f(xs: list[fp.Real]):
                a = 0
                for a in xs:
                    pass
                return a

    def test_nested_comprehension_clauses_must_differ(self):
        with pytest.raises(FPySyntaxError, match='shadows an existing definition'):
            @fp.fpy
            def f(xs: list[fp.Real]):
                return [a for a in xs for a in xs]

    def test_comprehension_target_shadowing_enclosing_loop(self):
        with pytest.raises(FPySyntaxError, match='shadows an existing definition'):
            @fp.fpy
            def f(xs: list[fp.Real]):
                ys = [0.0]
                for v in xs:
                    ys = [v * 2 for v in xs]
                return ys

    def test_target_not_visible_after_the_loop(self):
        with pytest.raises(FPySyntaxError, match='unbound variable `v`'):
            @fp.fpy
            def f(xs: list[fp.Real]):
                for v in xs:
                    pass
                return v

    def test_sibling_loops_may_reuse_a_target(self):
        # the first loop's target went out of scope, so this is not a shadow
        @fp.fpy
        def f(xs: list[fp.Real], ys: list[fp.Real]):
            s = 0
            for v in xs:
                s = s + v
            for v in ys:
                s = s + v
            return s

        assert f([1, 2], [3, 4]) == 10

    def test_earlier_loop_temp_does_not_block_a_later_target(self):
        # `t` is bound on only some paths after the first loop, so it cannot be
        # read and is not a definition the second target shadows
        @fp.fpy
        def f(xs: list[fp.Real]):
            s = 0
            for a in xs:
                t = a * 2
                s = s + t
            for t in xs:
                s = s + t
            return s

        assert f([1, 2]) == 9

    def test_context_target_in_a_loop_does_not_block_a_later_target(self):
        @fp.fpy
        def f(xs: list[fp.Real]):
            s = 0
            for a in xs:
                with fp.FP64 as c:
                    s = fp.round(s + a)
            for c in xs:
                s = s + c
            return s

        assert f([1, 2]) == 6

    def test_loop_body_assign_of_the_target_does_not_escape(self):
        # the shape `ZipElim` / `EnumerateElim` / `ForUnroll` emit: the target
        # becomes a body-local `Assign`, which must not block a later loop
        @fp.fpy
        def f(xs: list[fp.Real]):
            s = 0
            for i in range(len(xs)):
                a = xs[i]
                s = s + a
            for a in xs:
                s = s + a
            return s

        assert f([1, 2]) == 6

    def test_sibling_comprehension_may_reuse_a_loop_target(self):
        @fp.fpy
        def f(xs: list[fp.Real]):
            s = 0
            for v in xs:
                s = s + v
            return [v * s for v in xs]

        assert f([1, 2]) == [3, 6]


class TestFreeVars:
    def test_the_referenced_subset(self):
        @fp.fpy
        def f(x: fp.Real):
            return _g(x) * K + math.pi
        given = {NamedId(n) for n in ('_g', 'K', 'J', 'math')}
        result = SyntaxCheck.check(f.ast, free_vars=given)
        assert {str(v) for v in result.free_vars} == {'_g', 'K', 'math'}

    def test_the_decorator_records_them(self):
        @fp.fpy
        def f(x: fp.Real):
            return _g(x) * K
        assert {str(v) for v in f.ast.free_vars} == {'_g', 'K'}
