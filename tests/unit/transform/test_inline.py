"""
Unit tests for function inlining
"""

import fpy2 as fp

from fpy2.ast import Call
from fpy2.ast.visitor import DefaultVisitor
from fpy2.function import Function


def _count_fpy_calls(ast) -> int:
    """Number of remaining calls to user-defined FPy functions."""
    n = 0

    class _C(DefaultVisitor):
        def _visit_call(self, e, ctx):
            nonlocal n
            if isinstance(e.fn, Function):
                n += 1
            super()._visit_call(e, ctx)

    _C()._visit_function(ast, None)
    return n


class TestFuncInline():

    def assertASTEquiv(self, f: fp.ast.FuncDef, g: fp.ast.FuncDef, msg: str = ''):
        assert f.is_equiv(g), f'AST not equivalent:\nexpect:\n{g.format()}\nactual:\n{f.format()}\n{msg}'

    def test_example1(self):
        @fp.fpy
        def f():
            return fp.rational(1, 3) + fp.rational(1, 3)

        @fp.fpy
        def g():
            return fp.round(2) * f()

        @fp.fpy
        def expect():
            t = (fp.rational(1, 3) + fp.rational(1, 3))
            return (fp.round(2) * t)


        h = fp.transform.FuncInline.apply(g.ast, recursive=False)
        h.name = expect.name
        self.assertASTEquiv(h, expect.ast, 'inlining failed')

    def test_example2(self):
        @fp.fpy
        def f(x: fp.Real):
            return x + fp.rational(1, 3)

        @fp.fpy
        def g(x: fp.Real):
            return fp.round(2) * f(x)

        @fp.fpy
        def expect(x: fp.Real):
            x2: fp.Real = x
            t = (x2 + fp.rational(1, 3))
            return (fp.round(2) * t)

        h = fp.transform.FuncInline.apply(g.ast, recursive=False)
        h.name = expect.name
        self.assertASTEquiv(h, expect.ast, 'inlining failed')


    def test_example3(self):
        @fp.fpy(ctx=fp.REAL)
        def select_ctx(xs: list[fp.Real], p: fp.Real):
            e, _ = fp.libraries.core.max_e(xs)
            n = e - p
            return fp.MPFixedContext(n, fp.RM.RTZ)

        @fp.fpy
        def bna(xs: list[fp.Real], p: fp.Real):
            with select_ctx(xs, p):
                return [fp.round(x) for x in xs]

        @fp.fpy
        def expect(xs: list[fp.Real], p: fp.Real):
            xs4: list[fp.Real] = xs
            p5: fp.Real = p
            with fp.REAL:
                e6, _ = fp.libraries.core.max_e(xs4)
                n7 = (e6 - p5)
                t = fp.MPFixedContext(n7, fp.RM.RTZ)
            with t:
                return [fp.round(x) for x in xs]


        h = fp.transform.FuncInline.apply(bna.ast, recursive=False)
        h.name = expect.name

        h = fp.transform.ConstFold.apply(h, enable_op=False)
        e = fp.transform.ConstFold.apply(expect.ast, enable_op=False)
        self.assertASTEquiv(h, e, 'inlining failed')

    def test_recursive_bottom_up(self):
        """`recursive=True` flattens a multi-level call graph with a
        shared callee, leaving no user-function calls and preserving
        the computed value."""

        @fp.fpy
        def c(x: fp.Real) -> fp.Real:
            return x + 1

        @fp.fpy
        def b(x: fp.Real) -> fp.Real:
            return c(x) * 2

        @fp.fpy
        def a(x: fp.Real) -> fp.Real:
            # `c` is shared: reached via `b` and directly.
            return b(x) + c(x)

        inlined = fp.transform.FuncInline.apply(a.ast, recursive=True)
        # everything user-defined is inlined away
        assert _count_fpy_calls(inlined) == 0
        # value is preserved
        inlined_fn = Function(inlined)
        for xv in (0.0, 1.5, -3.25, 10.0):
            assert a(xv) == inlined_fn(xv)

    def test_a_call_not_evaluated_once_is_refused(self):
        """The body is spliced ahead of the call's statement, so a call its
        statement may skip or repeat is left in place: in a comprehension the
        targets would be unbound, and in a guarded arm the callee's `assert`
        would run on the path the guard excludes."""
        @fp.fpy
        def twice(x: fp.Real) -> fp.Real:
            assert x > 0
            t = x * 2
            return t

        @fp.fpy
        def uses_comp(xs: list[fp.Real]) -> fp.Real:
            ys = [twice(xs[i]) for i in range(len(xs))]
            return ys[0]

        @fp.fpy
        def uses_arm(x: fp.Real) -> fp.Real:
            return twice(x) if x > 0 else 0

        @fp.fpy
        def uses_chain(x: fp.Real) -> bool:
            return x > 0 and twice(x) > 1

        @fp.fpy
        def uses_while_cond(x: fp.Real) -> fp.Real:
            while x > 0 and twice(x) < 10:
                x = x + 1
            return x

        for f, arg in ((uses_comp, [1.0, 2.0]), (uses_arm, -1.0),
                       (uses_chain, -1.0), (uses_while_cond, -1.0)):
            inlined = fp.transform.FuncInline.apply(f.ast, recursive=True)
            assert _count_fpy_calls(inlined) == 1, f'{f.name}: the call should be left alone'
            assert repr(f.with_ast(inlined)(arg)) == repr(f(arg)), f.name

    def test_a_call_outside_the_comprehension_still_inlines(self):
        """The iterables are expressions of the enclosing block, so a call
        there is in an ordinary position and is inlined as usual."""
        @fp.fpy
        def pick(xs: list[fp.Real]) -> fp.Real:
            t = xs[0]
            return t

        @fp.fpy
        def uses_comp(xs: list[fp.Real]) -> fp.Real:
            ys = [x * pick(xs) for x in xs]
            return ys[0]

        inlined = fp.transform.FuncInline.apply(uses_comp.ast, recursive=True)
        fn = uses_comp.with_ast(inlined)
        assert repr(fn([2.0, 3.0])) == repr(uses_comp([2.0, 3.0]))

    def test_a_callee_name_is_never_a_fresh_one(self):
        """Inlined leaves-first, a callee already holds generated names; the
        names its caller generates stay apart from them."""
        @fp.fpy
        def leaf(x: fp.Real) -> fp.Real:
            return x + 1

        @fp.fpy
        def node(x: fp.Real) -> fp.Real:
            return leaf(x) * leaf(x + 2)

        @fp.fpy
        def root(x: fp.Real) -> fp.Real:
            return node(x) + node(x * 3)

        mod = fp.Module()
        mod.add(root)
        mod = mod.map(lambda f: f.with_ast(fp.transform.FuncInline.apply(f.ast, recursive=False)))
        fn = mod.public()[0]
        assert _count_fpy_calls(fn.ast) == 0
        for xv in (0.0, 1.5, -3.0):
            assert fn(xv) == root(xv)
