"""Unit tests for :class:`fpy2.analysis.DefineUse`.

Regression coverage for the loop-cond def-use bug: a ``while`` cond's
uses of loop-mutated variables must resolve through the loop-header
phi (not the pre-loop ``AssignDef``), otherwise downstream optimisers
fold the cond against a stale pre-loop value.
"""

import fpy2 as fp

from fpy2.analysis import DefineUse, PhiDef, AssignDef
from fpy2.ast import Compare, NamedId, Var, WhileStmt


def _find_while(block):
    for s in block.stmts:
        if isinstance(s, WhileStmt):
            return s
        for attr in ('body', 'ift', 'iff'):
            sub = getattr(s, attr, None)
            if sub is not None:
                r = _find_while(sub)
                if r is not None:
                    return r
    return None


class TestWhileCondResolution:
    """The ``while``-cond's uses of loop-mutated variables resolve
    through the loop-header phi."""

    def test_cond_var_resolves_to_phi(self):
        @fp.fpy
        def f(n: fp.Real) -> fp.Real:
            with fp.FP64:
                i = 0
                while i < n:
                    i = i + 1
                return i

        du = DefineUse.analyze(f.ast)
        whl = _find_while(f.ast.body)
        assert whl is not None

        cond = whl.cond
        assert isinstance(cond, Compare)
        i_in_cond = cond.args[0]
        assert isinstance(i_in_cond, Var)

        d = du.find_def_from_use(i_in_cond)
        assert isinstance(d, PhiDef), (
            f'cond Var(i) should resolve to the loop-header phi; '
            f'got {type(d).__name__}'
        )
        assert d.is_loop, 'phi should be a loop phi'

    def test_cond_var_not_mutated_resolves_to_outer_def(self):
        """A while-cond reference to a variable that *isn't* mutated
        in the body still resolves to the pre-loop def — only mutated
        variables get a header phi."""
        @fp.fpy
        def f(n: fp.Real) -> fp.Real:
            with fp.FP64:
                i = 0
                while i < n:
                    i = i + 1
                return i

        du = DefineUse.analyze(f.ast)
        whl = _find_while(f.ast.body)
        cond = whl.cond
        # ``n`` is not mutated in the body — should resolve to its
        # argument AssignDef directly.
        n_in_cond = cond.args[1]
        d = du.find_def_from_use(n_in_cond)
        assert isinstance(d, AssignDef)
        assert not isinstance(d, PhiDef)


class TestConstFoldOnLoopCond:
    """End-to-end: with the fix, :class:`ConstFold` no longer folds
    the cond against a stale pre-loop value."""

    def test_cond_does_not_fold_to_pre_loop_value(self):
        from fpy2.transform import ConstFold
        from fpy2.ast import BoolVal, Integer

        @fp.fpy
        def f(n: fp.Real) -> fp.Real:
            with fp.FP64:
                i = 0
                while i < n:
                    i = i + 1
                return i

        folded = ConstFold.apply(f.ast)
        whl = _find_while(folded.body)
        # The cond should still be a Compare (not folded to a BoolVal),
        # and its first arg should still be Var(i) (not Integer(0)).
        assert isinstance(whl.cond, Compare), \
            f'cond should stay Compare; got {type(whl.cond).__name__}'
        first = whl.cond.args[0]
        assert isinstance(first, Var), \
            f'cond Var(i) should stay Var; got {type(first).__name__}'

    def test_runtime_preserved(self):
        from fpy2.transform import ConstFold

        @fp.fpy
        def f(n: fp.Real) -> fp.Real:
            with fp.FP64:
                i = 0
                while i < n:
                    i = i + 1
                return i

        folded = ConstFold.apply(f.ast)
        # Wrap the folded AST back as a callable Function via the
        # original.  Re-execute and compare.
        g = f.with_ast(folded)
        for n in (0.0, 1.0, 3.0, 10.0):
            assert float(f(n, ctx=fp.FP64)) == float(g(n, ctx=fp.FP64)), \
                f'runtime mismatch at n={n}'


class TestTerminatedBranchJoin:
    """A branch that returns is not a predecessor of the join, so a name the
    surviving branch alone introduces still reaches the code after the ``if``.
    Before the fix, ``ReachingDefs`` dropped it and ``DefineUse`` raised a bare
    ``KeyError`` on the use.
    """

    def test_ift_returns_iff_introduces(self):
        @fp.fpy
        def f(c: bool):
            if c:
                return 0
            else:
                y = 1
            return y

        DefineUse.analyze(f.ast)
        assert f(True) == 0 and f(False) == 1

    def test_iff_returns_ift_introduces(self):
        @fp.fpy
        def f(c: bool):
            if c:
                y = 1
            else:
                return 0
            return y

        DefineUse.analyze(f.ast)
        assert f(True) == 1 and f(False) == 0

    def test_both_inner_branches_return(self):
        # the outer `ift` terminates only because the nested `if` does
        @fp.fpy
        def f(c: bool, d: bool):
            if c:
                if d:
                    return 0
                else:
                    return 1
            else:
                y = 2
            return y

        DefineUse.analyze(f.ast)
        assert f(True, False) == 1 and f(False, False) == 2

    def test_context_body_returns(self):
        @fp.fpy
        def f(c: bool):
            if c:
                with fp.FP64:
                    return 0
            else:
                y = 1
            return y

        DefineUse.analyze(f.ast)
        assert f(False) == 1

    def test_intro_gets_a_phi(self):
        # `cpp/variables` hoists a declaration before the `if` its class joins
        # at, so the join must have a phi or the name is declared inside the branch
        @fp.fpy
        def f(c: bool):
            if c:
                return 0
            else:
                y = 1
            return y

        info = DefineUse.analyze(f.ast)
        stmt = f.ast.body.stmts[0]
        phis = {str(p.name): p for p in info.phis[stmt]}
        assert 'y' in phis

    def test_redefinition_keeps_its_two_operand_phi(self):
        # `x` exists before the `if`, so the surviving branch's redefinition
        # still merges the normal way -- the storage classes must stay unified
        @fp.fpy
        def f(c: bool):
            x = 100000
            if c:
                return 0
            else:
                x = 1
            return x

        info = DefineUse.analyze(f.ast)
        stmt = f.ast.body.stmts[1]
        phis = {str(p.name): p for p in info.phis[stmt]}
        assert 'x' in phis and phis['x'].lhs != phis['x'].rhs
        assert f(False) == 1


class TestMergesOnlyLiveNames:
    """A join merges only the names live after it: a merge nothing reads would
    still make its operands one object."""

    def test_a_dead_rebinding_is_not_merged(self):
        @fp.fpy
        def f(x: fp.Real, c: bool) -> fp.Real:
            if c:
                r = x
            else:
                x = x * 2
                r = x + 1
            return r

        info = DefineUse.analyze(f.ast)
        phis = {str(p.name) for p in info.phis[f.ast.body.stmts[0]]}
        assert phis == {'r'}

    def test_the_back_edge_keeps_a_name_live(self):
        """``y`` is not read after the loop, but the next iteration reads it."""
        @fp.fpy
        def f(x: fp.Real) -> fp.Real:
            y = x
            z = 0
            while z < 10:
                z = z + y
                if z > 5:
                    y = y * 2
            return z

        info = DefineUse.analyze(f.ast)
        loop = _find_while(f.ast.body)
        inner = loop.body.stmts[1]
        assert 'y' in {str(p.name) for p in info.phis[inner]}
        assert 'y' in {str(p.name) for p in info.phis[loop]}


class TestAssertMessage:
    """An `assert`'s message is an expression like any other."""

    def test_a_comprehension_in_the_message_defines_its_target(self):
        @fp.fpy
        def f(xs: list[fp.Real], c: bool) -> bool:
            assert c, any([x > 0 for x in xs])
            return c

        info = DefineUse.analyze(f.ast)
        assert any(str(d.name) == 'x' for d in info.defs)
