"""
Unit tests for `Module`.
"""

import pytest

import titanfp.fpbench.fpcast as fpc

import fpy2 as fp

from fpy2 import CppCompiler, FPCoreCompiler, Module
from fpy2.types import RealType


# ----------------------------------------------------------------------
# Helpers: a small call graph — top -> {mid, leaf}, mid -> leaf.


def _funcs():
    @fp.fpy
    def leaf(x: fp.Real) -> fp.Real:
        return x + 1

    @fp.fpy
    def mid(x: fp.Real) -> fp.Real:
        return leaf(x) * 2

    @fp.fpy
    def top(x: fp.Real) -> fp.Real:
        return mid(x) + leaf(x)  # leaf reached via mid and directly

    return leaf, mid, top


class TestRegistration:
    def test_name_defaults_to_func_name(self):
        _, _, top = _funcs()
        m = Module()
        m.add(top)
        assert 'top' in m
        assert m.get('top').func is top
        assert len(m) == 1

    def test_explicit_name(self):
        _, _, top = _funcs()
        m = Module()
        m.add(top, name='entry')
        assert 'entry' in m and 'top' not in m
        assert m.get('entry').func is top

    def test_duplicate_name_raises(self):
        _, _, top = _funcs()
        m = Module()
        m.add(top)
        with pytest.raises(ValueError):
            m.add(top)

    def test_same_function_two_names_ok(self):
        _, _, top = _funcs()
        m = Module()
        m.add(top, name='a')
        m.add(top, name='b')
        assert len(m) == 2
        # public dedupes by identity
        assert m.public() == [top]

    def test_non_function_raises(self):
        m = Module()
        with pytest.raises(TypeError):
            m.add(object())  # type: ignore[arg-type]

    def test_bad_ctx_raises(self):
        _, _, top = _funcs()
        m = Module()
        with pytest.raises(TypeError):
            m.add(top, ctx='FP64')  # type: ignore[arg-type]

    def test_arg_types_length_mismatch_raises(self):
        _, _, top = _funcs()  # top has 1 arg
        m = Module()
        with pytest.raises(ValueError):
            m.add(top, arg_types=[RealType(fp.FP64), RealType(fp.FP64)])

    def test_monomorphization_spec_stored(self):
        _, _, top = _funcs()
        m = Module()
        m.add(top, ctx=fp.FP64, arg_types=[RealType(fp.FP64)])
        e = m.get('top')
        assert e.ctx is fp.FP64
        assert e.arg_types == (RealType(fp.FP64),)

    def test_iteration_order(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        m.add(mid)
        assert [e.name for e in m] == ['top', 'mid']


class TestPublicPrivate:
    def test_private_derived_from_call_chain(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        assert m.public() == [top]
        assert {f.name for f in m.private()} == {'mid', 'leaf'}
        assert m.functions() == [top] + m.private()

    def test_private_is_leaves_first(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        order = [f.name for f in m.private()]
        # leaf (a leaf) precedes mid (its caller)
        assert order.index('leaf') < order.index('mid')

    def test_shared_callee_deduped(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        names = [f.name for f in m.private()]
        assert names.count('leaf') == 1

    def test_public_wins_over_private(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        m.add(mid)  # mid is also a callee of top, but it's registered
        assert {f.name for f in m.public()} == {'top', 'mid'}
        # mid is no longer private; only leaf is
        assert [f.name for f in m.private()] == ['leaf']

    def test_leaf_only_module_has_no_private(self):
        leaf, _, _ = _funcs()
        m = Module()
        m.add(leaf)
        assert m.public() == [leaf]
        assert m.private() == []

    def test_derivation_invalidated_on_add(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(mid)
        assert {f.name for f in m.functions()} == {'mid', 'leaf'}
        # adding `top` must surface it in the recomputed view
        m.add(top)
        assert {f.name for f in m.functions()} == {'top', 'mid', 'leaf'}


def _fpy_callees(func):
    """Callee `Function`s referenced in a function's body."""
    from fpy2.ast.visitor import DefaultVisitor
    from fpy2.function import Function

    out = []

    class _C(DefaultVisitor):
        def _visit_call(self, e, ctx):
            if isinstance(e.fn, Function):
                out.append(e.fn)
            super()._visit_call(e, ctx)

    _C()._visit_function(func.ast, None)
    return out


class TestMap:
    def test_returns_new_module_original_unchanged(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        before = m.public() + m.private()
        m2 = m.map(lambda f: fp.strategies.monomorphize(f, fp.FP32))
        assert m2 is not m
        # original module's functions are untouched (same objects)
        assert m.public() + m.private() == before
        assert all(a is not b for a, b in zip(before, m2.functions()))

    def test_an_identity_map_keeps_every_function(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        m2 = m.map(lambda f: f.with_ast(fp.transform.ConstFold.apply(f.ast)))
        assert all(a is b for a, b in zip(m.functions(), m2.functions()))

    def test_a_new_runtime_is_kept(self):
        _, _, top = _funcs()
        m = Module()
        m.add(top)
        rt = fp.BytecodeInterpreter()
        m2 = m.map(lambda f: f.with_rt(rt))
        assert all(f.runtime is rt for f in m2.functions())

    def test_preserves_public_entries(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top, name='entry', ctx=fp.FP64)
        m2 = m.map(lambda f: f)
        assert [e.name for e in m2] == ['entry']
        assert m2.get('entry').ctx is fp.FP64
        assert {f.name for f in m2.private()} == {'mid', 'leaf'}

    def test_leaf_matches_direct_transform(self):
        # for a leaf (no calls), map's rebinding is a no-op, so the module
        # result is structurally identical to applying the transform directly.
        leaf, _, _ = _funcs()
        m = Module()
        m.add(leaf)
        T = lambda f: f.with_ast(fp.transform.ConstFold.apply(f.ast, enable_op=False))
        direct = fp.transform.ConstFold.apply(leaf.ast, enable_op=False)
        through = m.map(T).get('leaf').func.ast
        assert through.is_equiv(direct)

    def test_a_changed_leaf_rebuilds_exactly_its_callers(self):
        leaf, mid, top = _funcs()

        @fp.fpy
        def other(x: fp.Real) -> fp.Real:
            return x - 1

        m = Module()
        m.add(top)
        m.add(other)
        pin = lambda f: fp.strategies.monomorphize(f, fp.FP32) if f.name == 'leaf' else f
        m2 = m.map(pin)
        old = {f.name: f for f in m.functions()}
        new = {f.name: f for f in m2.functions()}
        assert new['other'] is old['other']
        for name in ('leaf', 'mid', 'top'):
            assert new[name] is not old[name], name
        # every caller points at the rebuilt callee, not the stale original
        for caller in m2.functions():
            for callee in _fpy_callees(caller):
                assert callee is new[callee.name]

    def test_preserves_semantics(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        T = lambda f: f.with_ast(fp.transform.ConstFold.apply(f.ast, enable_op=False))
        new_top = m.map(T).get('top').func
        for xv in (0.0, 1.5, -3.25, 10.0):
            assert top(xv) == new_top(xv)

    def test_funcinline_through_module(self):
        # a transform that changes call structure: after inlining, the public
        # entry has no remaining FPy calls, and semantics are preserved.
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        m2 = m.map(lambda f: f.with_ast(fp.transform.FuncInline.apply(f.ast)))
        new_top = m2.get('top').func
        assert _fpy_callees(new_top) == []
        for xv in (0.0, 1.5, -3.25, 10.0):
            assert top(xv) == new_top(xv)


def _pin(f):
    return fp.strategies.monomorphize(f, fp.FP32)


def _by_name(m):
    return {f.name: f for f in m.functions()}


class TestUpdate:
    def test_a_leaf_rebuilds_its_callers_and_nothing_else(self):
        leaf, mid, top = _funcs()

        @fp.fpy
        def other(x: fp.Real) -> fp.Real:
            return x - 1

        m = Module()
        m.add(top)
        m.add(other)
        m2 = m.update(leaf, _pin)
        old, new = _by_name(m), _by_name(m2)
        assert new['other'] is old['other']
        for name in ('leaf', 'mid', 'top'):
            assert new[name] is not old[name], name
        for caller in m2.functions():
            for callee in _fpy_callees(caller):
                assert callee is new[callee.name]

    def test_only_the_target_is_transformed(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        m2 = m.update(mid, _pin)
        old, new = _by_name(m), _by_name(m2)
        assert new['leaf'] is old['leaf']
        assert new['mid'].ast.meta != old['mid'].ast.meta
        assert new['top'].ast.meta == old['top'].ast.meta

    def test_a_public_under_two_names_updates_both(self):
        leaf, _, _ = _funcs()
        m = Module()
        m.add(leaf, name='a')
        m.add(leaf, name='b')
        m2 = m.update(leaf, _pin)
        assert m2.get('a').func is m2.get('b').func is not leaf

    def test_two_functions_sharing_a_body_stay_apart(self):
        leaf, _, _ = _funcs()
        twin = leaf.with_ast(leaf.ast)
        m = Module()
        m.add(leaf, name='a')
        m.add(twin, name='b')
        assert m.functions() == [leaf, twin]
        m2 = m.update(twin, _pin)
        assert m2.get('a').func is leaf
        assert m2.get('b').func is not twin

    def test_a_stale_handle_resolves_through_each_update(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        m2 = m.update(leaf, _pin)
        m3 = m2.update(top, _pin)
        # `mid` was rebuilt once, then untouched
        m4 = m3.update(mid, lambda f: f.with_ast(fp.transform.ConstFold.apply(f.ast)))
        assert _by_name(m4)['mid'] is _by_name(m3)['mid']
        m5 = m4.update(leaf, lambda f: f)
        assert _by_name(m5)['leaf'] is _by_name(m2)['leaf']

    def test_an_unknown_function_raises(self):
        leaf, _, top = _funcs()
        m = Module()
        m.add(leaf)
        with pytest.raises(ValueError):
            m.update(top, _pin)

    def test_inlining_drops_the_callee(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(mid)
        m2 = m.update(mid, fp.strategies.inline)
        assert m2.private() == []
        with pytest.raises(ValueError):
            m2.update(leaf, _pin)

    def test_a_handle_from_before_specialization_raises(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top, ctx=fp.FP64)
        with pytest.raises(ValueError):
            m.specialized().update(top, _pin)

    def test_a_cursor_into_a_caller_still_forwards(self):
        from fpy2.strategies import ExprCursor, FuncBody

        leaf, mid, _ = _funcs()
        m = Module()
        m.add(mid)
        site = ExprCursor(mid.ast, FuncBody().stmt(0).expr('expr').expr('args', 0))
        m2 = m.update(leaf, _pin)
        assert m2.get('mid').func.forward(site).resolve().fn is _by_name(m2)['leaf']


def _fpc_funcs():
    """Constant-free functions (FPCore rejects bare unrounded constants)."""
    @fp.fpy
    def helper(x: fp.Real) -> fp.Real:
        return x + x

    @fp.fpy
    def entry(x: fp.Real) -> fp.Real:
        return helper(x)

    return helper, entry


class TestCompileModule:
    def test_cpp_compiles_module(self):
        # ``compile_module`` and the older ``unit().add()`` path no longer
        # produce identical output (compile_module routes through
        # ``Specialize``, which mangles callee names differently than
        # cpp's internal ``_discover_specializations``).  Just check the
        # new pipeline emits a coherent translation unit.
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top, ctx=fp.FP64, arg_types=[RealType(fp.FP64)])

        out = CppCompiler().compile_module(m)
        assert 'top' in out
        # callees come out under mangled (private) names
        assert 'mid__' in out and 'leaf__' in out

    def test_cpp_rejects_non_module(self):
        with pytest.raises(TypeError):
            CppCompiler().compile_module(object())  # type: ignore[arg-type]

    def test_cpp_compiles_mapped_module(self):
        # map + compile compose: a mapped module still compiles
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top, ctx=fp.FP64, arg_types=[RealType(fp.FP64)])
        m2 = m.map(lambda f: f.with_ast(fp.transform.FuncInline.apply(f.ast)))
        out = CppCompiler().compile_module(m2)
        assert 'top' in out

    def test_fpc_returns_fpcore_per_entry(self):
        helper, entry = _fpc_funcs()
        m = Module()
        m.add(entry)
        m.add(helper, name='helper_pub')
        out = FPCoreCompiler().compile_module(m)
        assert sorted(out.keys()) == ['entry', 'helper_pub']
        assert all(isinstance(v, fpc.FPCore) for v in out.values())

    def test_fpc_ignores_arg_types(self):
        helper, entry = _fpc_funcs()
        m = Module()
        m.add(entry, arg_types=[RealType(fp.FP64)])  # fpc can't express this
        out = FPCoreCompiler().compile_module(m)
        assert isinstance(out['entry'], fpc.FPCore)

    def test_fpc_rejects_non_module(self):
        with pytest.raises(TypeError):
            FPCoreCompiler().compile_module(object())  # type: ignore[arg-type]


class TestCallGraph:
    def test_returns_module_call_graph(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        cg = m.call_graph()
        from fpy2 import ModuleCallGraph
        assert isinstance(cg, ModuleCallGraph)

    def test_publics_and_privates(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        cg = m.call_graph()
        assert cg.publics == [top]
        assert {f.name for f in cg.privates} == {'mid', 'leaf'}

    def test_callees_callers(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        cg = m.call_graph()
        assert cg.callees_of(top) == [mid, leaf]
        assert cg.callees_of(leaf) == []
        # leaf is called by mid (via the chain) and by top (directly)
        assert set(cg.callers_of(leaf)) == {mid, top}
        # top has no callers in the module
        assert cg.callers_of(top) == []

    def test_is_public(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        cg = m.call_graph()
        assert cg.is_public(top) is True
        assert cg.is_public(mid) is False
        assert cg.is_public(leaf) is False

    def test_iteration_leaves_first(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        cg = m.call_graph()
        order = list(cg)
        assert order.index(leaf) < order.index(mid)
        assert order.index(mid) < order.index(top)
        assert len(cg) == 3

    def test_contains(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        cg = m.call_graph()
        assert top in cg and mid in cg and leaf in cg

    def test_format_multi_root_shared_callee_marked(self):
        # two publics, both calling shared `helper -> leaf`
        @fp.fpy
        def leaf(x: fp.Real) -> fp.Real: return x + 1
        @fp.fpy
        def helper(x: fp.Real) -> fp.Real: return leaf(x) * 2
        @fp.fpy
        def top_a(x: fp.Real) -> fp.Real: return helper(x)
        @fp.fpy
        def top_b(x: fp.Real) -> fp.Real: return helper(x)

        m = Module(); m.add(top_a); m.add(top_b)
        out = m.call_graph().format()
        assert 'top_a' in out and 'top_b' in out
        # second occurrence of helper marked as a revisit
        assert 'helper (*)' in out

    def test_dot_styles_publics(self):
        leaf, mid, top = _funcs()
        m = Module()
        m.add(top)
        out = m.call_graph().dot()
        assert out.startswith('digraph module_call_graph {')
        # publics are bold; privates are not
        assert 'label="top", style=bold' in out
        assert 'label="mid"' in out and 'label="mid", style=bold' not in out
        # one edge per (caller, callee) pair
        assert out.count(' -> ') == 3   # top->mid, top->leaf, mid->leaf

    def test_call_graph_catches_cycle(self):
        from fpy2.analysis import CallGraphError
        from fpy2.ast.visitor import DefaultVisitor

        @fp.fpy
        def leaf(x: fp.Real) -> fp.Real: return x + 1
        @fp.fpy
        def m_(x: fp.Real) -> fp.Real: return leaf(x)

        # Patch m_'s only call to form a self-cycle m_ -> m_.
        calls = []
        class _C(DefaultVisitor):
            def _visit_call(self, e, ctx):
                calls.append(e); super()._visit_call(e, ctx)
        _C()._visit_function(m_.ast, None)
        calls[0].fn = m_

        # Eager private discovery walks the call graph at add() time,
        # so the cycle surfaces here rather than at call_graph().
        mod = Module()
        with pytest.raises(CallGraphError):
            mod.add(m_)
