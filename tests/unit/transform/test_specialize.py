"""
Unit tests for module-level specialization.

A spec is identified by its function, its calling context, its refined
argument *types*, the argument *values* the caller pinned, and the bounds the
caller's analysis derived inside it.  Types and values are separate axes: a
type says what a value may be, a pin says which value it is.
"""

import math
import os
import subprocess
import sys
import tempfile
import textwrap

import pytest
import titanfp.fpbench.fpcast as fpc

import fpy2 as fp
from fpy2 import CppCompiler, FPCoreCompiler, Module
from fpy2.analysis import FormatInfer
from fpy2.analysis.digit_bound import Z3Solver, solver_factory
from fpy2.transform import Specialize
from fpy2.types import ListType, RealType

_ROUND_AT = fp.MPFixedContext(-4, fp.RM.RTZ)


def _specs(module: fp.Module, *, size_key: bool = False) -> dict[str, fp.Function]:
    """Every spec of *module*, by name."""
    out = Specialize.apply(module, size_key=size_key)
    return {f.name: f for f in out.functions()}


def _module(*entries) -> fp.Module:
    m = fp.Module()
    for func, arg_types in entries:
        m.add(func, arg_types=arg_types)
    return m


class TestPinnedValues:
    """A context or rounding mode the caller knows is substituted into the
    callee, which is what makes a `with` over a *parameter* resolvable."""

    def test_a_pinned_context_reaches_the_body(self):
        @fp.fpy(ctx=fp.REAL)
        def callee(x, rho):
            with rho:
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return callee(x, fp.FP32)

        specs = _specs(_module((caller, [RealType(fp.FP64)])))
        body = next(f for n, f in specs.items() if n.startswith('callee')).format()
        assert 'with rho:' not in body
        assert 'FP32' in body

    def test_a_pinned_rounding_mode_reaches_the_body(self):
        """A rounding mode has no format, so it can only travel as a value."""
        @fp.fpy(ctx=fp.REAL)
        def callee(x, rm):
            with fp.MPFixedContext(-4, rm):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return callee(x, fp.RM.RTZ)

        specs = _specs(_module((caller, [RealType(fp.FP64)])))
        body = next(f for n, f in specs.items() if n.startswith('callee')).format()
        assert 'RoundingMode.RTZ' in body

    def test_two_pins_of_one_callee_are_two_specs(self):
        @fp.fpy(ctx=fp.REAL)
        def callee(x, rho):
            with rho:
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return callee(x, fp.FP32) + callee(x, fp.FP16)

        specs = _specs(_module((caller, [RealType(fp.FP64)])))
        callees = [n for n in specs if n.startswith('callee')]
        assert len(callees) == 2, callees

    def test_one_pin_shared_by_two_sites_is_one_spec(self):
        @fp.fpy(ctx=fp.REAL)
        def callee(x, rho):
            with rho:
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return callee(x, fp.FP32) + callee(x, fp.FP32)

        specs = _specs(_module((caller, [RealType(fp.FP64)])))
        assert len([n for n in specs if n.startswith('callee')]) == 1


class TestArgumentTypes:
    """The refined argument types are the other axis, and are exactly what
    `Monomorphize` is given -- so one key means one body."""

    def test_two_formats_are_two_specs(self):
        @fp.fpy(ctx=fp.REAL)
        def callee(x):
            with fp.FP32:
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x, y):
            return callee(x) + callee(y)

        specs = _specs(_module((caller, [RealType(fp.FP16), RealType(fp.FP64)])))
        assert len([n for n in specs if n.startswith('callee')]) == 2

    def test_lengths_key_only_under_size_key(self):
        @fp.fpy(ctx=fp.REAL)
        def callee(xs):
            return xs[0]

        @fp.fpy(ctx=fp.REAL)
        def caller(xs, ys):
            return callee(xs) + callee(ys)

        mod = _module((caller, [
            ListType(RealType(fp.FP32), 2), ListType(RealType(fp.FP32), 3),
        ]))
        assert len([n for n in _specs(mod) if n.startswith('callee')]) == 1
        assert len([
            n for n in _specs(mod, size_key=True) if n.startswith('callee')
        ]) == 2


class TestStability:
    """Spec names reach generated code, so they must not move between runs."""

    def test_names_are_stable_across_processes(self):
        """Spec names reach generated code, so they must not depend on hash
        randomization -- which an analysis keyed on AST node identity will
        leak into any iteration order it exposes."""
        prog = textwrap.dedent("""
            import fpy2 as fp
            from fpy2.transform import Specialize
            from fpy2.types import ListType, RealType

            # branches in a loop, so the callee has phi definitions -- which
            # is what makes `by_def` order follow node identity
            @fp.fpy(ctx=fp.REAL)
            def scan(xs, n):
                hit = False
                acc = 0
                with fp.MPFixedContext(n, fp.RM.RTZ):
                    ts = [fp.round(x) for x in xs]
                for t in ts:
                    if t > 0:
                        hit = True
                        acc = acc + t
                    else:
                        acc = acc - t
                return acc if hit else -acc

            @fp.fpy(ctx=fp.REAL)
            def caller(xs, ys):
                ps = [x * y for x, y in zip(xs, ys)]
                e = max([fp.logb(p) for p in ps])
                return scan(ps, e - 12)

            mod = fp.Module()
            mod.add(caller, arg_types=[ListType(RealType(fp.FP16), 2)] * 2)
            print(sorted(f.name for f in Specialize.apply(mod).functions()))
        """)
        # from a file, not `python -c`: the decorator reads the function's
        # source, which only 3.13 keeps for a `-c` command
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'prog.py')
            with open(path, 'w') as f:
                f.write(prog)
            runs = {
                subprocess.run(
                    [sys.executable, path], capture_output=True, text=True,
                    check=True, env={**os.environ, 'PYTHONHASHSEED': seed},
                ).stdout
                for seed in ('0', '1')
            }
        assert len(runs) == 1, runs

    def test_names_are_stable_across_runs(self):
        @fp.fpy(ctx=fp.REAL)
        def callee(x, rho):
            with rho:
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(xs):
            return callee(xs[0], _ROUND_AT)

        args = [ListType(RealType(fp.FP32), 4)]
        first = sorted(_specs(_module((caller, args)), size_key=True))
        second = sorted(_specs(_module((caller, args)), size_key=True))
        assert first == second


class TestShape:
    """An argument's *shape* pins even when its leaves do not."""

    def test_a_list_argument_is_not_the_polymorphic_spec(self):
        @fp.fpy(ctx=fp.REAL)
        def f(xs):
            return xs[0]

        for order in (('listy', 'poly'), ('poly', 'listy')):
            mod = fp.Module()
            for name in order:
                mod.add(f, name=name, arg_types=(
                    [ListType(RealType(None), 8)] if name == 'listy' else None
                ))
            assert sorted(_specs(mod)) == ['listy', 'poly'], order

    def test_a_discarded_parameter_does_not_split_the_spec(self):
        @fp.fpy(ctx=fp.REAL)
        def callee(x, _):
            return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return callee(x, fp.FP32) + callee(x, fp.FP16) + callee(x, fp.FP64)

        specs = _specs(_module((caller, [RealType(fp.FP64)])))
        assert len([n for n in specs if n.startswith('callee')]) == 1


class TestTheCallersClassNarrowsTheParameter:
    """A parameter format loses the NaN and infinities its caller's class rules
    out.  Through the type, so it is also in the key: a caller that cannot rule
    them out gets a spec of its own."""

    def test_a_guarded_and_an_unguarded_call_are_two_specs(self):
        @fp.fpy(ctx=fp.REAL)
        def scale(x, k):
            return x * 2 ** k

        @fp.fpy(ctx=fp.REAL)
        def caller(x, y):
            a = scale(x, max(fp.logb(y), -126))
            if fp.isfinite(y):
                return scale(x, max(fp.logb(y), -126))
            return a

        f32 = RealType(fp.FP32)
        specs = _specs(_module((caller, [f32, f32])))
        ks = [s.ast.args[1].type.fmt for n, s in specs.items() if n.startswith('scale')]
        assert sorted((k.enable_nan, k.enable_inf) for k in ks) == [
            (False, False), (True, True),
        ]


class TestDerivedBounds:
    """A caller's relation between two arguments -- `n` is `xs`'s greatest
    exponent less twelve -- reduces to no per-argument format, so it cannot be
    keyed directly.  The bounds it *yields* inside the callee can be."""

    @staticmethod
    def _rnd():
        @fp.fpy(ctx=fp.REAL)
        def rnd(xs, n):
            with fp.MPFixedContext(n, fp.RM.RTZ):
                ts = [fp.round(x) for x in xs]
            return sum(ts)
        return rnd

    def test_callers_that_bound_differently_get_separate_specs(self):
        """`e` bounds `ps`'s exponents and says nothing about `qs`, so the two
        calls need different precisions -- 12 and 22.  Argument formats and
        values are identical, so nothing else in the key separates them."""
        rnd = self._rnd()

        @fp.fpy(ctx=fp.REAL)
        def caller(xs, ys, zs, ws):
            ps = [x * y for x, y in zip(xs, ys)]
            qs = [z * w for z, w in zip(zs, ws)]
            e = max([fp.logb(p) for p in ps])
            return rnd(ps, e - 12) + rnd(qs, e - 12)

        l8 = ListType(RealType(fp.FP16), 8)
        specs = _specs(_module((caller, [l8, l8, l8, l8])))
        assert len([n for n in specs if n.startswith('rnd')]) == 2

    def test_one_relation_twice_is_two_specs(self):
        """The same relation from two calls derives the same bounds, but a
        spec analyzed from one call's relations is not shown to hold at the
        other (digit-bound.md, "Calls and returns"), so each takes its own."""
        rnd = self._rnd()

        @fp.fpy(ctx=fp.REAL)
        def caller(xs, ys):
            ps = [x * y for x, y in zip(xs, ys)]
            e = max([fp.logb(p) for p in ps])
            return rnd(ps, e - 12) + rnd(ps, e - 12)

        l8 = ListType(RealType(fp.FP16), 8)
        specs = _specs(_module((caller, [l8, l8])))
        assert len([n for n in specs if n.startswith('rnd')]) == 2

    def test_without_digit_bounds_no_relation_splits_a_spec(self):
        """The calls of `test_one_relation_twice_is_two_specs`, from formats
        alone: one spec, and no params."""
        rnd = self._rnd()

        @fp.fpy(ctx=fp.REAL)
        def caller(xs, ys):
            ps = [x * y for x, y in zip(xs, ys)]
            e = max([fp.logb(p) for p in ps])
            return rnd(ps, e - 12) + rnd(ps, e - 12)

        l8 = ListType(RealType(fp.FP16), 8)
        params: dict = {}
        out = Specialize.apply(
            _module((caller, [l8, l8])), bound_params=params, use_digit_bounds=False)
        assert len([f for f in out.functions() if f.name.startswith('rnd')]) == 1
        assert params == {}

    def test_trivial_bounds_add_no_key_segment(self):
        """A callee the caller bounds at nothing is named as it was before the
        axis existed -- here one segment, for the calling context alone."""
        @fp.fpy(ctx=fp.REAL)
        def leaf(x):
            return x

        @fp.fpy(ctx=fp.REAL)
        def caller(x):
            return leaf(x)

        mod = fp.Module()
        mod.add(caller)
        names = {f.name for f in Specialize.apply(mod).functions()}
        leaf_name = next(n for n in names if n.startswith('leaf'))
        assert leaf_name.count('__') == 1, leaf_name


class TestParamTermsFollowTheParametersTheyBindTo:
    """A `DigitBoundParams`' terms are bound to parameters by position, so
    dropping a dead parameter has to drop its term too -- otherwise every later
    parameter inherits the one before it, and `zip` hides the mismatch."""

    def test_a_dropped_parameter_takes_its_term(self):
        @fp.fpy(ctx=fp.REAL)
        def helper(unused, x, y):
            with fp.MPFixedContext(-8, fp.RM.RTZ):
                return fp.round(x) + fp.round(y)

        @fp.fpy(ctx=fp.REAL)
        def main(p, q, s):
            return helper(p, q, s)

        mod = _module((main, [RealType(fp.FP64), RealType(fp.FP16),
                              RealType(fp.FP64)]))
        bound_params: dict = {}
        specs = {
            f.name: f
            for f in Specialize.apply(mod, bound_params=bound_params).functions()
        }

        helpers = [n for n in specs if n.startswith('helper')]
        assert len(helpers) == 1
        # `unused` is dead and goes, so the spec is down to two parameters
        assert len(specs[helpers[0]].ast.args) == 2
        for name, params in bound_params.items():
            for args, _, _ in params.runs:
                assert len(args) == len(specs[name].ast.args), (
                    f'{name}: {len(args)} terms for '
                    f'{len(specs[name].ast.args)} parameters'
                )


class TestCallersThatBoundACalleeDifferentlyDoNotShare:
    """A spec is analyzed once, with one caller's params.  Two callers that
    derive different bounds inside the same callee must therefore take
    separate specs, or whichever was reached first decides the other's
    storage."""

    @staticmethod
    def _rnd_specs(fn):
        mod = _module((fn, [RealType(fp.FP64), RealType(fp.FP64)]))
        out = Specialize.apply(mod)
        return sorted(f.name for f in out.functions() if f.name.startswith('rnd'))

    def test_a_tied_and_an_untied_position_are_two_specs(self):
        @fp.fpy(ctx=fp.REAL)
        def rnd(x, n):
            with fp.MPFixedContext(n, fp.RM.RTZ):
                return fp.round(x)      # no assignment: `by_def` is the params

        @fp.fpy(ctx=fp.REAL)
        def tied_first(a, b):
            u = rnd(a, fp.logb(a) - 12)     # position tied to the value rounded
            v = rnd(a, fp.logb(b) - 12)     # position unrelated to it
            return u + v

        @fp.fpy(ctx=fp.REAL)
        def untied_first(a, b):
            v = rnd(a, fp.logb(b) - 12)
            u = rnd(a, fp.logb(a) - 12)
            return u + v

        first = self._rnd_specs(tied_first)
        assert len(first) == 2, first
        # ... and which caller came first must not decide the outcome
        assert first == self._rnd_specs(untied_first)

    def test_the_same_bounds_on_different_expressions_are_two_specs(self):
        """Each call ties one rounding tight and leaves the other loose, so
        the formats match as a multiset but not expression by expression; one
        spec would bound one call by the other's terms."""
        @fp.fpy(ctx=fp.REAL)
        def rnd(x, n):
            with fp.MPFixedContext(n, fp.RM.RTZ):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def both(x, y, p, q):
            return rnd(x, p) + rnd(y, q)

        @fp.fpy(ctx=fp.REAL)
        def f(a, b, c):
            s = both(a, b, fp.logb(a) - 3, fp.logb(c) - 3)
            t = both(a, b, fp.logb(c) - 3, fp.logb(b) - 3)
            return s + t

        mod = _module((f, [RealType(fp.FP32)] * 3))
        out = Specialize.apply(mod, size_key=True, bound_params={})
        names = [g.name for g in out.functions() if g.name.startswith('both')]
        assert len(names) == 2, names


class TestAUserNameIsNotUnmangled:
    """Specialization re-reads its own output, so it has to recover a spec's
    base name -- but by tracking what it coined, not by stripping a suffix a
    user's name can have too."""

    def test_two_functions_keep_two_symbols(self):
        import fpy2 as fp
        from fpy2.backend.cpp import CppCompiler
        from fpy2.types import RealType

        @fp.fpy(ctx=fp.FP64)
        def helper__deadbeef(x):
            return x + 1

        @fp.fpy(ctx=fp.FP64)
        def helper(x):
            return x + 2

        @fp.fpy(ctx=fp.FP64)
        def entry(x):
            return helper__deadbeef(x) + helper(x)

        m = fp.Module()
        m.add(entry, arg_types=[RealType(fp.FP64)])
        out = CppCompiler().compile_module(m)
        defs = [l for l in out.splitlines() if l.startswith('double helper')]
        assert len(defs) == 2 and len(set(defs)) == 2, defs


class TestClosuresOfOneDefKeepTheirOwnSymbols:
    """Two closures of one `def` are two functions with one name; reached at
    one instantiation, each still needs its own symbol."""

    def test_two_closures_are_two_symbols(self):
        def leaf(i):
            @fp.fpy(ctx=fp.FP64)
            def at(xs):
                return xs[i]
            return at

        def node(f, g):
            @fp.fpy(ctx=fp.FP64)
            def pair(xs):
                return f(xs) + g(xs)
            return pair

        low, high = node(leaf(0), leaf(1)), node(leaf(2), leaf(3))

        @fp.fpy(ctx=fp.FP64)
        def entry(xs):
            return low(xs) * high(xs)

        m = fp.Module()
        m.add(entry, arg_types=[ListType(RealType(fp.FP64), 4)])
        out = CppCompiler().compile_module(m)
        defs = [l for l in out.splitlines() if l.startswith('double pair')]
        assert len(defs) == 2 and len(set(defs)) == 2, defs


class TestCopiesOfOneFunctionAreOneSpec:
    """Specialization re-reads its own output, so from the second round on it
    is handed copies of a function, not the function.  A spec is the *source*
    function instantiated, so two copies reaching one instantiation are one
    spec -- as two, they took one name and the C++ defined it twice."""

    def test_calls_that_converge_in_a_later_round_share_a_spec(self):
        @fp.fpy(ctx=fp.REAL)
        def h(x):
            return fp.logb(x)

        @fp.fpy(ctx=fp.REAL)
        def rnd(s, rho):
            with rho:
                return fp.round(s)

        @fp.fpy(ctx=fp.REAL)
        def g(a, c):
            # `c`'s format is known only once `rnd`'s return is, a round later
            return rnd(a * c * c * h(a) * h(c), fp.FP16)

        @fp.fpy(ctx=fp.REAL)
        def f(A, c):
            d = c
            for a in A:
                d = g(a, d)
            return d

        mod = _module((f, [ListType(RealType(fp.FP16), 4), RealType(fp.FP16)]))
        names = [s.name for s in Specialize.apply(mod).functions()]
        assert len([n for n in names if n.startswith('h__')]) == 1, names


class TestSpecialize:
    def _polymorphic_funcs(self):
        """A polymorphic chain — outer -> inner -> leaf, all constant-free
        (so fpc accepts the specialized output too)."""
        @fp.fpy
        def leaf(x: fp.Real) -> fp.Real:
            return x + x

        @fp.fpy
        def inner(x: fp.Real) -> fp.Real:
            return leaf(x)

        @fp.fpy
        def outer(x: fp.Real) -> fp.Real:
            return inner(x)

        return outer

    def test_distinct_ctx_yields_distinct_specs(self):
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, name='outer_fp32', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])
        m.add(outer, name='outer_fp64', ctx=fp.FP64, arg_types=[RealType(fp.FP64)])

        s = m.specialized()
        f32 = s.get('outer_fp32').func
        f64 = s.get('outer_fp64').func
        assert f32 is not f64
        assert f32.ast is not f64.ast

    def test_callees_specialized_per_ctx(self):
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, name='outer_fp32', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])
        m.add(outer, name='outer_fp64', ctx=fp.FP64, arg_types=[RealType(fp.FP64)])

        s = m.specialized()
        # Two distinct private spec functions for `inner` and two for `leaf`
        priv_names = sorted(f.name for f in s.private())
        assert sum(n.startswith('inner__') for n in priv_names) == 2
        assert sum(n.startswith('leaf__') for n in priv_names) == 2
        assert len(priv_names) == len(set(priv_names))

    def test_shared_ctx_dedups_to_one_spec(self):
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, name='a', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])
        m.add(outer, name='b', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])

        s = m.specialized()
        # Same (FuncDef, ctx) → one specialized Function shared under two names
        assert s.get('a').func is s.get('b').func
        # callees too
        priv_names = [f.name for f in s.private()]
        assert len(priv_names) == len(set(priv_names))
        assert len(s.private()) == 2     # one specialized inner + one specialized leaf

    def test_same_ctx_different_arg_types_yields_distinct_specs(self):
        # two registrations at one ctx with different `arg_types` are distinct specs
        @fp.fpy
        def adder(x: fp.Real, y: fp.Real) -> fp.Real:
            return x + y

        m = Module()
        m.add(adder, name='a32', ctx=fp.FP32, arg_types=[RealType(fp.FP32), RealType(fp.FP32)])
        m.add(adder, name='a64', ctx=fp.FP32, arg_types=[RealType(fp.FP64), RealType(fp.FP64)])

        s = m.specialized()
        a32 = s.get('a32').func
        a64 = s.get('a64').func
        assert a32 is not a64
        assert a32.ast is not a64.ast

    def test_callee_specialized_per_arg_format_at_same_outer_ctx(self):
        # a callee reached at one ctx with differently formatted args gets distinct specs
        @fp.fpy
        def helper(x: fp.Real) -> fp.Real:
            return x + x

        @fp.fpy
        def caller(x: fp.Real) -> fp.Real:
            return helper(x)

        m = Module()
        # Same outer ctx (FP64), but arg comes in at different formats.
        m.add(caller, name='c32', ctx=fp.FP64, arg_types=[RealType(fp.FP32)])
        m.add(caller, name='c64', ctx=fp.FP64, arg_types=[RealType(fp.FP64)])

        s = m.specialized()
        helper_specs = [f for f in s.private() if f.name.startswith('helper__')]
        assert len(helper_specs) == 2                # one per arg format
        assert helper_specs[0] is not helper_specs[1]
        # the two specs share the ctx fingerprint and differ in the
        # arg_types fingerprint (form: ``helper__<ctx_fp>__<args_fp>``)
        ctx_fps = {f.name.split('__')[1] for f in helper_specs}
        arg_fps = {f.name.split('__')[2] for f in helper_specs}
        assert len(ctx_fps) == 1                     # same outer ctx
        assert len(arg_fps) == 2                     # different arg formats

    def test_public_names_preserved_privates_mangled(self):
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, name='outer_fp32', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])

        s = m.specialized()
        assert s.get('outer_fp32').func.name == 'outer_fp32'
        # privates are mangled
        for f in s.private():
            assert '__' in f.name

    def test_cross_function_calls_route_to_specialized_callees(self):
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, name='outer_fp32', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])
        m.add(outer, name='outer_fp64', ctx=fp.FP64, arg_types=[RealType(fp.FP64)])

        s = m.specialized()
        # outer_fp32's only callee must be the FP32 inner spec, not the FP64 one
        outer32 = s.get('outer_fp32').func
        cg = s.call_graph()
        callees = cg.callees_of(outer32)
        assert len(callees) == 1
        assert '__' in callees[0].name
        # and it lives in the FP32 chain (transitively reaches the FP32 leaf)
        fp32_funcs = {outer32, *cg.callees_of(outer32)}
        for f in list(fp32_funcs):
            fp32_funcs.update(cg.callees_of(f))
        outer64 = s.get('outer_fp64').func
        fp64_funcs = {outer64, *cg.callees_of(outer64)}
        for f in list(fp64_funcs):
            fp64_funcs.update(cg.callees_of(f))
        # the two chains are entirely disjoint
        assert fp32_funcs.isdisjoint(fp64_funcs)

    def test_polymorphic_passthrough(self):
        # ctx=None publics specialize to a single shared spec
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer)
        s = m.specialized()
        # one public, one inner spec, one leaf spec — all with original names
        assert [f.name for f in s.public()] == ['outer']
        assert {f.name for f in s.private()} == {'inner', 'leaf'}

    def test_specialized_compiles_through_fpc(self):
        # fpc gets per-context dedup for free
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, name='outer_fp32', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])
        m.add(outer, name='outer_fp64', ctx=fp.FP64, arg_types=[RealType(fp.FP64)])
        s = m.specialized()
        out = FPCoreCompiler().compile_module(s)
        assert sorted(out.keys()) == ['outer_fp32', 'outer_fp64']
        assert all(isinstance(v, fpc.FPCore) for v in out.values())

    def test_specialized_compiles_through_cpp(self):
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, name='outer_fp32', ctx=fp.FP32, arg_types=[RealType(fp.FP32)])
        m.add(outer, name='outer_fp64', ctx=fp.FP64, arg_types=[RealType(fp.FP64)])
        s = m.specialized()
        out = CppCompiler().compile_module(s)
        assert 'outer_fp32' in out and 'outer_fp64' in out

    def test_composes_with_map(self):
        outer = self._polymorphic_funcs()
        m = Module()
        m.add(outer, ctx=fp.FP32, arg_types=[RealType(fp.FP32)])
        s = m.specialized().map(lambda f: f)
        assert 'outer' in s

    def test_rejects_non_module(self):
        with pytest.raises(TypeError):
            Specialize.apply(object())  # type: ignore[arg-type]


class TestDigitBoundsOnlyWhereACallReadsThem:
    """`Specialize` reads a spec's digit bounds only at its calls -- a
    callee's key and `bound_params` -- so a spec with none goes without."""

    @staticmethod
    def _stores(module: fp.Module) -> int:
        with solver_factory(Z3Solver) as solvers:
            Specialize.apply(module)
        return len(solvers)

    def test_a_spec_without_calls_asks_for_none(self):
        @fp.fpy(ctx=fp.REAL)
        def leaf(x):
            with fp.FP32:
                return x * x

        assert self._stores(_module((leaf, [RealType(fp.FP32)]))) == 0

    def test_a_spec_with_a_call_asks_for_them(self):
        rnd = TestDerivedBounds._rnd()

        @fp.fpy(ctx=fp.REAL)
        def caller(xs, n):
            return rnd(xs, n)

        l8 = ListType(RealType(fp.FP16), 8)
        assert self._stores(_module((caller, [l8, RealType(fp.FP32)]))) > 0


@fp.fpy
def _leaf(a: fp.Real, b: fp.Real, e: fp.Real):
    with fp.MPFixedContext(e - 20):
        r = a + b
    return r


@fp.fpy
def _mid(a: fp.Real, b: fp.Real, e: fp.Real):
    return _leaf(a, b, e)


@fp.fpy
def _mid2(a: fp.Real, b: fp.Real, e: fp.Real):
    return _mid(a, b, e)


def _calling(callee: fp.Function) -> fp.Function:
    @fp.fpy
    def outer(x: fp.Real, y: fp.Real):
        with fp.FP32:
            e = max(fp.logb(x), fp.logb(y))
        with fp.MPFixedContext(e - 8):
            a = fp.round(x)
            b = fp.round(y)
        s = callee(a, b, e)
        return s
    return outer


class TestARelationReachesEveryLevel:
    """What the entry knows of its arguments to a call reaches the callee's
    callees too: each spec is analyzed under its caller's binding."""

    @staticmethod
    def _leaf_prec(callee: fp.Function) -> float:
        """The leaf's `a + b` as the C++ backend analyzes it."""
        module = fp.Module()
        module.add(_calling(callee), name='outer', arg_types=[RealType(fp.FP32)] * 2)
        params: dict = {}
        specs = CppCompiler().specialize(module, params)
        (leaf,) = [f for f in specs if f.name.startswith('_leaf')]
        info = FormatInfer.analyze(
            leaf.ast, use_digit_bounds=True, digit_bound_params=params.get(leaf.name))
        db = info.digit_bound
        assert db is not None
        (b,) = [db.bounds(e) for e in info.by_expr if e.format() == '(a + b)']
        return math.inf if b is None else b.prec

    def test_one_level(self) -> None:
        # `a + b` in the entry: 11
        assert self._leaf_prec(_leaf) <= 11

    @pytest.mark.parametrize('callee', [_mid, _mid2], ids=['two', 'three'])
    def test_deeper(self, callee: fp.Function) -> None:
        assert self._leaf_prec(callee) <= 11


@fp.fpy
def _unrelated(x: fp.Real, y: fp.Real, e: fp.Real):
    return _mid(x, y, e)


@fp.fpy
def _two_paths(x: fp.Real, y: fp.Real, z: fp.Real):
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
        f = max(fp.logb(z), fp.logb(z))
    s = _mid(x, y, e)
    t = _unrelated(x, y, f)
    return s + t


class TestAnAnalyzedSpecKeepsItsRelations:
    """`_mid`, reached first with `e` bounding its operands, derives its leaf
    from that; reached again through `_unrelated`, whose `f` bounds nothing,
    it cannot serve that call, nor can its leaf."""

    def test_the_other_path_gets_its_own_leaf(self) -> None:
        module = fp.Module()
        module.add(_two_paths, name='outer', arg_types=[RealType(fp.FP32)] * 3)
        params: dict = {}
        specs = CppCompiler().specialize(module, params)
        precs = []
        for leaf in [f for f in specs if f.name.startswith('_leaf')]:
            info = FormatInfer.analyze(
                leaf.ast, use_digit_bounds=True, digit_bound_params=params.get(leaf.name))
            assert info.digit_bound is not None
            (b,) = [info.digit_bound.bounds(e) for e in info.by_expr if e.format() == '(a + b)']
            precs.append(math.inf if b is None else b.prec)
        # `2 ** 100 + 2 ** -100` rounded at `2 ** -160` through `_unrelated`
        assert len(precs) == 2 and max(precs) > 201
