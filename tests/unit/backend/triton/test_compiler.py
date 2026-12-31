"""`TritonCompiler`: the pipeline in one call."""

import ast as pyast

import pytest

import fpy2 as fp
from fpy2 import Module
from fpy2.backend.backend import CompileError
from fpy2.backend.triton import TritonCompiler, unavailable
from fpy2.types import ListType, RealType

from .programs import K, batched_dot

FP16 = fp.IEEEContext(5, 16)

_ARGS = [
    ListType(ListType(RealType(FP16), K), 4),
    ListType(ListType(RealType(FP16), K), 4),
    ListType(RealType(fp.FP32), 4),
    RealType(fp.INTEGER),
]


def test_unavailable_is_none_or_a_reason():
    why = unavailable()
    assert why is None or (isinstance(why, str) and why)


_V4 = ListType(RealType(fp.FP32), 4)


class TestAbi:
    def test_a_missing_block_parameter_is_refused(self):
        """A kernel's tile width is a `constexpr` the launcher picks, so the
        program has to take it."""
        @fp.fpy(ctx=fp.FP32)
        def no_block(xs: list[fp.Real], out: list[fp.Real]):
            for i in range(len(xs)):
                out[i] = xs[i]
            return out

        with pytest.raises(CompileError, match='no `BLOCK` parameter'):
            TritonCompiler().compile(no_block, ctx=fp.FP32, arg_types=[_V4, _V4])
        m = Module()
        m.add(no_block, ctx=fp.FP32, arg_types=[_V4, _V4])
        with pytest.raises(CompileError, match='no `BLOCK` parameter'):
            TritonCompiler().compile_module(m)

    def test_the_block_name_is_configurable(self):
        @fp.fpy(ctx=fp.FP32)
        def f(xs: list[fp.Real], out: list[fp.Real], TILE: fp.Real):
            for i in range(len(xs)):
                out[i] = xs[i]
            return out

        k = TritonCompiler(block='TILE', drop_asserts=True).compile(
            f, ctx=fp.FP32, arg_types=[_V4, _V4, RealType(fp.INTEGER)])
        assert 'TILE: tl.constexpr' in k.source

    def test_an_assert_is_refused_by_default(self):
        """Here the `assert BLOCK >= 1` that `tile_loops` inserts: dropping
        one is a semantic change, so it is asked for."""
        @fp.fpy(ctx=fp.FP32)
        def f(xs: list[fp.Real], out: list[fp.Real], BLOCK: fp.Real):
            for i in range(len(xs)):
                out[i] = xs[i]
            return out

        with pytest.raises(CompileError, match='cannot raise'):
            TritonCompiler().compile(
                f, ctx=fp.FP32, arg_types=[_V4, _V4, RealType(fp.INTEGER)])


class TestModule:
    def test_every_entry_becomes_a_kernel(self):
        m = Module()
        m.add(batched_dot, ctx=fp.REAL, arg_types=_ARGS)
        out = TritonCompiler(drop_asserts=True).compile_module(m)
        assert len(out) == 1
        assert out[0].name == 'batched_dot'

    def test_one_function_at_two_lengths_is_two_kernels(self):
        @fp.fpy(ctx=fp.FP32)
        def row_sums(xss: list[list[fp.Real]], out: list[fp.Real], BLOCK: fp.Real):
            for r in range(len(out)):
                acc = 0.0
                for k in range(len(xss[r])):
                    acc = acc + xss[r][k]
                out[r] = acc
            return out

        def args(n: int) -> list:
            return [ListType(ListType(RealType(fp.FP32), n), 8), ListType(RealType(fp.FP32), 8),
                    RealType(fp.INTEGER)]

        m = Module()
        m.add(row_sums, name='k4', ctx=fp.FP32, arg_types=args(4))
        m.add(row_sums, name='k16', ctx=fp.FP32, arg_types=args(16))
        out = {k.name: k.source for k in TritonCompiler(drop_asserts=True).compile_module(m)}
        assert set(out) == {'k4', 'k16'}
        assert 'r * 4 ' in out['k4'] and 'r * 16 ' in out['k16']


class TestOptimize:
    """`optimize` gates `ConstFold` and `Simplify`, as the cpp backend's flag
    of the same name gates its optimizing transforms."""

    def test_optimizing_removes_the_debris(self):
        """`FreeVarElim` materializes a captured value and `ConstFold` then
        inlines past it, leaving a binding nothing reads."""
        SCALE = 2.5

        @fp.fpy(ctx=fp.FP32)
        def scaled(xs: list[fp.Real], out: list[fp.Real], BLOCK: fp.Real):
            for i in range(len(xs)):
                out[i] = xs[i] * SCALE
            return out

        argt = [_V4, _V4, RealType(fp.INTEGER)]
        on = TritonCompiler(drop_asserts=True).compile(
            scaled, ctx=fp.FP32, arg_types=argt).source
        off = TritonCompiler(drop_asserts=True, optimize=False).compile(
            scaled, ctx=fp.FP32, arg_types=argt).source
        assert 'SCALE' not in on
        assert 'SCALE = ' in off
        # the value still reaches the multiply either way
        assert '2.5' in on and '2.5' in off


class TestIterElim:
    def test_a_for_over_a_list_compiles(self):
        """`tl.static_range` yields an index, so the loop is indexed first."""
        @fp.fpy(ctx=fp.FP32)
        def f(xs: list[fp.Real], out: list[fp.Real], BLOCK: fp.Real):
            for i in range(len(out)):
                acc = fp.round(0)
                for x in xs:
                    acc = acc + x
                out[i] = acc
            return out

        k = TritonCompiler(drop_asserts=True).compile(
            f, ctx=fp.FP32, arg_types=[_V4, _V4, RealType(fp.INTEGER)])
        assert 'tl.load(xs_ptr + ' in k.source


RZ_FP16 = fp.IEEEContext(5, 16, fp.RM.RTZ)
_RZ_ARGT = [ListType(RealType(fp.FP64), 8), ListType(RealType(fp.FP16), 8),
            RealType(fp.INTEGER)]


@fp.fpy(ctx=fp.REAL)
def _rz(xs: list[fp.Real], out: list[fp.Real], BLOCK: fp.Real):
    for i in range(len(xs)):
        with RZ_FP16:
            out[i] = fp.round(xs[i])
    return out


class TestUnfold:
    """A rounding Triton cannot spell -- round-toward-zero into FP16 from
    `f64` -- is lowered to integer arithmetic where `unfold` asks for it."""

    def test_without_it_the_rounding_is_refused(self):
        with pytest.raises(CompileError, match='no cast spelling'):
            TritonCompiler(drop_asserts=True).compile(
                _rz, ctx=fp.REAL, arg_types=_RZ_ARGT)

    def test_with_it_the_rounding_compiles(self):
        k = TritonCompiler(
            drop_asserts=True, unfold=TritonCompiler.UnfoldMode.ROUNDINGS,
        ).compile(_rz, ctx=fp.REAL, arg_types=_RZ_ARGT)
        assert 'libdevice.trunc' in k.source
        pyast.parse(k.source)

    def test_a_rounding_mode_passed_to_a_callee_resolves(self):
        """Calls are inlined before specializing, so a rounding mode passed to a
        callee folds into its context, whose position the data decides."""
        @fp.fpy(ctx=fp.REAL)
        def trunc(x, n, rm):
            with fp.MPFixedContext(n, rm):
                return fp.round(x)

        @fp.fpy(ctx=fp.REAL)
        def f(xs: list[fp.Real], out: list[fp.Real], BLOCK: fp.Real):
            for i in range(len(xs)):
                out[i] = trunc(xs[i], fp.logb(xs[i]) - 8, fp.RM.RTZ)
            return out

        argt = [ListType(RealType(fp.FP16), 8), ListType(RealType(fp.FP32), 8),
                RealType(fp.INTEGER)]
        k = TritonCompiler(
            drop_asserts=True, unfold=TritonCompiler.UnfoldMode.ROUNDINGS,
        ).compile(f, ctx=fp.REAL, arg_types=argt)
        assert 'libdevice.trunc' in k.source
