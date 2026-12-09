"""
Testing `Context` methods.
"""

import fpy2 as fp
import pytest

from fractions import Fraction
from hypothesis import assume, given, strategies as st

from ..generators import *

def _common(cls):
    return common_contexts().filter(lambda ctx: isinstance(ctx, cls))

def _ordinal_contexts():
    return (
        _common(fp.OrdinalContext)
        | fixed_contexts(min_scale=-8, max_scale=8, max_nbits=8)
        | sm_fixed_contexts(min_scale=-8, max_scale=8, max_nbits=8)
        | mp_fixed_contexts(min_n=-16, max_n=16)
        | mps_float_contexts(max_p=8, min_emin=-64, max_emin=64)
        | efloat_contexts(max_es=4, max_nbits=8, min_eoffset=-16, max_eoffset=16)
    )

def _sized_contexts():
    return (
        _common(fp.SizedContext)
        | fixed_contexts(min_scale=-8, max_scale=8, max_nbits=8)
        | sm_fixed_contexts(min_scale=-8, max_scale=8, max_nbits=8)
        | efloat_contexts(max_es=4, max_nbits=8, min_eoffset=-16, max_eoffset=16)
    )

def _encodable_contexts():
    return _common(fp.EncodableContext) | _sized_contexts()


class TestOrdinalContext():
    """Testing `OrdinalContext` methods."""

    @given(_ordinal_contexts().filter(lambda ctx: not isinstance(ctx, fp.EFloatContext) or ctx.has_nonzero()))
    def test_minval(self, ctx: fp.EncodableContext):
        pos_min = ctx.minval()
        assert isinstance(pos_min, fp.Float)
        assert pos_min.is_positive()

        try:
            neg_min = ctx.minval(s=True)
            assert isinstance(neg_min, fp.Float)
            assert neg_min.is_negative()
        except ValueError:
            pass

    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_to_ordinal(self, ctx_x: tuple[fp.EncodableContext, fp.Float]):
        ctx, x = ctx_x
        ord = ctx.to_ordinal(x)
        assert isinstance(ord, int)

    @given(
        _ordinal_contexts().filter(lambda ctx: not isinstance(ctx, fp.SizedContext)),
        st.integers(-1000, 1000)
    )
    def test_from_ordinal(self, ctx: fp.EncodableContext, ord: int):
        x = ctx.from_ordinal(ord)
        assert isinstance(x, fp.Float)
        assert ctx.to_ordinal(x) == ord

    @given(
        _ordinal_contexts().filter(lambda ctx: not isinstance(ctx, fp.SizedContext)),
        floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False)
    )
    def test_to_fractional_ordinal_bracket(self, ctx: fp.OrdinalContext, x: fp.Float):
        below = ctx.to_ordinal(ctx.with_params(rm=fp.RM.RTN).round(x))
        above = ctx.to_ordinal(ctx.with_params(rm=fp.RM.RTP).round(x))
        assert below <= ctx.to_fractional_ordinal(x) <= above

    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_next_towards(self, ctx_x_y: tuple[fp.EncodableContext, fp.Float, fp.Float]):
        ctx, x, y = ctx_x_y
        if x != y:
            next_towards = ctx.next_towards(x, y)
            assert isinstance(next_towards, fp.Float)
            assert abs(ctx.to_ordinal(next_towards) - ctx.to_ordinal(x)) == 1

    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_next_towards_zero(self, ctx_x: tuple[fp.EncodableContext, fp.Float]):
        ctx, x = ctx_x
        if x != 0:
            y = ctx.next_towards_zero(x)
            assert isinstance(y, fp.Float)
            assert abs(y) < abs(x)
            assert abs(ctx.to_ordinal(y) - ctx.to_ordinal(x)) == 1

    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_next_away_zero(self, ctx_x: tuple[fp.EncodableContext, fp.Float]):
        ctx, x = ctx_x
        assume(not isinstance(ctx, fp.SizedContext) or ctx.smallest() < x < ctx.largest())
        if x != 0:
            y = ctx.next_away_zero(x)
            assert isinstance(y, fp.Float)
            assert abs(y) > abs(x)
            assert abs(ctx.to_ordinal(y) - ctx.to_ordinal(x)) == 1

    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_next_up(self, ctx_x: tuple[fp.EncodableContext, fp.Float]):
        ctx, x = ctx_x
        assume(not isinstance(ctx, fp.SizedContext) or x < ctx.largest())
        y = ctx.next_up(x) 
        assert isinstance(y, fp.Float)
        assert y >= x
        assert ctx.to_ordinal(y) == ctx.to_ordinal(x) + 1

    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_next_down(self, ctx_x: tuple[fp.EncodableContext, fp.Float]):
        ctx, x = ctx_x
        assume(not isinstance(ctx, fp.SizedContext) or x > ctx.smallest())
        y = ctx.next_down(x)
        assert isinstance(y, fp.Float)
        assert y <= x
        assert ctx.to_ordinal(y) == ctx.to_ordinal(x) - 1


    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(st.just(ctx), real_floats(prec_max=16, exp_min=-100, exp_max=100))
        ))
    def test_neighbours(self, ctx_x: tuple[fp.OrdinalContext, fp.RealFloat]):
        """`x` lies between its neighbors, equal exactly when `x` is a value
        and otherwise one ordinal apart; only past `±infval` has none."""
        ctx, x = ctx_x
        fmt = ctx.format()
        if isinstance(ctx, fp.SizedContext):
            lo, hi = _past(ctx, ctx.smallest(), -1), _past(ctx, ctx.largest(), 1)
            if not lo <= x <= hi:
                with pytest.raises(ValueError):
                    fmt._neighbours(x)
                return
        below, above = fmt._neighbours(x)
        assert below <= x <= above
        assert fmt.to_ordinal(above) - fmt.to_ordinal(below) == (0 if below == x else 1)


    @given(
        _ordinal_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                real_floats(prec_max=16, exp_min=-100, exp_max=100),
                real_floats(prec_max=16, exp_min=-100, exp_max=100),
            )))
    def test_dist(self, ctx_x_y: tuple[fp.OrdinalContext, fp.RealFloat, fp.RealFloat]):
        """`dist`'s sign is the comparison's, and between neighbors it
        counts in units of their gap."""
        ctx, x, y = ctx_x_y
        try:
            d = ctx.dist(x, y)
            below, above = ctx.format()._neighbours(x)
        except ValueError:
            return      # beyond `±infval`: `test_neighbours`
        assert (d > 0, d < 0) == (x > y, x < y)
        lo, hi = below.as_rational(), above.as_rational()
        assert ctx.dist(x, below) * (hi - lo) == x.as_rational() - lo


def _past(ctx: fp.OrdinalContext, end: fp.Float, step: int) -> fp.Float:
    """One ordinal past *end* -- `±infval` -- or *end* where none is."""
    try:
        return ctx.from_ordinal(ctx.to_ordinal(end) + step)
    except ValueError:
        return end


class TestSizedContext():
    """Testing `SizedContext` methods."""

    @given(_sized_contexts())
    def test_maxval(self, ctx: fp.SizedContext):
        pos_max = ctx.maxval()
        assert isinstance(pos_max, fp.Float)
        assert not pos_max.is_negative()

        try:
            neg_max = ctx.maxval(s=True)
            assert isinstance(neg_max, fp.Float)
            assert not neg_max.is_positive()
        except ValueError: 
            pass


class TestEncodableContext():
    """Testing `EncodableContext` methods."""

    @given(
        _encodable_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_encode(self, ctx_x: tuple[fp.EncodableContext, fp.Float]):
        ctx, x = ctx_x
        encoded = ctx.encode(x)
        assert isinstance(encoded, int)
        assert 0 <= encoded

    @given(
        _encodable_contexts().flatmap(
            lambda ctx: st.tuples(
                st.just(ctx),
                floats(prec_max=16, exp_min=-100, exp_max=100, allow_infinity=False, allow_nan=False, ctx=ctx)
            )))
    def test_decode(self, ctx_x: tuple[fp.EncodableContext, fp.Float]):
        ctx, x = ctx_x
        encoded = ctx.encode(x)
        decoded = ctx.decode(encoded)
        assert isinstance(decoded, fp.Float)
        assert x == decoded


class TestRoundingMode:
    """`rounding_mode()` reports the rounding *rule*, where `round_params`
    reports the precision it is applied at.  Double-rounding soundness is
    decided by the pair of modes, so every context has to answer."""

    def test_real_has_no_rounding_mode(self):
        assert fp.REAL.rounding_mode() is None

    def test_a_concrete_context_reports_its_mode(self):
        assert fp.FP64.rounding_mode() is fp.RoundingMode.RNE
        assert fp.INTEGER.rounding_mode() is fp.RoundingMode.RTZ

    def test_it_follows_with_params(self):
        ctx = fp.FP32.with_params(rm=fp.RoundingMode.RTO)
        assert ctx.rounding_mode() is fp.RoundingMode.RTO
        assert fp.FP32.rounding_mode() is fp.RoundingMode.RNE   # unchanged

    @given(common_contexts())
    def test_every_common_context_answers(self, ctx: fp.Context):
        """The value, not just the type: `rounding_mode()` reports the `rm` the
        context was built with."""
        rm = ctx.rounding_mode()
        assert rm is None or isinstance(rm, fp.RoundingMode)
        assert rm == getattr(ctx, 'rm', None)
        # a context that rounds names its rule
        if ctx.round_params() != (None, None):
            assert rm is not None

    @pytest.mark.parametrize('ctx', [
        fp.MPBFloatContext(8, -14, fp.FP16.format().pos_maxval if False else
                           __import__('fpy2.analysis.format_infer', fromlist=['AbstractFormat'])
                           .AbstractFormat.from_format(fp.FP16.format()).pos_bound,
                           fp.RoundingMode.RTZ),
        fp.MPFloatContext(11, fp.RoundingMode.RAZ),
        fp.MPSFloatContext(11, -14, fp.RoundingMode.RTO),
        fp.MPFixedContext(-4, fp.RoundingMode.RTP),
    ], ids=['mpb_float', 'mp_float', 'mps_float', 'mp_fixed'])
    def test_each_family_reports_its_own_mode(self, ctx: fp.Context):
        assert ctx.rounding_mode() is ctx.rm
