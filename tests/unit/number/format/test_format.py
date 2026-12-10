"""
Tests for concrete format types, format() and from_format().

For each context class, we verify:
1. format() returns the correct format class with the correct parameters.
2. from_format() reconstructs a context equivalent to the original.
3. Format-specific methods (representable_under, to_ordinal, ...) work correctly.
4. Format equality and hashing work correctly.
"""

import pytest
import fpy2 as fp
import fpy2.number.format
from hypothesis import given, strategies as st

from tests.unit.generators import (
    mp_float_contexts,
    mps_float_contexts,
    mp_fixed_contexts,
    efloat_contexts,
    fixed_contexts,
    sm_fixed_contexts,
    common_contexts,
)


###########################################################
# Helper: generators for concrete format types

@st.composite
def mp_float_formats(draw, max_p: int = 64):
    p = draw(st.integers(1, max_p))
    return fp.number.format.MPFloatFormat(p)

@st.composite
def ieee_formats(draw, max_es: int = 5, max_nbits: int = 16):
    es = draw(st.integers(2, max_es))
    nbits = draw(st.integers(es + 2, max_nbits))
    return fp.number.format.IEEEFormat(es, nbits)

@st.composite
def fixed_formats(draw, min_scale: int = -8, max_scale: int = 8, max_nbits: int = 8):
    ctx = draw(fixed_contexts(min_scale=min_scale, max_scale=max_scale, max_nbits=max_nbits))
    return ctx.format()

@st.composite
def sm_fixed_formats(draw, min_scale: int = -8, max_scale: int = 8, max_nbits: int = 8):
    ctx = draw(sm_fixed_contexts(min_scale=min_scale, max_scale=max_scale, max_nbits=max_nbits))
    return ctx.format()

@st.composite
def exp_formats(draw, max_nbits: int = 8, min_eoffset: int = -16, max_eoffset: int = 16):
    nbits = draw(st.integers(1, max_nbits))
    eoffset = draw(st.integers(min_eoffset, max_eoffset))
    return fp.number.format.ExpFormat(nbits, eoffset)


###########################################################
# Tests: abstract hierarchy membership

class TestFormatHierarchy:
    """Verify that format types implement the correct abstract interfaces."""

    def test_mp_float_format_is_format(self):
        fmt = fp.number.format.MPFloatFormat(53)
        assert isinstance(fmt, fp.number.format.Format)
        assert not isinstance(fmt, fp.number.format.OrdinalFormat)
        assert not isinstance(fmt, fp.number.format.SizedFormat)
        assert not isinstance(fmt, fp.number.format.EncodableFormat)

    def test_mp_fixed_format_is_ordinal(self):
        fmt = fp.number.format.MPFixedFormat(-10)
        assert isinstance(fmt, fp.number.format.Format)
        assert isinstance(fmt, fp.number.format.OrdinalFormat)
        assert not isinstance(fmt, fp.number.format.SizedFormat)

    def test_mps_float_format_is_ordinal(self):
        fmt = fp.number.format.MPSFloatFormat(24, -126)
        assert isinstance(fmt, fp.number.format.OrdinalFormat)
        assert not isinstance(fmt, fp.number.format.SizedFormat)

    def test_mpb_fixed_format_is_sized(self):
        fmt = fp.number.format.MPBFixedFormat(-1, fp.RealFloat(exp=0, c=127))
        assert isinstance(fmt, fp.number.format.OrdinalFormat)
        assert isinstance(fmt, fp.number.format.SizedFormat)
        assert not isinstance(fmt, fp.number.format.EncodableFormat)

    def test_mpb_float_format_is_sized(self):
        fmt = fp.number.format.MPBFloatFormat(24, -126, fp.RealFloat(exp=128, c=0xffffff))
        assert isinstance(fmt, fp.number.format.OrdinalFormat)
        assert isinstance(fmt, fp.number.format.SizedFormat)
        assert not isinstance(fmt, fp.number.format.EncodableFormat)

    def test_efloat_format_is_encodable(self):
        fmt = fp.MX_E4M3.format()
        assert isinstance(fmt, fp.number.format.OrdinalFormat)
        assert isinstance(fmt, fp.number.format.SizedFormat)
        assert isinstance(fmt, fp.number.format.EncodableFormat)

    def test_ieee_format_is_encodable(self):
        fmt = fp.number.format.IEEEFormat(11, 64)
        assert isinstance(fmt, fp.number.format.EFloatFormat)
        assert isinstance(fmt, fp.number.format.EncodableFormat)

    def test_fixed_format_is_encodable(self):
        fmt = fp.SINT8.format()
        assert isinstance(fmt, fp.number.format.MPBFixedFormat)
        assert isinstance(fmt, fp.number.format.EncodableFormat)

    def test_sm_fixed_format_is_encodable(self):
        fmt = fp.SMFixedContext(0, 8).format()
        assert isinstance(fmt, fp.number.format.MPBFixedFormat)
        assert isinstance(fmt, fp.number.format.EncodableFormat)

    def test_exp_format_is_encodable(self):
        fmt = fp.MX_E8M0.format()
        assert isinstance(fmt, fp.number.format.EncodableFormat)


###########################################################
# Tests: format() and from_format() round-trip

class TestFormatRoundTrip:
    """Test that format() and from_format() round-trip correctly."""

    @given(mp_float_contexts(max_p=64))
    def test_mp_float_round_trip(self, ctx: fp.MPFloatContext):
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.MPFloatFormat)
        assert fmt.pmax == ctx.pmax
        assert fmt.enable_nan == ctx.enable_nan
        assert fmt.enable_inf == ctx.enable_inf
        # Reconstruct context from format
        ctx2 = fp.MPFloatContext.from_format(fmt)
        assert ctx2.pmax == ctx.pmax
        assert ctx2.enable_nan == ctx.enable_nan
        assert ctx2.enable_inf == ctx.enable_inf

    @given(mp_fixed_contexts(min_n=-32, max_n=32))
    def test_mp_fixed_round_trip(self, ctx: fp.MPFixedContext):
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.MPFixedFormat)
        assert fmt.nmin == ctx.nmin
        assert fmt.enable_nan == ctx.enable_nan
        assert fmt.enable_inf == ctx.enable_inf
        ctx2 = fp.MPFixedContext.from_format(fmt)
        assert ctx2.nmin == ctx.nmin
        assert ctx2.enable_nan == ctx.enable_nan
        assert ctx2.enable_inf == ctx.enable_inf

    @given(mps_float_contexts(max_p=64, min_emin=-128, max_emin=128))
    def test_mps_float_round_trip(self, ctx: fp.MPSFloatContext):
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.MPSFloatFormat)
        assert fmt.pmax == ctx.pmax
        assert fmt.emin == ctx.emin
        assert fmt.enable_nan == ctx.enable_nan
        assert fmt.enable_inf == ctx.enable_inf
        ctx2 = fp.MPSFloatContext.from_format(fmt)
        assert ctx2.pmax == ctx.pmax
        assert ctx2.emin == ctx.emin
        assert ctx2.enable_nan == ctx.enable_nan
        assert ctx2.enable_inf == ctx.enable_inf

    @given(efloat_contexts(max_es=4, max_nbits=8, min_eoffset=-8, max_eoffset=8))
    def test_efloat_round_trip(self, ctx: fp.EFloatContext):
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.EFloatFormat)
        assert fmt.es == ctx.es
        assert fmt.nbits == ctx.nbits
        assert fmt.enable_inf == ctx.enable_inf
        assert fmt.nan_kind == ctx.nan_kind
        assert fmt.eoffset == ctx.eoffset
        ctx2 = fp.EFloatContext.from_format(fmt)
        assert ctx2.es == ctx.es
        assert ctx2.nbits == ctx.nbits
        assert ctx2.enable_inf == ctx.enable_inf

    @given(ieee_formats(max_es=5, max_nbits=16))
    def test_ieee_round_trip(self, fmt: fp.number.format.IEEEFormat):
        ctx = fp.IEEEContext.from_format(fmt)
        assert isinstance(ctx, fp.IEEEContext)
        fmt2 = ctx.format()
        assert isinstance(fmt2, fp.number.format.IEEEFormat)
        assert fmt == fmt2

    @given(fixed_contexts(min_scale=-8, max_scale=8, max_nbits=8))
    def test_fixed_round_trip(self, ctx: fp.FixedContext):
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.FixedFormat)
        assert fmt.signed == ctx.signed
        assert fmt.scale == ctx.scale
        assert fmt.nbits == ctx.nbits
        ctx2 = fp.FixedContext.from_format(fmt)
        assert ctx2.signed == ctx.signed
        assert ctx2.scale == ctx.scale
        assert ctx2.nbits == ctx.nbits

    @given(sm_fixed_contexts(min_scale=-8, max_scale=8, max_nbits=8))
    def test_sm_fixed_round_trip(self, ctx: fp.SMFixedContext):
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.SMFixedFormat)
        assert fmt.scale == ctx.scale
        assert fmt.nbits == ctx.nbits
        ctx2 = fp.SMFixedContext.from_format(fmt)
        assert ctx2.scale == ctx.scale
        assert ctx2.nbits == ctx.nbits

    @given(exp_formats(max_nbits=8, min_eoffset=-8, max_eoffset=8))
    def test_exp_round_trip(self, fmt: fp.number.format.ExpFormat):
        ctx = fp.ExpContext.from_format(fmt)
        assert isinstance(ctx, fp.ExpContext)
        assert ctx.nbits == fmt.nbits
        assert ctx.eoffset == fmt.eoffset
        fmt2 = ctx.format()
        assert fmt2 == fmt


###########################################################
# Tests: format equality and hashing

class TestFormatEquality:
    """Test that format __eq__ and __hash__ work correctly."""

    def test_mp_float_eq(self):
        fmt1 = fp.number.format.MPFloatFormat(53)
        fmt2 = fp.number.format.MPFloatFormat(53)
        assert fmt1 == fmt2
        assert hash(fmt1) == hash(fmt2)

    def test_mp_float_neq(self):
        fmt1 = fp.number.format.MPFloatFormat(24)
        fmt2 = fp.number.format.MPFloatFormat(53)
        assert fmt1 != fmt2

    def test_mp_fixed_eq(self):
        fmt1 = fp.number.format.MPFixedFormat(-4, True, False)
        fmt2 = fp.number.format.MPFixedFormat(-4, True, False)
        assert fmt1 == fmt2
        assert hash(fmt1) == hash(fmt2)

    def test_mp_fixed_neq_nmin(self):
        assert fp.number.format.MPFixedFormat(-4) != fp.number.format.MPFixedFormat(-5)

    def test_mp_fixed_neq_enable_nan(self):
        assert fp.number.format.MPFixedFormat(-4, True) != fp.number.format.MPFixedFormat(-4, False)

    def test_ieee_eq(self):
        fmt1 = fp.number.format.IEEEFormat(11, 64)
        fmt2 = fp.number.format.IEEEFormat(11, 64)
        assert fmt1 == fmt2
        assert hash(fmt1) == hash(fmt2)

    def test_ieee_neq(self):
        assert fp.number.format.IEEEFormat(8, 32) != fp.number.format.IEEEFormat(11, 64)

    def test_fixed_format_eq(self):
        fmt1 = fp.number.format.FixedFormat(True, 0, 8)
        fmt2 = fp.number.format.FixedFormat(True, 0, 8)
        assert fmt1 == fmt2
        assert hash(fmt1) == hash(fmt2)

    def test_sm_fixed_format_eq(self):
        fmt1 = fp.number.format.SMFixedFormat(0, 8)
        fmt2 = fp.number.format.SMFixedFormat(0, 8)
        assert fmt1 == fmt2
        assert hash(fmt1) == hash(fmt2)

    @given(common_contexts(), common_contexts())
    def test_eq_is_symmetric_and_equal_formats_hash_alike(self, x: fp.Context, y: fp.Context):
        a, b = x.format(), y.format()
        assert (a == b) == (b == a)
        if a == b:
            assert hash(a) == hash(b)

    def test_ieee_is_the_efloat_with_its_parameters(self):
        ctx = fp.EFloatContext(8, 32, True, fp.EFloatNanKind.IEEE_754, 0)
        assert fp.FP32.format() == ctx.format() and ctx.format() == fp.FP32.format()
        assert hash(fp.FP32.format()) == hash(ctx.format())
        assert fp.FP32 == ctx and hash(fp.FP32) == hash(ctx) and ctx.is_equiv(fp.FP32)

    @pytest.mark.parametrize('ctx,other', [
        (fp.FixedContext(True, -8, 16), fp.MPBFixedContext(-9, fp.RealFloat(exp=-8, c=(1 << 15) - 1),
                                                           neg_maxval=fp.RealFloat(s=True, exp=-8, c=1 << 15),
                                                           enable_neg_zero=False)),
        (fp.SMFixedContext(0, 8), fp.MPBFixedContext(-1, fp.RealFloat.from_int(127))),
    ], ids=['fixed', 'sm_fixed'])
    def test_another_class_is_another_format(self, ctx: fp.Context, other: fp.Context):
        """Same values, but the subclass adds an encoding: not equal, not equivalent."""
        a, b = ctx.format(), other.format()
        assert a != b and b != a
        assert not ctx.is_equiv(other) and not other.is_equiv(ctx)


###########################################################
# Tests: enable_nan / enable_inf on the float formats

class TestFloatFormatSpecialValues:
    """`enable_nan`/`enable_inf` gate special values on the float formats."""

    def _mpb(self, **kwargs):
        return fp.number.format.MPBFloatFormat(8, 4, fp.RealFloat(exp=0, c=100), **kwargs)

    def test_default_admits_specials(self):
        fmt = self._mpb()
        assert fmt.representable_in(fp.number.Float.nan())
        assert fmt.representable_in(fp.number.Float.inf(s=False))
        assert fmt.representable_in(fp.number.Float.inf(s=True))

    def test_disabled_specials_not_representable(self):
        fmt = self._mpb(enable_nan=False, enable_inf=False)
        assert not fmt.representable_in(fp.number.Float.nan())
        assert not fmt.representable_in(fp.number.Float.inf(s=False))
        assert not fmt.representable_in(fp.number.Float.inf(s=True))
        # finite values are unaffected
        assert fmt.representable_in(fp.RealFloat(exp=0, c=50))

    @pytest.mark.parametrize('enable_inf', [True, False])
    @pytest.mark.parametrize('fixed', [False, True])
    @pytest.mark.parametrize('s', [False, True])
    def test_infval_is_the_ordinal_past_max(self, enable_inf: bool, fixed: bool, s: bool):
        """`±infval` is one ordinal past `±MAX_VAL`, with or without
        infinities; one further has none, and an infinity has no ordinal."""
        if fixed:
            fmt = fp.number.format.MPBFixedFormat(-1, fp.RealFloat(c=7), enable_inf=enable_inf)
        else:
            fmt = self._mpb(enable_inf=enable_inf)
        i = fmt.to_ordinal(fmt.infval(s))
        assert i == fmt.to_ordinal(fmt.maxval(s)) + (-1 if s else 1)
        assert fmt.from_ordinal(i) == fmt.infval(s)
        with pytest.raises(ValueError):
            fmt.from_ordinal(i + (-1 if s else 1))
        if enable_inf:
            with pytest.raises(ValueError):
                fmt.to_ordinal(fp.number.Float.inf(s=s))

    def test_context_from_format_keeps_disabled_specials(self):
        for fmt in (self._mpb(enable_nan=False), self._mpb(enable_inf=False)):
            ctx = fp.MPBFloatContext.from_format(fmt)
            assert ctx.format() == fmt
            assert ctx.enable_nan == fmt.enable_nan
            assert ctx.enable_inf == fmt.enable_inf


###########################################################
# Tests: EncodableFormat methods

class TestEncodableFormat:
    """Test EncodableFormat methods on format types."""

    @given(exp_formats(max_nbits=8, min_eoffset=-8, max_eoffset=8).flatmap(
        lambda fmt: st.tuples(
            st.just(fmt),
            st.integers(0, (1 << fmt.nbits) - 2)  # representable ordinals (exclude NaN = all ones)
        )
    ))
    def test_exp_encode_decode_roundtrip(self, fmt_i):
        fmt, i = fmt_i
        x = fmt.decode(i)
        assert isinstance(x, fp.Float)
        if not x.isnan:
            encoded = fmt.encode(x)
            assert isinstance(encoded, int)
            decoded = fmt.decode(encoded)
            assert x == decoded

    @given(ieee_formats(max_es=5, max_nbits=16))
    def test_ieee_total_bits(self, fmt: fp.number.format.IEEEFormat):
        assert fmt.total_bits() == fmt.nbits

    @given(fixed_formats(min_scale=-8, max_scale=8, max_nbits=8))
    def test_fixed_total_bits(self, fmt: fp.number.format.FixedFormat):
        assert fmt.total_bits() == fmt.nbits

    @given(exp_formats(max_nbits=8, min_eoffset=-8, max_eoffset=8))
    def test_exp_total_bits(self, fmt: fp.number.format.ExpFormat):
        assert fmt.total_bits() == fmt.nbits


###########################################################
# Tests: specific known-good values

class TestFormatKnownValues:
    """Test format types with known-good values."""

    def test_fp64_format_from_format(self):
        ctx = fp.FP64
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.IEEEFormat)
        assert fmt.es == 11
        assert fmt.nbits == 64
        ctx2 = fp.IEEEContext.from_format(fmt)
        assert ctx2.is_equiv(ctx)

    def test_fp32_format_from_format(self):
        ctx = fp.FP32
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.IEEEFormat)
        assert fmt.es == 8
        assert fmt.nbits == 32
        ctx2 = fp.IEEEContext.from_format(fmt)
        assert ctx2.is_equiv(ctx)

    def test_sint8_format(self):
        ctx = fp.SINT8
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.FixedFormat)
        assert fmt.signed
        assert fmt.nbits == 8

    def test_uint8_format(self):
        ctx = fp.UINT8
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.FixedFormat)
        assert not fmt.signed
        assert fmt.nbits == 8

    def test_mx_e8m0_format(self):
        ctx = fp.MX_E8M0
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.ExpFormat)
        assert fmt.nbits == 8

    def test_mp_float_format_format_method(self):
        """format() on MPFloatContext returns MPFloatFormat."""
        ctx = fp.MPFloatContext(24)
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.MPFloatFormat)
        assert fmt.pmax == 24

    def test_mps_format_minval(self):
        """MPSFloatFormat.minval() works correctly."""
        fmt = fp.number.format.MPSFloatFormat(24, -126)
        minv = fmt.minval()
        assert isinstance(minv, fp.Float)
        assert minv.is_positive()
        neg_minv = fmt.minval(s=True)
        assert isinstance(neg_minv, fp.Float)
        assert neg_minv.is_negative()

    def test_mpb_float_format(self):
        """MPBFloatFormat works correctly."""
        ctx = fp.MPBFloatContext(24, -126, fp.RealFloat(exp=128, c=0xffffff))
        fmt = ctx.format()
        assert isinstance(fmt, fp.number.format.MPBFloatFormat)
        assert fmt.pmax == ctx.pmax
        assert fmt.emin == ctx.emin

    def test_efloat_format_encode_decode(self):
        """EFloatFormat encode/decode works correctly."""
        fmt = fp.MX_E4M3.format()
        ctx = fp.MX_E4M3
        v = ctx.round(1.5)
        enc = fmt.encode(v)
        dec = fmt.decode(enc)
        assert v == dec
