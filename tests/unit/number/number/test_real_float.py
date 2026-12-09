import fpy2 as fp
import math
import pytest

from fractions import Fraction
from hypothesis import assume, given, strategies as st

from ...generators import real_floats, rounding_modes


class TestRealFloatConstructors():
    """Testing `RealFloat` constructors."""

    @given(st.integers())
    def test_from_int(self, a: int):
        x = fp.RealFloat.from_int(a)
        assert isinstance(x, fp.RealFloat)
        assert x == a

    @given(st.floats(allow_infinity=False, allow_nan=False))
    def test_from_float(self, a: float):
        x = fp.RealFloat.from_float(a)
        assert isinstance(x, fp.RealFloat)
        assert x == a

    @given(real_floats(prec_max=16, exp_min=-32, exp_max=32))
    def test_from_rational_roundtrip(self, x: fp.RealFloat):
        # `from_rational` recovers the value, though not necessarily the encoding
        y = fp.RealFloat.from_rational(x.as_rational())
        assert isinstance(y, fp.RealFloat)
        assert y == x


class TestRealFloatAsRational():
    """Testing `RealFloat.as_rational`, which must be exact."""

    @given(real_floats(prec_max=16, exp_min=-64, exp_max=64))
    def test_exact(self, x: fp.RealFloat):
        q = x.as_rational()
        assert isinstance(q, Fraction)
        assert q == x
        # the value is `(-1)^s * c * 2**exp`, computed independently here
        assert q == Fraction(x.m) * Fraction(2) ** x.exp

    @given(st.integers(min_value=-64, max_value=64), st.integers(min_value=-64, max_value=64))
    def test_scaling_by_power_of_two(self, m: int, exp: int):
        # covers both the `exp >= 0` and `exp < 0` branches
        x = fp.RealFloat(m=m, exp=exp)
        assert x.as_rational() == Fraction(m) * Fraction(2) ** exp

    @given(st.booleans(), st.integers(min_value=-32, max_value=32))
    def test_zero(self, s: bool, exp: int):
        # zero of either sign, at any exponent
        assert fp.RealFloat(s=s, exp=exp, c=0).as_rational() == 0

    @pytest.mark.parametrize('exp', [-(10 ** 6), 10 ** 6])
    def test_large_exponent_is_tractable(self, exp: int):
        # `2 ** exp` routes through `pow` and is dramatically slower than a
        # shift at this magnitude; guard against reintroducing it
        x = fp.RealFloat(s=False, exp=exp, c=3)
        assert x.as_rational() == Fraction(3) * Fraction(2) ** exp
        assert hash(x) == hash(x.as_rational())


class TestRealFloatReprMethods():
    """Testing `RealFloat` representation methods"""

    def test_is_more_significant(self):
        x = fp.RealFloat(c=7, exp=0)
        assert x.is_more_significant(-2)
        assert x.is_more_significant(-1)
        assert not x.is_more_significant(0)
        assert not x.is_more_significant(1)

        y = fp.RealFloat(c=3, exp=-2)
        assert y.is_more_significant(-4)
        assert y.is_more_significant(-3)
        assert not y.is_more_significant(-2)
        assert not y.is_more_significant(-1)
        assert not y.is_more_significant(0)

    @given(real_floats(prec_max=64, exp_max=512, exp_min=-512), st.integers(-512, 512))
    def test_split(self, x: fp.RealFloat, n: int):
        hi, lo = x.split(n)
        assert isinstance(hi, fp.RealFloat)
        assert isinstance(lo, fp.RealFloat)
        assert x == hi + lo, f'x={x}, n={n}, hi={hi}, lo={lo}'
        assert hi.is_more_significant(n), f'x={x}, n={n}, hi={hi}, lo={lo}'
        assert lo.e <= n, f'x={x}, n={n}, hi={hi}, lo={lo}'

    @given(
        real_floats(prec_max=128, exp_min=-512, exp_max=512),
        st.one_of(st.integers(0, 64), st.none()),
        st.one_of(st.integers(-512, 512), st.none())
    )
    def test_normalize(self, x: fp.RealFloat, p: int | None, n: int | None):
        try:
            y = x.normalize(p=p, n=n)
            assert isinstance(y, fp.RealFloat)
            assert x == y, f'x={x}, p={p}, n={n}, y={y}'
            if p is not None:
                assert y.p <= p, f'x={x}, p={p}, n={n}, y={y}'
            if n is not None:
                assert y.exp > n, f'x={x}, p={p}, n={n}, y={y}'
        except ValueError:
            assert p is not None or n is not None, f'x={x}, p={p}, n={n}'

            # compute the split point
            match p, n:
                case int(), None:
                    n = x.e - p
                case None, int():
                    pass
                case int(), int():
                    n = max(x.e - p, n)
                case _:
                    raise RuntimeError('unreachable')

            _, lo = x.split(n)
            assert lo != 0, f'x={x}, p={p}, n={n}'

    @given(
        real_floats(prec_max=128, exp_min=-512, exp_max=512),
        st.one_of(st.integers(1, 64), st.none()),
        st.one_of(st.integers(-512, 512), st.none())
    )
    def test_next_away_zero(self, x: fp.RealFloat, p: int | None, n: int | None):
        assume(n is None or x.exp > n)
        assume(p is None or x.p <= p)
        y = x.next_away_zero(p=p, n=n)
        assert isinstance(y, fp.RealFloat)
        assert y != 0, f'x={x}, p={p}, n={n}, y={y}'
        assert abs(y) > abs(x), f'x={x}, p={p}, n={n}, y={y}'
        if p is not None:
            assert y.p <= p, f'x={x}, p={p}, n={n}, y={y}'
        if n is not None:
            assert y.exp > n, f'x={x}, p={p}, n={n}, y={y}'

    @given(
        real_floats(prec_max=128, exp_min=-512, exp_max=512),
        st.one_of(st.integers(1, 64), st.none()),
        st.one_of(st.integers(-512, 512), st.none())
    )
    def test_next_towards_zero(self, x: fp.RealFloat, p: int | None, n: int | None):
        assume(n is None or x.exp > n)
        assume(p is None or x.p <= p)
        assume(x != 0)
        y = x.next_towards_zero(p=p, n=n)
        assert isinstance(y, fp.RealFloat)
        assert abs(y) < abs(x), f'x={x}, p={p}, n={n}, y={y}'
        if p is not None:
            assert y.p <= p, f'x={x}, p={p}, n={n}, y={y}'
        if n is not None:
            assert y.exp > n, f'x={x}, p={p}, n={n}, y={y}'

    @given(
        real_floats(prec_max=128, exp_min=-512, exp_max=512),
        st.one_of(st.integers(1, 64), st.none()),
        st.one_of(st.integers(-512, 512), st.none())
    )
    def test_next_up(self, x: fp.RealFloat, p: int | None, n: int | None):
        assume(n is None or x.exp > n)
        assume(p is None or x.p <= p)
        y = x.next_up(p=p, n=n)
        assert isinstance(y, fp.RealFloat)
        assert y > x, f'x={x}, p={p}, n={n}, y={y}'
        if p is not None:
            assert y.p <= p, f'x={x}, p={p}, n={n}, y={y}'
        if n is not None:
            assert y.exp > n, f'x={x}, p={p}, n={n}, y={y}'

    @given(
        real_floats(prec_max=128, exp_min=-512, exp_max=512),
        st.one_of(st.integers(1, 64), st.none()),
        st.one_of(st.integers(-512, 512), st.none())
    )
    def test_next_down(self, x: fp.RealFloat, p: int | None, n: int | None):
        assume(n is None or x.exp > n)
        assume(p is None or x.p <= p)
        y = x.next_down(p=p, n=n)
        assert isinstance(y, fp.RealFloat)
        assert y < x, f'x={x}, p={p}, n={n}, y={y}'
        if p is not None:
            assert y.p <= p, f'x={x}, p={p}, n={n}, y={y}'
        if n is not None:
            assert y.exp > n, f'x={x}, p={p}, n={n}, y={y}'


class TestRealFloatArithmetic():
    """Testing `RealFloat` arithmetic operations."""

    @given(st.floats(allow_infinity=False, allow_nan=False))
    def test_abs(self, a: float):
        expect = abs(Fraction(a))
        actual = abs(fp.RealFloat.from_float(a))
        assert actual == expect

    @given(st.floats(allow_infinity=False, allow_nan=False))
    def test_neg(self, a: float):
        expect = -Fraction(a)
        actual = -fp.RealFloat.from_float(a)
        assert actual == expect

    @given(st.floats(allow_infinity=False, allow_nan=False))
    def test_trunc(self, a: float):
        expect = math.trunc(Fraction(a))
        actual = math.trunc(fp.RealFloat.from_float(a))
        assert actual == expect

    @given(st.floats(allow_infinity=False, allow_nan=False))
    def test_floor(self, a: float):
        expect = math.floor(Fraction(a))
        actual = math.floor(fp.RealFloat.from_float(a))
        assert actual == expect

    @given(st.floats(allow_infinity=False, allow_nan=False))
    def test_ceil(self, a: float):
        expect = math.ceil(Fraction(a))
        actual = math.ceil(fp.RealFloat.from_float(a))
        assert actual == expect

    @given(st.floats(allow_infinity=False, allow_nan=False))
    def test_round(self, a: float):
        expect = round(Fraction(a))
        actual = round(fp.RealFloat.from_float(a))
        assert actual == expect

    @given(
        st.floats(allow_infinity=False, allow_nan=False),
        st.floats(allow_infinity=False, allow_nan=False)
    )
    def test_add(self, a: float, b: float):
        expect = Fraction(a) + Fraction(b)
        actual = fp.RealFloat.from_float(a) + fp.RealFloat.from_float(b)
        assert actual == expect

    @pytest.mark.parametrize('a, b, expect_neg', [
        (-0.0, -0.0, True),
        (0.0, -0.0, False),
        (-0.0, 0.0, False),
        (0.0, 0.0, False),
    ])
    def test_add_of_two_zeros_keeps_the_ieee_sign(self, a, b, expect_neg):
        """IEEE 754 §6.3: a sum of two zeros is ``-0`` only when both are."""
        actual = fp.RealFloat.from_float(a) + fp.RealFloat.from_float(b)
        assert actual.is_zero()
        assert actual.s is expect_neg
        # and it agrees with the platform float
        assert actual.s is (math.copysign(1.0, a + b) < 0)

    @given(
        st.floats(allow_infinity=False, allow_nan=False),
        st.integers()
        | st.floats(allow_infinity=False, allow_nan=False)
        | st.fractions().filter(lambda x: fp.utils.is_dyadic(x))
    )
    def test_add_mixed(self, a: float, b: int | float | Fraction):
        actual = fp.RealFloat.from_float(a) + b
        assert isinstance(actual, fp.RealFloat)

    def test_add_inf_nan_for_out_of_range_self(self):
        """``RealFloat + inf/nan`` must return the absorbing value
        without converting ``self`` to a Python float — otherwise
        ``RealFloat``s outside ``float``'s range raise ``ValueError``.
        """
        huge = fp.RealFloat(s=False, exp=2000, c=1)
        with pytest.raises(ValueError, match='not representable'):
            float(huge)
        assert huge + float('inf') == float('inf')
        assert huge + float('-inf') == float('-inf')
        assert math.isnan(huge + float('nan'))

    def test_sub_inf_for_out_of_range_self(self):
        """``__sub__`` delegates to ``__add__(-other)`` so the same
        out-of-range path must succeed."""
        huge = fp.RealFloat(s=False, exp=2000, c=1)
        assert huge - float('inf') == float('-inf')
        assert huge - float('-inf') == float('inf')

    @given(
        st.floats(allow_infinity=False, allow_nan=False),
        st.floats(allow_infinity=False, allow_nan=False)
    )
    def test_sub(self, a: float, b: float):
        expect = Fraction(a) - Fraction(b)
        actual = fp.RealFloat.from_float(a) - fp.RealFloat.from_float(b)
        assert actual == expect

    @given(
        st.floats(allow_infinity=False, allow_nan=False),
        st.integers()
        | st.floats(allow_infinity=False, allow_nan=False)
        | st.fractions().filter(lambda x: fp.utils.is_dyadic(x))
    )
    def test_sub_mixed(self, a: float, b: int | float | Fraction):
        actual = fp.RealFloat.from_float(a) - b
        assert isinstance(actual, fp.RealFloat)

    @given(
        st.floats(allow_infinity=False, allow_nan=False),
        st.floats(allow_infinity=False, allow_nan=False)
    )
    def test_mul(self, a: float, b: float):
        expect = Fraction(a) * Fraction(b)
        actual = fp.RealFloat.from_float(a) * fp.RealFloat.from_float(b)
        assert actual == expect

    @given(
        st.floats(allow_infinity=False, allow_nan=False),
        st.integers()
        | st.floats(allow_infinity=False, allow_nan=False)
        | st.fractions().filter(lambda x: fp.utils.is_dyadic(x))
    )
    def test_mul_mixed(self, a: float, b: int | float | Fraction):
        actual = fp.RealFloat.from_float(a) * b
        assert isinstance(actual, fp.RealFloat)

    @given(
        st.floats(allow_infinity=False, allow_nan=False).filter(lambda x: x != 0.0),
        st.integers(min_value=0, max_value=1000)
    )
    def test_pow(self, a: float, b: int):
        expect = Fraction(a) ** b
        actual = fp.RealFloat.from_float(a) ** b
        assert actual == expect


class TestRealFloatNext():
    """Testing `RealFloat.next_*` in a system of `p` digits above `n`."""

    @given(
        st.integers(min_value=1, max_value=8),
        st.integers(min_value=-20, max_value=20),
        real_floats(prec_max=16, exp_min=-30, exp_max=30),
    )
    def test_next_up_and_down(self, p: int, n: int, x: fp.RealFloat):
        """`x` lies strictly between its steps, which are adjacent in the
        system where `x` is off it: there they are its roundings down and
        up."""
        below, above = x.next_down(p, n), x.next_up(p, n)
        assert below < x < above
        on = x == x.round(p, n, fp.RM.RTZ)
        assert below.next_up(p, n) == (x if on else above)
