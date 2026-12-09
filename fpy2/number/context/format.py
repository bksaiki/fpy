"""
This module defines the number format type.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from fractions import Fraction

from ..gmputils import round_prepare
from ..number import Float, Real, RealFloat

__all__ = [
    'EncodableFormat',
    'Format',
    'OrdinalFormat',
    'SizedFormat',
]

def _exact(x: Real | RealFloat | str) -> Fraction:
    """*x*, finite, as an exact rational."""
    match x:
        case Float() | RealFloat():
            return x.as_rational()
        case _:
            return Fraction(x)


class Format(ABC):
    """
    Number format type.

    A number format describes the set of representable values
    and the encoding of those values without specifying a rounding rule.
    It is a projection of a `Context` that retains only the
    format-specific parameters.

    Use `Context.format()` to obtain the format of a context
    and `Context.from_format()` to create a context from a format.
    """

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """
        Returns if this format and another format represent
        the same set of values.
        """
        ...

    @abstractmethod
    def __hash__(self) -> int:
        ...

    @abstractmethod
    def representable_in(self, x: Float | RealFloat) -> bool:
        """
        Returns if `x` is representable under this format.

        Representable is not the same as canonical,
        but every canonical value must be representable.
        """
        ...

    @abstractmethod
    def canonical_under(self, x: Float) -> bool:
        """
        Returns if `x` is canonical under this format.

        This function only considers relevant attributes to judge
        if a value is canonical. Thus, there may be more than
        one canonical value for a given number despite the function name.
        The result of `self.normalize()` is always canonical.
        """
        ...

    @abstractmethod
    def normal_under(self, x: Float) -> bool:
        """
        Returns if `x` is "normal" under this format.

        For IEEE-style formats, this means that `x` is finite, non-zero,
        and `x.normalize()` has full precision.
        """
        ...

    @abstractmethod
    def normalize(self, x: Float) -> Float:
        """Returns the canonical form of `x` under this format."""
        ...


class OrdinalFormat(Format):
    """
    Number format for formats that map to ordinal numbers.

    Most common number formats fall under this category.
    There exists a bijection between representable values
    and a subset of the integers.
    """

    def to_ordinal(self, x: Float) -> int:
        """
        Maps a number to an ordinal number.

        In a format with a maximum value, `±infval` maps to the ordinal one
        past `±MAX_VAL`.  Infinities and NaN have no ordinal.
        """
        if not isinstance(x, Float):
            raise TypeError(f'Expected a \'Float\', got \'{type(x)}\' for x={x}')
        i = self._ordinal(x)
        if i is None:
            raise ValueError(f'x={x} has no ordinal under this format')
        return i

    @abstractmethod
    def _ordinal(self, x: Float) -> int | None:
        """*x*'s ordinal (`to_ordinal`), or `None` where it has none."""
        ...

    def to_fractional_ordinal(self, x: Real | RealFloat | str) -> Fraction:
        """
        Maps a number to a (fractional) ordinal number.

        Unlike `self.to_ordinal(x)`, the argument `x` does not
        have to be representable under this format.
        If `x` is representable, then
        `self.to_ordinal(x) == self.to_fractional_ordinal(x)`.
        Otherwise, between its neighbors `y1 < x < y2`, it is
        `to_ordinal(y1) + (x - y1) / (y2 - y1)`: linear, so increasing.

        Raises a `ValueError` if `x` is not finite or lies beyond `±infval`.
        """
        p, n = self.unbounded_params()
        xr = self._prepare(x)
        i = self._ordinal(Float() if xr.is_zero() else Float.from_real(xr))
        if i is not None:
            return Fraction(i)
        # between its two steps in the unbounded system, which must be values
        # of this format or `±infval`
        below, above = xr.next_down(p, n), xr.next_up(p, n)
        i = self.to_ordinal(self._value(below))
        self._value(above)
        lo, hi = below.as_rational(), above.as_rational()
        return i + (_exact(x) - lo) / (hi - lo)

    def dist(self, x: Real | RealFloat | str, y: Real | RealFloat | str) -> Fraction:
        """
        The signed count of steps from `y` to `x`, in units of the gap
        between neighbors: `to_fractional_ordinal(x) - to_fractional_ordinal(y)`.
        Positive if `x > y`, negative if `x < y`, zero if equal.
        """
        return self.to_fractional_ordinal(x) - self.to_fractional_ordinal(y)

    @abstractmethod
    def from_ordinal(self, x: int) -> Float:
        """
        Maps an ordinal number to a number: the inverse of `to_ordinal()`.
        """
        ...

    @abstractmethod
    def minval(self, s: bool = False) -> Float:
        """
        Returns the (signed) representable value with the minimum magnitude
        under this format.

        This value will map to +/-1 through `to_ordinal()`.
        """
        ...

    @abstractmethod
    def unbounded_params(self) -> tuple[int | None, int | None]:
        """
        The precision `p` and least absolute digit `n` of the unbounded
        system this format's values are cut from, as `RealFloat.round`
        takes them (`None`: unbounded).
        """
        ...

    def _prepare(self, x: Real | RealFloat | str) -> RealFloat:
        """*x* as a `RealFloat` that steps and rounds in this format's
        unbounded system as *x* does (`round_prepare`).

        Raises a `ValueError` if *x* is not finite.
        """
        p, n = self.unbounded_params()
        xr = round_prepare(x, p, n)
        if isinstance(xr, Float):
            if xr.is_nar():
                raise ValueError(f'Expected a finite value, got x={x}')
            xr = xr.as_real()
        return xr

    def _value(self, y: RealFloat) -> Float:
        """A step *y* as a value of this format, or `±infval`: a `-0` is
        `+0` where the format has no `-0`.

        Raises a `ValueError` if it is neither, as past `±infval`.
        """
        v = Float.from_real(y)
        if v.is_zero() and v.s and not self.representable_in(v):
            v = Float()
        if self._ordinal(v) is None:
            raise ValueError(f'{v} is neither a value of this format nor `±infval`')
        return v

    def next_towards(self, x: Real | RealFloat | str, y: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards `y`: `next_up(x)` or
        `next_down(x)`, and `x` itself if `y == x`.  `y` may be infinite.

        Raises a `ValueError` if `x` is not finite, `y` is NaN, or the step
        lies beyond `±infval`.
        """
        xr = self._prepare(x)
        if isinstance(y, float):
            y = Float.from_float(y)
        if isinstance(y, Float) and y.isnan:
            raise ValueError(f'Expected a non-NaN value, got y={y}')
        if isinstance(y, Float) and y.isinf:
            up = not y.s
        else:
            d = _exact(y) - _exact(x)
            if d == 0:
                return Float.from_real(xr)
            up = d > 0
        return self.next_up(xr) if up else self.next_down(xr)

    def next_towards_zero(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards zero: off this format, `x`
        rounded towards zero.  A zero is its own.

        Raises a `ValueError` if `x` is not finite or lies beyond `±infval`.
        """
        p, n = self.unbounded_params()
        xr = self._prepare(x)
        if xr.is_zero():
            return self._value(xr)
        return self._value(xr.next_towards_zero(p, n))

    def next_away_zero(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` away from zero: off this format,
        `x` rounded away from zero.  Past `±MAX_VAL`, it is `±infval`.

        Raises a `ValueError` if `x` is not finite or the step lies beyond
        `±infval`.
        """
        p, n = self.unbounded_params()
        return self._value(self._prepare(x).next_away_zero(p, n))

    def next_up(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards positive infinity: off this
        format, `x` rounded up.  Past `MAX_VAL`, it is `infval`.

        Raises a `ValueError` if `x` is not finite or the step lies beyond
        `±infval`.
        """
        p, n = self.unbounded_params()
        return self._value(self._prepare(x).next_up(p, n))

    def next_down(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards negative infinity: off this
        format, `x` rounded down.  Past `-MAX_VAL`, it is `-infval`.

        Raises a `ValueError` if `x` is not finite or the step lies beyond
        `±infval`.
        """
        p, n = self.unbounded_params()
        return self._value(self._prepare(x).next_down(p, n))

    def ulp_up(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap above `x`: `next_up(x)` minus `x` rounded down.  Off
        this format, the gap between its neighbors; past `MAX_VAL`, its
        binade's spacing.

        Raises a `ValueError` where `next_up` does.
        """
        xr = self._prepare(x)
        return self.next_up(xr) - self._rounded(xr, self.next_down)

    def ulp_down(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap below `x`: `x` rounded up minus `next_down(x)`.  Off
        this format, the gap between its neighbors.

        Raises a `ValueError` where `next_down` does.
        """
        xr = self._prepare(x)
        return self._rounded(xr, self.next_up) - self.next_down(xr)

    def ulp_above(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap away from zero: `ulp_up(x)` for a positive `x` and
        `ulp_down(x)` for a negative one.  A zero's is the least value.

        Raises a `ValueError` where `next_away_zero` does.
        """
        xr = self._prepare(x)
        return self.ulp_down(xr) if xr.s else self.ulp_up(xr)

    def ulp_below(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap toward zero: `ulp_down(x)` for a positive `x` and
        `ulp_up(x)` for a negative one.

        Raises a `ValueError` for a zero, which has no gap toward zero, and
        where `next_towards_zero` does.
        """
        xr = self._prepare(x)
        if xr.is_zero():
            raise ValueError(f'a zero has no gap toward zero: x={x}')
        return self.ulp_up(xr) if xr.s else self.ulp_down(xr)

    def _rounded(self, xr: RealFloat, step: Callable[[RealFloat], Float]) -> Float:
        """*xr* itself where it is a value of this format or `±infval`, else
        its *step*: rounding it down with `next_down`, up with `next_up`."""
        v = Float() if xr.is_zero() else Float.from_real(xr)
        return v if self._ordinal(v) is not None else step(xr)


class SizedFormat(OrdinalFormat):
    """
    Number format for formats encodable in a fixed size.

    These formats may be mapped to ordinal numbers, and they
    have a (positive) minimum and (positive) maximum value.
    """

    @property
    def emax(self) -> int:
        """
        The normalized exponent of the maximum representable value
        under this format.
        """
        pos_e = self.largest().e
        neg_e = self.smallest().e
        return max(pos_e, neg_e)

    @abstractmethod
    def maxval(self, s: bool = False) -> Float:
        """
        Returns the (signed) representable value with the maximum magnitude
        under this format.

        If `self.maxval() == 0`, then this format cannot represent
        any finite, non-zero values.
        """
        ...

    @abstractmethod
    def infval(self, s: bool = False) -> Float:
        """
        Returns the (signed) value that is the "next" value after
        the maximum representable value under this format.
        """
        ...

    @abstractmethod
    def largest(self) -> Float:
        """
        Returns the largest representable value (towards positive infinity)
        under this format.
        """
        ...

    @abstractmethod
    def smallest(self) -> Float:
        """
        Returns the smallest representable value (towards negative infinity)
        under this format.
        """
        ...


class EncodableFormat(SizedFormat):
    """
    Number format for formats that can be encoded as bitstrings.

    Most common number formats fall under this category.
    These formats define a way to encode a number in memory.
    """

    @abstractmethod
    def total_bits(self) -> int:
        """Returns the total number of bits used to encode a number under this format."""
        ...

    @abstractmethod
    def encode(self, x: Float) -> int:
        """
        Encodes a number constructed under this format as a bitstring.
        This operation is format dependent.
        """
        ...

    @abstractmethod
    def decode(self, x: int) -> Float:
        """
        Decodes a bitstring as a number constructed under this format.
        This operation is format dependent.
        """
        ...
