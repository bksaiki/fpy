"""
This module defines the number format type.
"""

from abc import ABC, abstractmethod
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
        xr = round_prepare(x, p, n)
        if isinstance(xr, Float):
            if xr.is_nar():
                raise ValueError(f'Expected a finite value, got x={x}')
            xr = xr.as_real()
        if xr.is_zero():
            return Fraction(0)
        i = self._ordinal(Float.from_real(xr))
        if i is not None:
            return Fraction(i)
        # between its two steps in the unbounded system, which must have
        # ordinals: beyond `±infval` they do not
        below, above = xr.next_down(p, n), xr.next_up(p, n)
        i = self._step_ordinal(below)
        self._step_ordinal(above)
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

    def _step_ordinal(self, y: RealFloat) -> int:
        """The ordinal of a step *y* in the unbounded system; a zero is 0."""
        return 0 if y.is_zero() else self.to_ordinal(Float.from_real(y))

    def _next_towards(self, x: Float, y: Float) -> Float:
        """
        Returns the next value after `x` towards `y`.
        """
        if y.isinf:
            step = -1 if y.s else 1
            return self.from_ordinal(self.to_ordinal(x) + step)
        else:
            xord = self.to_ordinal(x)
            yord = self.to_ordinal(y)
            step = 1 if xord < yord else -1
            return self.from_ordinal(xord + step)

    def next_towards(self, x: Float, y: Float) -> Float:
        """
        Returns the next value after `x` towards `y`.
        Past `±MAX_VAL`, it is `±infval`.

        Raises a `ValueError` if
        - `x` or `y` is not representable under this format, or
        - `x` or `y` is `NaN`, or
        - `x` is infinite
        - `x == y`
        """
        if not self.representable_in(x):
            raise ValueError('x is not representable under this format', x)
        if not self.representable_in(y):
            raise ValueError('y is not representable under this format', y)
        if x.isnan:
            raise ValueError('x is NaN', x)
        if y.isnan:
            raise ValueError('y is NaN', y)
        if x.isinf:
            raise ValueError('x is infinite', x)
        if x == y:
            raise ValueError('x and y are equal so there is no next value towards y', x, y)
        return self._next_towards(x, y)

    def next_towards_zero(self, x: Float) -> Float:
        """
        Returns the next value after `x` towards zero.

        Raises a `ValueError` if
        - `x` is not representable under this format, or
        - `x` is `NaN`, or
        - `x` is infinite
        - `x == 0`
        """
        if not self.representable_in(x):
            raise ValueError('x is not representable under this format', x)
        if x.isnan:
            raise ValueError('x is NaN', x)
        if x.isinf:
            raise ValueError('x is infinite', x)
        if x == 0:
            raise ValueError('x is zero so there is no next value towards zero', x)
        return self._next_towards(x, self.from_ordinal(0))

    def next_away_zero(self, x: Float) -> Float:
        """
        Returns the next value after `x` away from zero.
        Past `±MAX_VAL`, it is `±infval`.

        Raises a `ValueError` if
        - `x` is not representable under this format, or
        - `x` is `NaN`, or
        - `x` is infinite
        - `x == 0`
        """
        if not self.representable_in(x):
            raise ValueError('x is not representable under this format', x)
        if x.isnan:
            raise ValueError('x is NaN', x)
        if x.isinf:
            raise ValueError('x is infinite', x)
        if x == 0:
            raise ValueError('x is zero so there is no next value away from zero', x)
        # zero is ordinal 0, so away from it is one ordinal further from 0
        xord = self.to_ordinal(x)
        return self.from_ordinal(xord + (-1 if xord < 0 else 1))

    def next_up(self, x: Float) -> Float:
        """
        Returns the next value after `x` towards positive infinity.
        Past `MAX_VAL`, it is `infval`.

        Raises a `ValueError` if
        - `x` is not representable under this format, or
        - `x` is `NaN`, or
        - `x` is infinite
        """
        if not self.representable_in(x):
            raise ValueError('x is not representable under this format', x)
        if x.isnan:
            raise ValueError('x is NaN', x)
        if x.isinf:
            raise ValueError('x is infinite', x)
        return self._next_towards(x, Float(isinf=True))

    def next_down(self, x: Float) -> Float:
        """
        Returns the next value after `x` towards negative infinity.
        Past `-MAX_VAL`, it is `-infval`.

        Raises a `ValueError` if
        - `x` is not representable under this format, or
        - `x` is `NaN`, or
        - `x` is infinite
        """
        if not self.representable_in(x):
            raise ValueError('x is not representable under this format', x)
        if x.isnan:
            raise ValueError('x is NaN', x)
        if x.isinf:
            raise ValueError('x is infinite', x)
        return self._next_towards(x, Float(isinf=True, s=True))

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
