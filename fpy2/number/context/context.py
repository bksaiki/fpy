"""
This module defines the rounding context type.
"""

from abc import ABC, abstractmethod
from fractions import Fraction
from typing import Any, Self

from ..gmputils import round_prepare
from ..number import Float, Real, RealFloat
from ..round import RoundingMode
from .format import EncodableFormat, Format, OrdinalFormat, SizedFormat

__all__ = [
    'Context',
    'EncodableContext',
    'OrdinalContext',
    'SizedContext',
    'zero_sign',
]


def zero_sign(x: RealFloat | Float, enable_neg_zero: bool) -> bool:
    """The sign *x* keeps under a context with `enable_neg_zero`."""
    return x.s and (enable_neg_zero or not x.is_zero())


class Context(ABC):
    """
    Rounding context type.

    Most mathematical operators on numbers
    can be decomposed into two steps:

    1. a mathematically-correct operation over real numbers,
    interpreting numbers as real numbers;

    2. a rounding operation to limit the number significant digits
    and decide how the "lost" digits will affect the final output.

    Thus, rounding enforces a particular "format" for numbers,
    but they should just be considered unbounded real numbers
    when in isolation. The characteristics of the rounding operation are
    summarized by this type.

    A context is one rounding function onto its format, `format()`: the
    format is the set of representable values, and the context adds the
    rounding parameters that pick the function.  Format parameters read
    through a context, such as `pmax`, come from its format.
    """

    def __enter__(self) -> Self:
        raise RuntimeError('do not call directly')

    def __exit__(self, *args: object) -> None:
        raise RuntimeError('do not call directly')

    @abstractmethod
    def with_params(self, **kwargs: Any) -> Self:
        """Returns `self` but with updated parameters."""
        ...

    @abstractmethod
    def is_stochastic(self) -> bool:
        """
        Returns if this context is stochastic.

        Stochastic contexts are used for probabilistic rounding.
        """
        ...

    @abstractmethod
    def format(self) -> Format:
        """
        Returns the number format associated with this context.

        The format describes the set of representable values without
        the rounding rule. Format-only methods on `Context`
        (`representable_under`, etc.) default to delegating
        to the corresponding method on `self.format()`.
        """
        ...

    def is_equiv(self, other: 'Context') -> bool:
        """
        Returns if this context and another context round values to
        the same set of representable values. Two contexts are equivalent
        if they produce the same set of representable values.
        """
        if not isinstance(other, Context):
            raise TypeError(f'Expected \'Context\', got \'{type(other)}\' for other={other}')
        return self.format() == other.format()

    def _bind(self, y: Float) -> Float:
        """*y*, a value of this context's format, as one of this context."""
        y._ctx = self
        return y

    def _bind_representable(self, y: Float) -> Float:
        """*y* as a value of this context where it is representable; another,
        such as `±infval`, stays unbound."""
        return self._bind(y) if self.format().representable_in(y) else y

    def representable_under(self, x: Float | RealFloat) -> bool:
        """
        Returns if `x` is representable under this context.

        Representable is not the same as canonical,
        but every canonical value must be representable.
        """
        match x:
            case Float():
                if x.ctx is not None and self.format() == x.ctx.format():
                    # same context, so representable
                    return True
            case RealFloat():
                pass
            case _:
                raise TypeError(f'Expected \'RealFloat\' or \'Float\', got \'{type(x)}\' for x={x}')
        return self.format().representable_in(x)

    def canonical_under(self, x: Float) -> bool:
        """
        Returns if `x` is canonical under this context.

        This function only considers relevant attributes to judge
        if a value is canonical. Thus, there may be more than
        one canonical value for a given number despite the function name.
        The result of `self.normalize()` is always canonical.
        """
        return self.format().canonical_under(x)

    def normal_under(self, x: Float) -> bool:
        """
        Returns if `x` is "normal" under this context.

        For IEEE-style contexts, this means that `x` is finite, non-zero,
        and `x.normalize()` has full precision.
        """
        return self.format().normal_under(x)

    def normalize(self, x: Float) -> Float:
        """Returns the canonical form of `x` under this context."""
        return self._bind(self.format().normalize(x))

    @abstractmethod
    def rounding_mode(self) -> RoundingMode | None:
        """
        Returns the rounding mode used under this context, or `None` where
        there is none.
        """
        ...

    @abstractmethod
    def round_params(self) -> tuple[int | None, int | None]:
        """
        Returns the rounding parameters `(max_p, min_n)` used for rounding
        under this context.

        - (p, None) => floating-point style rounding
        - (p, n) => floating-point style rounding with subnormalization
        - (None, n) => fixed-point style rounding
        - (None, None) => real computation; no rounding

        These parameters also determine the amount of precision for
        intermediate round-to-odd operations (provided by MPFR / `gmpy2`).
        """
        ...

    def round(self, x: Real | RealFloat | str, *, exact: bool = False) -> Float:
        """
        Rounds any number according to this context.

        If `exact=True`, then the rounding operation will raise a `ValueError`
        if rounding produces an inexact result.
        """
        return self._round_at(self._round_prepare(x), None, exact)

    def round_at(self, x: Real | RealFloat | str, n: int, *, exact: bool = False) -> Float:
        """
        Rounds any number to a representable value with
        an unnormalized exponent of at minimum `n + 1`.

        Rounding is done by the following rules:

        - if `x` is representable and has an unnormalized exponent
          of at minimum `n + 1`, then `self.round_at(x, n) == x`
        - if `x` is between two representable values `i1 < x < i2`
          where both `i1` and `i2` have unnormalized exponents of at
          minimum `n + 1`,  then the context information determines
          which value is returned.

        If `exact=True`, then the rounding operation will raise a `ValueError`
        if rounding produces an inexact result.
        """
        if not isinstance(n, int):
            raise TypeError(f'Expected \'int\' for n={n}, got {type(n)}')
        return self._round_at(self._round_prepare(x), n, exact)

    def _round_at(self, x: RealFloat | Float, n: int | None, exact: bool) -> Float:
        """Rounds *x*, already prepared, with no digit below position *n*
        (`None`: precision alone decides)."""
        raise NotImplementedError

    def round_integer(self, x: Real | RealFloat | str) -> Float:
        """
        Rounds any number to an integer according to this context.

        Rounding is done by the following rules:

        - if `x` is a representable integer, then `self.round_integer(x) == x`
        - if `x` is between two representable integers `i1 < x < i2`,
          then the context information determines which integer
          is returned.

        This is equivalent to `self.round_at(x, -1)`.
        """
        return self.round_at(x, -1)

    def _round_prepare(self, x: Real | RealFloat | str) -> RealFloat | Float:
        """
        Initial step during rounding: *x* as a `RealFloat` or `Float` that
        rounds under this context as *x* does (`round_prepare`).
        """
        p, n = self.round_params()
        return round_prepare(x, p, n)


class OrdinalContext(Context):
    """
    Rounding context for formats that map to ordinal numbers.

    Most common number formats fall under this category.
    There exists a bijection between representable values
    and a subset of the integers.
    """

    @abstractmethod
    def format(self) -> OrdinalFormat:
        ...

    def _bind_ordinal(self, y: Float) -> Float:
        """*y*, a value with an ordinal, as a value of this context unless
        it is `±infval`."""
        return y if self.format()._is_infval(y) else self._bind(y)

    def to_ordinal(self, x: Float) -> int:
        """
        Maps a number to an ordinal number.

        In a context with a maximum value, `±infval` maps to the ordinal one
        past `±MAX_VAL`.  Infinities and NaN have no ordinal.
        """
        return self.format().to_ordinal(x)

    def to_fractional_ordinal(self, x: Real | RealFloat | str) -> Fraction:
        """
        Maps a number to a (fractional) ordinal number.

        Unlike `self.to_ordinal(x)`, the argument `x` does not
        have to be representable under this context.
        If `x` is representable, then
        `self.to_ordinal(x) == self.to_fractional_ordinal(x)`.
        Otherwise, between its neighbors `y1 < x < y2`, it is
        `to_ordinal(y1) + (x - y1) / (y2 - y1)`: linear, so increasing.

        Raises a `ValueError` if `x` is not finite or lies beyond `±infval`.
        """
        return self.format().to_fractional_ordinal(x)

    def dist(self, x: Real | RealFloat | str, y: Real | RealFloat | str) -> Fraction:
        """
        `to_fractional_ordinal(x) - to_fractional_ordinal(y)`: positive if
        `x > y`, negative if `x < y`, zero if equal.
        """
        return self.format().dist(x, y)

    def from_ordinal(self, x: int) -> Float:
        """
        Maps an ordinal number to a number: the inverse of `to_ordinal()`.
        """
        return self._bind_ordinal(self.format().from_ordinal(x))

    def minval(self, s: bool = False) -> Float:
        """
        Returns the (signed) representable value with the minimum magnitude
        under this context.

        This value will map to +/-1 through `to_ordinal()`.
        """
        return self._bind(self.format().minval(s))

    def next_towards(self, x: Real | RealFloat | str, y: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards `y`: `next_up(x)` or
        `next_down(x)`, and `x` itself if `y == x` and `x` is representable
        or `±infval`.  `y` may be infinite.

        Raises a `ValueError` if `x` is not finite, `y` is NaN, `y == x`
        for an `x` neither representable nor `±infval`, or the next value
        lies beyond `±infval`.
        """
        return self._bind_ordinal(self.format().next_towards(x, y))

    def next_below(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards zero: where `x` is not
        representable, `x` rounded towards zero.  `next_below(±0)` is `±0`.

        Raises a `ValueError` if `x` is not finite or lies beyond `±infval`.
        """
        return self._bind(self.format().next_below(x))

    def next_above(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` away from zero: where `x` is not
        representable, `x` rounded away from zero.  Past `±MAX_VAL`, it is
        `±infval`.

        Raises a `ValueError` if `x` is not finite or the next value lies
        beyond `±infval`.
        """
        return self._bind_ordinal(self.format().next_above(x))

    def next_up(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards positive infinity: where `x`
        is not representable, `x` rounded up.  Past `MAX_VAL`, it is `infval`.

        Raises a `ValueError` if `x` is not finite or the next value lies
        beyond `±infval`.
        """
        return self._bind_ordinal(self.format().next_up(x))

    def next_down(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the next value after `x` towards negative infinity: where `x`
        is not representable, `x` rounded down.  Past `-MAX_VAL`, it is
        `-infval`.

        Raises a `ValueError` if `x` is not finite or the next value lies
        beyond `±infval`.
        """
        return self._bind_ordinal(self.format().next_down(x))

    def ulp_up(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap above `x`: `next_up(x)` minus `x` rounded down.  Where
        `x` is not representable, the gap between its neighbors; past
        `MAX_VAL`, its binade's spacing.

        Raises a `ValueError` where `next_up(x)` or `x` rounded down does
        not exist.
        """
        return self._bind_representable(self.format().ulp_up(x))

    def ulp_down(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap below `x`: `x` rounded up minus `next_down(x)`.  Where
        `x` is not representable, the gap between its neighbors; past
        `-MAX_VAL`, its binade's spacing.

        Raises a `ValueError` where `next_down(x)` or `x` rounded up does
        not exist.
        """
        return self._bind_representable(self.format().ulp_down(x))

    def ulp_above(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap away from zero: `ulp_up(x)` for a positive `x` and
        `ulp_down(x)` for a negative one.  `ulp_above(±0)` is the least
        positive representable value.

        Raises a `ValueError` where `next_above` does.
        """
        return self._bind_representable(self.format().ulp_above(x))

    def ulp_below(self, x: Real | RealFloat | str) -> Float:
        """
        Returns the gap toward zero: `ulp_down(x)` for a positive `x` and
        `ulp_up(x)` for a negative one.

        Raises a `ValueError` for a zero, and where `next_below` does.
        """
        return self._bind_representable(self.format().ulp_below(x))


class SizedContext(OrdinalContext):
    """
    Rounding context for formats encodable in a fixed size.

    These formats may be mapped to ordinal numbers, and they
    have a (positive) minimum and (positive) maximum value.
    """

    @property
    def emax(self) -> int:
        """
        The normalized exponent of the maximum representable value
        under this context.
        """
        return self.format().emax

    @abstractmethod
    def format(self) -> SizedFormat:
        ...

    def maxval(self, s: bool = False) -> Float:
        """
        Returns the (signed) representable value with the maximum magnitude
        under this context.

        If `self.maxval() == 0`, then this context cannot represent
        any finite, non-zero values.
        """
        return self._bind(self.format().maxval(s))

    def infval(self, s: bool = False) -> Float:
        """
        Returns the (signed) value that is the "next" value after
        the maximum representable value under this context.
        """
        return self._bind_representable(self.format().infval(s))

    def largest(self) -> Float:
        """
        Returns the largest representable value (towards positive infinity)
        under this context.
        """
        return self._bind(self.format().largest())

    def smallest(self) -> Float:
        """
        Returns the smallest representable value (towards negative infinity)
        under this context.
        """
        return self._bind(self.format().smallest())


class EncodableContext(SizedContext):
    """
    Rounding context for formats that can be encoded as bitstrings.

    Most common number formats fall under this category.
    These formats define a way to encode a number in memory.
    """

    @abstractmethod
    def format(self) -> EncodableFormat:
        ...

    def total_bits(self) -> int:
        """Returns the total number of bits used to encode a number under this context."""
        return self.format().total_bits()

    def encode(self, x: Float) -> int:
        """
        Encodes a number constructed under this context as a bitstring.
        This operation is context dependent.
        """
        return self.format().encode(x)

    def decode(self, x: int) -> Float:
        """
        Decodes a bitstring as a a number constructed under this context.
        This operation is context dependent.
        """
        return self._bind(self.format().decode(x))
