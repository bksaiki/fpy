"""
This module defines the usual fixed-width, two's complement, fixed-point numbers.
"""

from typing import Any

from ...utils import DEFAULT, DefaultOr, bitmask, default_or, default_repr
from ..number import RNG, Float, RealFloat
from ..round import OverflowMode, RoundingMode
from .context import EncodableContext
from .format import EncodableFormat
from .mpb_fixed import MPBFixedContext, MPBFixedFormat


def _fixed_to_mpb_fixed(
    signed: bool,
    scale: int,
    nbits: int,
) -> tuple[RealFloat, RealFloat]:
    """
    Computes the maximum positive and negative values
    for a fixed-width fixed-point representation.
    """
    if signed:
        pos_maxval = RealFloat(exp=scale, c=bitmask(nbits - 1))
        neg_maxval = RealFloat(s=True, exp=scale, c=1 << (nbits - 1))
    else:
        pos_maxval = RealFloat(exp=scale, c=bitmask(nbits))
        neg_maxval = RealFloat.zero()

    return pos_maxval, neg_maxval


class FixedFormat(MPBFixedFormat, EncodableFormat):
    """
    Number format for two's complement, fixed-width, fixed-point numbers.

    This format is parameterized by whether it is signed `signed`,
    the scale factor `scale`, and the total number of bits `nbits`.
    It describes the set of representable values for `FixedContext`.
    """

    signed: bool
    """is the representation signed?"""

    scale: int
    """the implicit scale factor of the representation"""

    nbits: int
    """the total number of bits in the representation"""

    def __init__(self, signed: bool, scale: int, nbits: int) -> None:
        if not isinstance(signed, bool):
            raise TypeError(f'Expected \'bool\' for signed={signed}, got {type(signed)}')
        if not isinstance(scale, int):
            raise TypeError(f'Expected \'int\' for scale={scale}, got {type(scale)}')
        if not isinstance(nbits, int):
            raise TypeError(f'Expected \'int\' for nbits={nbits}, got {type(nbits)}')
        if signed:
            if nbits < 2:
                raise ValueError(f'For signed representation, nbits={nbits} must be at least 2')
        elif nbits < 1:
            raise ValueError(f'For unsigned representation, nbits={nbits} must be at least 1')

        pos_maxval, neg_maxval = _fixed_to_mpb_fixed(signed, scale, nbits)
        nmin = scale - 1

        # unlike sign-magnitude, two's complement has a single encoding
        # of zero, so a negative zero is not representable
        MPBFixedFormat.__init__(self, nmin, pos_maxval, neg_maxval,
                                enable_neg_zero=False)
        self.signed = signed
        self.scale = scale
        self.nbits = nbits

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, FixedFormat)
            and self.signed == other.signed
            and self.scale == other.scale
            and self.nbits == other.nbits
        )

    def __hash__(self) -> int:
        return hash((self.__class__, self.signed, self.scale, self.nbits))

    def __repr__(self) -> str:
        return self.__class__.__name__ + f'(signed={self.signed!r}, scale={self.scale!r}, nbits={self.nbits!r})'

    def total_bits(self) -> int:
        return self.nbits

    def encode(self, x: Float) -> int:
        if not isinstance(x, Float):
            raise TypeError(f'Expected \'Float\', got x={x}')
        if not self.representable_in(x):
            raise ValueError(f'Expected representable value, got x={x} for self={self}')

        if x.c == 0:
            c = 0
        else:
            offset = x.exp - self.scale
            if offset >= 0:
                c = x.c << offset
            else:
                c = x.c >> -offset

            if self.signed and x.s:
                c = (1 << self.nbits) - c

        return c

    def decode(self, x: int) -> Float:
        if not isinstance(x, int):
            raise TypeError(f'Expected \'int\', got x={x}')
        if x < 0 or x >= (1 << self.nbits):
            raise ValueError(f'Expected value in range [0, {1 << self.nbits}), got x={x}')

        if self.signed:
            smask = (1 << (self.nbits - 1))
            if x & smask == 0:
                c = x
                s = False
            else:
                c = (1 << self.nbits) - x
                s = True
        else:
            c = x
            s = False

        return Float(s=s, exp=self.scale, c=c)


class FixedContext(MPBFixedContext, EncodableContext):
    """
    Rounding context for two's fixed-width, two's complement, fixed-point numbers.

    This context is parameterized by whether it is signed, `signed`,
    the scale factor `scale`, the total number of bits `nbits`,
    the rounding mode `rm`, and the overflow behavior `overflow`.

    Optionally, specify the following keywords:

    - `nan_value`: if NaN is not enabled, what value should NaN round to? [default: `None`];
      if not set, then `round()` will raise a `ValueError` on NaN.
    - `inf_value`: if Inf is not enabled, what value should Inf round to? [default: `None`];
      if not set, then `round()` will raise a `ValueError` on infinity.

    Unlike `MPBFixedContext`, the `FixedContext` inherits from
    `EncodableContext`, since the representation has a well-defined encoding.
    """

    _fmt: FixedFormat

    def __init__(
        self,
        signed: bool,
        scale: int,
        nbits: int,
        rm: RoundingMode = RoundingMode.RNE,
        overflow: OverflowMode = OverflowMode.WRAP,
        num_randbits: int | None = 0,
        *,
        rng: RNG | None = None,
        nan_value: Float | None = None,
        inf_value: Float | None = None
    ) -> None:
        fmt = FixedFormat(signed, scale, nbits)
        super().__init__(
            fmt.nmin, fmt.pos_maxval, rm, overflow, num_randbits,
            neg_maxval=fmt.neg_maxval, rng=rng,
            enable_nan=False, enable_inf=False, enable_neg_zero=False,
            nan_value=nan_value, inf_value=inf_value
        )

        self._fmt = fmt

    @property
    def signed(self) -> bool:
        """is the representation signed?"""
        return self._fmt.signed

    @property
    def scale(self) -> int:
        """the implicit scale factor of the representation"""
        return self._fmt.scale

    @property
    def nbits(self) -> int:
        """the total number of bits in the representation"""
        return self._fmt.nbits

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}(signed={self.signed!r}, scale={self.scale!r}, '
            f'nbits={self.nbits!r}, rm={self.rm!r}, overflow={self.overflow!r}, '
            f'num_randbits={self.num_randbits!r}, nan_value={self.nan_value!r}, '
            f'inf_value={self.inf_value!r})'
        )

    def with_params(
        self, *,
        signed: DefaultOr[bool] = DEFAULT,
        scale: DefaultOr[int] = DEFAULT,
        nbits: DefaultOr[int] = DEFAULT,
        rm: DefaultOr[RoundingMode] = DEFAULT,
        overflow: DefaultOr[OverflowMode] = DEFAULT,
        num_randbits: DefaultOr[int | None] = DEFAULT,
        rng: DefaultOr[RNG | None] = DEFAULT,
        nan_value: DefaultOr[Float | None] = DEFAULT,
        inf_value: DefaultOr[Float | None] = DEFAULT,
        **kwargs: Any
    ) -> 'FixedContext':
        if kwargs:
            raise TypeError(f'Unexpected keyword arguments: {kwargs}')
        return FixedContext(
            default_or(signed, self._fmt.signed),
            default_or(scale, self._fmt.scale),
            default_or(nbits, self._fmt.nbits),
            default_or(rm, self.rm),
            default_or(overflow, self.overflow),
            default_or(num_randbits, self.num_randbits),
            rng=default_or(rng, self.rng),
            nan_value=default_or(nan_value, self.nan_value),
            inf_value=default_or(inf_value, self.inf_value),
        )

    def format(self) -> FixedFormat:
        return self._fmt

    @classmethod
    def from_format(
        cls,
        fmt: MPBFixedFormat,
        *,
        rm: RoundingMode = RoundingMode.RNE,
        overflow: OverflowMode | None = None,
        num_randbits: int | None = 0,
        rng: RNG | None = None,
        nan_value: Float | None = None,
        inf_value: Float | None = None,
    ) -> 'FixedContext':
        """Creates a context from a `FixedFormat` and rounding parameters."""
        if not isinstance(fmt, FixedFormat):
            raise TypeError(f'Expected \'FixedFormat\', got {type(fmt)}')
        if overflow is None:
            overflow = OverflowMode.WRAP
        return cls(
            fmt.signed, fmt.scale, fmt.nbits, rm, overflow, num_randbits,
            rng=rng, nan_value=nan_value, inf_value=inf_value,
        )
