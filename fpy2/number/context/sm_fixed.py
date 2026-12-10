"""
This module defines fixed-width, sign-magnitude, fixed-point numbers.
"""

from typing import Any

from ...utils import DEFAULT, DefaultOr, bitmask, default_or, default_repr
from ..number import RNG, Float, RealFloat
from ..round import OverflowMode, RoundingMode
from .context import EncodableContext
from .format import EncodableFormat
from .mpb_fixed import MPBFixedContext, MPBFixedFormat


class SMFixedFormat(MPBFixedFormat, EncodableFormat):
    """
    Number format for sign-magnitude, fixed-width, fixed-point numbers.

    This format is parameterized by the scale factor `scale` and
    the total number of bits `nbits`.
    It describes the set of representable values for `SMFixedContext`.
    """

    scale: int
    """the implicit scale factor of the representation"""

    nbits: int
    """the total number of bits in the representation"""

    def __init__(self, scale: int, nbits: int) -> None:
        if not isinstance(scale, int):
            raise TypeError(f'Expected \'int\' for scale={scale}, got {type(scale)}')
        if not isinstance(nbits, int):
            raise TypeError(f'Expected \'int\' for nbits={nbits}, got {type(nbits)}')
        if nbits < 2:
            raise ValueError(f'nbits={nbits} must be at least 2 for SMFixedFormat')

        nmin = scale - 1
        pos_maxval = RealFloat(exp=scale, c=bitmask(nbits - 1))

        MPBFixedFormat.__init__(self, nmin, pos_maxval)
        self.scale = scale
        self.nbits = nbits

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, SMFixedFormat)
            and self.scale == other.scale
            and self.nbits == other.nbits
        )

    def __hash__(self) -> int:
        return hash((self.__class__, self.scale, self.nbits))

    def __repr__(self) -> str:
        return self.__class__.__name__ + f'(scale={self.scale!r}, nbits={self.nbits!r})'

    def total_bits(self) -> int:
        return self.nbits

    def encode(self, x: Float) -> int:
        if not isinstance(x, Float):
            raise TypeError(f'Expected \'Float\', got x={x}')
        if not self.representable_in(x):
            raise ValueError(f'Expected representable value, got x={x} for self={self}')

        sbit = 1 if x.s else 0

        if x.c == 0:
            c = 0
        else:
            offset = x.exp - self.scale
            if offset >= 0:
                c = x.c << offset
            else:
                c = x.c >> -offset

        return (sbit << (self.nbits - 1)) | c

    def decode(self, x: int) -> Float:
        if not isinstance(x, int):
            raise TypeError(f'Expected \'int\', got x={x}')
        if x < 0 or x >= (1 << self.nbits):
            raise ValueError(f'Expected value in range [0, {1 << self.nbits}), got x={x}')

        s = bool((x >> (self.nbits - 1)) & 1)
        c = x & bitmask(self.nbits - 1)
        return Float(s, self.scale, c)


class SMFixedContext(MPBFixedContext, EncodableContext):
    """
    Rounding context for fixed-width, sign-magnitude, fixed-point numbers.

    This context is parameterized by the scale factor `scale`,
    the total number of bits `nbits`, the rounding mode `rm`, and
    the overflow behavior `overflow`.

    Optionally, specify the following keywords:

    - `nan_value`: if NaN is not enabled, what value should NaN round to? [default: `None`];
      if not set, then `round()` will raise a `ValueError` on NaN.
    - `inf_value`: if Inf is not enabled, what value should Inf round to? [default: `None`];
      if not set, then `round()` will raise a `ValueError` on infinity.
    """

    _fmt: SMFixedFormat

    def __init__(
        self,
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
        fmt = SMFixedFormat(scale, nbits)
        super().__init__(
            nmin=fmt.nmin,
            maxval=fmt.pos_maxval,
            rm=rm,
            overflow=overflow,
            num_randbits=num_randbits,
            rng=rng,
            enable_nan=False,
            enable_inf=False,
            nan_value=nan_value,
            inf_value=inf_value
        )

        self._fmt = fmt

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
            f'{self.__class__.__name__}(scale={self.scale!r}, nbits={self.nbits!r}, '
            f'rm={self.rm!r}, overflow={self.overflow!r}, '
            f'num_randbits={self.num_randbits!r}, nan_value={self.nan_value!r}, '
            f'inf_value={self.inf_value!r})'
        )

    def with_params(
        self, *,
        scale: DefaultOr[int] = DEFAULT,
        nbits: DefaultOr[int] = DEFAULT,
        rm: DefaultOr[RoundingMode] = DEFAULT,
        overflow: DefaultOr[OverflowMode] = DEFAULT,
        num_randbits: DefaultOr[int | None] = DEFAULT,
        rng: DefaultOr[RNG | None] = DEFAULT,
        nan_value: DefaultOr[Float | None] = DEFAULT,
        inf_value: DefaultOr[Float | None] = DEFAULT,
        **kwargs: Any
    ) -> 'SMFixedContext':
        if kwargs:
            raise TypeError(f'Unexpected keyword arguments: {kwargs}')
        return SMFixedContext(
            default_or(scale, self._fmt.scale),
            default_or(nbits, self._fmt.nbits),
            default_or(rm, self.rm),
            default_or(overflow, self.overflow),
            default_or(num_randbits, self.num_randbits),
            rng=default_or(rng, self.rng),
            nan_value=default_or(nan_value, self.nan_value),
            inf_value=default_or(inf_value, self.inf_value),
        )

    def format(self) -> SMFixedFormat:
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
    ) -> 'SMFixedContext':
        """Creates a context from a `SMFixedFormat` and rounding parameters."""
        if not isinstance(fmt, SMFixedFormat):
            raise TypeError(f'Expected \'SMFixedFormat\', got {type(fmt)}')
        if overflow is None:
            overflow = OverflowMode.WRAP
        return cls(
            fmt.scale, fmt.nbits, rm, overflow, num_randbits,
            rng=rng, nan_value=nan_value, inf_value=inf_value,
        )
