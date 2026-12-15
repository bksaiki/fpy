"""
cpp backend: round-to-odd from nearest-even arithmetic, emitted inline.

mpfx's ``engine_eft.hpp``, flattened into statements at the use site: the
nearest-even result, an error-free transformation of its error, and
``round_finalize``, which keeps the result if the error is zero or the result
odd and otherwise steps to its neighbor toward the error.  Emitted only where
:func:`fpy2.analysis.format_infer.eft_ok` admits the operands; non-finite
operands, a zero divisor and a non-positive square root take the nearest-even
operation, whose result the rounding mode does not change.

Each operation is its own statement, which contraction within a statement
(clang's default) leaves alone; ``-ffp-contract=fast`` fuses across statements
and breaks ``fma``'s.  ``FLT_EVAL_METHOD == 0`` is asserted where the code is
emitted.
"""

from collections.abc import Callable, Sequence
from typing import Protocol

from ...analysis.format_infer import (
    AbstractFormat,
    EftOp,
    FormatBound,
    eft_ok,
    to_abstract,
)
from ...ast.fpyast import Add, Div, Expr, Fma, Mul, Sqrt, Sub
from ...number import RM, Context
from ...number.format import IEEEFormat
from .types import CppScalar

__all__ = ['emit_rto', 'rto_admits', 'rto_op', 'rto_type']

_OPS: dict[type[Expr], EftOp] = {
    Add: EftOp.ADD, Sub: EftOp.SUB, Mul: EftOp.MUL,
    Div: EftOp.DIV, Sqrt: EftOp.SQRT, Fma: EftOp.FMA,
}
"""The nodes lowered one operation at a time."""

_NATIVE = ((CppScalar.F32, IEEEFormat(8, 32)), (CppScalar.F64, IEEEFormat(11, 64)))


def rto_op(e: Expr) -> EftOp | None:
    """*e*'s round-to-odd lowering, if it has one."""
    return _OPS.get(type(e))


def rto_type(ctx: Context) -> CppScalar | None:
    """``float`` or ``double`` where *ctx* rounds to odd in that format."""
    if ctx.rounding_mode() is not RM.RTO or ctx.is_stochastic():
        return None
    fmt = ctx.format()
    return next((ty for ty, f in _NATIVE if fmt == f), None)


def rto_admits(e: Expr, ctx: Context, formats: Sequence[FormatBound]) -> bool:
    """Whether *e* under *ctx*, its operands of *formats*, is lowered inline."""
    op = rto_op(e)
    if op is None or rto_type(ctx) is None:
        return False
    afs: list[AbstractFormat] = []
    for f in formats:
        af = to_abstract(f)
        if af is None:
            return False
        afs.append(af)
    return eft_ok(op, ctx, *afs)


_UINT = {CppScalar.F32: (CppScalar.U32, 32), CppScalar.F64: (CppScalar.U64, 64)}
"""The unsigned type holding a float type's bits, and its width."""


class Lines(Protocol):
    """Where emitted statements go: the emitter's line writer."""

    def add_line(self, line: str = '') -> None: ...
    def indent(self) -> None: ...
    def dedent(self) -> None: ...


class _Emit:
    """mpfx's error-free transformations, each step a fresh ``const``."""

    ty: str
    """the C++ spelling of the float type"""
    uint: CppScalar
    width: int
    out: Lines
    fresh: Callable[[], str]

    def __init__(self, ty: CppScalar, out: Lines, fresh: Callable[[], str]) -> None:
        self.ty = ty.format()
        self.uint, self.width = _UINT[ty]
        self.out = out
        self.fresh = fresh

    def let(self, expr: str, ty: str | None = None) -> str:
        t = self.fresh()
        self.out.add_line(f'const {ty or self.ty} {t} = {expr};')
        return t

    def fast_two_sum(self, x: str, y: str) -> tuple[str, str]:
        s = self.let(f'{x} + {y}')
        yy = self.let(f'{s} - {x}')
        return s, self.let(f'{y} - {yy}')

    def two_sum(self, x: str, y: str) -> tuple[str, str]:
        swap = self.let(f'std::fabs({x}) < std::fabs({y})', 'bool')
        a = self.let(f'{swap} ? {y} : {x}')
        b = self.let(f'{swap} ? {x} : {y}')
        return self.fast_two_sum(a, b)

    def two_prod(self, x: str, y: str) -> tuple[str, str]:
        p = self.let(f'{x} * {y}')
        return p, self.let(f'std::fma({x}, {y}, -{p})')

    def two_div(self, x: str, y: str) -> tuple[str, str]:
        q = self.let(f'{x} / {y}')
        return q, self.let(f'-std::fma({q}, {y}, -{x}) / {y}')

    def two_sqrt(self, x: str) -> tuple[str, str]:
        r1 = self.let(f'std::sqrt({x})')
        n = self.let(f'std::fma(-{r1}, {r1}, {x})')
        return r1, self.let(f'{n} / (static_cast<{self.ty}>(2) * {r1})')

    def eft_fma(self, x: str, y: str, z: str) -> tuple[str, str]:
        r1 = self.let(f'std::fma({x}, {y}, {z})')
        u1, u2 = self.two_prod(x, y)
        a1, a2 = self.two_sum(z, u2)
        b1, b2 = self.two_sum(u1, a1)
        g = self.let(f'({b1} - {r1}) + {b2}')
        return r1, self.let(f'{g} + {a2}')

    def distill3(self, ordered: bool, a0: str, a1: str, a2: str) -> tuple[str, str, str]:
        """One round of distillation; *ordered* if ``|a0| >= |a1|``."""
        s0, e0 = self.fast_two_sum(a0, a1) if ordered else self.two_sum(a0, a1)
        s1, e1 = self.two_sum(s0, a2)
        b1, b2 = self.two_sum(e0, e1)
        swap = self.let(f'std::fabs({s1}) < std::fabs({b1})', 'bool')
        return self.let(f'{swap} ? {b1} : {s1}'), self.let(f'{swap} ? {s1} : {b1}'), b2

    def finalize(self, r: str, hi: str, lo: str) -> None:
        """``r = round_finalize(hi, lo)``: the neighbor toward *lo* is toward
        zero when the signs differ, and either way the odd one."""
        u, w = self.uint.format(), self.width
        self.out.add_line(f'if ({lo} == static_cast<{self.ty}>(0)) {{')
        self.out.indent()
        self.out.add_line(f'{r} = {hi};')
        self.out.dedent()
        self.out.add_line('} else {')
        self.out.indent()
        bh, bl, b = self.fresh(), self.fresh(), self.fresh()
        self.out.add_line(f'{u} {bh};')
        self.out.add_line(f'{u} {bl};')
        self.out.add_line(f'std::memcpy(&{bh}, &{hi}, sizeof({self.ty}));')
        self.out.add_line(f'std::memcpy(&{bl}, &{lo}, sizeof({self.ty}));')
        self.out.add_line(f'const {u} {b} = ({bh} - (({bh} ^ {bl}) >> {w - 1})) | static_cast<{u}>(1);')
        self.out.add_line(f'std::memcpy(&{r}, &{b}, sizeof({self.ty}));')
        self.out.dedent()
        self.out.add_line('}')


def _fallback(op: EftOp, ty: CppScalar, xs: list[str]) -> tuple[str, str]:
    """When *op* takes the nearest-even operation, and that operation."""
    finite = ' || '.join(f'!std::isfinite({x})' for x in xs)
    match op:
        case EftOp.ADD:
            return finite, f'{xs[0]} + {xs[1]}'
        case EftOp.SUB:
            return finite, f'{xs[0]} - {xs[1]}'
        case EftOp.MUL:
            return finite, f'{xs[0]} * {xs[1]}'
        case EftOp.DIV:
            return f'{finite} || {xs[1]} == static_cast<{ty.format()}>(0)', f'{xs[0]} / {xs[1]}'
        case EftOp.SQRT:
            return f'{finite} || {xs[0]} <= static_cast<{ty.format()}>(0)', f'std::sqrt({xs[0]})'
        case EftOp.FMA:
            return finite, f'std::fma({xs[0]}, {xs[1]}, {xs[2]})'
        case EftOp.ADD3:
            return finite, f'({xs[0]} + {xs[1]}) + {xs[2]}'
        case _:
            raise RuntimeError(f'unreachable: {op}')


def _eft(op: EftOp, e: _Emit, xs: list[str]) -> tuple[str, str]:
    """The nearest-even result of *op* and its error."""
    match op:
        case EftOp.ADD:
            return e.two_sum(xs[0], xs[1])
        case EftOp.SUB:
            return e.two_sum(xs[0], f'-{xs[1]}')
        case EftOp.MUL:
            return e.two_prod(xs[0], xs[1])
        case EftOp.DIV:
            return e.two_div(xs[0], xs[1])
        case EftOp.SQRT:
            return e.two_sqrt(xs[0])
        case EftOp.FMA:
            return e.eft_fma(xs[0], xs[1], xs[2])
        case EftOp.ADD3:
            hi, lo, rest = e.distill3(True, *e.distill3(False, xs[0], xs[1], xs[2]))
            # mpfx returns it too, and `round_finalize` reads only the first two
            e.out.add_line(f'static_cast<void>({rest});')
            return hi, lo
        case _:
            raise RuntimeError(f'unreachable: {op}')


def emit_rto(
    op: EftOp, ty: CppScalar, args: Sequence[str], out: Lines, fresh: Callable[[], str],
) -> str:
    """
    Emit the round-to-odd *op* of *args* in the C++ float type *ty*
    (``F32`` or ``F64``) as statements into *out*, and return the name
    holding the result.  *fresh* supplies new identifiers.
    """
    e = _Emit(ty, out, fresh)
    xs = [a if a.isidentifier() else e.let(a) for a in args]
    special, fallback = _fallback(op, ty, xs)
    r = fresh()
    out.add_line(f'{ty.format()} {r};')
    out.add_line(f'if ({special}) {{')
    out.indent()
    out.add_line(f'{r} = {fallback};')
    out.dedent()
    out.add_line('} else {')
    out.indent()
    out.add_line('static_assert(FLT_EVAL_METHOD == 0, "fpy: round-to-odd needs no extended precision");')
    hi, lo = _eft(op, e, xs)
    e.finalize(r, hi, lo)
    out.dedent()
    out.add_line('}')
    return r
