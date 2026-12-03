"""
Bit-accurate models of Google TPU MXU arithmetic, from MMA-Sim's TPU
models (https://github.com/microsoft/MMA-Sim, unreleased at b953d74:
`arithmetic/fdp.py`, `tpu/sim.py`).

Unlike `nv.py` and `amd.py`, the accumulator is not part of the
datapath: the MXU computes a dot product `sum_k a_k * b_k`, and an
external FP32 adder merges `c` into the result. The models compute

    d = add_fp32(mxu(a, b), c)

An instruction without `C` is `c = -0.0`: `x + (-0.0) = x` in RNE, so
the MXU result, signed zero included, passes through unchanged.

Instruction-to-model mapping (BF16 or FP8 inputs, FP32 output):

    arch    weight load   inputs       K    model          F   P  M  sticky  cross
    -----------------------------------------------------------------------------
    v5e     vmatpush      BF16         128  make_ftz_fdp   26  4  2  yes     no
    v6e     vmatpush3     BF16         128  make_ftz_fdp   26  4  2  yes     no
    v6e     vmatpush1+2   BF16         256  make_ftz_fdp   26  4  4  yes     yes
    v7      vmatpush3     BF16         128  make_ftz_fdp   27  4  2  no      no
    v7      vmatpush1     BF16         256  make_ftz_fdp   27  8  2  no      yes
    v7      vmatpush1     E4M3FN/E5M2  256  make_t_fdp

The alignment reads each exact product's exponent (`logb(a * b)`), not
the sum of its factors' exponent fields, and zero products never take
part, so there is no `e_zero` and the models need no format contexts.
NaN results are a canonical NaN (0x7FC00000) on the hardware; FPy has
no payloads, so the models just return NaN.
"""

import fpy2 as fp

from .utils import (flush_subnormal, flush_subnormal_signed, fused_sum,
                    overflow_inf, sum_special_values)

RNE_FP32 = fp.FP32
P_FP32 = fp.FP32.pmax
TINY_FP32 = 2.0 ** fp.FP32.emin

# the FP8 datapath's intermediate format: 9 significant bits in FP32's
# exponent range, as the hardware carries it (FP8 values never reach its
# subnormals or overflow, and never produce -0)
P9_RTZ = fp.IEEEContext(8, 17, fp.RM.RTZ)
P9_RNE = fp.IEEEContext(8, 17, fp.RM.RNE)

###########################################################
# Helpers

@fp.fpy(ctx=fp.REAL)
def add_fp32(x, y):
    """FP32 RNE addition; inputs and output flush to +/-0.0 (sign kept)."""
    x = flush_subnormal_signed(x, TINY_FP32)
    y = flush_subnormal_signed(y, TINY_FP32)
    with RNE_FP32:
        z = fp.round(x + y)
    return flush_subnormal_signed(z, TINY_FP32)

@fp.fpy(ctx=fp.REAL)
def cross_halves(xs):
    """
    Reorders `xs` (length 2h) as consecutive blocks
    `xs[4i:4i+4], xs[h+4i:h+4i+4]` for i < h/4, interleaving its halves.
    """
    h = len(xs) / 2
    ys = fp.empty(2 * h)
    for i in range(h / 4):
        for j in range(4):
            ys[8 * i + j] = xs[4 * i + j]
            ys[8 * i + 4 + j] = xs[h + 4 * i + j]
    return ys

@fp.fpy(ctx=fp.REAL)
def merge_pairs(xs):
    """FP32 sums of adjacent pairs."""
    return [add_fp32(xs[2 * i], xs[2 * i + 1]) for i in range(len(xs) / 2)]

###########################################################
# Model factories

def make_ftz_fdp(F: int, P: int, M: int, sticky: bool, cross: bool):
    """
    Builds an FTZ-FDP dot-product-accumulate; BF16 MXU instructions.

    The products are summed `P` at a time in fused partials, truncated
    at `F` fractional bits below the leading product. The partials are
    merged `M` at a time by pairwise FP32 adds, and the merges summed
    serially from +0. `sticky` applies v5e/v6e's sticky correction;
    `cross` reorders the K = 256 operands (`cross_halves`) first.
    Assumes `P * M` divides K.
    """
    assert P in (4, 8) and M in (2, 4), 'unsupported FTZ-FDP configuration'

    @fp.fpy(ctx=fp.REAL)
    def partial(A, B):
        """One fused P-wide partial, rounded to FP32."""
        # Step 1: exact products of flushed inputs; |p| >= 2^128 overflows
        prods = [overflow_inf(flush_subnormal(a, TINY_FP32) * flush_subnormal(b, TINY_FP32))
                 for a, b in zip(A, B)]
        if any([not fp.isfinite(p) for p in prods]):
            return sum_special_values(prods, 0)

        # subnormal products flush to +0, and zeros take no part
        prods = [flush_subnormal(p, TINY_FP32) for p in prods]
        if all([p == 0 for p in prods]):
            return 0

        # Step 2: truncate at F fractional bits below the leading product
        n = max([fp.logb(p) for p in prods]) - F - 1   # logb(0) = -inf
        with fp.MPFixedContext(n, fp.RM.RTZ):
            ts = [fp.round(p) for p in prods]
        t = sum(ts)

        # Step 3 (v5e/v6e): discarded tails of surviving terms become a
        # signed half-LSB, cancelling if both signs occur
        if sticky:
            up = any([r != p and r > 0 for p, r in zip(prods, ts)])
            down = any([r != p and r < 0 for p, r in zip(prods, ts)])
            s = t + (2 ** n if up else 0) - (2 ** n if down else 0)
            if abs(t) < 2 ** (n + 1 + P_FP32):
                # FP32 holds t exactly: the tail truncates it at the LSB
                with fp.MPFixedContext(n, fp.RM.RTZ):
                    t = fp.round(s)
            else:
                # FP32 rounds t: the tail is its sticky bit
                t = s

        # Step 4: round to FP32; a zero or subnormal partial is +0
        with RNE_FP32:
            r = fp.round(t)
        return flush_subnormal(r, TINY_FP32)

    @fp.fpy(ctx=fp.REAL)
    def ftz_fdp(A, B, c):
        """Fused partials, pairwise merges, serial sum, then `c`."""
        if cross:
            A = cross_halves(A)
            B = cross_halves(B)
        parts = [partial(A[i:i + P], B[i:i + P]) for i in range(0, len(A), P)]
        parts = merge_pairs(parts)
        if M == 4:
            parts = merge_pairs(parts)
        d = 0
        for x in parts:
            d = add_fp32(d, x)
        return add_fp32(d, c)

    return ftz_fdp

def make_t_fdp():
    """
    Builds a T-FDP dot-product-accumulate; v7 FP8 MXU instructions
    (K = 256, E4M3FN or E5M2).

    The `cross_halves`-reordered products are summed 8 at a time in
    fused partials, truncated at 8 fractional bits below the leading
    product and then to 9 significant bits; the partials are summed
    serially from +0, each sum rounded to nearest at 9 significant
    bits. No flushing: FP8 products cannot leave FP32's normal range.
    """
    @fp.fpy(ctx=fp.REAL)
    def partial(A, B):
        """One fused 8-wide partial, truncated to 9 significant bits."""
        prods = [a * b for a, b in zip(A, B)]
        if any([not fp.isfinite(p) for p in prods]):
            return sum_special_values(prods, 0)
        if all([p == 0 for p in prods]):
            return 0

        n = max([fp.logb(p) for p in prods]) - 9   # 8 fractional bits
        t = fused_sum(prods, n, fp.RM.RTZ)
        with P9_RTZ:
            return fp.round(t)

    @fp.fpy(ctx=fp.REAL)
    def t_fdp(A, B, c):
        """Fused partials, serial 9-bit sum, then `c`."""
        A = cross_halves(A)
        B = cross_halves(B)
        d = 0
        for i in range(0, len(A), 8):
            x = partial(A[i:i + 8], B[i:i + 8])
            # FP64 has at least 2 * 9 + 2 bits, so rounding its sum again
            # is rounding the exact sum
            with fp.FP64:
                s = d + x
            with P9_RNE:
                d = fp.round(s)
        return add_fp32(d, c)

    return t_fdp


def table8_cases():
    """
    The paper's Eq. 10 example on every TPU model:

        d = 2^23 + (-2^23) + (-0.5) + (-0.25) + (-0.125)

    The exact answer is -0.875. The MXU rounds -2^23 - 0.875 to FP32
    (or truncates the small products away, on FP8) before `c` is
    added. FP8 uses E5M2 so the inputs are representable. Returns
    (name, result thunk, expected) triples.
    """
    def pad(xs, k):
        return xs + [0.0] * (k - len(xs))

    a = [-2.0**13, -0.5, -0.25, -0.125]
    b = [2.0**10, 1.0, 1.0, 1.0]
    c = 2.0**23

    def dpa(model, k):
        return lambda: float(model(pad(a, k), pad(b, k), c))

    return [
        ('v5e/v6e.bf16 K128',  dpa(make_ftz_fdp(26, 4, 2, True, False), 128),  -1.0),
        ('v6e.bf16 K256',      dpa(make_ftz_fdp(26, 4, 4, True, True), 256),   -1.0),
        ('v7.bf16 K128',       dpa(make_ftz_fdp(27, 4, 2, False, False), 128), -1.0),
        ('v7.bf16 K256',       dpa(make_ftz_fdp(27, 8, 2, False, True), 256),  -1.0),
        ('v7.e5m2 K256',       dpa(make_t_fdp(), 256),                         0.0),
    ]


if __name__ == "__main__":
    for name, thunk, expected in table8_cases():
        print(f'{name:20s} {thunk():+.3f}')
