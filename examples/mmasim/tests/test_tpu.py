"""
Validation for the TPU MXU models in `tpu.py`.

Two tiers:

1. Directed checks (need only `fpy2`): the paper's Eq. 10 example,
   special values, flushing and signed zeros, v5e/v6e's sticky
   correction, the K = 256 operand order, and the FP8 datapath's
   9-bit roundings.

2. A randomized differential sweep against the MMA-Sim reference
   implementation (https://github.com/microsoft/MMA-Sim), comparing
   every instruction configuration bit-for-bit, with and without `C`,
   over the five input distributions of `common.py` and one with
   widely spread exponents. This tier needs the `mmasim` package (see
   requirements.txt):

       pip install -r requirements.txt
       python tests/test_tpu.py [--trials N]
"""

import argparse
import os
import random
import sys

# the parent for `models`, this directory for `common`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fpy2 as fp
from models import tpu

FAILURES = 0

def check(name, ok, detail=''):
    global FAILURES
    print(f'{"ok  " if ok else "FAIL"} {name}{"" if ok else "  " + detail}')
    if not ok:
        FAILURES += 1

###########################################################
# Tier 1: directed checks (fpy2 only)

V5E = tpu.make_ftz_fdp(26, 4, 2, True, False)
V7 = tpu.make_ftz_fdp(27, 4, 2, False, False)
V7_K256 = tpu.make_ftz_fdp(27, 8, 2, False, True)
V7_FP8 = tpu.make_t_fdp()

def pad(xs, k):
    return xs + [0.0] * (k - len(xs))

def is_zero(x, neg):
    return x == 0 and fp.signbit(x) == neg

def check_table8():
    for name, thunk, expected in tpu.table8_cases():
        got = thunk()
        check(f'table8 {name}', got == expected, f'got {got}, expected {expected}')

def check_specials():
    inf, nan = float('inf'), float('nan')
    check('special NaN input', fp.isnan(V5E(pad([nan], 8), pad([1.0], 8), 0.0)))
    check('special inf * 0', fp.isnan(V5E(pad([inf], 8), pad([0.0], 8), 0.0)))
    check('special inf - inf', fp.isnan(V5E(pad([inf, 1.0], 8), pad([1.0, -inf], 8), 0.0)))
    check('special c = -inf', float(V5E(pad([1.0], 8), pad([1.0], 8), -inf)) == -inf)
    # BF16 products overflow to infinity at 2^128
    d = V5E(pad([2.0**64], 8), pad([2.0**64], 8), 0.0)
    check('product overflow', float(d) == inf, f'got {float(d)}')

def check_flushing():
    # subnormal BF16 inputs flush to +0: the product vanishes
    d = V5E(pad([2.0**-130], 8), pad([2.0**10], 8), 0.0)
    check('ftz input', is_zero(d, False), f'got {float(d)}')
    # a product below FP32's normal range flushes too
    d = V5E(pad([2.0**-64], 8), pad([2.0**-63], 8), 0.0)
    check('ftz product', is_zero(d, False), f'got {float(d)}')
    # a subnormal c flushes, keeping its sign
    d = V5E([0.0] * 8, [0.0] * 8, -2.0**-130)
    check('ftz c keeps sign', is_zero(d, False), f'got {float(d)}')

    # the serial sum underflows to -0 in its last step: 2^-126 then
    # -1.5 * 2^-126 gives -2^-127, flushed to -0
    a = [0.0] * 128
    b = [0.0] * 128
    a[0], b[0] = 2.0**-63, 2.0**-63
    a[120], b[120] = -1.5 * 2.0**-63, 2.0**-63
    check('mxu -0 survives c = -0', is_zero(V5E(a, b, -0.0), True))
    check('mxu -0 + c = +0 is +0', is_zero(V5E(a, b, 0.0), False))

def check_sticky():
    # a tie at FP32 (1 + 2^-24) broken upward by a discarded positive tail:
    # 1 + 3 * 2^-26 + 1.5 * 2^-26, truncated to 1 + 2^-24
    a = pad([1.0, 1.5 * 2.0**-12, 1.5 * 2.0**-13], 8)
    b = pad([1.0, 2.0**-13, 2.0**-13], 8)
    d = V5E(a, b, -0.0)
    check('sticky breaks FP32 tie', float(d) == 1 + 2.0**-23, f'got {float(d)}')

    # under cancellation t = 2^-8 - 2^-26 is exact in FP32, and an
    # opposing tail truncates it one LSB further
    a = pad([1.0, -(1 - 2.0**-8), -1.5 * 2.0**-13], 8)
    b = pad([1.0, 1.0, 2.0**-13], 8)
    d = V5E(a, b, -0.0)
    check('sticky truncates exact sum', float(d) == 2.0**-8 - 2.0**-25, f'got {float(d)}')
    d = V7(a, b, -0.0)   # no sticky; LSB 2^-27
    check('no sticky on v7', float(d) == 2.0**-8 - 1.5 * 2.0**-26, f'got {float(d)}')

    # a product truncated away entirely leaves no tail
    a = pad([1.0, -(1 - 2.0**-8), -2.0**-14], 8)
    b = pad([1.0, 1.0, 2.0**-14], 8)
    d = V5E(a, b, -0.0)
    check('sticky ignores vanished terms', float(d) == 2.0**-8, f'got {float(d)}')

def check_cross():
    # K = 256: k = 128 shares k = 0's partial, so its product is
    # truncated against 1 - 1 rather than summed alone
    a = [0.0] * 256
    b = [0.0] * 256
    a[0], a[1], a[128] = 1.0, -1.0, 2.0**-15
    b[0], b[1], b[128] = 1.0, 1.0, 2.0**-15
    d = V7_K256(a, b, -0.0)
    check('cross halves share a partial', is_zero(d, False), f'got {float(d)}')

def check_fp8():
    # partial: 2 + 2^-7 + 2^-8 truncates to 9 bits, 2 + 2^-7
    a = pad([1.0, 1.0, 2.0**-4, 2.0**-4], 256)
    b = pad([1.0, 1.0, 2.0**-3, 2.0**-4], 256)
    d = V7_FP8(a, b, -0.0)
    check('fp8 partial truncates to 9 bits', float(d) == 2 + 2.0**-7, f'got {float(d)}')

    # serial sum: 2 + 3 * 2^-8 is a 9-bit tie, rounded to even 2 + 2^-6
    # (k = 4 starts the second partial)
    a = pad([1.0, 0.0, 0.0, 0.0, 1.5 * 2.0**-4], 256)
    b = pad([2.0, 0.0, 0.0, 0.0, 2.0**-3], 256)
    d = V7_FP8(a, b, -0.0)
    check('fp8 sum rounds to nearest 9 bits', float(d) == 2 + 2.0**-6, f'got {float(d)}')

###########################################################
# Tier 2: randomized differential sweep vs MMA-Sim (needs torch)

def run_sweep(trials):
    import torch  # type: ignore[import-not-found]
    from mmasim.tpu import MMA  # type: ignore[import-not-found]
    import common as vc

    torch.manual_seed(0)

    def rand_spread(n, dtype):
        """standard normal scaled by 2^U[-8, 8]: a partial's products span
        past F, so truncation leaves tails (sticky)."""
        return (torch.randn(n) * torch.exp2(torch.randint(-8, 9, (n,)).float())).to(dtype)

    gens = [*vc.GENS, rand_spread]

    def run_config(name, sim, model, dtype):
        K = sim.k
        fails = 0
        for i in range(trials):
            gen = gens[i % len(gens)]
            a, b = gen(K, dtype), gen(K, dtype)
            c = gen(1, torch.float32)[0]
            af, bf = a.float().tolist(), b.float().tolist()
            if not vc.same(sim.dpa(a, b, c.clone()), model(af, bf, float(c))):
                fails += 1
            if not vc.same(sim.dpa(a, b), model(af, bf, -0.0)):
                fails += 1
        check(f'sweep {name}: {2 * trials - fails}/{2 * trials}', fails == 0)

    bf16 = 'vmatmul.mubr.bf16.gmra'
    run_config('v5e.bf16    K128',
               MMA('TPU-v5e', 'vmatmul.bf16.gmra', weight_load='vmatpush'),
               tpu.make_ftz_fdp(26, 4, 2, True, False), torch.bfloat16)
    run_config('v6e.bf16    K128',
               MMA('TPU-v6e', bf16, weight_load='vmatpush3', shape=(16, 128, 128)),
               tpu.make_ftz_fdp(26, 4, 2, True, False), torch.bfloat16)
    run_config('v6e.bf16    K256',
               MMA('TPU-v6e', bf16, weight_load='vmatpush1+vmatpush2'),
               tpu.make_ftz_fdp(26, 4, 4, True, True), torch.bfloat16)
    run_config('v7.bf16     K128',
               MMA('TPU-v7', bf16, weight_load='vmatpush3', shape=(16, 128, 128)),
               tpu.make_ftz_fdp(27, 4, 2, False, False), torch.bfloat16)
    run_config('v7.bf16     K256',
               MMA('TPU-v7', bf16, weight_load='vmatpush1'),
               tpu.make_ftz_fdp(27, 8, 2, False, True), torch.bfloat16)
    run_config('v7.e4m3fn   K256',
               MMA('TPU-v7', 'vmatmul.mubr.f8e4m3fn.gmra', weight_load='vmatpush1'),
               tpu.make_t_fdp(), torch.float8_e4m3fn)
    run_config('v7.e5m2     K256',
               MMA('TPU-v7', 'vmatmul.mubr.f8e5m2.gmra', weight_load='vmatpush1'),
               tpu.make_t_fdp(), torch.float8_e5m2)

###########################################################

def directed():
    check_table8()
    check_specials()
    check_flushing()
    check_sticky()
    check_cross()
    check_fp8()

def test_directed_checks():
    """The torch-free checks, so `pytest` runs them too.

    `main` adds the differential sweep against the reference implementation,
    which needs `requirements.txt` and so cannot be a plain test.
    """
    global FAILURES
    FAILURES = 0
    directed()
    assert not FAILURES, f'{FAILURES} check(s) failed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=1000,
                        help='trials per configuration in the sweep (default 1000)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)

    directed()

    try:
        run_sweep(args.trials)
    except ImportError as e:
        print(f'---- differential sweep skipped ({e}); pip install -r requirements.txt')

    if FAILURES:
        print(f'{FAILURES} check(s) FAILED')
        sys.exit(1)
    print('all checks passed')

if __name__ == '__main__':
    main()
