"""
Programs digit-bound inference has been unsound or faulty on, and rewrites of
one kernel whose bound should survive each: fixtures for
:func:`.digit_bound_oracle.check_bounds`.
"""

# FPy programs: an unused result is what a fixture is about
# ruff: noqa: F841, B007

from fractions import Fraction
from typing import NamedTuple

import fpy2 as fp
from fpy2.number import (
    ExpContext,
    FixedContext,
    Float,
    MPBFixedContext,
    MPBFloatContext,
    MPFixedContext,
    OverflowMode,
    RealFloat,
)
from fpy2.types import ListType, RealType, Type

from .digit_bound_oracle import Arg

R = RealType(fp.FP32)
L = ListType(R, 4)
LL = ListType(L, 2)
LU = ListType(R, None)
INF = float('inf')
NAN = float('nan')
W = Fraction(2 ** 24 - 1)
FP32_MAX = W * 2 ** 104
ONES = [1.0, 1.0, 1.0, 1.0]


class Fixture(NamedTuple):
    fn: fp.Function
    arg_types: list[Type]
    runs: list[list[Arg]] | None = None
    """The inputs that show it; adversarial inputs where `None`."""
    analyses: int = 2
    """How many analyses in one process it takes."""


# -- unsound or faulty in a prototype ------------------------------------

@fp.fpy(ctx=fp.REAL)
def either_shift(xs, ys):
    r = xs if xs[0] > ys[0] else ys
    a = [r[i] for i in range(3)]
    es = [fp.logb(x) for x in xs]
    fs = [fp.logb(y) for y in ys]
    e = max(max(es), max(fs))
    for i in range(1, 4):
        xs[i] = r[i - 1] * 2
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        t = fp.round(xs[3])
    return t + a[0]


@fp.fpy(ctx=fp.REAL)
def last_match(xs, ys):
    y = ys[0]
    for i in range(4):
        if xs[i] > 1:
            y = xs[i]
    e = max(fp.logb(xs[3]), fp.logb(ys[0]))
    with fp.MPFixedContext(e - 5, fp.RM.RTZ):
        t = fp.round(y)
    return t


C5 = MPBFloatContext(8, -10, RealFloat.from_int(5), fp.RM.RTZ, OverflowMode.SATURATE)


@fp.fpy(ctx=fp.REAL)
def sat(xs, ys):
    with fp.MPFixedContext(0, fp.RM.RTZ):
        b = fp.round(xs[0])
    if abs(b) < 8:
        with C5:
            r = fp.round(b)
    else:
        r = b
    return r


CSUB = MPBFloatContext(8, -10, RealFloat.from_int(255), fp.RM.RNE, enable_inf=False, enable_nan=False,
                       inf_value=Float.from_int(255), nan_value=Float.from_int(1))


@fp.fpy(ctx=fp.REAL)
def infval(xs, ys):
    r = xs[1]
    if fp.isinf(xs[0]):
        with CSUB:
            r = fp.round(xs[0])
    return r


@fp.fpy(ctx=fp.REAL)
def nanval(xs, ys):
    r = xs[1]
    if fp.isnan(xs[0]):
        with CSUB:
            r = fp.round(xs[0])
    return r


@fp.fpy(ctx=fp.REAL)
def zap(xs):
    xs[0] = 0
    return 1


@fp.fpy(ctx=fp.REAL)
def zapb(xs):
    xs[0] = 0
    return True


@fp.fpy(ctx=fp.REAL)
def via_ifexpr(xs, ys):
    t = 1 if ys[0] > 1 else zap(xs)
    with fp.FP32:
        r = fp.round(xs[0] * ys[1])
    return r + t


@fp.fpy(ctx=fp.REAL)
def via_or(xs, ys):
    b = ys[0] > 1 or zapb(xs)
    with fp.FP32:
        r = fp.round(xs[0] * ys[1])
    return r


@fp.fpy(ctx=fp.REAL)
def via_and(xs, ys):
    b = ys[0] < 1 and zapb(xs)
    with fp.FP32:
        r = fp.round(xs[0] * ys[1])
    return r


@fp.fpy(ctx=fp.REAL)
def rebind(xss, ys):
    k = 0
    while ys[0] > 1 and k < 1:
        xss[0] = xss[1]
        with fp.INTEGER:
            k = k + 1
    xss[0][0] = ys[2] * 0 + 1
    xss[1][0] = ys[1]
    with fp.MPFixedContext(-4, fp.RM.RTZ):
        t = fp.round(xss[0][0])
    return t


@fp.fpy(ctx=fp.REAL)
def inner(x):
    if abs(x) > 1:
        return x * 1024
    k = fp.logb(x)
    return sum([x for _ in range(k)])


@fp.fpy(ctx=fp.REAL)
def mid(x):
    y = inner(x)
    return x * x * x


@fp.fpy(ctx=fp.REAL)
def top(xs, ys):
    r = mid(xs[0])
    return r + ys[0]


@fp.fpy(ctx=fp.REAL)
def comp_rows(xs, ys):
    rows = [[x * 1 for x in xs] for _ in range(2)]
    rows[0][1] = ys[0] * 1048576
    k = 0 if ys[1] > 1 else 1
    with fp.MPFixedContext(-8, fp.RM.RTZ):
        t = fp.round(rows[k][1])
    return t


@fp.fpy(ctx=fp.REAL)
def slice_max(xs, ys):
    es = [fp.logb(x) for x in xs]
    k = 0 if ys[0] > 1 else 2
    fs = es[k:k + 2]
    e = max(fs)
    d = es[3]
    with fp.MPFixedContext(e - 5, fp.RM.RTZ):
        t = fp.round(xs[3])
    return t + d


@fp.fpy(ctx=fp.REAL)
def ops(xs, ys):
    a = xs[0] * ys[0]
    with fp.MPFloatContext(4):
        m = max(a, ys[1])
        k = min(a, ys[1])
    return m + k


@fp.fpy(ctx=fp.REAL)
def exp_scale(xs, ys):
    with ExpContext(8, 0):
        s = fp.round(abs(xs[0]))
    return s * ys[0]


@fp.fpy(ctx=fp.REAL)
def exp2_of_logb(xs, ys):
    with fp.MPFloatContext(4):
        e = fp.exp2(fp.logb(xs[0]))
    return e * ys[0]


STOCHASTIC = fp.MPFloatContext(2, fp.RM.RTZ, 8)


@fp.fpy(ctx=fp.REAL)
def at_random(xs, ys):
    c = fp.digits(31, -4, 2)
    with STOCHASTIC:
        y = abs(c)
    return y + xs[0]


@fp.fpy(ctx=fp.REAL)
def int_over_unknown(xs, ys):
    if ys[1] > 1:
        xs[0] = fp.dim(xs) + xs[1]
    r = xs if xs[2] > 1 else ys
    t = xs[2] if xs[2] == 0 else zap(r)
    es = [fp.logb(x) for x in ys]
    e = max(max(es), fp.logb(xs[2]))
    with fp.MPFixedContext(e - 6, fp.RM.RTZ):
        out = fp.round(ys[0] + xs[2])
    return out + t


@fp.fpy(ctx=fp.REAL)
def addsub(x, y):
    a = x + y
    b = x - y
    if a == 0:
        t = b * 2
    else:
        t = b * 4
    return t


@fp.fpy(ctx=fp.REAL)
def negadd(x, y):
    a = x + y
    b = (-x) + y
    if a == 0:
        t = b * 2
    else:
        t = b * 4
    return t


@fp.fpy(ctx=fp.REAL)
def pm1(x):
    lo = x - 1
    hi = x + 1
    e = fp.logb(hi)
    with fp.MPFixedContext(e - 3, fp.RM.RTZ):
        t = fp.round(lo)
    return t


@fp.fpy(ctx=fp.REAL)
def logbpos(x, y):
    a = x + y
    e = fp.logb(a)
    with fp.MPFixedContext(e - 4, fp.RM.RTZ):
        t = fp.round(x - y)
    return t


@fp.fpy(ctx=fp.REAL)
def consts_frac(x):
    a = x + 0.625
    b = x + 0.875
    if a == 0:
        t = b * 3
    else:
        t = b * 1
    return t


@fp.fpy(ctx=fp.REAL)
def ceilfloor(x):
    b = fp.floor(x)
    a = fp.ceil(x)
    if b == 0:
        t = a * 2
    else:
        t = a * 4
    return t


@fp.fpy(ctx=fp.REAL)
def rtp(x):
    with fp.MPFixedContext(-1, fp.RM.RTP):
        a = fp.round(x)
        b = fp.round(-x)
    if a == 0:
        t = b * 2
    else:
        t = b * 1
    return t


@fp.fpy(ctx=fp.REAL)
def thunk_leak(xs, y):
    t = 3.0
    for x in xs:
        t = 4.0
    if y > 0:
        m = max(xs)
        u = t
    else:
        u = 1.0
    r = t * y
    return r + u


@fp.fpy(ctx=fp.REAL)
def store_under_made(xs, y):
    k = 0
    while k < y:
        xs = [xs[1], xs[0], xs[2], xs[3]]
        k = k + 1
    b = y > 0
    z = xs[0] if b else y
    if b:
        xs[0] = 1024.0
    w = xs[0] * 1
    return w + z


@fp.fpy(ctx=fp.REAL)
def any_alias(xs, y):
    xs[0] = 3.0
    ys = xs
    k = 0
    while k < y:
        xs = [xs[1], xs[0], xs[2], xs[3]]
        k = k + 1
    t = xs[1] * 1
    xs[0] = 1024.0
    w = ys[0] * 1
    return w + t


@fp.fpy(ctx=fp.REAL)
def int_then_real(x):
    e = fp.logb(x)
    t = 0.0
    for i in range(2):
        t = e * 3
        e = 0.5
    return t


NONPOS = MPBFixedContext(-1, RealFloat.from_int(0), fp.RM.RTZ, OverflowMode.SATURATE,
                         neg_maxval=RealFloat.from_int(-8))


@fp.fpy(ctx=fp.REAL)
def nonpos(x):
    with NONPOS:
        r = fp.round(x)
    return r * 3


CI = MPFixedContext(-1, fp.RM.RTZ, inf_value=Float.from_int(2 ** 300))
CN = MPFixedContext(-1, fp.RM.RTZ, nan_value=Float.from_int(2 ** 300))
I8 = FixedContext(True, 0, 8, fp.RM.RTZ, OverflowMode.WRAP)
SR = MPFixedContext(-4, fp.RM.RTZ, num_randbits=8)


@fp.fpy(ctx=fp.REAL)
def sum_inf(xs):
    with CI:
        r = sum(xs)
    return r


@fp.fpy(ctx=fp.REAL)
def sum_nan(xs):
    with CN:
        r = sum(xs)
    return r


@fp.fpy(ctx=fp.REAL)
def wrap8(x):
    y = abs(x)
    with I8:
        r = fp.round(y)
    return r


@fp.fpy(ctx=fp.REAL)
def inner_loop(j, ys):
    t = 0.0
    for i in range(4):
        t = ys[i] * (i - j)
    return t


@fp.fpy(ctx=fp.REAL)
def outer(ys):
    zs = [inner_loop(j, ys) for j in range(4)]
    return zs[0] + zs[1]


@fp.fpy(ctx=fp.REAL)
def two_sr(x, y):
    with SR:
        a0 = fp.round(x * y)
    with SR:
        b0 = fp.round(x * y)
    with SR:
        a1 = fp.round(x * y)
    with SR:
        b1 = fp.round(x * y)
    if a1 == 0:
        s1 = b1 * 2
    else:
        s1 = b1 * 4
    return s1 + a0 + b0


@fp.fpy(ctx=fp.REAL)
def nested_maps(xs, ys):
    t = 0.5
    for i in range(4):
        for y in ys:
            t = y * 2
    return t * 1


@fp.fpy(ctx=fp.REAL)
def havoc_logb(x, n):
    e = 0
    k = 0
    while k < n:
        with fp.FP32:
            e = fp.logb(x)
        k = k + 1
    if e < -1000:
        y = 2 ** 200
    else:
        y = x
    return y * 1


@fp.fpy(ctx=fp.REAL)
def empty_range(xs, x):
    t = x
    for i in range(0, len(xs), 1):
        t = t * 2
    if len(xs) < 1:
        y = 2 ** 200
    else:
        y = x
    return y * 1


@fp.fpy(ctx=fp.REAL)
def scatter(x):
    idx = [1, 1, 0, 0]
    scale = [1.0, 1.0, fp.digits(1, -20, 2), 1.0]
    out = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        out[i + idx[i]] = scale[i] * x
    return out[1] + out[2]


@fp.fpy(ctx=fp.REAL)
def store_before_made(x, y):
    xs = [x]
    t = xs
    k = 0
    while k < y:
        t[0] = x * x
        t = [0.0]
        k = k + 1
    return xs[0] * 3


@fp.fpy(ctx=fp.REAL)
def made_in_loop(x, y):
    k = 0
    while k < y:
        t = [x]
        t[0] = x * x
        return t
    return [x]


@fp.fpy(ctx=fp.REAL)
def returns_made(x, y):
    r = made_in_loop(x, y)
    return r[0] * 3


@fp.fpy(ctx=fp.REAL)
def many_arms(xs):
    acc = 0.0
    for x in xs:
        if x > 0:
            acc = acc + x
        else:
            acc = acc - x
        if acc > 4:
            acc = acc * 2
    return acc * 3


# -- early returns and helpers, as a design might be written -------------

@fp.fpy(ctx=fp.REAL)
def guard_first(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    if any([not fp.isfinite(p) for p in prods]):
        return fp.nan()
    es = [fp.logb(p) for p in prods]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def nested_return(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    if xs[0] > 1:
        if ys[0] > 2:
            return prods[0] + prods[1]
        prods[0] = prods[1]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def return_in_loop(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    acc = 0
    for i in range(len(xs)):
        if prods[i] > 4:
            return acc + prods[i]
        with fp.MPFixedContext(-4, fp.RM.RTZ):
            acc = acc + fp.round(prods[i])
    return acc + xs[0]


@fp.fpy(ctx=fp.REAL)
def both_arms(xs, ys):
    p = xs[0] * ys[0]
    q = xs[1] * ys[1]
    if p > q:
        with fp.MPFixedContext(-8, fp.RM.RTZ):
            return fp.round(p) + fp.round(q)
    else:
        return p + q


@fp.fpy(ctx=fp.REAL)
def clip(x):
    if x > 1024:
        return 1024
    if x < -1024:
        return -1024
    return x


@fp.fpy(ctx=fp.REAL)
def scrub(row):
    if abs(row[0]) < 1:
        return 0
    row[0] = 0
    return 1


@fp.fpy(ctx=fp.REAL)
def helper(xs, ys):
    prods = [clip(x) * clip(y) for x, y in zip(xs, ys)]
    n = scrub(prods)
    es = [fp.logb(p) for p in prods]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts) + n


@fp.fpy(ctx=fp.REAL)
def boost(x):
    if x > 1024:
        return x * 1048576
    return 1


@fp.fpy(ctx=fp.REAL)
def boosted(xs, ys):
    prods = [boost(x) * y for x, y in zip(xs, ys)]
    with fp.MPFixedContext(-20, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def settle(row):
    if abs(row[1]) < 1:
        return 0
    row[0] = row[1] * 0 + 1
    return 1


@fp.fpy(ctx=fp.REAL)
def kept(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    n = settle(prods)
    with fp.MPFixedContext(-8, fp.RM.RTZ):
        r = fp.round(prods[0])
    return r + n


# -- fallbacks and corner rules ------------------------------------------

@fp.fpy(ctx=fp.REAL)
def while_runtime(xs, ys):
    x = xs[0]
    k = 0
    while abs(x) > 1 and k < 200:
        with fp.FP32:
            x = fp.round(x * fp.rational(1, 2))
        k = k + 1
    with fp.MPFixedContext(-20, fp.RM.RTZ):
        r = fp.round(x * ys[0])
    return r + k


@fp.fpy(ctx=fp.REAL)
def while_stores(xs, ys):
    out = [x for x in xs]
    i = 0
    while out[0] > 4 and i < 3:
        out[i + 1] = out[i] * ys[i]
        out[0] = out[0] * fp.rational(1, 4)
        with fp.INTEGER:
            i = i + 1
    with fp.MPFixedContext(-8, fp.RM.RTZ):
        ts = [fp.round(v) for v in out]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def long_loop(xs, ys):
    acc = xs[0]
    for i in range(100):
        with fp.FP32:
            acc = fp.round(acc * ys[1] + xs[2])
    with fp.MPFixedContext(-8, fp.RM.RTZ):
        r = fp.round(acc)
    return r + xs[3]


@fp.fpy(ctx=fp.REAL)
def no_rule(xs, ys):
    with fp.FP32:
        q = xs[0] / ys[0]
        s = fp.sqrt(abs(xs[1]))
        a = fp.round(q)
        b = fp.round(s)
    with fp.MPFixedContext(fp.logb(a) - 6, fp.RM.RTZ):
        c = fp.round(b)
    return a + c


@fp.fpy(ctx=fp.REAL)
def one_of_two(xss, ys):
    row = xss[0] if ys[0] > 1 else xss[1]
    row[2] = ys[1] * 4096
    with fp.MPFixedContext(-8, fp.RM.RTZ):
        a = fp.round(xss[0][2])
        b = fp.round(xss[1][2])
    return a + b


@fp.fpy(ctx=fp.REAL)
def zero_or_not(xs, ys):
    p = xs[0] * ys[0]
    if abs(p) >= 1:
        p = 0
    e = max(fp.logb(p), fp.logb(xs[1]))
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        t = fp.round(xs[1]) + fp.round(p)
    return t


@fp.fpy(ctx=fp.REAL)
def inf_or_not(xs, ys):
    d = fp.logb(xs[0])
    if ys[0] > 1:
        d = fp.logb(xs[0] * 0)
    m = max(d, fp.logb(xs[1]))
    with fp.MPFixedContext(m - 6, fp.RM.RTZ):
        t = fp.round(xs[1])
    return t + xs[2]


@fp.fpy(ctx=fp.REAL)
def pair_merge(xs, ys):
    if xs[0] > ys[0]:
        p = (xs[0], fp.logb(xs[0]))
    else:
        p = (ys[0] * 8, fp.logb(ys[0]) + 3)
    v, e = p
    with fp.MPFixedContext(e - 6, fp.RM.RTZ):
        r = fp.round(v)
    return r + xs[1]


@fp.fpy(ctx=fp.REAL)
def grow_last(zs):
    zs[3] = zs[3] * 1024
    return 0


@fp.fpy(ctx=fp.REAL)
def comp_effects(xs, ys):
    zs = [x * 1 for x in xs]
    ws = [grow_last(zs) + z for z in zs]
    with fp.MPFixedContext(-8, fp.RM.RTZ):
        ts = [fp.round(w) for w in ws]
    return sum(ts) + ys[0]


FIXTURES = {
    'either-shift': Fixture(either_shift, [L, L], [[[W / 2 ** 23, 1, 1, 1], [0, 0, 0, 0]]]),
    'last-match': Fixture(last_match, [L, L], [[[W / 8, 1, 1, 1], [1, 0, 0, 0]]]),
    'sat': Fixture(sat, [L, L], [[[6, 1, 1, 1], ONES], [[5, 1, 1, 1], ONES], [[7, 1, 1, 1], ONES]]),
    'infval': Fixture(infval, [L, L], [[[INF, 1, 1, 1], ONES], [[-INF, 1, 1, 1], ONES]]),
    'nanval': Fixture(nanval, [L, L], [[[NAN, 1, 1, 1], ONES]]),
    'via-ifexpr': Fixture(via_ifexpr, [L, L], [[[3, 1, 0, 0], [2, 3, 0, 0]], [[3, 1, 0, 0], [0, 3, 0, 0]]]),
    'via-or': Fixture(via_or, [L, L], [[[3, 1, 0, 0], [2, 3, 0, 0]], [[3, 1, 0, 0], [0, 3, 0, 0]]]),
    'via-and': Fixture(via_and, [L, L], [[[3, 1, 0, 0], [2, 3, 0, 0]], [[3, 1, 0, 0], [0, 3, 0, 0]]]),
    'rebind': Fixture(rebind, [LL, L], [[[[1, 1, 1, 1], [2, 2, 2, 2]], [3, 7, 0, 0]],
                                        [[[1, 1, 1, 1], [2, 2, 2, 2]], [0, 7, 0, 0]]]),
    'early-return-fallback': Fixture(top, [L, L], [[[2 ** 100, 1, 1, 1], ONES], [[Fraction(1, 2), 1, 1, 1], ONES]]),
    'comp-rows': Fixture(comp_rows, [L, L], [[ONES, [FP32_MAX, 3, 0, 0]], [ONES, [FP32_MAX, 0, 0, 0]]]),
    'slice-max': Fixture(slice_max, [L, L], [[[1, 1, 1, W / 2 ** 10], [3, 0, 0, 0]],
                                             [[1, 1, 1, W / 2 ** 10], [0, 0, 0, 0]]]),
    'ops': Fixture(ops, [L, L], [[[W / 2 ** 20, 1, 1, 1], [W / 2 ** 20, 1, 1, 1]]]),
    'exp-scale': Fixture(exp_scale, [L, L], [[[3, 1, 1, 1], ONES], [[0, 1, 1, 1], ONES],
                                             [[Fraction(1, 2 ** 140), 1, 1, 1], ONES], [[INF, 1, 1, 1], ONES]]),
    'exp2-of-logb': Fixture(exp2_of_logb, [L, L], [[[3, 1, 1, 1], ONES], [[W * 2 ** 100, 1, 1, 1], ONES]]),
    'at-random': Fixture(at_random, [L, L], [[ONES, ONES]] * 40),
    'int-over-unknown': Fixture(int_over_unknown, [L, L], [[[1.5, 2.5, 0.75, 4.0], [0.3125, 2.75, 1.0, 1.0]]]),
    'addsub': Fixture(addsub, [R, R], [[1.0, -1.0], [1.0, 1.0], [3.0, 0.5]]),
    'negadd': Fixture(negadd, [R, R], [[1.0, -1.0], [1.0, 1.0], [3.0, 0.5]]),
    'pm1': Fixture(pm1, [R], [[-1.0 + 2 ** -12], [3.0], [-0.75]]),
    'logbpos': Fixture(logbpos, [R, R], [[1.0, -1.0 + 2 ** -20], [3.0, 1.0]]),
    'consts-frac': Fixture(consts_frac, [R], [[-0.625], [1.0], [-0.875]]),
    'ceilfloor': Fixture(ceilfloor, [R], [[0.5], [1.5], [-0.5]]),
    'rtp': Fixture(rtp, [R], [[-0.5], [1.5]]),
    'thunk-leak': Fixture(thunk_leak, [LU, R], [[[], -1.0], [[1.0], 1.0], [[1.0, 2.0], -1.0], [[], 1.0]]),
    'store-under-made': Fixture(store_under_made, [L, R], [[[3.0, 1.0, 1.0, 1.0], -1.0], [[3.0, 1.0, 1.0, 1.0], 1.0]]),
    'any-alias': Fixture(any_alias, [L, R], [[ONES, -1.0], [ONES, 1.0]]),
    'int-then-real': Fixture(int_then_real, [R], [[128.0], [3.0], [2.0 ** -20]]),
    'nonpos': Fixture(nonpos, [R], [[-3.0], [5.0], [-100.0], [-0.5]]),
    'sum-inf': Fixture(sum_inf, [L], [[[INF, 1.0, 1.0, 1.0]], [ONES]]),
    'sum-nan': Fixture(sum_nan, [L], [[[INF, -INF, 1.0, 1.0]], [ONES]]),
    'wrap8': Fixture(wrap8, [R], [[128.0], [3.0], [-100.0], [129.0]]),
    'callee-map-index': Fixture(outer, [L], [[[1.0, 2.0, 3.0, 4.0]]]),
    'two-sr': Fixture(two_sr, [R, R], [[2.0 ** -6, 1.0]] * 300, analyses=4),
    'nested-maps': Fixture(nested_maps, [L, LU], [[ONES, []], [ONES, [3.0]]]),
    'havoc-logb': Fixture(havoc_logb, [R, R], [[0.0, 1.0], [3.0, 1.0], [0.0, 0.0]]),
    'empty-range': Fixture(empty_range, [LU, R], [[[], 3.0], [[1.0, 2.0], 3.0]]),
    'scatter': Fixture(scatter, [R], [[W]]),
    'store-before-made': Fixture(store_before_made, [R, R], [[W, 5.0]]),
    'returns-made': Fixture(returns_made, [R, R], [[W, 5.0]]),
    'many-arms': Fixture(many_arms, [L], [[[W, 1.0, -1.0, 2.0]], [[1.0, -W, 3.0, -0.5]]]),
    'guard-first': Fixture(guard_first, [L, L]),
    'nested-return': Fixture(nested_return, [L, L]),
    'return-in-loop': Fixture(return_in_loop, [L, L]),
    'both-arms': Fixture(both_arms, [L, L]),
    'helper': Fixture(helper, [L, L]),
    'boosted': Fixture(boosted, [L, L]),
    'kept': Fixture(kept, [L, L]),
    'while-runtime': Fixture(while_runtime, [L, L]),
    'while-stores': Fixture(while_stores, [L, L]),
    'long-loop': Fixture(long_loop, [L, L]),
    'no-rule': Fixture(no_rule, [L, L]),
    'one-of-two': Fixture(one_of_two, [LL, L]),
    'zero-or-not': Fixture(zero_or_not, [L, L]),
    'inf-or-not': Fixture(inf_or_not, [L, L]),
    'pair-merge': Fixture(pair_merge, [L, L]),
    'comp-effects': Fixture(comp_effects, [L, L]),
}


# -- rewrites of one kernel ----------------------------------------------

@fp.fpy(ctx=fp.REAL)
def base(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def index_loops(xs, ys):
    n = len(xs)
    prods = fp.empty(n)
    for i in range(n):
        prods[i] = xs[i] * ys[i]
    es = fp.empty(n)
    for i in range(n):
        es[i] = fp.logb(prods[i])
    e = max(es)
    ts = fp.empty(n)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        for i in range(n):
            ts[i] = fp.round(prods[i])
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def range2(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    ts = fp.empty(n)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        for i in range(0, n):
            ts[i] = fp.round(prods[i])
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def reversed_read(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    ts = fp.empty(n)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        for i in range(n):
            with fp.INTEGER:
                k = n - 1 - i
            ts[i] = fp.round(prods[k])
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def running_max(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    e = fp.logb(prods[0])
    for p in prods:
        e = max(e, fp.logb(p))
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def running_max_index(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    e = fp.logb(prods[0])
    for i in range(1, n):
        e = max(e, fp.logb(prods[i]))
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def max_of_halves(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(max(es[0:2]), max(es[2:4]))
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def explicit_max(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(max(es[0], es[1]), max(es[2], es[3]))
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def inline_logb(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    e = max([fp.logb(x * y) for x, y in zip(xs, ys)])
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def sum_of_exps(xs, ys):
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(x) + fp.logb(y) + 1 for x, y in zip(xs, ys)]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def strided(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    ts = fp.empty(n)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        for i in range(0, n, 2):
            with fp.INTEGER:
                j = i + 1
            ts[i] = fp.round(prods[i])
            ts[j] = fp.round(prods[j])
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def round_recomputed(xs, ys):
    es = [fp.logb(x * y) for x, y in zip(xs, ys)]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(x * y) for x, y in zip(xs, ys)]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def while_round(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    ts = fp.empty(n)
    i = 0
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        while i < n:
            ts[i] = fp.round(prods[i])
            with fp.INTEGER:
                i = i + 1
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def mul(a, b):
    return a * b


@fp.fpy(ctx=fp.REAL)
def helper_call(xs, ys):
    prods = [mul(x, y) for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(p) for p in prods]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def copy_list(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    qs = fp.empty(n)
    for i in range(n):
        qs[i] = prods[i]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        ts = [fp.round(q) for q in qs]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def two_pass_inplace(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    ts = [p for p in prods]
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        for i in range(n):
            ts[i] = fp.round(ts[i])
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def swapped_pair(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    ts = fp.empty(n)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        for i in range(0, 2):
            ts[i] = fp.round(prods[i])
        for i in range(2, 4):
            ts[i] = fp.round(prods[i])
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def shifted(xs, ys):
    n = len(xs)
    prods = [x * y for x, y in zip(xs, ys)]
    es = [fp.logb(p) for p in prods]
    e = max(es)
    ts = fp.empty(n)
    m = n + 1
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        for i in range(1, m):
            with fp.INTEGER:
                k = i - 1
            ts[k] = fp.round(prods[k])
    return sum(ts)


REWRITES = {f.name: f for f in (
    base, index_loops, range2, reversed_read, running_max, running_max_index, max_of_halves,
    explicit_max, inline_logb, sum_of_exps, strided, round_recomputed, while_round, helper_call,
    copy_list, two_pass_inplace, swapped_pair, shifted,
)}
"""Each takes two lists of four FP32 values and rounds every product at ten
binades below the largest."""
