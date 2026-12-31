"""
Digit-bound inference against runs (:func:`.digit_bound_oracle.check`) over
shapes, regressions, fixtures and generated programs; and the precision the
analysis should reach.
"""

# FPy programs: an unused read is what some shapes test, and `all` takes a list
# ruff: noqa: F841, B007, C419

import os
from pathlib import Path

import pytest

import fpy2 as fp
from fpy2.analysis import FormatAnalysis, FormatInfer, memo
from fpy2.analysis.digit_bound import (
    DigitBoundParams,
    DigitBounds,
    Z3Solver,
    solver_factory,
)
from fpy2.analysis.digit_bound.interpret import Interpreter
from fpy2.analysis.digit_bound.system import Unsupported
from fpy2.analysis.format_infer import AbstractFormat
from fpy2.analysis.format_infer.analysis import Special
from fpy2.ast.fpyast import Round
from fpy2.module import Module
from fpy2.strategies import monomorphize
from fpy2.transform import Specialize
from fpy2.types import ListType, RealType

from .digit_bound_fixtures import FIXTURES, REWRITES
from .digit_bound_generators import generate, load, mixed, pair_inputs, pairs
from .digit_bound_oracle import L4, Undecided, check

# -- the shapes ----------------------------------------------------------


def _fp32s(n: int) -> list[ListType]:
    """One argument, a list of *n* FP32 values."""
    return [ListType(RealType(fp.FP32), n)]


@fp.fpy(ctx=fp.REAL)
def _paired_sums(xs):
    ys = [2 ** (-fp.logb(x)) for x in xs]
    s1 = sum(xs)
    s2 = sum(ys)
    p = s1 * s2
    e = max([fp.logb(x) for x in xs])
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        r = fp.round(p)
    return p + p + r


@fp.fpy(ctx=fp.REAL)
def _carried(xs):
    # nonzero: a zero's `msb` is unconstrained, which would hide the join
    acc = fp.digits(1, -200, 2)
    out = fp.empty(len(xs))
    for j in range(len(xs)):
        prev = acc
        y = xs[j] * 2
        e = fp.logb(y)
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            out[j] = fp.round(prev)
        acc = y
    return out


@fp.fpy(ctx=fp.REAL)
def _reversed_write(xs):
    n = len(xs)
    out = fp.empty(n)
    for j in range(n):
        with fp.INTEGER:
            k = n - 1 - j
        out[k] = xs[j] * 2
    rs = fp.empty(n)
    for i in range(n):
        rs[i] = out[i] + xs[i]
    return rs


@fp.fpy(ctx=fp.REAL)
def _product(xs, ys):
    zs = [x * y for x in xs for y in ys]
    a = zs[1]
    b = xs[1]
    return a + b


@fp.fpy(ctx=fp.REAL)
def _outer_max(xs):
    out = fp.empty(2)
    for j in range(2):
        es = [fp.logb(x) for x in xs]
        t = xs[0]
        e = max(es)
        with fp.MPFixedContext(e - 12, fp.RM.RTZ):
            out[j] = fp.round(t)
    return out


@fp.fpy(ctx=fp.REAL)
def _affine(xs):
    out = fp.empty(3)
    for i in range(3):
        out[i] = xs[i + 1] - xs[i]
    return out


@fp.fpy(ctx=fp.REAL)
def _covering(xs):
    ys = fp.empty(4)
    for i in range(4):
        ys[i] = xs[i] * xs[i]
    zs = fp.empty(4)
    for i in range(4):
        zs[i] = ys[i] + xs[i]
    return zs


@fp.fpy(ctx=fp.REAL)
def _nested_inner_index(xs):
    out = fp.empty(4)
    for _ in range(2):
        for j in range(4):
            out[j] = xs[j] * 2
    return out


@fp.fpy(ctx=fp.REAL)
def _carried_list(xs):
    ys = [x for x in xs]
    for _ in range(3):
        ys = [y * 2 for y in ys]
    zs = fp.empty(4)
    for i in range(4):
        zs[i] = ys[i] + xs[i]
    return zs


@fp.fpy(ctx=fp.REAL)
def _branch(xs):
    out = fp.empty(4)
    for i in range(4):
        x = xs[i]
        if x > 0:
            y = x * 4
        else:
            y = x
        out[i] = y + x
    return out


@fp.fpy(ctx=fp.REAL)
def _inner_write_paired(xs, ys):
    out = fp.empty(4)
    for i in range(4):
        for j in range(4):
            out[i] = xs[j] * ys[i]
    rs = fp.empty(4)
    for i in range(4):
        rs[i] = out[i] + ys[i] + xs[i]
    return rs


@fp.fpy(ctx=fp.REAL)
def _gather_counter(xs):
    out = fp.empty(3)
    k = 0
    for t in range(1, 4):
        out[k] = xs[t]
        with fp.INTEGER:
            k = k + 1
    rs = fp.empty(3)
    for i in range(3):
        rs[i] = out[i] + xs[i + 1]
    return rs


@fp.fpy(ctx=fp.REAL)
def _gather_counter_copied(xs):
    out = fp.empty(3)
    k = 0
    for t in range(1, 4):
        out[k] = xs[t]
        with fp.INTEGER:
            k1 = k + 1
        k = k1                  # the step through a name, as the C++ pipeline leaves it
    rs = fp.empty(3)
    for i in range(3):
        rs[i] = out[i] + xs[i + 1]
    return rs


@fp.fpy(ctx=fp.REAL)
def _gather_one_index(xs):
    out = fp.empty(3)
    for t in range(1, 4):
        out[0] = xs[t]          # out[0] is xs[3]; the rest never written
    rs = fp.empty(3)
    for i in range(3):
        rs[i] = out[0] + xs[i + 1]
    return rs


@fp.fpy(ctx=fp.REAL)
def _gather_inner(xs):
    out = fp.empty(3)
    k = 0
    for t in range(1, 4):
        for _ in range(2):
            out[k] = xs[t]
        with fp.INTEGER:
            k = k + 1
    rs = fp.empty(3)
    for i in range(3):
        rs[i] = out[i] + xs[i + 1]
    return rs


@fp.fpy(ctx=fp.REAL)
def _after_loop(xs):
    acc = xs[0]
    for i in range(4):
        acc = xs[i] * 2         # past the loop, 2 * xs[3]
    rs = fp.empty(4)
    for i in range(4):
        rs[i] = acc + xs[i]
    return rs


@fp.fpy(ctx=fp.REAL)
def _g(zs, y):
    t = y * 2
    e0 = fp.logb(zs[0])
    with fp.MPFixedContext(e0 - 10, fp.RM.RTZ):
        r = fp.round(t)
    return r


@fp.fpy(ctx=fp.REAL)
def _callee_in_loop(xs):
    out = fp.empty(4)
    for i in range(4):
        y = xs[i]
        r = _g(xs, y)
        out[i] = r + y
    return out


@fp.fpy(ctx=fp.FP64)
def _sum_of(xs):
    return sum(xs)


@fp.fpy(ctx=fp.FP64)
def _sum_if(xs, flag):
    y = 0.0
    if flag > 0:
        y = _sum_of(xs)
    return y


@fp.fpy(ctx=fp.FP64)
def _callee_skipped_later(xs):
    # the second call, on one element, skips `_sum_of`
    t = 0.0
    for i in range(2):
        with fp.INTEGER:
            n = 4 - 3 * i
            flag = 1 - i
        t = t + _sum_if(xs[0:n], flag)
    return t


@fp.fpy(ctx=fp.REAL)
def _nested_cover(xs):
    out = fp.empty(4)
    for j in range(4):
        e = fp.logb(xs[j])
        a = xs[j]
        for i in range(4):
            with fp.MPFixedContext(e - 4, fp.RM.RTZ):
                a = fp.round(xs[i])
        out[j] = a
    return out


@fp.fpy(ctx=fp.REAL)
def _product_of_one(xs):
    zs = [x * y for x in xs for y in xs]
    return sum(zs)


@fp.fpy(ctx=fp.REAL)
def _comp_in_loop(xs):
    rs = fp.empty(4)
    for j in range(4):
        e = fp.logb(xs[j])
        ys = [x * 2 for x in xs]
        for k in range(4):
            with fp.MPFixedContext(e - 5, fp.RM.RTZ):
                rs[k] = fp.round(ys[k])
    return rs


@fp.fpy(ctx=fp.REAL)
def _parts_paired(xs):
    ys = [2 ** (-fp.logb(x)) for x in xs]
    m = max([xs[t] for t in range(1, 3)])
    n = max([ys[t] for t in range(1, 3)])
    return m * n


@fp.fpy(ctx=fp.REAL)
def _shared_part(xs):
    s = fp.digits(1, 300, 2)
    for t in range(1, 4):
        s = 2 ** fp.logb(xs[t])
    ys = [xs[u] * 2 for u in range(1, 4)]
    out = fp.empty(3)
    for i in range(3):
        out[i] = ys[i] + s
    return out


@fp.fpy(ctx=fp.REAL)
def _list_scalar_exit(xs):
    ys = [fp.digits(1, -300, 2) for x in xs]
    s = fp.digits(1, 300, 2)
    for i in range(4):
        ys = [x for x in xs]
        s = 2 ** fp.logb(ys[i])
    out = fp.empty(4)
    for k in range(4):
        out[k] = ys[k] + s
    return out


@fp.fpy(ctx=fp.REAL)
def _partial_then_cover(xs):
    out = fp.empty(4)
    for i in range(4):
        with fp.INTEGER:
            k = 3 - i
        out[k] = xs[i] * 1024
        out[i] = xs[i]
    rs = fp.empty(4)
    for i in range(4):
        rs[i] = out[i] + xs[i]
    return rs


@fp.fpy(ctx=fp.REAL)
def _outer_rewrite(xs, ys):
    out = fp.empty(4)
    for r in range(4):
        for i in range(4):
            out[i] = xs[i] * ys[r]
    rs = fp.empty(4)
    for j in range(4):
        rs[j] = out[j] + ys[j]
    return rs


@fp.fpy(ctx=fp.REAL)
def _outer_gather(xs, ys):
    out = fp.empty(3)
    for r in range(4):
        k = 0
        for t in range(1, 4):
            out[k] = xs[t] * ys[r]
            with fp.INTEGER:
                k = k + 1
    rs = fp.empty(4)
    for j in range(4):
        rs[j] = out[0] + ys[j]
    return rs


@fp.fpy(ctx=fp.REAL)
def _tuple_outer(xs, ys):
    out = [(x, x) for x in xs]
    for r in range(4):
        for i in range(4):
            out[i] = (xs[i] * ys[r], xs[i])
    rs = fp.empty(4)
    for j in range(4):
        a, _ = out[j]
        rs[j] = a + ys[j]
    return rs


@fp.fpy(ctx=fp.REAL)
def _read_then_cover(xs):
    out = [x * fp.digits(1, -20, 2) for x in xs]
    es = fp.empty(4)
    for i in range(4):
        es[i] = fp.logb(out[i])
        out[i] = xs[i]
    zs = fp.empty(4)
    for k in range(4):
        e = es[k]
        with fp.MPFixedContext(e - 1, fp.RM.RTZ):
            zs[k] = fp.round(out[k])
    return zs


@fp.fpy(ctx=fp.REAL)
def _unknown_prior(xs):
    out = fp.empty(4)
    for i in range(4):
        out[i] = xs[i] * fp.digits(1, -20, 2)
    es = fp.empty(4)
    for i in range(4):
        es[i] = fp.logb(out[i])
        with fp.INTEGER:
            k = 3 - i
        out[k] = xs[i]
    zs = fp.empty(4)
    for k in range(4):
        e = es[k]
        with fp.MPFixedContext(e - 1, fp.RM.RTZ):
            zs[k] = fp.round(out[k])
    return zs


@fp.fpy(ctx=fp.REAL)
def _partial_leak(xs):
    n = len(xs)
    out = fp.empty(n)
    for j in range(n):
        with fp.INTEGER:
            k = n - 1 - j
        out[k] = xs[j] * 2
    for _ in range(1):
        out[0] = fp.digits(1, -100, 2)
    rs = fp.empty(n)
    for i in range(n):
        e = fp.logb(xs[i])
        with fp.MPFixedContext(e - 300, fp.RM.RTZ):
            z = fp.round(xs[i])
        rs[i] = out[i] + z
    return rs


@fp.fpy(ctx=fp.REAL)
def _zip_sibling(xs, ys):
    z = zip(xs, ys)
    out = fp.empty(4)
    for j in range(4):
        p, _ = z[j]
        with fp.INTEGER:
            e = max(fp.logb(xs[0]), -160)
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            out[j] = fp.round(p)
    return out


@fp.fpy(ctx=fp.REAL)
def _zip_copy(xs, ys):
    z = zip(xs, ys)
    h = fp.empty(4)
    for j in range(4):
        p, _ = z[j]
        h[j] = p
    with fp.INTEGER:
        e = max(fp.logb(h[0]), -160)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        r = fp.round(h[3])
    return r


@fp.fpy(ctx=fp.REAL)
def _zip_nested(xs, ys):
    z = zip(xs, ys)
    out = fp.empty(4)
    for i in range(4):
        with fp.INTEGER:
            e = max(fp.logb(xs[i]), -160)
        for j in range(4):
            p, _ = z[j]
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                out[j] = fp.round(p)
    return out


@fp.fpy(ctx=fp.REAL)
def _inner_partial(xs, ys):
    out = fp.empty(4)
    rs = fp.empty(4)
    for r in range(4):
        s = ys[r] * 2
        with fp.INTEGER:
            k = 3 - r
        for _ in range(1):
            out[k] = s          # out[3] is ys[0] * 2, from the first iteration
        e = fp.logb(s)
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            rs[r] = fp.round(out[3])
    return rs


# -- rounding under each context class ----------------------------------

_F32 = [RealType(fp.FP32)]


@fp.fpy(ctx=fp.REAL)
def _logb_rounded(x):
    with fp.MPFloatContext(2):
        e = fp.logb(x)
    with fp.MPFixedContext(e - 3, fp.RM.RTZ):
        y = fp.round(x)
    return y


@fp.fpy(ctx=fp.REAL)
def _int_sub_rounded(x):
    e = fp.logb(x)
    with fp.MPFloatContext(2, fp.RM.RTZ):
        n = e - 3
    with fp.MPFixedContext(n, fp.RM.RTZ):
        y = fp.round(x)
    return y


@fp.fpy(ctx=fp.REAL)
def _sum_fixed_raz(xs):
    ys = [fp.digits(1, -10, 2) for x in xs]
    with fp.MPFixedContext(-1, fp.RM.RAZ):
        s = sum(ys)
    return s


@fp.fpy(ctx=fp.REAL)
def _sum_float_raz(xs):
    ys = [fp.digits(1, -10, 2) for x in xs]
    ys[0] = 1
    with fp.MPFloatContext(1, fp.RM.RAZ):
        s = sum(ys)
    return s


@fp.fpy(ctx=fp.REAL)
def _sum_of_one_fixed(xs):
    with fp.MPFixedContext(-1, fp.RM.RTZ):
        s = sum(xs)
    return s


@fp.fpy(ctx=fp.REAL)
def _bounded_fixed(x):
    c = fp.digits(31, -4, 2)
    with fp.FixedContext(True, 0, 16):
        y = c * c
    return y


@fp.fpy(ctx=fp.REAL)
def _symbolic_float(xs):
    c = fp.digits(31, -4, 2)
    p = len(xs)
    with fp.MPFloatContext(p):
        y = c * c
    return y




@fp.fpy(ctx=fp.REAL)
def _underflow_mul(x):
    c = fp.digits(1, -100, 2)
    with fp.IEEEContext(8, 32, fp.RM.RTP):
        y = c * c
    return y


@fp.fpy(ctx=fp.REAL)
def _underflow_round(x):
    c = fp.digits(1, -200, 2)
    with fp.IEEEContext(8, 32, fp.RM.RAZ):
        y = fp.round(c)
    return y


@fp.fpy(ctx=fp.REAL)
def _underflow_exp2(x):
    with fp.IEEEContext(8, 32, fp.RM.RTP):
        y = fp.exp2(-200)
    return y


@fp.fpy(ctx=fp.REAL)
def _unsigned_wrap(x):
    a = fp.digits(1, 0, 2)
    b = fp.digits(2, 0, 2)
    with fp.FixedContext(False, 0, 8):
        y = a - b
    return y


@fp.fpy(ctx=fp.REAL)
def _saturate(x):
    c = fp.digits(16, 0, 2)
    with fp.FixedContext(True, 0, 8, fp.RM.RNE, fp.OverflowMode.SATURATE):
        y = c * c
    return y


@fp.fpy(ctx=fp.REAL)
def _all_of_or(xs):
    b = [(1 if x == 0 else 0) for x in xs]
    p = sum(xs) * sum(b)
    c = all([x == 0 or y == 0 for x, y in zip(xs, b)])
    n = -200 if c else fp.logb(p)
    with fp.MPFixedContext(n - 10, fp.RM.RTZ):
        r = fp.round(xs[0])
    return r + p

@fp.fpy(ctx=fp.REAL)
def _all_of_empty(xs):
    y = xs[0]
    p = y * 2
    with fp.INTEGER:
        k = len(xs) - 4
    c = all([y == 0 for t in range(k)])
    n = -200 if c else fp.logb(p)
    with fp.MPFixedContext(n - 10, fp.RM.RTZ):
        r = fp.round(xs[1])
    return r + p


@fp.fpy(ctx=fp.REAL)
def _first_big(xs):
    for x in xs:
        if x > 1:
            return x + 1
    return fp.inf()

@fp.fpy(ctx=fp.REAL)
def _return_in_loop(xs):
    r = _first_big(xs)
    ys = fp.empty(4)
    for i in range(4):
        e = max(fp.logb(xs[i]), -20)
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            ys[i] = fp.round(r)
    return ys

@fp.fpy(ctx=fp.REAL)
def _first_big_or_first(xs):
    for z in xs:
        if z > 1:
            return z * 2
    return fp.digits(1, -200, 2)

@fp.fpy(ctx=fp.REAL)
def _returns_merged(xs):
    r = _first_big_or_first(xs)
    e = fp.logb(xs[0])
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        y = fp.round(r)
    return y


@fp.fpy(ctx=fp.REAL)
def _alias_write(xs):
    ys = [x for x in xs]
    zs = ys
    zs[0] = xs[1] * 1024
    a = ys[0]
    e = fp.logb(xs[0])
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        r = fp.round(a)
    return r

@fp.fpy(ctx=fp.REAL)
def _alias_after_writes(xs):
    ys = fp.empty(4)
    for i in range(4):
        ys[i] = xs[i] * 1024
    zs = ys
    e = fp.logb(xs[0])
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        r = fp.round(zs[0])
    return r

@fp.fpy(ctx=fp.REAL)
def _scale(zs):
    for i in range(4):
        zs[i] = zs[i] * 1024
    return 0

@fp.fpy(ctx=fp.REAL)
def _callee_writes(xs):
    ys = [x * 1 for x in xs]
    t = _scale(ys)
    rs = fp.empty(4)
    for i in range(4):
        rs[i] = ys[i] + xs[i]
    return rs

@fp.fpy(ctx=fp.REAL)
def _put(zs, y):
    zs[0] = y
    return y

@fp.fpy(ctx=fp.REAL)
def _callee_writes_one(xs, ys):
    ws = [x * 2 for x in xs]
    r = _put(ws, ys[1] * 1024)
    return [w + x for w, x in zip(ws, xs)]

@fp.fpy(ctx=fp.REAL)
def _iterate_written(xs):
    rs = fp.empty(4)
    k = 0
    for x in xs:
        xs[3] = x * 1024
        rs[k] = x * 2
        with fp.INTEGER:
            k = k + 1
    return rs

@fp.fpy(ctx=fp.REAL)
def _iterate_written_ahead(xs):
    out = [x for x in xs]
    ys = fp.empty(4)
    k = 0
    for x in out:
        ys[k] = x
        if k < 3:
            out[k + 1] = x * 1024
        k = k + 1
    return ys


@fp.fpy(ctx=fp.REAL)
def _universal_across_iterations(xs, ys):
    acc = fp.digits(1, -200, 2)
    out = fp.empty(4)
    for r in range(4):
        prev = acc
        with fp.INTEGER:
            k = 3 - r
        w = ys[k]
        with fp.FP32:
            zs = [x * w for x in xs]
        y = fp.digits(1, -200, 2)
        for i in range(4):
            z = zs[i]
            if not fp.isfinite(z):
                y = w * fp.digits(1, 200, 2)
            else:
                y = z
        acc = y
        m = fp.empty(4)
        for j in range(4):
            t = zs[j]
            m[j] = fp.isfinite(t)
        if all(m):
            out[r] = prev
        else:
            out[r] = fp.digits(1, -200, 2)
    return out

@fp.fpy(ctx=fp.REAL)
def _arm_seed_leaks(xs):
    x = xs[0]
    t = xs[1]
    if x >= 1:
        with fp.INTEGER:
            m = min(fp.logb(x), 5)
        with fp.MPFixedContext(m - 3, fp.RM.RTZ):
            t = fp.round(xs[1])
    e = fp.logb(x)
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        r = fp.round(xs[2])
    return r + t

@fp.fpy(ctx=fp.REAL)
def _maybe_inf(x, c):
    y = x * 2
    if c > 0:
        return fp.inf()
    return y

@fp.fpy(ctx=fp.REAL)
def _dropped_inf_return(x, c):
    r = _maybe_inf(x, c)
    m = min(fp.logb(r), 3)
    with fp.MPFixedContext(m - 10, fp.RM.RTZ):
        z = fp.round(x)
    return z + m

@fp.fpy(ctx=fp.REAL)
def _through_inf(x, y):
    with fp.FP16:
        v = x * x
    with fp.FP64:
        r = fp.fmod(y, v)
    return r * 2


@fp.fpy(ctx=fp.REAL)
def _read_after_cover(xs):
    out = [x for x in xs]
    rs = fp.empty(4)
    for i in range(4):
        out[i] = xs[i] * 1024
        rs[i] = out[3] + xs[i]
    return rs

@fp.fpy(ctx=fp.REAL)
def _inner_read_after_cover(xs):
    out = [x for x in xs]
    rs = fp.empty(4)
    for i in range(4):
        out[i] = xs[i] * 1024
        s = xs[i]
        for k in range(4):
            s = out[k] + s
        rs[i] = s
    return rs

@fp.fpy(ctx=fp.REAL)
def _double_cover(xs):
    out = [x for x in xs]
    for i in range(4):
        y = out[i]
        out[i] = xs[i] * 0.0009765625
        out[i] = xs[i] * 0.0009765625
    return out

@fp.fpy(ctx=fp.REAL)
def _cover_then_partial(xs):
    out = [x for x in xs]
    for i in range(4):
        y = out[i]
        out[i] = xs[i] * 0.0009765625
        out[0] = xs[i] * 0.0009765625
    return out

@fp.fpy(ctx=fp.REAL)
def _literal_in_loop(xs):
    r = xs[0]
    for i in range(4):
        x = xs[i]
        zs = [x, x, x, x]
        b = zs[i]
        c = zs[0]
        e = fp.logb(xs[0])
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            r = fp.round(c)
    return r

@fp.fpy(ctx=fp.REAL)
def _zip_literal_in_loop(xs):
    r = xs[0]
    for j in range(4):
        x = xs[j]
        zs = [x, x, x, x]
        z = zip(zs, xs)
        for k in range(4):
            p, q = z[k]
            e = fp.logb(q)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                r = fp.round(p)
    return r

@fp.fpy(ctx=fp.REAL)
def _phi_literal_in_loop(xs):
    r = xs[0]
    for j in range(4):
        x = xs[j]
        zs = [x, x, x, x]
        if x > 0:
            w = zs
        else:
            w = xs
        for k in range(4):
            a = zs[k]
            e = fp.logb(xs[k])
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                r = fp.round(a)
    return r

@fp.fpy(ctx=fp.REAL)
def _zip_filled_in_loop(xs):
    r = xs[0]
    for j in range(4):
        x = xs[j]
        zs = fp.empty(4)
        for i in range(4):
            zs[i] = x
        z = zip(zs, xs)
        for k in range(4):
            p, q = z[k]
            e = fp.logb(q)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                r = fp.round(p)
    return r

@fp.fpy(ctx=fp.REAL)
def _first(zs):
    return zs[0] * 2

@fp.fpy(ctx=fp.REAL)
def _covered_to_callee_rounded(xs):
    out = fp.empty(4)
    rs = fp.empty(4)
    for i in range(4):
        out[i] = xs[i] * 1024
        e = fp.logb(xs[i])
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            rs[i] = fp.round(_first(out))
    return rs

@fp.fpy(ctx=fp.REAL)
def _nested_carry(xs, ys):
    xss = [xs, ys]
    r = xs[0]
    for row in xss:
        acc = row[0]
        for x in row:
            e = fp.logb(x)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                r = fp.round(acc)
            acc = x
    return r

@fp.fpy(ctx=fp.REAL)
def _nested_const(xs, ys):
    xss = [xs, ys]
    r = xs[0]
    for row in xss:
        for x in row:
            e = fp.logb(x)
            a = row[0]
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                r = fp.round(a)
    return r

@fp.fpy(ctx=fp.REAL)
def _nested_max(xs, ys):
    xss = [xs, ys]
    r = xs[0]
    for row in xss:
        for x in row:
            e = fp.logb(x)
            s = max(row)
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                r = fp.round(s)
    return r

@fp.fpy(ctx=fp.REAL)
def _repeat(y: fp.Real):
    return [y for _ in range(4)]

@fp.fpy(ctx=fp.REAL)
def _inferred_correspondence(xs):
    out = fp.empty(4)
    for j in range(4):
        x = xs[j]
        zs = _repeat(x)
        for k in range(4):
            a = zs[k]
            e = fp.logb(xs[k])
            with fp.MPFixedContext(e - 10, fp.RM.RTZ):
                out[k] = fp.round(a)
    return out

@fp.fpy(ctx=fp.REAL)
def _times(zs: list[fp.Real], ws: list[fp.Real]):
    return [z * w for z, w in zip(zs, ws)]

@fp.fpy(ctx=fp.REAL)
def _inferred_correspondence_arg(xs):
    r = xs
    for j in range(4):
        x = xs[j]
        zs = fp.empty(4)
        for i in range(4):
            zs[i] = x
        r = _times(zs, xs)
    return r

@fp.fpy(ctx=fp.REAL)
def _branch_list_value(xs, ys):
    es1 = [fp.logb(x) for x in xs]
    es2 = [fp.logb(x) - 1 for x in xs]
    if ys[0] > 0:
        es = es1
    else:
        es = es2
    a = es[0]
    b = es[3]
    t = xs[3]
    with fp.MPFixedContext(a - 10, fp.RM.RTZ):
        r = fp.round(t)
    return r + b

@fp.fpy(ctx=fp.REAL)
def _ifexpr_list_value(xs, ys):
    es1 = [fp.logb(x) for x in xs]
    es2 = [fp.logb(x) - 1 for x in xs]
    es = es1 if ys[0] > 0 else es2
    a = es[0]
    b = es[3]
    t = xs[3]
    with fp.MPFixedContext(a - 10, fp.RM.RTZ):
        r = fp.round(t)
    return r + b

@fp.fpy(ctx=fp.REAL)
def _same_or_doubled(xs):
    if xs[0] > 0:
        return xs
    return [x * 2 for x in xs]

@fp.fpy(ctx=fp.REAL)
def _returned_list_merge(xs):
    r = _same_or_doubled(xs)
    m = sum(r)
    ys = fp.empty(4)
    for i in range(4):
        e = fp.logb(xs[i])
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            ys[i] = fp.round(m)
    return ys


@fp.fpy(ctx=fp.REAL)
def _reassign_then_partial(xs, ys):
    out = [x for x in xs]
    for i in range(4):
        y = out[i]
        out = [z * 0.0009765625 for z in ys]
        out[0] = ys[i] * 0.0009765625
    return out

@fp.fpy(ctx=fp.REAL)
def _zero_trip_exit(xs, ys):
    out = [x for x in xs]
    for i in range(0):
        out = [z * 0.0009765625 for z in ys]
        out[0] = ys[0] * 0.0009765625
    zs = fp.empty(4)
    for k in range(4):
        zs[k] = out[k] + xs[k]
    return zs


@fp.fpy(ctx=fp.REAL)
def _while_carried(xs):
    t = xs[0]
    k = 0
    while k < 3:
        t = t * 1024
        with fp.INTEGER:
            k = k + 1
    return t


@fp.fpy(ctx=fp.REAL)
def _while_written(xs):
    out = [x for x in xs]
    k = 0
    while k < 4:
        out[k] = xs[k] * 1024
        with fp.INTEGER:
            k = k + 1
    return out


@fp.fpy(ctx=fp.REAL)
def _while_rounding(xs):
    t = xs[0]
    r = xs[0]
    k = 0
    while k < 4:
        e = fp.logb(xs[k])
        with fp.MPFixedContext(e - 10, fp.RM.RTZ):
            r = fp.round(t)
        t = xs[k]
        with fp.INTEGER:
            k = k + 1
    return r


@fp.fpy(ctx=fp.FP32)
def _declared_float(xs):
    return [x * x for x in xs]


@fp.fpy(ctx=fp.MPFixedContext(-10, fp.RM.RNE))
def _declared_fixed(x, y):
    return x * y + x


@fp.fpy(ctx=fp.FP16)
def _declared_overflow(x, y):
    t = x * y
    return t + x


# -- a call's result, bounded at its site ---------------------------------


@fp.fpy(ctx=fp.REAL)
def _double(y):
    return y * 2


@fp.fpy(ctx=fp.REAL)
def _call_format_bound(x, y):
    r = _double(y)
    a = x * x
    with fp.FP64:
        m = fp.fmod(a, r)
    return m


# -- lists written in loops, then read ------------------------------------


@fp.fpy(ctx=fp.REAL)
def _summary_pair(xs, ys):
    c = fp.empty(4)
    for i in range(4):
        with fp.INTEGER:
            k = 3 - i
        with fp.FP32:
            c[k] = ys[i] * 2
    zs = [c[j] for j in range(4)]
    d = zs[0] + zs[1]
    return d


@fp.fpy(ctx=fp.REAL)
def _built_then_chosen(xs, ys):
    out = fp.empty(4)
    for i in range(4):
        out[i] = xs[i]
    other = [y for y in ys]
    z = out if xs[0] > 0 else other
    e = fp.logb(out[1])
    with fp.MPFixedContext(e - 10, fp.RM.RTZ):
        r = fp.round(z[1])
    return r


@fp.fpy(ctx=fp.REAL)
def _built_beside_another(xs, ys):
    out = fp.empty(4)
    for i in range(4):
        out[i] = xs[i]
    other = [y for y in ys]
    xss = [out, other]
    t = other[1]
    u = out[1]
    return t + u


@fp.fpy(ctx=fp.REAL)
def _written_zip_unpacked(xs, ys):
    ws = zip(xs, ys)
    al = ws
    al[0] = (ys[1] * 1024, xs[1])
    out = fp.empty(4)
    for i in range(4):
        a, b = ws[i]  # noqa: RUF059 -- the zip has two fields
        out[i] = a + xs[i]
    return out


# -- a constant-index read of a list of lists ------------------------------


@fp.fpy(ctx=fp.REAL)
def _row_read(ys):
    xss = [[x for x in ys], [y for y in ys]]
    row = xss[0]
    t = ys[0]
    return [row[i] for i in range(4)]


# -- a store through a row ------------------------------------------------


@fp.fpy(ctx=fp.REAL)
def _row_alias(xss):
    row = xss[0]
    row[1] = xss[1][0] * 1024
    return xss[0][1]


@fp.fpy(ctx=fp.REAL)
def _row_iterated(xss):
    for row in xss:
        row[1] = row[0] * 1024
    return xss[0][1]


@fp.fpy(ctx=fp.REAL)
def _row_shared(xs):
    a = [x for x in xs]
    xss = [a, a]
    a[1] = xs[0] * 1024
    return xss[0][1]


@fp.fpy(ctx=fp.REAL)
def _row_held(xss):
    r = xss[0]
    xss[0][1] = xss[1][0] * 1024
    return r[1]


@fp.fpy(ctx=fp.REAL)
def _row_iterated_written(xss):
    t = xss[0][0]
    for x in xss[0]:
        xss[0][1] = x * 1024
        t = x
    return t


@fp.fpy(ctx=fp.REAL)
def _same(xs):
    return xs


@fp.fpy(ctx=fp.REAL)
def _returned_alias(xs):
    r = _same(xs)
    r[1] = xs[0] * 1024
    return xs[1]


_L2x4 = ListType(L4, 2)
_XS = ListType(RealType(fp.FP16))
_ROWS = ListType(ListType(RealType(fp.FP32)))


@fp.fpy(ctx=fp.REAL)
def _nested_list_store(xs, c, zs):
    out = fp.empty(len(zs))
    for j in range(len(zs)):
        d = c
        for i in range(len(xs)):
            es = fp.empty(1)
            es[0] = max(fp.logb(xs[i]), -14)
            with fp.MPFixedContext(-1, fp.RM.RTZ):
                y = fp.round((2 ** -es[0]) * xs[i])
            d = d + y
        out[j] = d
    return out


@fp.fpy(ctx=fp.REAL)
def _refused_row_store(xs, out):
    e = max(fp.logb(xs[0]), -14)
    row = out[0]
    row[0] = xs[0]
    with fp.MPFixedContext(-1, fp.RM.RTZ):
        y = fp.round((2 ** -e) * xs[0])
    return y + out[0][0]


@fp.fpy(ctx=fp.REAL)
def _row_store_in_loop(xs, out, c):
    r = c
    for i in range(len(out)):
        row = out[i]
        e = max(fp.logb(xs[0]), -14)
        with fp.MPFixedContext(-1, fp.RM.RTZ):
            y = fp.round((2 ** -e) * xs[0])
        row[0] = y + r
        r = r + out[0][0]
    return r


@fp.fpy(ctx=fp.REAL)
def _row_store_in_map(xs, out):
    ys = fp.empty(len(xs))
    for i in range(len(xs)):
        row = out[i]
        row[0] = xs[i]
        e = max(fp.logb(xs[i]), -14)
        with fp.MPFixedContext(-1, fp.RM.RTZ):
            ys[i] = fp.round((2 ** -e) * xs[i])
    return ys[0] + out[0][0]


# -- lists a statement or loop changes, read after ---

_FP32 = RealType(fp.FP32)
_I = RealType(fp.SINT8)


@fp.fpy(ctx=fp.REAL)
def _deferred_list_abandoned(xs, z):
    ys = [z, z]
    for i in range(4):
        ys = [z, z]
        ys[0] = xs[i]
    t = xs[ys[0] * 0 + 1]
    u = ys[0]
    with fp.MPFixedContext(fp.logb(z) - 3, fp.RM.RTZ):
        v = fp.round(u)
    return v


@fp.fpy(ctx=fp.REAL)
def _deferred_list_stored(xs, z):
    ys = [z, z]
    for i in range(4):
        ys = [xs[i] * 0 + 1, xs[i] * 0 + 1]
    for k in range(2):
        ys[k] = z
    with fp.MPFixedContext(fp.logb(z) - 3, fp.RM.RTZ):
        t = fp.round(ys[0] * ys[1])
    return t


@fp.fpy(ctx=fp.REAL)
def _aliased_row_stored(xss, yss, i, j, z):
    xss[0] = yss[i]
    a = yss[j][0]
    acc = 0
    for _ in range(i):
        y = xss[0]
        y[0] = z
        acc = acc + 1
    b = yss[j][0]
    with fp.MPFixedContext(fp.logb(a) - 3, fp.RM.RTZ):
        t = fp.round(b)
    return t


@fp.fpy(ctx=fp.REAL)
def _rows_replaced_in_map(xss, xs, z, m):
    r = xss[0]
    for i in range(2):
        xss[i] = [xs[i], xs[i], xs[i], xs[i]]
        acc = 0
        for k in range(m):
            y = xss[i]
            y[0] = z
            acc = acc + 1
    xss[0][0] = z
    t = r[0]
    with fp.MPFixedContext(fp.logb(z) - 3, fp.RM.RTZ):
        u = fp.round(t)
    return u


@fp.fpy(ctx=fp.REAL)
def _unknown_row_stored(yss, zs, ws, i):
    acc = 0
    for k in range(i):
        zs = ws
        acc = acc + 1
    yss[0] = zs
    r = yss[i]
    return r[0]


@fp.fpy(ctx=fp.REAL)
def _unknown_row_in_map(xss, ws, z, m):
    for i in range(2):
        acc = 0
        q = ws
        for k in range(m):
            y = xss[i]
            y[0] = z
            q = ws
            acc = acc + 1
        xss[i] = q
    return xss[0][0]


@fp.fpy(ctx=fp.REAL)
def _shared_spec_inner(x):
    with fp.MPFixedContext(-30, fp.RM.RTZ):
        t = fp.round(x + 1048576)
    return t * 0


@fp.fpy(ctx=fp.REAL)
def _shared_spec_outer(x):
    return _shared_spec_inner(x)


@fp.fpy(ctx=fp.REAL)
def _shared_spec(x):
    if fp.logb(x) == 3:
        a = _shared_spec_outer(x)
    else:
        a = _shared_spec_outer(x)
    return a

# -- shapes held to a precision -------------------------------------------


_FINITE = RealType(fp.MX_E2M1)
"""A format with no infinity or NaN."""


@fp.fpy
def _selections(x: fp.Real, y: fp.Real):
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
    with fp.MPFixedContext(e - 8):
        a = fp.round(x)
        b = fp.round(y)
    with fp.MPFixedContext(e - 20):
        m = max(a, b)
        n = min(a, b)
    return (m, n)


@fp.fpy
def _int_max(x: fp.Real, y: fp.Real):
    with fp.FP32:
        i = fp.logb(x)
        n = max(i, i + 3)
        d = n - i
    with fp.MPFixedContext(fp.logb(y) - d):
        r = fp.round(y)
    return r


@fp.fpy
def _running_max(xs: list[fp.Real]):
    with fp.FP32:
        e = fp.logb(xs[0])
        for x in xs:
            e = max(e, fp.logb(x))
    with fp.MPFixedContext(e - 8):
        ys = [fp.round(x) for x in xs]
    return ys


@fp.fpy
def _running_max_while(xs: list[fp.Real]):
    with fp.FP32:
        e = fp.logb(xs[0])
        i = 1
        while i < len(xs):
            e = max(e, fp.logb(xs[i]))
            i += 1
    with fp.MPFixedContext(e - 8):
        ys = [fp.round(x) for x in xs]
    return ys


@fp.fpy
def _running_min(xs: list[fp.Real]):
    with fp.FP32:
        e = fp.logb(xs[0])
        for x in xs:
            e = min(e, fp.logb(x))
        m = 2 ** e
    out = fp.empty(len(xs))
    for i in range(len(xs)):
        with fp.MPFixedContext(fp.logb(xs[i]) - 8):
            out[i] = fp.round(m)
    return out


@fp.fpy
def _running_max_branch(xs: list[fp.Real]):
    with fp.FP32:
        e = fp.logb(xs[0])
        for x in xs:
            if x > 0:
                e = max(e, fp.logb(x))
    with fp.MPFixedContext(e - 8):
        ys = [fp.round(x) for x in xs]
    return ys


@fp.fpy
def _counter(xs: list[fp.Real]):
    with fp.FP32:
        n = 0
        for x in xs:
            n = n + 1
        k = n - 1
    with fp.MPFixedContext(k):
        r = fp.round(xs[0])
    return r


@fp.fpy
def _either_way(xs: list[fp.Real]):
    with fp.FP32:
        e = 0
        for x in xs:
            e = e + fp.logb(x)
    with fp.MPFixedContext(e - 8):
        r = fp.round(xs[0])
    return r


@fp.fpy
def _arm_inf_other(x: fp.Real, c: fp.Real):
    with fp.FP32:
        e = fp.logb(x)
    if c > 0:
        with fp.FP32:
            d = fp.inf()
        y = x
    else:
        d = e
        with fp.MPFixedContext(e - 8):
            y = fp.round(x)
    with fp.MPFixedContext(d - 30):
        yy = y * 1
    return yy


@fp.fpy
def _arm_inf_same(x: fp.Real, c: fp.Real):
    with fp.FP32:
        e = fp.logb(x)
    if c > 0:
        with fp.FP32:
            y = fp.inf()
    else:
        with fp.MPFixedContext(e - 8):
            y = fp.round(x)
    with fp.MPFixedContext(e - 30):
        yy = y * 1
    return yy


@fp.fpy
def _abs_arm(x: fp.Real, z: fp.Real):
    s = 0
    with fp.FP32:
        t = abs(x) >= 1 and abs(z) >= 1
    if t:
        with fp.FP16:
            y = fp.round(x)
            w = fp.round(z)
        with fp.REAL:
            s = y + w
    return s


@fp.fpy
def _abs_rounds(x: fp.Real, z: fp.Real):
    # `abs(z)` rounds 2 ** -24 up to 1, so the test says nothing of `z`
    s = 0
    with fp.MPFixedContext(-1, fp.RM.RTP):
        t = abs(x) >= 1 and abs(z) >= 1
    if t:
        with fp.FP16:
            y = fp.round(x)
            w = fp.round(z)
        with fp.REAL:
            s = y + w
    return s


@fp.fpy
def _overflow_to_largest(x: fp.Real):
    # FP16 rounds 2 ** 20 toward zero to 65504, below the operand's binade
    with fp.MPFixedContext(19, fp.RM.RTZ):
        x1 = fp.round(x)
    with fp.IEEEContext(5, 16, fp.RM.RTZ):
        y = fp.round(x1)
    with fp.REAL:
        s = y + 1
    return s


@fp.fpy
def _pairs_through_alias(x: fp.Real, y: fp.Real, c: fp.Real, d: fp.Real):
    # `qs[0] = ...` writes `ps[0]` too: its fields are not `(a, b)`'s
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
    with fp.MPFixedContext(e - 8):
        a = fp.round(x)
        b = fp.round(y)
    ps = [(a, b), (a, b)]
    qs = ps
    qs[0] = (c, d)
    u, v = ps[0]
    with fp.REAL:
        s = u + v
    return s


@fp.fpy
def _counter_maybe_empty(xs: list[fp.Real], z: fp.Real):
    # over an empty list, `n` leaves the loop as it entered
    with fp.SINT8:
        n = 0
        for x in xs:
            n = n + 1
        k = n - 1
    with fp.MPFixedContext(k):
        r = fp.round(z)
    return r


@fp.fpy
def _abs_at_least_tiny(x: fp.Real):
    # the least FP32 value sits on the test's own binade
    s = 0
    if abs(x) >= fp.digits(1, -149, 2):
        with fp.FP16:
            s = fp.round(x)
    return s


@fp.fpy
def _abs_below(x: fp.Real):
    r = 0
    if abs(x) < 1:
        with fp.MPFixedContext(-30):
            r = fp.round(x)
    return r


@fp.fpy
def _finite_sources(x: fp.Real, xs: list[fp.Real], c: fp.Real):
    a = 1.5
    if c > 0:
        m = x
    else:
        m = 2.5
    ys = fp.empty(len(xs))
    for i in range(len(xs)):
        ys[i] = xs[i]
    l = ys[0]
    return (a, m, l)


@fp.fpy
def _rescaled(x: fp.Real):
    with fp.FP32:
        k = fp.logb(x)
        t = 2 ** -k * x
    with fp.MX_E4M3:
        q = fp.round(t)
    with fp.FP32:
        y = 2 ** k * q
    return y


@fp.fpy
def _destructured(x: fp.Real, y: fp.Real):
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
    with fp.MPFixedContext(e - 8):
        a = fp.round(x)
        b = fp.round(y)
    p = (a, b)
    u, v = p
    with fp.REAL:
        s = u + v
    return s


@fp.fpy
def _tuple_from_list(x: fp.Real, y: fp.Real):
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
    with fp.MPFixedContext(e - 8):
        a = fp.round(x)
        b = fp.round(y)
    ps = [(a, b), (a, b)]
    u, v = ps[0]
    with fp.REAL:
        s = u + v
    return s


@fp.fpy
def _iterated_pairs(xs: list[fp.Real]):
    with fp.FP32:
        e = max([fp.logb(x) for x in xs])
    with fp.MPFixedContext(e - 8):
        ps = [(fp.round(x), e) for x in xs]
    with fp.REAL:
        s = 0
        for q, k in ps:
            s = q * 2 ** -k
    return s


@fp.fpy
def _pair(x: fp.Real, y: fp.Real):
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
    with fp.MPFixedContext(e - 8):
        a = fp.round(x)
        b = fp.round(y)
    return (a, b)


@fp.fpy
def _returned_pair(x: fp.Real, y: fp.Real):
    u, v = _pair(x, y)
    with fp.REAL:
        s = u + v
    return s


@fp.fpy
def _returned_pair_fst(x: fp.Real, y: fp.Real):
    p = _pair(x, y)
    with fp.REAL:
        s = fp.fst(p) + fp.snd(p)
    return s


@fp.fpy
def _pairs_at_index(xs: list[fp.Real]):
    # a comprehension's fields vary with its element: index 2's are not the
    # generic element's
    with fp.FP32:
        e = max([fp.logb(x) for x in xs])
    with fp.MPFixedContext(e - 8):
        ps = [(fp.round(x), fp.logb(x)) for x in xs]
    u, v = ps[2]
    with fp.REAL:
        s = u * 2 ** -v
    return s


@fp.fpy
def _pair_either(x: fp.Real, y: fp.Real, c: fp.Real):
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
    with fp.MPFixedContext(e - 8):
        a = fp.round(x)
        b = fp.round(y)
    if c > 0:
        return (a, e)
    return (b * 1024, e)


@fp.fpy
def _returned_pairs_merged(x: fp.Real, y: fp.Real, c: fp.Real):
    u, v = _pair_either(x, y, c)
    with fp.REAL:
        s = u * 2 ** -v
    return s


@fp.fpy(ctx=fp.REAL)
def _nested_write_two_carries(xs, ys):
    # `l0`, written in a nested loop, reads `ys`; so does each carried value
    # below
    l0 = fp.empty(4)
    for r in range(4):
        for i in range(4):
            l0[i] = xs[i] * ys[r]
    a = [x * 0 for x in xs]
    for i in range(4):
        acc = fp.digits(1, -140, 2)
        for j in range(4):
            p = acc
            a[i] = ys[j] * 2
            t = a[i]
            e = fp.logb(t)
            with fp.MPFixedContext(e - 24, fp.RM.RTZ):
                r = fp.round(p)
            acc = t
    b = [x * 0 for x in xs]
    for i in range(4):
        acc2 = fp.digits(1, -140, 2)
        for j in range(4):
            p2 = acc2
            b[i] = ys[j] * 2
            t2 = b[i]
            e2 = fp.logb(t2)
            with fp.MPFixedContext(e2 - 24, fp.RM.RTZ):
                r2 = fp.round(p2)
            acc2 = t2
    return l0


@fp.fpy(ctx=fp.REAL)
def _round_at_constant(xs):
    # each element on its own grid: index 2's is not the generic element's
    with fp.MPFixedContext(-200, fp.RM.RTZ):
        r = fp.round(xs[2])
    return r + xs[0]


@fp.fpy(ctx=fp.REAL)
def _round_at_affine(xs):
    out = fp.empty(2)
    for k in range(2):
        with fp.MPFixedContext(-200, fp.RM.RTZ):
            out[k] = fp.round(xs[2 * k + 1])
    return out


@fp.fpy(ctx=fp.REAL)
def _round_in_builder(xs):
    out = fp.empty(4)
    for i in range(4):
        with fp.MPFixedContext(-200, fp.RM.RTZ):
            out[i] = fp.round(xs[i] * 2)
    return out[3] + out[0]


@fp.fpy(ctx=fp.REAL)
def _round_refused_index(xs):
    out = fp.empty(4)
    for i in range(4):
        for j in range(4):
            with fp.MPFixedContext(-200, fp.RM.RTZ):
                out[i] = fp.round(xs[j])
    return out


@fp.fpy(ctx=fp.REAL)
def _zero_arm(x):
    # the zero arm has no digits
    with fp.MPFixedContext(fp.logb(x) - 12, fp.RM.RTZ):
        r = fp.round(x)
    y = 0 if x == 0 else r
    return y + r


@fp.fpy(ctx=fp.REAL)
def _deep_truncation(x, y):
    # the position reaches far below `x`'s own grid
    with fp.MPFixedContext(fp.logb(y) - 40, fp.RM.RTZ):
        r = fp.round(x)
    return r


@fp.fpy(ctx=fp.FP64)
def _carries(x, y):
    # `a, b < 2`; at quantum 2, `a + b` and `abs(a)` carry a binade, as `ceil`
    # does and `trunc` does not
    a = x * fp.exp2(-15)
    b = y * fp.exp2(-15)
    with fp.MPFixedContext(0, fp.RM.RNE):
        z = a + b
        p = abs(a)
    return z + p + fp.ceil(a) + fp.trunc(a)


@fp.fpy(ctx=fp.REAL)
def _scale_named(x):
    # the factor bound to a name, as `HoistInvariant` leaves it
    k = fp.logb(x) - 10
    s = 2 ** -k
    with fp.MPFixedContext(-1, fp.RM.RTZ):
        r = fp.round(x * s)
    return r


@fp.fpy(ctx=fp.REAL)
def _zero_then_sum(x, z):
    # `r` is always zero, so `y` is exactly `z`
    with fp.MPFixedContext(fp.logb(x) + 5, fp.RM.RTZ):
        r = fp.round(x)
    y = r + z
    with fp.MPFixedContext(fp.logb(z) - 8, fp.RM.RTZ):
        w = fp.round(y)
    return w


@fp.fpy(ctx=fp.FP64)
def _ident(x: fp.Real) -> fp.Real:
    return x


@fp.fpy(ctx=fp.FP64)
def _guard_on_its_path(x):
    # `abs(x) < 1` only where `y` and `w` are assigned
    y = 0.0
    w = 0.0
    if x < 1:
        if x > -1:
            y = x
            w = _ident(x)
    return x + y + w


@fp.fpy(ctx=fp.REAL)
def _evens(xs):
    # a max over the evens places each even element
    n = len(xs)
    es = [fp.logb(xs[i]) for i in range(len(xs))]
    ev = max([es[i] for i in range(0, n, 2)])
    with fp.MPFixedContext(ev - 12, fp.RM.RTZ):
        ts = [fp.round(xs[i]) for i in range(0, n, 2)]
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def _evens_counted(xs):
    # `_evens` as counted loops, the index `0 + 2 * k` built in steps
    es = [fp.logb(xs[i]) for i in range(len(xs))]
    evs = fp.empty(4)
    for k in range(4):
        with fp.INTEGER:
            j = 2 * k
            i = 0 + j
        evs[k] = es[i]
    ev = max(evs)
    ts = fp.empty(4)
    for k in range(4):
        with fp.INTEGER:
            j = 2 * k
            i = 0 + j
        with fp.MPFixedContext(ev - 12, fp.RM.RTZ):
            ts[k] = fp.round(xs[i])
    return sum(ts)


@fp.fpy(ctx=fp.REAL)
def _finite_on_one_arm(x, z, c):
    # `round(y)` is finite on its arm only: off it, `y` may be infinite
    with fp.FP32:
        y = z * z
    t = 0.0
    if c > 0:
        with fp.MPFixedContext(-8):
            t = fp.round(y)
    p = max(-fp.logb(y), -200)
    with fp.MPFixedContext(p):
        r = fp.round(x)
    return r + t


@fp.fpy(ctx=fp.REAL)
def _never_finite(x):
    if x > 0:
        return fp.inf()
    return fp.nan()


@fp.fpy(ctx=fp.REAL)
def _round_never_finite(x):
    y = _never_finite(x)
    with fp.FP64:
        z = fp.round(y)
    return z


@fp.fpy
def _rounded_again(x: fp.Real, y: fp.Real):
    with fp.FP32:
        e = max(fp.logb(x), fp.logb(y))
    with fp.MPFixedContext(e - 8):
        a = fp.round(x)
        b = fp.round(y)
    with fp.MPFixedContext(e - 20):
        r = fp.round(a)
    with fp.REAL:
        t = fp.round(a + b)
    return (r, t)


SHAPES = {
    'paired-sums': (_paired_sums, _fp32s(2)),
    'carried': (_carried, [L4]),
    'reversed-write': (_reversed_write, [L4]),
    'product': (_product, [ListType(RealType(fp.FP32), 2), ListType(RealType(fp.FP16), 2)]),
    'outer-max': (_outer_max, [L4]),
    'affine': (_affine, [L4]),
    'covering': (_covering, [L4]),
    'nested-inner-index': (_nested_inner_index, [L4]),
    'carried-list': (_carried_list, [L4]),
    'branch': (_branch, [L4]),
    'inner-write-paired': (_inner_write_paired, [L4, L4]),
    'gather-counter': (_gather_counter, [L4]),
    'gather-counter-copied': (_gather_counter_copied, [L4]),
    'gather-one-index': (_gather_one_index, [L4]),
    'gather-inner': (_gather_inner, [L4]),
    'after-loop': (_after_loop, [L4]),
    'callee-in-loop': (_callee_in_loop, [L4]),
    'callee-skipped-later': (_callee_skipped_later, [ListType(RealType(fp.FP16), 4)]),
    'nested-cover': (_nested_cover, [L4]),
    'product-of-one': (_product_of_one, [L4]),
    'comp-in-loop': (_comp_in_loop, [L4]),
    'parts-paired': (_parts_paired, _fp32s(3)),
    'shared-part': (_shared_part, [L4]),
    'list-scalar-exit': (_list_scalar_exit, [L4]),
    'partial-then-cover': (_partial_then_cover, [L4]),
    'outer-rewrite': (_outer_rewrite, [L4, L4]),
    'outer-gather': (_outer_gather, [L4, L4]),
    'tuple-outer': (_tuple_outer, [L4, L4]),
    'read-then-cover': (_read_then_cover, [L4]),
    'unknown-prior': (_unknown_prior, [L4]),
    'partial-leak': (_partial_leak, [L4]),
    'zip-sibling': (_zip_sibling, [L4, L4]),
    'zip-copy': (_zip_copy, [L4, L4]),
    'zip-nested': (_zip_nested, [L4, L4]),
    'inner-partial': (_inner_partial, [L4, L4]),
    'logb-rounded': (_logb_rounded, _F32),
    'int-sub-rounded': (_int_sub_rounded, _F32),
    'sum-fixed-raz': (_sum_fixed_raz, [L4]),
    'sum-float-raz': (_sum_float_raz, _fp32s(8)),
    'sum-of-one-fixed': (_sum_of_one_fixed, _fp32s(1)),
    'bounded-fixed': (_bounded_fixed, _F32),
    'symbolic-float': (_symbolic_float, _fp32s(2)),
    'underflow-mul': (_underflow_mul, _F32),
    'underflow-round': (_underflow_round, _F32),
    'underflow-exp2': (_underflow_exp2, _F32),
    'unsigned-wrap': (_unsigned_wrap, _F32),
    'saturate': (_saturate, _F32),
    'all-of-or': (_all_of_or, [L4]),
    'all-of-empty': (_all_of_empty, [L4]),
    'return-in-loop': (_return_in_loop, [L4]),
    'returns-merged': (_returns_merged, [L4]),
    'alias-write': (_alias_write, [L4]),
    'alias-after-writes': (_alias_after_writes, [L4]),
    'callee-writes': (_callee_writes, [L4]),
    'callee-writes-one': (_callee_writes_one, [L4, L4]),
    'iterate-written': (_iterate_written, [L4]),
    'iterate-written-ahead': (_iterate_written_ahead, [L4]),
    'universal-across-iterations': (_universal_across_iterations, [L4, L4]),
    'arm-seed-leaks': (_arm_seed_leaks, [L4]),
    'dropped-inf-return': (_dropped_inf_return, [*_F32, *_F32]),
    'through-inf': (_through_inf, [*_F32, *_F32]),
    'read-after-cover': (_read_after_cover, [L4]),
    'inner-read-after-cover': (_inner_read_after_cover, [L4]),
    'double-cover': (_double_cover, [L4]),
    'cover-then-partial': (_cover_then_partial, [L4]),
    'literal-in-loop': (_literal_in_loop, [L4]),
    'zip-literal-in-loop': (_zip_literal_in_loop, [L4]),
    'phi-literal-in-loop': (_phi_literal_in_loop, [L4]),
    'zip-filled-in-loop': (_zip_filled_in_loop, [L4]),
    'covered-to-callee-rounded': (_covered_to_callee_rounded, [L4]),
    'nested-carry': (_nested_carry, [L4, L4]),
    'nested-const': (_nested_const, [L4, L4]),
    'nested-max': (_nested_max, [L4, L4]),
    'inferred-correspondence': (_inferred_correspondence, [L4]),
    'inferred-correspondence-arg': (_inferred_correspondence_arg, [L4]),
    'branch-list-value': (_branch_list_value, [L4, L4]),
    'ifexpr-list-value': (_ifexpr_list_value, [L4, L4]),
    'returned-list-merge': (_returned_list_merge, [L4]),
    'reassign-then-partial': (_reassign_then_partial, [L4, L4]),
    'zero-trip-exit': (_zero_trip_exit, [L4, L4]),
    'while-carried': (_while_carried, [L4]),
    'while-written': (_while_written, [L4]),
    'while-rounding': (_while_rounding, [L4]),
    'declared-float': (_declared_float, [L4]),
    'declared-fixed': (_declared_fixed, [*_F32, *_F32]),
    'declared-overflow': (_declared_overflow, [RealType(fp.FP16), RealType(fp.FP16)]),
    'call-format-bound': (_call_format_bound, [*_F32, *_F32]),
    'row-alias': (_row_alias, [_L2x4]),
    'row-iterated': (_row_iterated, [_L2x4]),
    'row-shared': (_row_shared, [L4]),
    'row-held': (_row_held, [_L2x4]),
    'row-iterated-written': (_row_iterated_written, [_L2x4]),
    'nested-list-store': (_nested_list_store, [_XS, RealType(fp.FP32), _XS]),
    'refused-row-store': (_refused_row_store, [_XS, _ROWS]),
    'row-store-in-loop': (_row_store_in_loop, [_XS, _ROWS, RealType(fp.FP32)]),
    'row-store-in-map': (_row_store_in_map, [_XS, _ROWS]),
    'deferred-list-abandoned': (_deferred_list_abandoned, [L4, _FP32]),
    'deferred-list-stored': (_deferred_list_stored, [L4, _FP32]),
    'aliased-row-stored': (_aliased_row_stored, [ListType(L4, 2), ListType(L4), _I, _I, _FP32]),
    'rows-replaced-in-map': (_rows_replaced_in_map, [ListType(L4, 2), L4, _FP32, _I]),
    'unknown-row-stored': (_unknown_row_stored, [ListType(ListType(_FP32)), ListType(_FP32), ListType(_FP32), _I]),
    'unknown-row-in-map': (_unknown_row_in_map, [ListType(ListType(_FP32), 2), ListType(_FP32), _FP32, _I]),
    'shared-spec': (_shared_spec, [_FP32]),
    'returned-alias': (_returned_alias, [L4]),
    'row-read': (_row_read, [L4]),
    'summary-pair': (_summary_pair, [L4, L4]),
    'built-then-chosen': (_built_then_chosen, [L4, L4]),
    'built-beside-another': (_built_beside_another, [L4, L4]),
    'written-zip-unpacked': (_written_zip_unpacked, [L4, L4]),
    'selections': (_selections, [*_F32, *_F32]),
    'int-max': (_int_max, [*_F32, *_F32]),
    'running-max': (_running_max, [L4]),
    'running-max-while': (_running_max_while, [L4]),
    'running-min': (_running_min, [L4]),
    'running-max-branch': (_running_max_branch, [L4]),
    'counter': (_counter, [L4]),
    'either-way': (_either_way, [L4]),
    'arm-inf-other': (_arm_inf_other, [*_F32, *_F32]),
    'arm-inf-same': (_arm_inf_same, [*_F32, *_F32]),
    'abs-arm': (_abs_arm, [*_F32, *_F32]),
    'abs-rounds': (_abs_rounds, [*_F32, *_F32]),
    'overflow-to-largest': (_overflow_to_largest, _F32),
    'pairs-through-alias': (_pairs_through_alias, _F32 * 4),
    'counter-maybe-empty': (_counter_maybe_empty, [ListType(_F32[0], 0), *_F32]),
    'abs-below': (_abs_below, _F32),
    'abs-at-least-tiny': (_abs_at_least_tiny, _F32),
    'finite-sources': (_finite_sources, [_FINITE, ListType(_FINITE, 4), *_F32]),
    'rescaled': (_rescaled, [RealType(fp.FP16)]),
    'destructured': (_destructured, [*_F32, *_F32]),
    'tuple-from-list': (_tuple_from_list, [*_F32, *_F32]),
    'iterated-pairs': (_iterated_pairs, [L4]),
    'returned-pair': (_returned_pair, [*_F32, *_F32]),
    'returned-pair-fst': (_returned_pair_fst, [*_F32, *_F32]),
    'rounded-again': (_rounded_again, [*_F32, *_F32]),
    'round-at-constant': (_round_at_constant, [L4]),
    'nested-write-two-carries': (_nested_write_two_carries, [L4, L4]),
    'round-at-affine': (_round_at_affine, [L4]),
    'round-in-builder': (_round_in_builder, [L4]),
    'round-refused-index': (_round_refused_index, [L4]),
    'pairs-at-index': (_pairs_at_index, [L4]),
    'returned-pairs-merged': (_returned_pairs_merged, [*_F32, *_F32, *_F32]),
    'zero-arm': (_zero_arm, _F32),
    'deep-truncation': (_deep_truncation, [RealType(fp.FP16), *_F32]),
    'carries': (_carries, [RealType(fp.FP16), RealType(fp.FP16)]),
    'scale-named': (_scale_named, [RealType(fp.FP16)]),
    'zero-then-sum': (_zero_then_sum, [*_F32, RealType(fp.FP16)]),
    'guard-on-its-path': (_guard_on_its_path, [RealType(fp.FP64)]),
    'evens': (_evens, _fp32s(8)),
    'evens-counted': (_evens_counted, _fp32s(8)),
    'finite-on-one-arm': (_finite_on_one_arm, _F32 * 3),
}

RUNS = {
    # a shape, and a run the adversarial inputs miss
    'return-in-loop': [[2.0 ** 100, 2.0 ** -10, 2.0 ** -10, 2.0 ** -10]],   # 101 digits at the rounding
    'returns-merged': [[2.0 ** -149, 1 + 2.0 ** -20, 1, 1]],                # 21 digits
    'finite-on-one-arm': [[2.0 ** -149, 2.0 ** 100, -1]],                  # the fact holds only on its arm
}


SEEDS = int(os.environ.get('DIGIT_BOUND_SEEDS', '16'))
"""How many generated programs of each kind the suite runs; more with
`DIGIT_BOUND_SEEDS`."""


# -- the bounds against runs ---------------------------------------------

@pytest.mark.parametrize('shape', list(SHAPES))
def test_a_shape_agrees_with_its_runs(shape: str) -> None:
    fn, arg_types = SHAPES[shape]
    assert check(fn, arg_types) == []


@pytest.mark.parametrize('name', list(RUNS))
def test_a_pinned_run_agrees(name: str) -> None:
    fn, arg_types = SHAPES[name]
    assert check(fn, arg_types, RUNS[name]) == []


@pytest.mark.parametrize('name', list(FIXTURES))
def test_a_fixture_agrees_with_its_runs(name: str) -> None:
    fx = FIXTURES[name]
    assert check(fx.fn, fx.arg_types, fx.runs, analyses=fx.analyses) == []


@pytest.mark.parametrize('seed', range(SEEDS))
def test_a_generated_program_agrees_with_its_runs(seed: int, tmp_path: Path) -> None:
    fn = load(generate(seed), tmp_path / f'gen{seed}.py')
    assert check(fn, [L4, L4]) == []


@pytest.mark.parametrize('seed', range(SEEDS))
def test_a_mixed_program_agrees_with_its_runs(seed: int, tmp_path: Path) -> None:
    fn = load(mixed(seed), tmp_path / f'mixed{seed}.py')
    assert check(fn, [L4, L4, ListType(L4, 2)]) == []


@pytest.mark.parametrize('seed', range(SEEDS))
def test_a_pairs_program_agrees_with_its_runs(seed: int, tmp_path: Path) -> None:
    fn = load(pairs(seed), tmp_path / f'pairs{seed}.py')
    r = RealType(fp.FP32)
    assert check(fn, [L4, ListType(r, None), r, r], pair_inputs(seed)) == []


# -- paths the defaults leave unreached -----------------------------------

_FOR_LOOPS = ('carried', 'gather-counter', 'iterate-written', 'running-max', 'return-in-loop', 'nested-carry')

_LOOP_RULE = [
    *(pytest.param(shape, 2, Interpreter.BUDGET, id=f'{shape}-past-the-unroll') for shape in (*_FOR_LOOPS, 'while-carried')),
    *(pytest.param(shape, Interpreter.UNROLL, 0, id=f'{shape}-past-the-budget') for shape in _FOR_LOOPS),
]


@pytest.mark.parametrize('shape, unroll, budget', _LOOP_RULE)
def test_the_loop_rule_agrees_with_its_runs(shape: str, unroll: int, budget: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loops taken by the loop rule from the start, or after one iteration
    unrolled."""
    monkeypatch.setattr(Interpreter, 'UNROLL', unroll)
    monkeypatch.setattr(Interpreter, 'BUDGET', budget)
    fn, arg_types = SHAPES[shape]
    assert check(fn, arg_types) == []


_CALLS = ('callee-in-loop', 'callee-writes', 'covered-to-callee-rounded', 'returned-pairs-merged', 'guard-on-its-path',
          'shared-spec')


@pytest.mark.parametrize('shape', _CALLS)
def test_a_call_analysed_apart_agrees_with_its_runs(shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Interpreter, 'WORK', -1)
    fn, arg_types = SHAPES[shape]
    assert check(fn, arg_types) == []


@pytest.mark.parametrize('shape', _CALLS)
def test_a_specialised_callee_agrees_with_its_runs(shape: str) -> None:
    """A copy of the callee Specialize makes, analyzed continuing its caller's
    system."""
    fn, arg_types = SHAPES[shape]
    mod = Module()
    mod.add(fn, ctx=fp.REAL, arg_types=arg_types)
    params: dict[str, DigitBoundParams] = {}
    out = Specialize.apply(mod, size_key=True, bound_params=params)
    callees: dict[str, DigitBounds] = {}
    for f in out.functions():
        if f.name in params:
            db = FormatInfer.analyze(f.ast, use_digit_bounds=True, digit_bound_params=params[f.name]).digit_bound
            assert db is not None
            callees[f.name] = db
    assert callees
    (entry,) = out.public()
    assert check(entry, arg_types, callees=callees) == []


@pytest.mark.parametrize('shape', ('carried', 'callee-in-loop', 'abs-arm', 'universal-across-iterations'))
def test_an_undecided_solver_only_loosens(shape: str) -> None:
    fn, arg_types = SHAPES[shape]
    with solver_factory(Undecided):
        assert check(fn, arg_types) == []


def test_a_failed_analysis_leaves_the_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise Unsupported('no rule')

    fn, arg_types = SHAPES['abs-arm']
    ast = monomorphize(fn, args=arg_types).ast
    with memo.disabled():
        plain = FormatInfer.analyze(ast)
        monkeypatch.setattr(Interpreter, 'run', fail)
        info = FormatInfer.analyze(ast, use_digit_bounds=True)
    assert info.digit_bound is not None and info.digit_bound.error == 'no rule'
    assert all(info.digit_bound.bounds(e) is None for e in info.by_expr)
    assert info.by_expr == plain.by_expr


# -- precision targets ---------------------------------------------------

def _round_precs(info: FormatAnalysis) -> list[int | float]:
    """The precision of every rounding's final format, callees' included."""
    out = [AbstractFormat.from_format(f).prec for e, f in info.by_expr.items() if isinstance(e, Round)]
    for sub in info.by_call.values():
        out += _round_precs(sub)
    return out


@pytest.mark.parametrize('name', list(REWRITES))
def test_a_rewrite_keeps_the_bound(name: str) -> None:
    """Ten binades below the largest product: ten digits."""
    ast = monomorphize(REWRITES[name], args=[L4, L4]).ast
    assert all(p <= 10 for p in _round_precs(FormatInfer.analyze(ast, use_digit_bounds=True)))


TARGETS = [
    # shape, expression, bound: what a straight-line equivalent reaches
    ('selections', 'max(a, b)', 'prec', 11),            # `a + b` in its place
    ('int-max', 'fp.round(y)', 'prec', 4),              # `d = i + 3 - i` in its place
    ('running-max', 'fp.round(x)', 'prec', 9),          # `max([logb(x) for x in xs])` in its place
    ('running-min', 'fp.round(m)', 'prec', 10),         # `min([logb(x) for x in xs])` in its place
    ('arm-inf-other', '(y * 1)', 'prec', 9),            # the arm making `d` infinite never rounds at `d - 30`
    ('arm-inf-same', '(y * 1)', 'prec', 11),            # the kept arm alone
    ('abs-arm', '(y + w)', 'prec', 27),                 # FP16 roundings of values at least 1: a `2 ** -10` grid
    ('abs-below', 'fp.round(x)', 'mag', -1),            # `abs(x) < 1`, which no format states
    ('rescaled', '((2 ** k) * q)', 'mag', 16),          # FP16's largest, carried once
    ('destructured', '(u + v)', 'prec', 10),            # `a + b` in its place
    ('tuple-from-list', '(u + v)', 'prec', 10),
    ('returned-pair', '(u + v)', 'prec', 10),
    ('returned-pair-fst', '(fp.fst(p) + fp.snd(p))', 'prec', 10),
    ('iterated-pairs', '(q * (2 ** -k))', 'prec', 9),   # `q * 2 ** -e` with `q` direct
    ('rounded-again', 'fp.round(a)', 'prec', 11),       # `a * 1` in its place
    ('rounded-again', 'fp.round((a + b))', 'prec', 10), # `a + b` under REAL
    ('outer-max', 'fp.round(t)', 'prec', 12),
    ('zero-arm', '(0 if x == 0 else r)', 'prec', 12),   # `r` alone
    ('zero-arm', '(y + r)', 'prec', 13),
    ('deep-truncation', 'fp.round(x)', 'exp', -24),     # FP16's grid, not the position's
    ('carries', '(x * fp.exp2(-15))', 'mag', 0),
    ('carries', '(a + b)', 'mag', 2),                   # 1.75 + 1.75 to 4
    ('carries', 'abs(a)', 'mag', 1),                    # 1.75 to 2
    ('carries', 'fp.ceil(a)', 'mag', 1),
    ('carries', 'fp.trunc(a)', 'mag', 0),
    ('scale-named', 'fp.round((x * s))', 'mag', 10),    # `x * 2 ** -k` below `2 ** 11`
    ('zero-then-sum', 'fp.round(y)', 'mag', 15),        # `z`'s range
    ('evens', 'fp.round(xs[i])', 'prec', 12),
    ('evens-counted', 'fp.round(xs[i])', 'prec', 12),
]


@pytest.mark.parametrize('name, text, field, limit', TARGETS, ids=[f'{n}:{t}' for n, t, _, _ in TARGETS])
def test_a_bound_meets_its_target(name: str, text: str, field: str, limit: int) -> None:
    """At most *limit* digits or binades; for `exp`, a grid no finer."""
    fn, arg_types = SHAPES[name]
    info = FormatInfer.analyze(monomorphize(fn, args=arg_types).ast, use_digit_bounds=True)
    assert info.digit_bound is not None
    found = [info.digit_bound.bounds(e) for e in info.by_expr if e.format() == text]
    assert found
    for b in found:
        assert b is not None
        assert b.exp >= limit if field == 'exp' else getattr(b, field) <= limit


def test_a_value_with_no_finite_case_keeps_its_infinities() -> None:
    ast = monomorphize(_round_never_finite, args=_F32).ast
    info = FormatInfer.analyze(ast, use_digit_bounds=True)
    (fmt,) = [v for e, v in info.by_expr.items() if e.format() == 'fp.round(y)']
    assert Special.POS_INF in fmt.values


def test_the_system_stays_the_program_s_size() -> None:
    """Copies of a list written in a nested loop do not compound."""
    fn, arg_types = SHAPES['nested-write-two-carries']
    with solver_factory(Z3Solver) as solvers:
        FormatInfer.analyze(monomorphize(fn, args=arg_types).ast, use_digit_bounds=True)
    assert sum(s.stats.variables for s in solvers) < 1000
