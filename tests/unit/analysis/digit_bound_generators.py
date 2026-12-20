"""
Generators of programs for :func:`.digit_bound_oracle.check`, each the source
of a module defining `f` (:func:`load` loads one):

- :func:`generate`: a few blocks drawn from the shapes the analysis covers;
- :func:`mixed`: an effect inside every control construct -- lists changed
  through aliases, in branches, in operands evaluated on some runs only, in
  loops, in helpers that return early, in statements with no rule -- then a
  rounding at a position computed from the lists as they are by then;
- :func:`pairs`: two values that could be taken for one another, and values a
  loop leaves that are first read elsewhere, run on :func:`pair_inputs`.
"""

import importlib.util
import random
import sys
from collections.abc import Callable
from pathlib import Path

import fpy2 as fp

from .digit_bound_oracle import Arg

_MIXED_HEADER = '''\
import fpy2 as fp
from fpy2.number import ExpContext, Float, MPBFloatContext, OverflowMode, RealFloat

SAT = MPBFloatContext(8, -10, RealFloat.from_int(5), fp.RM.RTZ, OverflowMode.SATURATE)
SUB = MPBFloatContext(8, -10, RealFloat.from_int(255), fp.RM.RNE, enable_inf=False, enable_nan=False,
                      inf_value=Float.from_int(255), nan_value=Float.from_int(1))
EXP = ExpContext(8, 0)


@fp.fpy(ctx=fp.REAL)
def zap(xs, k):
    xs[k] = 0
    return 1


@fp.fpy(ctx=fp.REAL)
def zapb(xs, k):
    xs[k] = 0
    return True


@fp.fpy(ctx=fp.REAL)
def pick(x, y):
    if abs(x) > 1:
        return x * 1024
    if y > 0:
        return y
    return x + y


@fp.fpy(ctx=fp.REAL)
def first_over(xs, t):
    for i in range(4):
        if xs[i] > t:
            return xs[i] * 4
    return t


@fp.fpy(ctx=fp.REAL)
def bump(xs, i, v):
    xs[i] = xs[i] + v
    return xs[i]


@fp.fpy(ctx=fp.REAL)
def f(xs, ys, zss):
'''


def mixed(seed: int) -> str:
    """`f(xs, ys, zss)`: two lists of four and a list of two such rows."""
    rng = random.Random(seed)
    lines: list[str] = []
    lists = ['xs', 'ys']
    nums = ['ys[1]', 'xs[2]']
    count = 0

    def name(base: str) -> str:
        nonlocal count
        count += 1
        return f'{base}{count}'

    def emit(*block: str) -> None:
        lines.extend('    ' + ln for ln in block)

    def num() -> str:
        return rng.choice([*nums, f'{rng.choice(lists)}[{rng.randrange(4)}]'])

    def cond() -> str:
        return rng.choice([f'{num()} > 1', f'{num()} < {num()}', f'abs({num()}) < 8',
                           f'fp.isfinite({num()})', f'{num()} == 0'])

    def alias() -> None:
        r = name('r')
        emit(f'{r} = {rng.choice(lists)} if {cond()} else {rng.choice(lists)}')
        lists.append(r)

    def shift_loop() -> None:
        # stores into a list it may be reading through another name
        dst, src, d = rng.choice(lists), rng.choice(lists), rng.choice([-1, 0, 1])
        lo, hi = {-1: (1, 4), 0: (0, 4), 1: (0, 3)}[d]
        body = f'{dst}[i] = {src}[i + {d}] * {rng.choice([2, 1, 3])}' if d else f'{dst}[i] = {src}[i] * 2 + {num()}'
        emit(f'for i in range({lo}, {hi}):', f'    {body}')

    def snapshot() -> None:
        a = name('a')
        emit(f'{a} = [{rng.choice(lists)}[i] for i in range({rng.randrange(1, 5)})]')
        nums.append(f'{a}[0]')

    def effect_in_ifexpr() -> None:
        t = name('t')
        emit(f'{t} = {rng.choice(["1", num()])} if {cond()} else zap({rng.choice(lists)}, {rng.randrange(4)})')
        nums.append(t)

    def effect_in_shortcut() -> None:
        emit(f'{name("b")} = {cond()} {rng.choice(["or", "and"])} zapb({rng.choice(lists)}, {rng.randrange(4)})')

    def effect_in_compare() -> None:
        emit(f'{name("b")} = 0 < {num()} < bump({rng.choice(lists)}, {rng.randrange(4)}, 1)')

    def early_return() -> None:
        t = name('t')
        emit(f'{t} = ' + rng.choice([f'pick({num()}, {num()})', f'first_over({rng.choice(lists)}, {num()})']))
        nums.append(t)

    def partial_bind() -> None:
        y = name('y')
        emit(f'{y} = {num()}', 'for i in range(4):', f'    if {rng.choice(lists)}[i] > 1:',
             f'        {y} = {rng.choice(lists)}[i]')
        nums.append(y)

    def carried() -> None:
        s = name('s')
        emit(f'{s} = {num()}', f'for i in range({rng.randrange(2, 5)}):', f'    {s} = {s} * 2 + {rng.choice(lists)}[i]')
        nums.append(s)

    def rebinding_while() -> None:
        k = name('k')
        emit(f'{k} = 0', f'while {cond()} and {k} < {rng.randrange(1, 3)}:', '    zss[0] = zss[1]',
             '    with fp.INTEGER:', f'        {k} = {k} + 1')

    def row_store() -> None:
        emit(rng.choice([f'zss[{rng.randrange(2)}][{rng.randrange(4)}] = {num()}',
                         f'zss[0][0] = {num()} * 0 + 1',
                         f'zss[1] = {rng.choice(["xs", "ys"])}']))
        nums.append(f'zss[{rng.randrange(2)}][{rng.randrange(4)}]')

    def row_loop() -> None:
        emit('for i in range(2):', f'    zss[i][{rng.randrange(4)}] = zss[1 - i][{rng.randrange(4)}] + {num()}')

    def counted_while() -> None:
        k, v = name('k'), name('v')
        emit(f'{k} = 0', f'{v} = {num()}', f'while {k} < {rng.randrange(1, 4)}:',
             f'    {v} = {v} + {rng.choice(lists)}[{k}]', '    with fp.INTEGER:', f'        {k} = {k} + 1')
        nums.append(v)

    def no_rule() -> None:
        t = name('t')
        emit(f'{t} = pick({num()}, {num()}) + fp.dim({rng.choice(lists)})')
        nums.append(t)

    def no_rule_branch() -> None:
        emit(f'if {cond()}:', f'    {rng.choice(lists)}[{rng.randrange(4)}] = fp.dim(xs) + {num()}')

    def rounding() -> None:
        t = name('t')
        ctx = rng.choice(['SAT', 'SUB', 'EXP', 'fp.FP32', 'fp.INTEGER', 'fp.MPFixedContext(-2, fp.RM.RTP)'])
        emit(f'with {ctx}:', f'    {t} = fp.round({num()} * {num()})')
        nums.append(t)

    def operation() -> None:
        t, a, b = name('t'), num(), num()
        emit(f'{t} = ' + rng.choice([
            f'fp.ceil({a} / {b})', f'fp.floor({a}) + fp.trunc({b})', f'fp.fmod({a}, {b})',
            f'fp.remainder({a}, {b})', f'fp.copysign({a}, {b})', f'fp.fdim({a}, {b})', f'max({a}, {b})',
            f'min({a}, {b}) * 2', f'fp.roundint({a}) - fp.nearbyint({b})', f'-abs({a}) + fp.hypot({a}, {b})',
        ]))
        nums.append(t)

    moves: list[Callable[[], None]] = [
        alias, shift_loop, snapshot, effect_in_ifexpr, effect_in_shortcut, effect_in_compare, early_return,
        partial_bind, carried, rebinding_while, row_store, row_loop, counted_while, no_rule, no_rule_branch,
        rounding, operation,
    ]
    for _ in range(rng.randrange(3, 8)):
        rng.choice(moves)()
    v = num()
    emit(f'es = [fp.logb(x) for x in {rng.choice(lists)}]', f'e = max(max(es), fp.logb({v}))',
         f'with fp.MPFixedContext(e - {rng.randrange(3, 12)}, {rng.choice(["fp.RM.RTZ", "fp.RM.RNE"])}):',
         f'    out = fp.round({rng.choice(lists)}[{rng.randrange(4)}] + {v})',
         f'return out + {num()}')
    return _MIXED_HEADER + '\n'.join(lines) + '\n'


_PAIRS_HEADER = '''\
import fpy2 as fp
from fpy2.number import FixedContext, Float, MPBFixedContext, MPFixedContext, OverflowMode, RealFloat

G = [3.0, 2.0, 0.5, 1.0]
SR = MPFixedContext(-4, fp.RM.RTZ, num_randbits=8)
I8 = FixedContext(True, 0, 8, fp.RM.RTZ, OverflowMode.WRAP)
NONPOS = MPBFixedContext(-1, RealFloat.from_int(0), fp.RM.RTZ, OverflowMode.SATURATE, neg_maxval=RealFloat.from_int(-8))
CI = MPFixedContext(-1, fp.RM.RTZ, inf_value=Float.from_int(2 ** 300))
CN = MPFixedContext(-1, fp.RM.RTZ, nan_value=Float.from_int(2 ** 300))


@fp.fpy(ctx=fp.REAL)
def inner(j, ys):
    t = 0.0
    for i in range(4):
        t = ys[i] * (i - j)
    return t


@fp.fpy(ctx=fp.REAL)
def f(xs, us, x, y):
'''


def pairs(seed: int) -> str:
    """`f(xs, us, x, y)`: a list of four, a list of any length, two numbers."""
    rng = random.Random(seed)
    lines: list[str] = []
    nums = ['x', 'y', 'xs[0]', 'xs[3]']
    count = 0

    def name(base: str) -> str:
        nonlocal count
        count += 1
        return f'{base}{count}'

    def emit(*block: str) -> None:
        lines.extend('    ' + ln for ln in block)

    def num() -> str:
        return rng.choice(nums)

    def cond() -> str:
        return rng.choice([f'{num()} > 0', f'{num()} == 0', f'{num()} < {num()}', f'abs({num()}) < 1'])

    def tested_and_used(a: str, b: str, t: str, against: str, scale: int) -> None:
        emit(f'if {a} == {against}:', f'    {t} = {b} * 2', 'else:', f'    {t} = {b} * {scale}')
        nums.extend([t, b])

    def twins() -> None:
        # two results of the same operands: one tested, the other used
        a, b, t = name('a'), name('b'), name('t')
        p, q = num(), num()
        one, other = rng.choice([
            (f'{p} + {q}', f'{p} - {q}'), (f'{p} + {q}', f'(-{p}) + {q}'), (f'fp.ceil({p})', f'fp.floor({p})'),
            (f'{p} + 0.625', f'{p} + 0.875'), (f'{p} * {q}', f'{p} * (-{q})'), (f'fp.trunc({p})', f'fp.roundint({p})'),
            (f'abs({p}) + {q}', f'{p} + {q}'), (f'fp.copysign({p}, {q}) + 1', f'{p} + 1'), (f'{p} - {q}', f'{q} - {p}'),
            (f'fp.floor({p})', f'fp.nearbyint({p})'), (f'{p} * 0.75', f'{p} * 0.625'),
        ])
        if rng.random() < 0.5:
            one, other = other, one
        emit(f'{a} = {one}', f'{b} = {other}')
        tested_and_used(a, b, t, rng.choice(['0', '1', num()]), 4)

    def rounded_twins() -> None:
        # the same, rounded: by sign, by mode, at a position
        a, b, t = name('a'), name('b'), name('t')
        p = num()
        rm = rng.choice(['RTP', 'RTN', 'RTZ', 'RNE'])
        match rng.choice(['sign', 'mode', 'position']):
            case 'sign':
                emit(f'with fp.MPFixedContext(-1, fp.RM.{rm}):', f'    {a} = fp.round({p})', f'    {b} = fp.round(-{p})')
            case 'mode':
                emit('with fp.MPFixedContext(-1, fp.RM.RTP):', f'    {a} = fp.round({p})',
                     'with fp.MPFixedContext(-1, fp.RM.RTN):', f'    {b} = fp.round({p})')
            case 'position':
                e = name('e')
                emit(f'{e} = fp.logb({p} + {num()})', f'with fp.MPFixedContext({e} - 3, fp.RM.{rm}):',
                     f'    {a} = fp.round({p} - {num()})', f'    {b} = fp.round({p} + 1)')
            case _:
                raise RuntimeError('unreachable')
        tested_and_used(a, b, t, '0', 1)

    def loop_name_in_branch() -> None:
        # a name a loop of unknown length may set, read first inside a branch
        t, u, r = name('t'), name('u'), name('r')
        emit(f'{t} = {rng.choice(["3.0", num()])}', 'for v in us:',
             f'    {t} = {rng.choice(["4.0", "v * 2", f"{num()} + 1"])}',
             f'if {cond()}:', f'    {name("m")} = {rng.choice(["us[0]", "max(us)"])}', f'    {u} = {t}',
             'else:', f'    {u} = 1.0', f'{r} = {t} * {num()}')
        nums.extend([r, u])

    def unknown_list_store() -> None:
        # a list nothing is known of, read and then stored into under a condition
        k, b, z, w = name('k'), name('b'), name('z'), name('w')
        i, j = rng.randrange(4), rng.randrange(4)
        aliased = rng.random() < 0.5
        if aliased:
            emit(f'xs[{j}] = {rng.choice(["3.0", num()])}', 'ys = xs')
        emit(f'{k} = 0', f'while {k} < {rng.choice(["y", "x"])}:', '    xs = [xs[1], xs[0], xs[2], xs[3]]',
             f'    {k} = {k} + 1', f'{b} = {cond()}', f'{z} = xs[{i}] if {b} else {num()}')
        emit(*([f'if {b}:', f'    xs[{j}] = 1024.0'] if rng.random() < 0.6 else [f'xs[{j}] = 1024.0']))
        emit(f'{w} = {"ys" if aliased else "xs"}[{j}] * 1')
        nums.extend([w, z])

    def integer_then_real() -> None:
        e, t = name('e'), name('t')
        emit(f'{e} = fp.logb({num()})', f'{t} = 0.0', f'for i in range({rng.randrange(2, 4)}):',
             f'    {t} = {e} * 3 + {t}', f'    {e} = {rng.choice(["0.5", num()])}')
        nums.append(t)

    def host_read() -> None:
        t = name('t')
        emit(f'{t} = G[{rng.randrange(4)}] * {num()}')
        nums.append(t)

    def repeated() -> None:
        # a rounding that need not give the same result twice
        a, b, t = name('a'), name('b'), name('t')
        p = num()
        if rng.random() < 0.6:
            emit('with SR:', f'    {a} = fp.round({p})', 'with SR:', f'    {b} = fp.round({p})')
        else:
            emit('with fp.MPFixedContext(-1, fp.RM.RTP):', f'    {a} = fp.nearbyint({p})',
                 'with fp.MPFixedContext(-1, fp.RM.RTN):', f'    {b} = fp.nearbyint({p})')
        tested_and_used(a, b, t, '0', 4)

    def called_loops() -> None:
        # an element that calls a function with a loop of its own
        z = name('z')
        if rng.random() < 0.5:
            emit(f'{z} = [inner(j, xs) for j in range(4)]')
        else:
            emit(f'{z} = [0.0, 0.0, 0.0, 0.0]', 'for j in range(4):', f'    {z}[j] = inner(j, xs) + {num()}')
        nums.append(f'{z}[{rng.randrange(4)}]')

    def nested_unknown() -> None:
        t = name('t')
        emit(f'{t} = {rng.choice(["0.5", num()])}', f'for i in range({rng.randrange(2, 5)}):', '    for v in us:',
             f'        {t} = v * 2 + {rng.choice(["0", "xs[i]"])}')
        nums.append(t)

    def signed_into_format() -> None:
        # an operand of known sign into a format that wraps, or has one sign
        y, r = name('y'), name('r')
        emit(f'{y} = {rng.choice(["abs", "-abs"])}({num()}){rng.choice(["", " * 64", " + 100"])}',
             f'with {rng.choice(["I8", "I8", "NONPOS"])}:', f'    {r} = fp.round({y})')
        nums.append(r)

    def reduced_with_substitutes() -> None:
        r = name('r')
        reduction = rng.choice(['sum(xs)', 'max(xs)', 'min(xs)', 'sum(xs) + xs[0]'])
        emit(f'with {rng.choice(["CI", "CN"])}:', f'    {r} = {reduction}')
        nums.append(r)

    moves: list[Callable[[], None]] = [
        repeated, called_loops, nested_unknown, signed_into_format, reduced_with_substitutes, twins, twins,
        rounded_twins, loop_name_in_branch, unknown_list_store, integer_then_real, host_read,
    ]
    for _ in range(rng.randrange(2, 5)):
        rng.choice(moves)()
    emit(f'return {num()} + {num()}')
    return _PAIRS_HEADER + '\n'.join(lines) + '\n'


def pair_inputs(seed: int, runs: int = 14) -> list[list[Arg]]:
    """Inputs for :func:`pairs`: on a grid of eighths, so sums cancel and
    tests on zero go both ways; infinities only in `xs`, since a loop counts
    up to `x` or `y`."""
    rng = random.Random(seed * 7919 + 1)
    grid: list[float] = [k / 8 for k in range(-24, 25)]
    grid += [0.0, 0.0, 1.0, -1.0, 128.0, 129.0, -200.0, 2.0 ** -12 - 1, 2.0 ** -20, 2.0 ** -6]
    with_inf = grid + [float('inf'), float('-inf')] * 3
    return [[[rng.choice(with_inf) for _ in range(4)], [rng.choice(grid) for _ in range(rng.randrange(0, 4))],
             rng.choice(grid), rng.choice(grid)] for _ in range(runs)]


_ELT = ('{}', '{} * 2', '{} * 1024', '2 ** (-fp.logb({}))')
"""What an element becomes."""

_CTXS = ('fp.REAL', 'fp.REAL', 'fp.FP32', 'fp.FP16', 'fp.MPFixedContext(-40, fp.RM.RNE)')
"""What `f` is declared under."""

_HEADER = '''\
import fpy2 as fp


@fp.fpy(ctx=fp.REAL)
def _g(zs, y):
    e0 = fp.logb(zs[0])
    with fp.MPFixedContext(e0 - 10, fp.RM.RTZ):
        r = fp.round(y * 2)
    return r


@fp.fpy(ctx={ctx})
def f(xs, ys):
'''

KINDS = (
    'map', 'zip', 'product-read', 'cover', 'reverse', 'inner-cover-past', 'outer-repeat',
    'carried', 'rounded-cover', 'inner-rounding', 'aggregate', 'part-max', 'gather',
    'scalar-add', 'call', 'while-carried', 'while-written', 'while-rounding', 'with-map',
    'with-sum', 'nested', 'nested-store', 'inner-cover-read', 'row-alias', 'row-iterated',
    'row-shared', 'partial-in-loop', 'diagonal-outer', 'diagonal-part', 'carried-sum',
)
"""The blocks :func:`generate` draws from."""

def generate(seed: int) -> str:
    """The source of a module defining `f(xs, ys)`, two lists of four, under a
    drawn context: a few blocks drawn from :data:`KINDS`."""
    rng = random.Random(seed)
    ctx = rng.choice(_CTXS)
    lists, scalars, lines = ['xs', 'ys'], [], []

    def name(base: str) -> str:
        return f'{base}{len(lines)}'

    def elt(x: str) -> str:
        return rng.choice(_ELT).format(x)

    def emit(*block: str) -> None:
        lines.extend('    ' + ln for b in block for ln in b.split('\n'))

    for _ in range(rng.randint(2, 4)):
        a, b = rng.choice(lists), rng.choice(lists)
        k = rng.choice((4, 10, 24))
        out = name('l')
        match rng.choice(KINDS):
            case 'map':
                emit(f'{out} = [{elt("x")} for x in {a}]')
            case 'zip':
                emit(f'{out} = [x * y for x, y in zip({a}, {b})]')
            case 'product-read':
                out, zs = name('s'), name('zs')
                emit(f'{zs} = [x * y for x in {a} for y in {b}]', f'{out} = {zs}[{rng.randrange(16)}]')
            case 'cover':
                emit(f'{out} = fp.empty(4)', 'for i in range(4):',
                     f'    {out}[i] = {a}[i] {rng.choice("+-*")} {b}[i]')
            case 'reverse':
                emit(f'{out} = fp.empty(4)', 'for i in range(4):', '    with fp.INTEGER:',
                     '        k = 3 - i', f'    {out}[k] = {elt(f"{a}[i]")}')
            case 'inner-cover-past':
                # read past the inner loop that wrote it
                t = name('t')
                emit(f'{out} = fp.empty(4)', 'for i in range(4):', '    for j in range(4):',
                     f'        {out}[i] = {a}[j] * {b}[i]', f'    {t} = {out}[i]', f'    e = fp.logb({t})',
                     f'    with fp.MPFixedContext(e - {k}, fp.RM.RTZ):', f'        w = fp.round({a}[i])')
            case 'outer-repeat':
                emit(f'{out} = fp.empty(4)', 'for r in range(4):', '    for i in range(4):',
                     f'        {out}[i] = {a}[i] * {b}[r]')
            case 'carried':
                acc = name('acc')
                emit(f'{acc} = {a}[0]', f'{out} = fp.empty(4)', 'for i in range(4):',
                     f'    prev = {acc}', f'    y = {elt(f"{a}[i]")}', '    e = fp.logb(y)',
                     f'    with fp.MPFixedContext(e - {k}, fp.RM.RTZ):',
                     f'        {out}[i] = fp.round(prev)', f'    {acc} = y')
                scalars.append(acc)
            case 'rounded-cover':
                emit(f'{out} = fp.empty(4)', 'for i in range(4):', f'    e = fp.logb({a}[i])',
                     f'    with fp.MPFixedContext(e - {k}, fp.RM.RTZ):',
                     f'        {out}[i] = fp.round({b}[i])')
            case 'inner-rounding':
                emit(f'{out} = fp.empty(4)', 'for j in range(4):', f'    e = fp.logb({a}[j])',
                     f'    w = {a}[j]', '    for i in range(4):',
                     f'        with fp.MPFixedContext(e - {k}, fp.RM.RTZ):',
                     f'            w = fp.round({b}[i])', f'    {out}[j] = w')
            case 'aggregate':
                out = name('s')
                agg = rng.choice(('max', 'min', 'sum'))
                emit(f'{out} = {agg}({a})', f'{name("e")} = max([fp.logb(x) for x in {a}])')
            case 'part-max':
                out = name('s')
                emit(f'{out} = max([{a}[t] for t in range(1, 3)])')
            case 'gather':
                out, g = name('s'), name('g')
                emit(f'{g} = fp.empty(3)', 'k = 0', 'for t in range(1, 4):',
                     f'    {g}[k] = {elt(f"{a}[t]")}', '    with fp.INTEGER:', '        k = k + 1',
                     f'{out} = max({g})')
            case 'scalar-add' if scalars:
                emit(f'{out} = fp.empty(4)', 'for i in range(4):',
                     f'    {out}[i] = {a}[i] + {rng.choice(scalars)}')
            case 'while-carried':
                out = name('s')
                emit(f'{out} = {a}[0]', 'k = 0', 'while k < 3:', f'    {out} = {elt(out)}',
                     '    with fp.INTEGER:', '        k = k + 1')
            case 'while-written':
                emit(f'{out} = [x for x in {a}]', 'k = 0', 'while k < 4:',
                     f'    {out}[k] = {elt(f"{b}[k]")}', '    with fp.INTEGER:', '        k = k + 1')
            case 'while-rounding':
                out, t = name('s'), name('t')
                emit(f'{t} = {a}[0]', f'{out} = {a}[0]', 'k = 0', 'while k < 4:', f'    e = fp.logb({b}[k])',
                     f'    with fp.MPFixedContext(e - {k}, fp.RM.RTZ):', f'        {out} = fp.round({t})',
                     f'    {t} = {b}[k]', '    with fp.INTEGER:', '        k = k + 1')
            case 'with-map':
                inner = rng.choice(('fp.FP32', 'fp.FP16', f'fp.MPFixedContext(-{k}, fp.RM.RTZ)'))
                emit(f'with {inner}:', f'    {out} = [{elt("x")} for x in {a}]')
            case 'with-sum':
                out = name('s')
                emit(f'with {rng.choice(("fp.FP32", "fp.FP16"))}:', f'    {out} = sum({a})')
            case 'nested':
                # rows built fresh, read through the outer list and a row
                xss, row = name('xss'), name('row')
                emit(f'{xss} = [[{elt("x")} for x in {a}], [{elt("y")} for y in {b}]]',
                     f'{row} = {xss}[{rng.randrange(2)}]',
                     f'{out} = [{row}[i] + {xss}[1][i] for i in range(4)]')
            case 'nested-store':
                xss = name('xss')
                emit(f'{xss} = [[x for x in {a}], [y for y in {b}]]', 'for i in range(4):',
                     f'    {xss}[0][i] = {elt(f"{b}[i]")}', f'{out} = [x for x in {xss}[0]]')
            case 'inner-cover-read':
                acc, t = name('acc'), name('t')
                emit(f'{out} = [x * 0 for x in {a}]', 'for i in range(4):', f'    {acc} = fp.digits(1, -140, 2)',
                     '    for j in range(4):', f'        p = {acc}', f'        {out}[i] = {elt(f"{b}[j]")}',
                     f'        {t} = {out}[i]', f'        e = fp.logb({t})',
                     f'        with fp.MPFixedContext(e - {k}, fp.RM.RTZ):', '            r = fp.round(p)',
                     f'        {acc} = {t}')
            case 'row-alias':
                xss, row = name('xss'), name('row')
                emit(f'{xss} = [[x for x in {a}], [y for y in {b}]]', f'{row} = {xss}[0]',
                     f'{row}[{rng.randrange(4)}] = {elt(f"{b}[0]")}', f'{out} = [x for x in {xss}[0]]')
            case 'row-iterated':
                xss, row = name('xss'), name('row')
                emit(f'{xss} = [[x for x in {a}], [y for y in {b}]]', f'for {row} in {xss}:',
                     f'    {row}[1] = {elt(f"{row}[0]")}', f'{out} = [x for x in {xss}[0]]')
            case 'row-shared':
                c, xss = name('c'), name('xss')
                emit(f'{c} = [x for x in {a}]', f'{xss} = [{c}, {c}]',
                     f'{c}[1] = {elt(f"{b}[0]")}', f'{out} = [x for x in {xss}[1]]')
            case 'partial-in-loop':
                v = name('v')
                emit(f'{out} = [{elt("x")} for x in {a}]', 'for t in range(4):',
                     f'    {v} = {out}[{rng.randrange(1, 4)}]', f'    {out}[0] = {elt(f"{b}[t]")}')
            case 'diagonal-outer':
                emit(f'{out} = [x for x in {a}]', 'for r in range(2):', '    for i in range(4):',
                     f'        {out}[i] = {elt(f"{out}[i]")}')
            case 'diagonal-part':
                emit(f'{out} = [x for x in {a}]', f'for i in range({rng.randrange(1, 4)}):',
                     f'    {out}[i] = {elt(f"{out}[i]")}')
            case 'carried-sum':
                c, t = name('c'), name('t')
                emit(f'{c} = [x for x in {a}]', f'{t} = {a}[0]', 'for r in range(3):',
                     f'    {t} = sum({c})', f'    {c} = [{elt("x")} for x in {c}]', f'{out} = {c}')
            case 'call' | 'scalar-add':
                # a scalar add with no scalar yet is a call
                emit(f'{out} = fp.empty(4)', 'for i in range(4):',
                     f'    {out}[i] = _g({a}, {a}[i]) + {a}[i]')
            case kind:
                raise RuntimeError(f'unreachable: {kind}')
        (scalars if out.startswith('s') else lists).append(out)
    emit(f'return {lists[-1]}')
    return _HEADER.format(ctx=ctx) + '\n'.join(lines) + '\n'


def load(source: str, path: Path) -> fp.Function:
    """`f` of the module *source*, written to *path*: the decorator reads a
    function's source from its file."""
    path.write_text(source)
    name = f'_digit_bound_gen_{abs(hash(path))}'
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.f
