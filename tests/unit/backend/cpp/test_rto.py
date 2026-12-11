"""
The round-to-odd code :func:`emit_rto` emits inline, against the oracle
(:func:`tests.unit.analysis.eft_oracle.eft_round`), bit for bit.

Lean proves the algorithm; the oracle runs it with Lean's final step.  This
checks what neither covers: that the C++ is that algorithm, that its bit
manipulation is the final step, and that the compiler leaves its nearest-even
operations alone -- so it runs again under ``-ffp-contract=fast``.

Cases are the ones a lowering would emit: finite operands `eft_ok` admits, at
the native formats' limits and at random, and the non-finite, zero-divisor and
non-positive-root operands every lowering sends to the nearest-even operation.
"""

import random
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

from fpy2.analysis.format_infer import EftOp, eft_ok
from fpy2.backend.cpp import CppCompiler
from fpy2.backend.cpp.rto import emit_rto
from fpy2.backend.cpp.types import CppScalar
from fpy2.number import RM, Float, IEEEContext
from tests.unit.analysis.eft_oracle import eft_round, tight_format

_CXX = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')

_BUILDS = {
    'plain': ['-std=c++11', '-O2', '-Wall', '-Wextra', '-Werror'],
    # `-march=native` gives it FMA instructions to contract into, where the host has them
    'contract': ['-std=c++11', '-O2', '-Wall', '-Wextra', '-Werror', '-march=native',
                 '-ffp-contract=fast'],
}

_ARITY = {
    EftOp.ADD: 2, EftOp.SUB: 2, EftOp.MUL: 2, EftOp.DIV: 2,
    EftOp.SQRT: 1, EftOp.FMA: 3, EftOp.ADD3: 3,
}

class _Writer:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.depth = 1

    def add_line(self, line: str = '') -> None:
        self.lines.append('    ' * self.depth + line)

    def indent(self) -> None:
        self.depth += 1

    def dedent(self) -> None:
        self.depth -= 1


def _function(op: EftOp, ty: CppScalar) -> str:
    """``rto_<op>_<ty>``, whose body is the inline code for *op*."""
    params = [f'x{i}' for i in range(_ARITY[op])]
    w = _Writer()
    names = (f'_t{i}' for i in range(1_000_000))
    r = emit_rto(op, ty, params, w, lambda: next(names))
    t = ty.format()
    sig = ', '.join(f'{t} {p}' for p in params)
    return '\n'.join([f'{t} rto_{op.value}_{t}({sig}) {{', *w.lines, f'    return {r};', '}'])


def _dispatch(ty: str) -> str:
    calls = []
    for op, k in _ARITY.items():
        args = ', '.join(f'x[{i}]' for i in range(k))
        calls.append(f'if (!std::strcmp(op, "{op.value}")) return rto_{op.value}_{ty}({args});')
    return (f'static {ty} dispatch_{ty}(const char *op, const {ty} *x) {{\n    '
            + '\n    '.join(calls) + '\n    std::abort();\n}')


_DRIVER = r'''
#include <cstdio>
#include <cstdlib>
template <typename T, typename U, typename F>
static void run(F f, const char *op, int n, const unsigned long long *b) {
    T x[3];
    for (int i = 0; i < n; ++i) { U u = static_cast<U>(b[i]); std::memcpy(&x[i], &u, sizeof(T)); }
    const T r = f(op, x);
    U u; std::memcpy(&u, &r, sizeof(T));
    std::printf("%llx\n", static_cast<unsigned long long>(u));
}
int main() {
    char op[16]; int w, n;
    while (std::scanf("%15s %d %d", op, &w, &n) == 3) {
        unsigned long long b[3] = { 0, 0, 0 };
        for (int i = 0; i < n; ++i) if (std::scanf("%llx", &b[i]) != 1) return 1;
        if (w == 32) run<float, uint32_t>(dispatch_float, op, n, b);
        else run<double, uint64_t>(dispatch_double, op, n, b);
    }
    return 0;
}
'''


@pytest.fixture(scope='module')
def drivers():
    if _CXX is None:
        pytest.skip('no C++ compiler')
    cc = CppCompiler()
    fns = [_function(op, ty) for ty in (CppScalar.F32, CppScalar.F64) for op in _ARITY]
    src = '\n'.join([cc.prelude(), *fns, _dispatch('float'), _dispatch('double'), _DRIVER])
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / 'd.cpp'
        cpp.write_text(src)
        exes = {}
        for name, flags in _BUILDS.items():
            exe = Path(td) / name
            build = subprocess.run([_CXX, *flags, '-o', str(exe), str(cpp)],
                                   capture_output=True, text=True)
            assert build.returncode == 0, build.stderr[-3000:]
            exes[name] = exe
        yield exes


_F32 = IEEEContext(8, 32, RM.RTO)
_F64 = IEEEContext(11, 64, RM.RTO)


def _edges(ctx: IEEEContext) -> list[Float]:
    """Values at the format's limits, both signs."""
    one = Float.from_int(1)
    tiny = ctx.minval()
    norm = ctx.min_normal()
    mx = ctx.maxval()
    vs = [
        tiny, ctx.next_up(tiny), ctx.max_subnormal(), norm, ctx.next_up(norm),
        one, ctx.next_up(one), ctx.next_down(one), ctx.next_down(Float.from_int(2)),
        Float.from_int(3), ctx.round(Fraction(1, 3)), ctx.round(Fraction(2, 3)),
        mx, ctx.next_down(mx), ctx.round(mx.as_rational() / 2), ctx.round(mx.as_rational() / 3),
        Float.from_rational(Fraction(2) ** (ctx.emax // 2)),
        Float.from_rational(Fraction(2) ** (ctx.emin // 2)),
    ]
    return [Float()] + vs + [-v for v in vs]


def _specials() -> list[Float]:
    return [Float.inf(), Float.inf(s=True), Float.nan(), Float(), Float(s=True), Float.from_int(-1)]


def _random(ctx: IEEEContext, rng: random.Random, n: int) -> list[Float]:
    """Values with random digits, spread over the exponent range."""
    p = ctx.pmax
    out = []
    for _ in range(n):
        e = rng.randint(ctx.emin, ctx.emax)
        c = rng.randint(1 << (p - 1), (1 << p) - 1)
        out.append(ctx.round(Fraction(c * rng.choice((1, -1))) * Fraction(2) ** (e - p + 1)))
    return out


def _spread(ctx: IEEEContext, rng: random.Random, n: int, k: int) -> list[tuple[Float, ...]]:
    """*n* tuples of *k* values, each up to two significands' width below the
    first: the sums overlap partially, so the three-way sum's second pass sees
    both its errors nonzero (about half the time at FP64, never when the
    exponents cluster)."""
    p = ctx.pmax
    out = []
    for _ in range(n):
        base = rng.randint(ctx.emin + 3 * p, ctx.emax - p)
        xs = []
        for i in range(k):
            e = base - (rng.randint(1, 2 * p) if i else 0)
            c = rng.randint(1 << (p - 1), (1 << p) - 1)
            xs.append(ctx.round(Fraction(c * rng.choice((1, -1))) * Fraction(2) ** (e - p + 1)))
        out.append(tuple(xs))
    return out


def _cases(op: EftOp, ctx: IEEEContext) -> list[tuple[Float, ...]]:
    k = _ARITY[op]
    cands: list[tuple[Float, ...]]
    rng = random.Random(hash((op.value, ctx.nbits)) & 0xffff)
    pool = _edges(ctx)
    if k == 1:
        cands = [(x,) for x in pool + _random(ctx, rng, 400)]
    elif k == 2:
        cands = [(x, y) for x in pool for y in pool]
        rs = _random(ctx, rng, 2000)
        cands += list(zip(rs[::2], rs[1::2]))
        cands += _spread(ctx, rng, 1000, 2)
    else:
        cands = [tuple(rng.choice(pool) for _ in range(3)) for _ in range(2000)]
        rs = _random(ctx, rng, 3000)
        cands += list(zip(rs[::3], rs[1::3], rs[2::3]))
        cands += _spread(ctx, rng, 2000, 3)
    admitted = [xs for xs in cands if eft_ok(op, ctx, *(tight_format(x) for x in xs))]
    sp = _specials()
    fallback = [tuple(rng.choice(sp + pool) for _ in range(k)) for _ in range(200)]
    fallback = [xs for xs in fallback if not all(x.is_finite() for x in xs)
                or (op is EftOp.DIV and xs[1].is_zero())
                or (op is EftOp.SQRT and xs[0] <= 0)]
    return admitted + fallback


def _same(a: Float, b: Float) -> bool:
    if a.isnan or b.isnan:
        return a.isnan and b.isnan
    return a == b and (not a.is_zero() or a.s == b.s)


@pytest.mark.parametrize('build', list(_BUILDS))
@pytest.mark.parametrize('ctx', [_F32, _F64], ids=['fp32', 'fp64'])
@pytest.mark.parametrize('op', list(EftOp), ids=lambda op: op.name)
def test_inline_matches_oracle(drivers, op: EftOp, ctx: IEEEContext, build: str):
    cases = _cases(op, ctx)
    assert len(cases) > 100
    stdin = '\n'.join(
        f'{op.value} {ctx.nbits} {len(xs)} ' + ' '.join(f'{ctx.encode(x):x}' for x in xs)
        for xs in cases
    )
    run = subprocess.run([str(drivers[build])], input=stdin, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    got = [ctx.decode(int(h, 16)) for h in run.stdout.split()]
    assert len(got) == len(cases)
    want = [eft_round(op, ctx, *xs) for xs in cases]
    bad = [(xs, g, w) for xs, g, w in zip(cases, got, want) if not _same(g, w)]
    assert not bad, f'{len(bad)} of {len(cases)} differ; first: {bad[:3]}'
