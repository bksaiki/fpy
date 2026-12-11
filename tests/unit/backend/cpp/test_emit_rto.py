"""
Arithmetic under a native round-to-odd context: emitted inline where `eft_ok`
admits the operands' formats, refused otherwise.

Compiled programs run against the interpreter, bit for bit; the inline code
itself is checked against the oracle in `test_rto`.
"""

import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

import fpy2 as fp
from fpy2.backend.cpp import CppCompiler
from fpy2.backend.cpp import unfold_round
from fpy2.backend.cpp.compiler import CppCompileError
from fpy2.backend.unfold_round import UnfoldKind
from fpy2.number import RM, Float, IEEEContext
from fpy2.strategies import monomorphize
from fpy2.types import RealType

from .test_rto import _edges, _random

_CXX = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')

RTO64 = IEEEContext(11, 64, RM.RTO)
RTO32 = IEEEContext(8, 32, RM.RTO)


@fp.fpy
def add64(x: fp.Real, y: fp.Real) -> fp.Real:
    with fp.IEEEContext(11, 64, fp.RM.RTO):
        t = x + y
    return t


@fp.fpy
def sub64(x: fp.Real, y: fp.Real) -> fp.Real:
    with fp.IEEEContext(11, 64, fp.RM.RTO):
        t = x - y
    return t


@fp.fpy
def mul64(x: fp.Real, y: fp.Real) -> fp.Real:
    # `x * y` is exact in FP64; times `x` again it is not
    with fp.IEEEContext(11, 64, fp.RM.RTO):
        t = x * y * x
    return t


@fp.fpy
def div64(x: fp.Real, y: fp.Real) -> fp.Real:
    with fp.IEEEContext(11, 64, fp.RM.RTO):
        t = x / y
    return t


@fp.fpy
def sqrt64(x: fp.Real) -> fp.Real:
    with fp.IEEEContext(11, 64, fp.RM.RTO):
        t = fp.sqrt(x)
    return t


@fp.fpy
def fma64(x: fp.Real, y: fp.Real, z: fp.Real) -> fp.Real:
    with fp.IEEEContext(11, 64, fp.RM.RTO):
        t = fp.fma(x, y, z)
    return t


@fp.fpy
def div32(x: fp.Real, y: fp.Real) -> fp.Real:
    with fp.IEEEContext(8, 32, fp.RM.RTO):
        t = x / y
    return t


@fp.fpy
def fma32(x: fp.Real, y: fp.Real, z: fp.Real) -> fp.Real:
    with fp.IEEEContext(8, 32, fp.RM.RTO):
        t = fp.fma(x, y, z)
    return t


@fp.fpy
def inside_rtp(x: fp.Real, y: fp.Real) -> fp.Real:
    with fp.IEEEContext(11, 64, fp.RM.RTP):
        a = x + y
        with fp.IEEEContext(11, 64, fp.RM.RTO):
            t = x + y
        # `t` and `a` are adjacent, so this is exact and shows `t`'s last bit
        u = t - a
    return u


_CTYPE = {32: ('float', 'uint32_t'), 64: ('double', 'uint64_t')}


def _run(f: fp.Function, src: IEEEContext, out: IEEEContext, arity: int, xss: list[tuple[Float, ...]]) -> None:
    """Compile *f* for *src* operands, run it on *xss*, and diff against the
    interpreter."""
    if _CXX is None:
        pytest.skip('no C++ compiler')
    cc = CppCompiler()
    body = cc.compile(f, arg_types=[RealType(src)] * arity)
    name = f.name
    ret_ty, ret_u = _CTYPE[out.nbits]
    args = ', '.join(f'a[{i}]' for i in range(arity))
    driver = f'''
#include <cstdio>
int main() {{
    unsigned long long b;
    float a[3];
    for (;;) {{
        for (int i = 0; i < {arity}; ++i) {{
            if (std::scanf("%llx", &b) != 1) return 0;
            uint32_t u = static_cast<uint32_t>(b);
            std::memcpy(&a[i], &u, sizeof(float));
        }}
        const {ret_ty} r = {name}({args});
        {ret_u} u; std::memcpy(&u, &r, sizeof(r));
        std::printf("%llx\\n", static_cast<unsigned long long>(u));
    }}
}}
'''
    single = IEEEContext(8, 32)
    stdin = '\n'.join(' '.join(f'{single.encode(x):x}' for x in xs) for xs in xss)
    with tempfile.TemporaryDirectory() as td:
        cpp, exe = Path(td) / 'm.cpp', Path(td) / 'm'
        cpp.write_text('\n'.join([cc.prelude(), body, driver]))
        build = subprocess.run([_CXX, '-std=c++11', '-O2', '-Wall', '-Wextra', '-Werror',
                                '-o', str(exe), str(cpp)], capture_output=True, text=True)
        assert build.returncode == 0, build.stderr[-3000:]
        run = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    got = [out.decode(int(h, 16)) for h in run.stdout.split()]
    want = [f(*xs) for xs in xss]
    assert len(got) == len(want)
    bad = [(xs, g, w) for xs, g, w in zip(xss, got, want)
           if not (g.isnan and w.isnan) and not (g == w and g.s == w.s)]
    assert not bad, f'{len(bad)} of {len(xss)} differ; first: {bad[:3]}'


def _inputs(src: IEEEContext, arity: int) -> list[tuple[Float, ...]]:
    rng = random.Random(arity)
    pool = _edges(src) + _random(src, rng, 200)
    return [tuple(rng.choice(pool) for _ in range(arity)) for _ in range(1500)]


@pytest.mark.parametrize('f,src,out,arity', [
    (add64, fp.FP32, RTO64, 2),
    (sub64, fp.FP32, RTO64, 2),
    (mul64, fp.FP32, RTO64, 2),
    (div64, fp.FP32, RTO64, 2),
    (sqrt64, fp.FP32, RTO64, 1),
    (fma64, fp.FP32, RTO64, 3),
    (div32, fp.FP16, RTO32, 2),
    (fma32, fp.FP16, RTO32, 3),
    (inside_rtp, fp.FP32, IEEEContext(11, 64, RM.RTP), 2),
], ids=['add64', 'sub64', 'mul64', 'div64', 'sqrt64', 'fma64', 'div32', 'fma32', 'inside_rtp'])
def test_matches_interpreter(f, src, out, arity):
    _run(f, src, out, arity, _inputs(src, arity))


def test_sets_nearest_inside_a_directed_block():
    """The error-free code needs nearest-even hardware, whatever the enclosing
    block set."""
    out = CppCompiler().compile(inside_rtp, arg_types=[RealType(fp.FP32)] * 2)
    assert out.index('FE_UPWARD') < out.index('FE_TONEAREST') < out.index('std::memcpy')


def test_no_mode_change_without_fenv():
    """Under `enable_fenv=False` the caller delivers nearest-even."""
    out = CppCompiler(enable_fenv=False).compile(div64, arg_types=[RealType(fp.FP32)] * 2)
    assert 'fesetround' not in out and 'std::memcpy' in out


def test_declined_operands_refuse():
    """FP64 operands can sum past FP64's bound: no theorem, so today's refusal."""
    with pytest.raises(CppCompileError, match='no matching signature for Add'):
        CppCompiler().compile(add64, arg_types=[RealType(fp.FP64)] * 2)


@pytest.mark.parametrize('src,kinds', [
    (fp.FP32, []),
    (fp.FP64, [UnfoldKind.ARITH]),
], ids=['admitted', 'declined'])
def test_unfold_sees_only_declined_sites(src, kinds):
    """An admitted operation is no site for `DOUBLE_ROUND` to split."""
    func = monomorphize(add64, args=[RealType(src)] * 2).ast
    assert [s.kind for s in unfold_round.sites(func)] == kinds
