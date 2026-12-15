"""
`unfold=DOUBLE_ROUND` through a round-to-odd intermediate: arithmetic under a
directed or saturating target the op table cannot spell, computed at FP32 or
FP64 round-to-odd and re-rounded.

The compiled program must equal the *single* rounding into the target, which
is the claim double rounding makes.  Exhaustive over FP8 operands, so every
pair of values -- subnormals, the largest, zeros, NaN -- goes through the
intermediate and the target's lowered rounding.
"""

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from itertools import product
from pathlib import Path

import pytest

import fpy2 as fp
from fpy2 import ops
from fpy2.backend.cpp import CppCompiler
from fpy2.backend.cpp.unfold_round import UnfoldMode
from fpy2.number import RM, Float, IEEEContext, OverflowMode
from fpy2.types import RealType

_CXX = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
_SINGLE = IEEEContext(8, 32)


def _program(op: str, ctx: fp.Context) -> fp.Function:
    match op:
        case 'add':
            @fp.fpy
            def f(x: fp.Real, y: fp.Real) -> fp.Real:
                with ctx:
                    t = x + y
                return t
        case 'sub':
            @fp.fpy
            def f(x: fp.Real, y: fp.Real) -> fp.Real:
                with ctx:
                    t = x - y
                return t
        case 'mul':
            @fp.fpy
            def f(x: fp.Real, y: fp.Real) -> fp.Real:
                with ctx:
                    t = x * y
                return t
        case 'div':
            @fp.fpy
            def f(x: fp.Real, y: fp.Real) -> fp.Real:
                with ctx:
                    t = x / y
                return t
        case 'sqrt':
            @fp.fpy
            def f(x: fp.Real) -> fp.Real:
                with ctx:
                    t = fp.sqrt(x)
                return t
        case _:
            raise ValueError(op)
    return f


_REF: dict[str, Callable] = {
    'add': ops.add, 'sub': ops.sub, 'mul': ops.mul, 'div': ops.div, 'sqrt': ops.sqrt,
}


def _values(src: fp.EncodableContext) -> list[Float]:
    return [src.decode(i) for i in range(1 << src.format().total_bits())]


def _run(op: str, src: fp.EncodableContext, target: fp.Context, *, enable_fenv: bool = True) -> str:
    """Compile *op* under *target* for *src* operands, run it on every operand
    tuple, diff against the single rounding, and return the emitted body."""
    if _CXX is None:
        pytest.skip('no C++ compiler')
    arity = 1 if op == 'sqrt' else 2
    f = _program(op, target)
    cc = CppCompiler(unfold=UnfoldMode.DOUBLE_ROUND, enable_fenv=enable_fenv)
    body = cc.compile(f, arg_types=[RealType(src)] * arity)
    args = ', '.join(f'a[{i}]' for i in range(arity))
    driver = f'''
#include <cstdio>
int main() {{
    unsigned long long b;
    float a[2];
    for (;;) {{
        for (int i = 0; i < {arity}; ++i) {{
            if (std::scanf("%llx", &b) != 1) return 0;
            uint32_t u = static_cast<uint32_t>(b);
            std::memcpy(&a[i], &u, sizeof(float));
        }}
        const float r = f({args});
        uint32_t u; std::memcpy(&u, &r, sizeof(r));
        std::printf("%x\\n", u);
    }}
}}
'''
    xss = list(product(_values(src), repeat=arity))
    stdin = '\n'.join(' '.join(f'{_SINGLE.encode(x):x}' for x in xs) for xs in xss)
    with tempfile.TemporaryDirectory() as td:
        cpp, exe = Path(td) / 'm.cpp', Path(td) / 'm'
        cpp.write_text('\n'.join([cc.prelude(), body, driver]))
        build = subprocess.run([_CXX, '-std=c++11', '-O2', '-w', '-o', str(exe), str(cpp)],
                               capture_output=True, text=True)
        assert build.returncode == 0, build.stderr[-3000:]
        run = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    got = [_SINGLE.decode(int(h, 16)) for h in run.stdout.split()]
    assert len(got) == len(xss)
    bad = []
    for xs, g in zip(xss, got):
        w = _REF[op](*xs, ctx=target)
        if not ((g.isnan and w.isnan) or (g == w and g.s == w.s)):
            bad.append((xs, g, w))
    assert not bad, f'{len(bad)} of {len(xss)} differ; first: {bad[:3]}'
    return body


_E4M3_RTZ = fp.MX_E4M3.with_params(rm=RM.RTZ)
_E4M3_RAZ = fp.MX_E4M3.with_params(rm=RM.RAZ)
_E5M2_RTZ = fp.MX_E5M2.with_params(rm=RM.RTZ)
_E5M2_SAT = fp.MX_E5M2.with_params(overflow=OverflowMode.SATURATE)


@pytest.mark.parametrize('op', ['add', 'sub', 'mul', 'div', 'sqrt'])
@pytest.mark.parametrize('src,target', [
    (fp.MX_E4M3, _E4M3_RTZ),
    (fp.MX_E4M3, _E4M3_RAZ),
    (fp.MX_E5M2, _E5M2_RTZ),
    (fp.MX_E5M2, _E5M2_SAT),
], ids=['e4m3-rtz', 'e4m3-raz', 'e5m2-rtz', 'e5m2-sat'])
def test_matches_single_rounding(op: str, src: fp.EncodableContext, target: fp.Context):
    _run(op, src, target)


@pytest.mark.parametrize('op', ['div', 'sqrt'])
def test_directed_takes_round_to_odd(op: str):
    """`div` and `sqrt` under a directed target had no intermediate before."""
    assert 'std::memcpy' in _run(op, fp.MX_E4M3, _E4M3_RTZ)


@pytest.mark.parametrize('op', ['div', 'sqrt'])
def test_nearest_keeps_round_to_nearest(op: str):
    """A nearest target still takes the RNE intermediate, with no error-free code."""
    assert 'std::memcpy' not in _run(op, fp.MX_E4M3, fp.MX_E4M3)


@pytest.mark.parametrize('op', ['div', 'sqrt'])
def test_without_fenv(op: str):
    """`enable_fenv=False`: the caller delivers RNE, which round-to-odd needs."""
    body = _run(op, fp.MX_E4M3, _E4M3_RTZ, enable_fenv=False)
    assert 'fesetround' not in body and 'std::memcpy' in body
