"""
Compilation tests for the MMA-Sim designs (`examples/mmasim/designs.py`,
`DESIGNS` and `TPU_DESIGNS`): each design to C++, compiled with `cc -c`, and
to a Triton kernel.

    python -m tests.infra.backend.mmasim            # every design
    python -m tests.infra.backend.mmasim -k volta   # designs whose name matches
    python -m tests.infra.backend.mmasim --keep     # keep the C++ files
    python -m tests.infra.backend.mmasim --threads 8  # 8 worker processes
"""

import argparse
import multiprocessing
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'examples' / 'mmasim'))

from designs import DESIGNS, TPU_DESIGNS, Build, compile_matmul, cpp_compiler, prepare

from .cpp import _CPP_CMD, _CPP_OPTIONS

_BOTH = frozenset({'C++', 'Triton'})

_EXPECTED_REFUSALS = {
    # `e_fdpa` sums exactly: no storage holds the sum (C++ needs 524 bits)
    'amd.cdna1.bf16': _BOTH,
    'amd.cdna1.f16': _BOTH,
    # Triton: `prods` is a list in registers, read whole; and with `cross`,
    # slices of a local list at a loop offset
    'tpu.v5e.bf16.k128': frozenset({'Triton'}),
    'tpu.v6e.bf16.k256': frozenset({'Triton'}),
    'tpu.v7.bf16.k128': frozenset({'Triton'}),
    'tpu.v7.bf16.k256': frozenset({'Triton'}),
    # Triton: slices of `cross_halves`' local list at a loop offset
    'tpu.v7.e4m3.k256': frozenset({'Triton'}),
    'tpu.v7.e5m2.k256': frozenset({'Triton'}),
}
"""The backends each design is refused by; one that compiles must be removed."""


def _compile_cpp(name: str, build: Build, out: Path) -> None:
    compiler = cpp_compiler()
    src = compiler.compile_module(prepare(build))
    path = out / (re.sub(r'\W+', '_', name) + '.cpp')
    path.write_text('\n'.join(compiler.headers()) + '\n' + compiler.helpers() + '\n' + src + '\n')
    cmd = _CPP_CMD + _CPP_OPTIONS + ['-c', '-o', str(path.with_suffix('.o')), str(path)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


_TPU = {name for name, _ in TPU_DESIGNS}


def _compile_triton(name: str, build: Build, out: Path) -> None:
    compile_matmul(build, None, fixed_k=name in _TPU)


_BUILDS = dict(DESIGNS + TPU_DESIGNS)
_BACKENDS = {'C++': _compile_cpp, 'Triton': _compile_triton}


def _check(task: tuple[str, str, str]) -> tuple[str, str | None]:
    """Compiles one `(design, backend, out dir)`: its report line, and its
    failure if any."""
    name, backend, out = task
    expected = backend in _EXPECTED_REFUSALS.get(name, ())
    failure = None
    try:
        _BACKENDS[backend](name, _BUILDS[name], Path(out))
        status = 'ok'
        if expected:
            failure = f'{name} ({backend}): compiles; remove it from _EXPECTED_REFUSALS'
    except subprocess.CalledProcessError as e:
        status = 'cc failed'
        failure = f'{name} ({backend}): {e.stderr.strip()}'
    except Exception as e:  # noqa: BLE001 -- a refusal is a result
        status = type(e).__name__ + (' (expected)' if expected else '')
        if not expected:
            failure = f'{name} ({backend}): {type(e).__name__}: {e}'
    return f'{name:28} {backend:6} {status}', failure


def test_compile_mmasim(select: str | None = None, keep: bool = False, threads: int = 1) -> list[str]:
    """Every design matching *select* to C++ and to Triton, in *threads* worker
    processes: the failures, as `<design> (<backend>): <error>`.  A refusal
    fails unless `_EXPECTED_REFUSALS` expects it of that backend, where
    compiling fails instead."""
    names = [n for n in _BUILDS if select is None or re.search(select, n)]
    failures = []
    with tempfile.TemporaryDirectory(prefix='fpy_mmasim_', delete=not keep) as d:
        if keep:
            print(f'Writing C++ to `{d}`')
        tasks = [(n, backend, d) for n in names for backend in _BACKENDS]
        with multiprocessing.Pool(threads) as pool:
            for line, failure in pool.imap(_check, tasks):
                print(line, flush=True)
                if failure is not None:
                    failures.append(failure)
    print(f'{len(names)} designs, {len(failures)} failures')
    for f in failures:
        print(f'FAILED {f}')
    return failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compile the MMA-Sim designs to C++ and Triton')
    parser.add_argument('-k', dest='select', metavar='PATTERN', default=None,
                        help='only designs whose name matches PATTERN (a regex)')
    parser.add_argument('--keep', action='store_true', help='keep the C++ files')
    parser.add_argument('--threads', type=int, default=1,
                        help='worker processes (default 1)')
    args = parser.parse_args()
    sys.exit(1 if test_compile_mmasim(args.select, args.keep, args.threads) else 0)
