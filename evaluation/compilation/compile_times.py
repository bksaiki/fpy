"""
Time how long FPy takes to generate each MMA-Sim design's model, with each
backend: its C++ (as `compile.compile_design` generates it, but not the entry's
signature, which `fpy2_models` needs for its wrapper and which redoes the
specialization and analyses) and its Triton kernel
(`compile_triton.compile_matmul`). Generation only: neither the C++ compiler
nor Triton's own compilation runs.

The table, `<results>/compilation/compile-times.csv` (`plots.py`), has a row
per design and backend: whether FPy compiled it, why not, the seconds it
took, and what digit-bound analysis asked of its solver (z3): the stores it
made, the variables and constraints it stated, the queries it made and the
satisfiability checks they took, how many a warm start settled, how many
degraded, and the seconds the solver took. Its provenance has the run's wall time. `--dump DIR` also writes
each generated model, for diffing two runs.

    python evaluation/compilation/compile_times.py -j 16
    python evaluation/compilation/compile_times.py --smoke   # the first 2 designs
"""

import argparse
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# `common/mma`, for `compile`, `compile_triton` and `core`; `examples/mmasim`, for `models`
sys.path[:0] = [str(ROOT / 'evaluation' / 'common' / 'mma'), str(ROOT / 'examples' / 'mmasim')]

from compile import DESIGNS, Build, _filename, cpp_compiler, prepare
from compile_triton import compile_matmul
from core import outputs

from fpy2.analysis.digit_bound import SolverStats, Z3Solver, solver_factory

RESULTS = ROOT / 'evaluation' / 'results'
BACKENDS = ('cpp', 'triton')
# compiled once in each process before timing, so no design pays for the
# first import or cache fill
WARM = 'fp32 (fma)'


def generate_cpp(build: Build) -> str:
    """*build*'s C++, as `compile.compile_design` generates it."""
    return cpp_compiler().compile_module(prepare(build))


def generate(job: tuple[str, str, Path | None]) -> dict:
    """One design's model from one backend, the seconds it took, and its
    solver's statistics; or why FPy refused it.  The model is written under
    the job's dump directory, where it has one."""
    name, backend, dump = job
    build = dict(DESIGNS)[name]
    t0 = time.perf_counter()
    # z3, the default backend; its statistics are kept anyway, so this costs nothing
    with solver_factory(Z3Solver) as solvers:
        try:
            if backend == 'cpp':
                model, suffix = generate_cpp(build), '.cpp'
            else:
                model, suffix = compile_matmul(build, None)[0].source, '.py'
            status, reason = 'ok', ''
        except Exception as e:  # noqa: BLE001 -- a refusal is a result
            status, reason = 'refused', f'{type(e).__name__}: {e}'
    seconds = time.perf_counter() - t0
    if dump is not None and status == 'ok':
        out = dump / backend / (_filename(name).removesuffix('.cpp') + suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(model)
    stats = sum((s.stats for s in solvers), SolverStats())
    return {'design': name, 'backend': backend, 'status': status, 'reason': reason,
            'seconds': seconds, 'stores': len(solvers), 'variables': stats.variables,
            'constraints': stats.constraints, 'queries': stats.queries,
            'checks': stats.checks, 'confirmed': stats.confirmed, 'degraded': stats.degraded,
            'solver_seconds': stats.solver_time}


def _warm() -> None:
    for backend in BACKENDS:
        generate((WARM, backend, None))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=str(__doc__).splitlines()[1])
    ap.add_argument('--results', type=Path, default=RESULTS,
                    help="the outputs' root (default: %(default)s)")
    ap.add_argument('-j', '--jobs', type=int, default=1,
                    help='processes generating models (default: %(default)s)')
    ap.add_argument('--smoke', action='store_true', help='the first 2 designs')
    ap.add_argument('--dump', type=Path, help='write each generated model under this directory')
    args = ap.parse_args(argv)

    designs = DESIGNS[:2] if args.smoke else DESIGNS
    jobs = [(name, backend, args.dump) for backend in BACKENDS for name, _ in designs]
    t0 = time.perf_counter()
    if args.jobs <= 1:
        _warm()
        rows = [generate(j) for j in jobs]
    else:
        with ProcessPoolExecutor(args.jobs, initializer=_warm) as pool:
            rows = list(pool.map(generate, jobs))
    wall = time.perf_counter() - t0
    for r in rows:
        print(f'{r["backend"]:6} {r["design"]:40} {r["status"]:7} {r["seconds"]:6.1f}s '
              f'{r["constraints"]:7} constraints {r["queries"]:5} queries {r["checks"]:6} checks',
              flush=True)

    table = args.results / 'compilation' / 'compile-times.csv'
    outputs.write_csv(table, rows)
    outputs.write_json(table.with_suffix('.provenance.json'), {
        'argv': sys.argv, **outputs.commit(), 'machine': platform.platform(), 'cpus': os.cpu_count(),
        'settings': {k: v if isinstance(v, int) else str(v) for k, v in vars(args).items()},
        'seconds': {'total': wall}})
    print(f'{len(designs)} designs, {sum(r["status"] == "refused" for r in rows)} refused: {table}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
