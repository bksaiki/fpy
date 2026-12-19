"""
Is every run a model of the digit-bound system?

The analysis is sound because each run of the program satisfies its
constraints, with the values the run computed standing for the terms.  For
each run, each expression it evaluated exactly once is stated to have, in one
of its instances, the value it took; the system must stay satisfiable.  Two
values taken for one, or a value made under the wrong condition, make it
unsatisfiable on a run where they differ, whether or not a bound breaks.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import fpy2 as fp
from fpy2.analysis import FormatInfer, memo
from fpy2.analysis.digit_bound.solver import Fact, Formula
from fpy2.analysis.digit_bound.symbolic import SymbolicAnalysis
from fpy2.analysis.digit_bound.system import Num, System
from fpy2.ast.fpyast import Expr, ForStmt, FuncDef, ListComp, WhileStmt
from fpy2.ast.visitor import DefaultVisitor
from fpy2.env import ForeignEnv
from fpy2.interpret import get_default_interpreter
from fpy2.interpret.byte import BytecodeCompiler
from fpy2.interpret.value import to_value
from fpy2.number import Float
from fpy2.strategies import monomorphize
from fpy2.types import ListType, RealType, Type

from .digit_bound_fixtures import FIXTURES
from .digit_bound_generators import mixed, pair_inputs, pairs
from .digit_bound_oracle import L4, Arg, _arg, _inputs, load
from .test_digit_bound_oracle import SEEDS, SHAPES


def _runs(ast: FuncDef, env: ForeignEnv, runs: list[list[Any]]) -> Iterator[dict[Expr, Float]]:
    """For each run that finishes: each expression it evaluated exactly once,
    with its value."""
    now: dict[int, list[Any]] = {}

    def observe(i: int, v: Any) -> Any:
        now.setdefault(i, []).append(v)
        return v

    compiler = BytecodeCompiler(ast, env, hook=observe)
    run = compiler.compile()
    ctx = get_default_interpreter()._func_ctx(ast, fp.REAL)
    for args in runs:
        now.clear()
        try:
            run(*[to_value(a) for a in args], __ctx__=ctx)
        except Exception:  # noqa: BLE001, S112 -- a run that stops is not one the bounds speak of
            continue
        yield {compiler.hook_sites[i]: vs[0] for i, vs in now.items() if len(vs) == 1 and isinstance(vs[0], Float)}


class _InLoops(DefaultVisitor):
    """The expressions a loop may evaluate more than once."""

    out: set[Expr]
    _depth: int

    def __init__(self) -> None:
        self.out = set()
        self._depth = 0

    def _visit_expr(self, e: Expr, ctx: Any) -> None:
        if self._depth:
            self.out.add(e)
        super()._visit_expr(e, ctx)

    def _visit_for(self, stmt: ForStmt, ctx: Any) -> None:
        self._visit_expr(stmt.iterable, ctx)
        self._depth += 1
        self._visit_block(stmt.body, ctx)
        self._depth -= 1

    def _visit_while(self, stmt: WhileStmt, ctx: Any) -> None:
        self._depth += 1
        super()._visit_while(stmt, ctx)
        self._depth -= 1

    def _visit_list_comp(self, e: ListComp, ctx: Any) -> None:
        self._depth += 1
        super()._visit_list_comp(e, ctx)
        self._depth -= 1


def _is(system: System, r: Num, x: Float) -> Formula:
    """The abstract number *r* is the value *x*."""
    if r.val is not None:
        # an integer followed exactly: its term is its value
        if x.is_finite() and x.as_rational().denominator == 1:
            return system.terms.eq(r.val, int(x.as_rational()))
        return True
    if x.isnan:
        return r.nan
    sign: Formula = True if r.neg is None else r.neg if x.s else system.terms.not_(r.neg)
    if x.isinf:
        return system.terms.and_(system.is_inf(r), sign)
    assert r.z is not None and r.msb is not None and r.lsb is not None
    if x.is_zero():
        return system.terms.and_(r.fin, r.z)
    return system.terms.and_(r.fin, system.terms.not_(r.z), system.terms.not_(r.nan), system.terms.eq(r.msb, x.e),
                             system.terms.eq(r.lsb, x.exp + (x.c & -x.c).bit_length() - 1), sign)


def not_models(fn: fp.Function, arg_types: list[Type], runs: list[list[Arg]] | None = None) -> list[str]:
    """The runs of *fn* that are not models of its system."""
    mono = monomorphize(fn, args=arg_types)
    ast = mono.ast
    with memo.disabled():
        res = SymbolicAnalysis(ast, FormatInfer.analyze(ast))
    if res.error is not None:
        return []
    interpreter = res.interpreter
    system = interpreter.sys
    args = [[_arg(a) for a in r] for r in runs] if runs is not None else _inputs(arg_types)
    in_loops = _InLoops()
    in_loops._visit_function(ast, None)
    bad = []

    def holds(claim: Formula) -> bool:
        g, w = system.terms.literal(), system.fresh('witness')
        system.solver.assume(Fact(system.terms.and_(claim, system.terms.eq(w, 0)), guard=(g,)))
        return claim is not False and system.solver.reaches(w, 0, frozenset({g}))

    for values in _runs(ast, mono.env, args):
        # one evaluation of a loop's body stands for each iteration, so the
        # values a loop's expressions took are claimed one at a time: two
        # may come from different iterations
        outside: list[Formula] = []
        inside: list[Formula] = []
        for node, x in values.items():
            insts = interpreter.inst.of.get(node)
            if insts:
                c = system.terms.or_(*(system.terms.and_(*guard, _is(system, system.digits(r), x))
                                       for r, guard in insts))
                (inside if node in in_loops.out else outside).append(c)
        base = system.terms.and_(*outside)
        if not all(holds(system.terms.and_(base, c)) for c in inside or [True]):
            bad.append(str({n.format()[:40]: str(v) for n, v in list(values.items())[:6]}))
    return bad


@pytest.mark.parametrize('name', list(FIXTURES))
def test_a_fixtures_runs_are_models(name: str) -> None:
    fx = FIXTURES[name]
    assert not_models(fx.fn, fx.arg_types, fx.runs) == []


@pytest.mark.parametrize('shape', list(SHAPES))
def test_a_shapes_runs_are_models(shape: str) -> None:
    fn, arg_types = SHAPES[shape]
    assert isinstance(fn, fp.Function) and isinstance(arg_types, list)
    assert not_models(fn, arg_types) == []


@pytest.mark.parametrize('seed', range(SEEDS))
def test_a_mixed_programs_runs_are_models(seed: int, tmp_path: Path) -> None:
    fn = load(mixed(seed), tmp_path / f'mixed{seed}.py')
    assert not_models(fn, [L4, L4, ListType(L4, 2)]) == []


@pytest.mark.parametrize('seed', range(SEEDS))
def test_a_pairs_programs_runs_are_models(seed: int, tmp_path: Path) -> None:
    fn = load(pairs(seed), tmp_path / f'pairs{seed}.py')
    r = RealType(fp.FP32)
    assert not_models(fn, [L4, ListType(r, None), r, r], pair_inputs(seed)) == []
