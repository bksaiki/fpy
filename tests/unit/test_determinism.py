"""Passes are deterministic: equal inputs give structurally equal outputs.

Identity preservation compares a pass's output with its input, and memoized
analyses are checked by compiling with the memo on and off, so both rest on
this.  A sample of the C++ corpus stands in for the whole, which was checked
once: every pass and strategy below, applied twice to all 237 functions.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from itertools import islice

import pytest

import fpy2 as fp
import fpy2.strategies as st
from fpy2.ast import FuncDef
from fpy2.backend.backend import hoist
from fpy2.backend.cpp.unfold_round import UnfoldMode
from fpy2.backend.cpp.unfold_round import unfold as unfold_round
from fpy2.backend.fpc import _apply_fpc_passes
from fpy2.backend.triton.normalize import normalize
from fpy2.function import Function
from fpy2.transform import (
    AssertElim,
    EnumerateElim,
    FreeVarElim,
    Hoistable,
    IterElim,
    ReduceFusion,
    RoundElim,
    StatementForm,
    ZipElim,
)
from fpy2.transform.simplify import Simplify
from tests.infra.backend.cpp import _CORPUS_COMPILER, _inst_type, corpus

_SAMPLE_EVERY = 8
"""Every eighth corpus function: about thirty, across every corpus source."""

_PASSES: dict[str, Callable[[FuncDef], FuncDef]] = {
    'FreeVarElim': FreeVarElim.apply,
    'EnumerateElim': EnumerateElim.apply,
    'ZipElim': ZipElim.apply,
    'IterElim': IterElim.apply,
    'AssertElim': AssertElim.apply,
    'Hoistable': Hoistable.apply,
    'ReduceFusion': ReduceFusion.apply,
    'StatementForm': StatementForm.apply,
    'RoundElim': RoundElim.apply,
    'Simplify': Simplify.apply,
    'hoist': hoist,
    'unfold_round': lambda fd: unfold_round(fd, UnfoldMode.DOUBLE_ROUND),
    'triton.normalize': normalize,
    'fpc passes': _apply_fpc_passes,
}
"""The `FuncDef` passes the backends' pipelines run."""

_NOT_STRATEGIES = {
    'sites', 'refusals',
    'attempt', 'first', 'foreach', 'predicate', 'repeat', 'seq',
    'context_at', 'format_at', 'value_class_at',
}
_STRATEGIES = sorted(
    n for n in st.__all__ if not n[0].isupper() and n not in _NOT_STRATEGIES
)
_EXTRA_ARGS = {'insert_round': (fp.FP64,), 'split_round': (fp.FP64,), 'split': (2,)}


def _arg_types(func: Function) -> list:
    return [_inst_type(t) for t in fp.analysis.TypeInfer.check(func.ast).arg_types]


def _sample() -> list[Function]:
    """Corpus functions monomorphized to FP64 and closed, as the compiler sees
    them."""
    out = []
    for func in islice(corpus(), 0, None, _SAMPLE_EVERY):
        try:
            ctx = fp.FP64 if func.ast.ctx is None else None
            out.append(st.close(st.monomorphize(func, ctx, _arg_types(func))))
        except Exception:
            continue
    return out


_FUNCS = _sample()


def _same(a: FuncDef, b: FuncDef) -> bool:
    return a.is_equiv(b) and a.meta == b.meta


def _outcome(
    run: Callable[[Function], FuncDef], func: Function
) -> FuncDef | type[Exception]:
    try:
        return run(func)
    except Exception as e:
        return type(e)


def _assert_deterministic(run: Callable[[Function], FuncDef]) -> None:
    applied = 0
    for func in _FUNCS:
        a = _outcome(run, func)
        b = _outcome(run, func)
        if isinstance(a, FuncDef) and isinstance(b, FuncDef):
            applied += 1
            assert _same(a, b), func.name
        else:
            assert a == b, func.name  # the same refusal both times
    assert applied > 0


@pytest.mark.parametrize('name', sorted(_PASSES))
def test_a_pipeline_pass_is_deterministic(name: str) -> None:
    p = _PASSES[name]
    _assert_deterministic(lambda f: p(f.ast))


@pytest.mark.parametrize('name', _STRATEGIES)
def test_a_strategy_is_deterministic(name: str) -> None:
    s = getattr(st, name)
    extra = _EXTRA_ARGS.get(name, ())
    _assert_deterministic(lambda f: s(f, *extra).ast)


def _compiled(funcs: list[Function]) -> list[str]:
    return [
        _CORPUS_COMPILER.compile(f, ctx=fp.FP64, arg_types=_arg_types(f))
        for f in funcs
    ]


def _compilable() -> list[Function]:
    out = []
    for func in islice(corpus(), 0, None, _SAMPLE_EVERY):
        try:
            _compiled([func])
        except Exception:
            continue
        out.append(func)
    return out


def test_compiling_twice_gives_the_same_code() -> None:
    funcs = _compilable()
    assert funcs
    assert _compiled(funcs) == _compiled(funcs)


_HASH_SCRIPT = f'''
import hashlib
from itertools import islice
import fpy2 as fp
from tests.infra.backend.cpp import _CORPUS_COMPILER, _inst_type, corpus
for func in islice(corpus(), 0, None, {_SAMPLE_EVERY}):
    try:
        args = [_inst_type(t) for t in fp.analysis.TypeInfer.check(func.ast).arg_types]
        code = _CORPUS_COMPILER.compile(func, ctx=fp.FP64, arg_types=args)
    except Exception as e:
        code = type(e).__name__
    print(func.name, hashlib.sha1(code.encode()).hexdigest())
'''


def _compiled_under(seed: str) -> str:
    env = {**os.environ, 'PYTHONHASHSEED': seed}
    out = subprocess.run(
        [sys.executable, '-c', _HASH_SCRIPT],
        env=env, capture_output=True, text=True, check=True,
    )
    return out.stdout


def test_the_hash_seed_does_not_change_the_code() -> None:
    assert _compiled_under('1') == _compiled_under('2')
