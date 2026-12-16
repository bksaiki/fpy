"""Memoized analyses: a result is reused for the same `FuncDef` and
parameters, and only then."""

import gc
import weakref

import fpy2 as fp

from fpy2 import Module
from fpy2.analysis import (
    Alias,
    ArraySizeInfer,
    DefineUse,
    FormatInfer,
    SyntaxCheck,
    TypeInfer,
    ValueClassInfer,
)
from fpy2.analysis.digit_bound import DigitBoundParams, DigitBoundStore
from fpy2.analysis.memo import disabled
from fpy2.ast.visitor import DefaultTransformVisitor


def _f():
    @fp.fpy
    def f(xs: list[fp.Real]) -> fp.Real:
        s = 0
        for x in xs:
            s += x
        return s

    return f


def _copy(ast):
    return DefaultTransformVisitor()._visit_function(ast, None)


def test_a_repeat_returns_the_same_result():
    ast = _f().ast
    assert DefineUse.analyze(ast) is DefineUse.analyze(ast)
    assert TypeInfer.check(ast) is TypeInfer.check(ast)


def test_an_equal_function_misses():
    ast = _f().ast
    assert DefineUse.analyze(_copy(ast)) is not DefineUse.analyze(ast)


def test_a_different_parameter_misses():
    ast = _f().ast
    a = Alias.analyze(ast)
    assert Alias.analyze(ast, linked=frozenset({(0, 0)})) is not a
    assert Alias.analyze(ast, linked=frozenset()) is a


def test_a_derived_argument_is_not_part_of_the_key():
    ast = _f().ast
    types = TypeInfer.check(ast)
    assert TypeInfer.check(ast, def_use=DefineUse.analyze(_copy(ast))) is types


def test_a_memo_argument_is_not_part_of_the_key():
    ast = _f().ast
    assert Alias.analyze(ast, summaries={}) is Alias.analyze(ast)


def test_a_child_is_keyed_by_its_parameters():
    ast = _f().ast
    plain = ValueClassInfer.analyze(ast, alias=Alias.analyze(ast))
    assert ValueClassInfer.analyze(ast, alias=Alias.analyze(ast)) is plain
    linked = Alias.analyze(ast, linked=frozenset({(0, 0)}))
    assert ValueClassInfer.analyze(ast, alias=linked) is not plain


def test_an_explicit_free_variable_set_runs_unmemoized():
    ast = _f().ast
    free: set = set()
    assert SyntaxCheck.check(ast, free_vars=free) is not SyntaxCheck.check(ast, free_vars=free)


def test_a_callers_constraint_store_runs_unmemoized():
    ast = _f().ast
    params = DigitBoundParams(DigitBoundStore(), ())
    a = FormatInfer.analyze(ast, use_digit_bounds=True, digit_bound_params=params)
    b = FormatInfer.analyze(ast, use_digit_bounds=True, digit_bound_params=params)
    assert a is not b


def test_settings_are_part_of_the_key():
    ast = _f().ast
    sizes = ArraySizeInfer.analyze(ast)
    assert ArraySizeInfer.analyze(ast, seed_from_asserts=False) is not sizes
    assert FormatInfer.analyze(ast, array_size=sizes) is FormatInfer.analyze(ast, array_size=sizes)


def test_disabled_runs_afresh():
    ast = _f().ast
    first = DefineUse.analyze(ast)
    with disabled():
        assert DefineUse.analyze(ast) is not first
    assert DefineUse.analyze(ast) is first


def test_results_are_freed_with_the_function():
    ast = _copy(_f().ast)
    result = weakref.ref(TypeInfer.check(ast))
    del ast
    gc.collect()
    assert result() is None


def test_an_unchanged_function_keeps_its_results_across_map():
    f = _f()
    m = Module()
    m.add(f)
    types = TypeInfer.check(f.ast)
    m2 = m.map(lambda g: g.with_ast(fp.transform.ConstFold.apply(g.ast)))
    assert TypeInfer.check(m2.get('f').func.ast) is types
