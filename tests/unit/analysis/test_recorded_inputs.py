"""Each analysis result records the function, analyses and settings it was
computed from."""

import fpy2 as fp

from fpy2.analysis import (
    Alias,
    ArraySizeInfer,
    CallGraph,
    ContextUse,
    Defs,
    DefineUse,
    Escape,
    FormatInfer,
    Hoistability,
    LiveVars,
    PartialEval,
    Purity,
    Reachability,
    ReachingDefs,
    SyntaxCheck,
    TypeInfer,
    ValueClassInfer,
)
from fpy2.analysis.array_size import ListSize
from fpy2.analysis.digit_bound import DigitBoundInfer


@fp.fpy
def _f(xs: list[fp.Real]) -> fp.Real:
    s = 0
    for x in xs:
        s += x
    return s


def test_the_function_is_recorded():
    ast = _f.ast
    assert Defs.analyze(ast).ast is ast
    assert ReachingDefs.analyze(ast).ast is ast
    assert DefineUse.analyze(ast).ast is ast
    assert LiveVars.analyze(ast).ast is ast
    assert Reachability.analyze(ast).func is ast
    assert CallGraph.analyze(ast).root is ast
    assert Hoistability.analyze(ast).func is ast
    assert SyntaxCheck.check(ast).func is ast
    assert PartialEval.apply(ast).func is ast
    assert TypeInfer.check(ast).func is ast
    assert Purity.analyze(ast).ast is ast


def test_given_analyses_are_recorded():
    ast = _f.ast
    def_use = DefineUse.analyze(ast)
    pe = PartialEval.apply(ast, def_use=def_use)
    types = TypeInfer.check(ast, def_use=def_use)
    assert pe.def_use is def_use
    assert types.def_use is def_use
    assert Purity.analyze(ast, def_use=def_use).def_use is def_use

    ctx_use = ContextUse.analyze(ast, partial_eval=pe)
    assert (ctx_use.func, ctx_use.partial_eval) == (ast, pe)

    alias = Alias.analyze(ast, def_use=def_use, type_info=types)
    assert alias.func is ast
    assert (alias.def_use, alias.type_info) == (def_use, types)

    summaries: dict = {}
    escape = Escape.analyze(ast, summaries, def_use=def_use, alias=alias)
    assert escape.func is ast
    assert escape.summaries is summaries
    assert (escape.def_use, escape.alias) == (def_use, alias)

    classes = ValueClassInfer.analyze(
        ast, def_use=def_use, type_info=types, ctx_use=ctx_use, alias=alias,
    )
    assert classes.func is ast
    assert (classes.type_info, classes.ctx_use, classes.alias) == (types, ctx_use, alias)

    sizes = ArraySizeInfer.analyze(ast, partial_eval=pe, type_info=types)
    assert sizes.func is ast
    assert (sizes.partial_eval, sizes.type_info, sizes.def_use) == (pe, types, def_use)

    fmt = FormatInfer.analyze(
        ast, def_use=def_use, type_info=types, ctx_use=ctx_use, array_size=sizes,
    )
    assert fmt.func is ast
    assert (fmt.type_info, fmt.ctx_use, fmt.array_size) == (types, ctx_use, sizes)

    db = DigitBoundInfer.analyze(ast, fmt, classes=classes)
    assert db.func is ast
    assert (db.view, db.classes) == (fmt, classes)


def test_computed_analyses_are_recorded():
    ast = _f.ast
    classes = ValueClassInfer.analyze(ast)
    assert classes.alias.func is ast
    assert classes.alias.type_info is classes.type_info
    pe = PartialEval.apply(ast)
    assert ContextUse.analyze(ast, partial_eval=pe).partial_eval.def_use is pe.def_use


def test_settings_are_recorded():
    ast = _f.ast
    linked = frozenset({(0, 0)})
    summaries: dict = {}
    alias = Alias.analyze(ast, summaries=summaries, linked=linked)
    assert alias.summaries is summaries
    assert alias.linked == linked

    arg_sizes = (ListSize(None, 4),)
    sizes = ArraySizeInfer.analyze(ast, arg_sizes=arg_sizes, seed_from_asserts=False)
    assert sizes.arg_sizes == arg_sizes
    assert sizes.seed_from_asserts is False

    fmt = FormatInfer.analyze(
        ast, loop_iter_limit=3, range_set_threshold=5, set_format_threshold=7,
    )
    assert (fmt.loop_iter_limit, fmt.range_set_threshold, fmt.set_format_threshold) == (3, 5, 7)
    assert fmt.digit_bound is None
    fmt = FormatInfer.analyze(ast, use_digit_bounds=True)
    assert fmt.digit_bound is not None and fmt.digit_bound.func is ast
