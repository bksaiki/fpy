"""
Unit tests for the :class:`fpy2.transform.CompToLoop` transform.

The rewrite mints fresh names via ``Gensym``, all under ``temp_id``, so
comparing against a hand-written golden AST is brittle.  These tests assert

1. **Structural shape** — the comprehension is gone, replaced by an `fp.empty`
   allocation and a loop that writes every slot.
2. **Semantic equivalence** via the interpreter: one clause, several
   independent clauses, a `TupleBinding` target, and `[row for row in xss]`,
   whose outer list is fresh over the *same* inner lists.
3. **Refusals**, by the reason each gives -- a dependent clause list, whose
   length is a sum rather than a product, and the positions with no statement
   slot.
4. **The `where` contract** — a listing reports exactly what `where=None`
   rewrites.
"""

import re

import pytest

import fpy2 as fp
from fpy2 import Function
from fpy2.analysis import ArraySizeInfer
from fpy2.analysis.array_size import ListSize, concrete_size
from fpy2.analysis.format_infer import FormatInfer
from fpy2.ast.fpyast import Empty, ForStmt, IndexedAssign, ListComp
from fpy2.ast.visitor import DefaultVisitor
from fpy2.transform import (
    CompToLoop,
    ExprCursor,
    TransformDeclined,
)
from fpy2.utils import NamedId

# ----------------------------------------------------------------------
# Helpers


@fp.fpy
def _needs_positive_g(x: fp.Real) -> bool:
    assert x > 0.0, 'g'
    return True


@fp.fpy
def _needs_positive_h(x: fp.Real) -> bool:
    assert x > 0.0, 'h'
    return True


def _count(ast, kind) -> int:
    """How many *kind* nodes are in *ast*."""
    n = 0

    class _C(DefaultVisitor):
        def _visit_list_comp(self, e, ctx):
            nonlocal n
            if kind is ListComp:
                n += 1
            super()._visit_list_comp(e, ctx)

        def _visit_for(self, stmt, ctx):
            nonlocal n
            if kind is ForStmt:
                n += 1
            super()._visit_for(stmt, ctx)

        def _visit_indexed_assign(self, stmt, ctx):
            nonlocal n
            if kind is IndexedAssign:
                n += 1
            super()._visit_indexed_assign(stmt, ctx)

        def _visit_naryop(self, e, ctx):
            nonlocal n
            if kind is Empty and isinstance(e, Empty):
                n += 1
            super()._visit_naryop(e, ctx)

    _C()._visit_function(ast, None)
    return n


def _lower(f, **kw) -> Function:
    return Function(CompToLoop.apply(f.ast, **kw), runtime=f.runtime)


def _vals(xs):
    """A nested list of floats, so results compare by value."""
    return [_vals(x) for x in xs] if isinstance(xs, list) else float(xs)


def _agree(f, *args, **kw) -> bool:
    return _vals(_lower(f, **kw)(*args)) == _vals(f(*args))


# ----------------------------------------------------------------------
# Programs


@fp.fpy(ctx=fp.FP64)
def _one(xs: list[fp.Real]) -> list[fp.Real]:
    return [x * x for x in xs]


@fp.fpy(ctx=fp.FP64)
def _product(xs: list[fp.Real], ys: list[fp.Real]) -> list[fp.Real]:
    return [a + b for a in xs for b in ys]


@fp.fpy(ctx=fp.FP64)
def _ragged(xss: list[list[fp.Real]]) -> list[fp.Real]:
    return [b for a in xss for b in a]


@fp.fpy(ctx=fp.FP64)
def _ragged3(xsss: list[list[list[fp.Real]]]) -> list[fp.Real]:
    return [c for a in xsss for b in a for c in b]


@fp.fpy(ctx=fp.FP64)
def _pairs(ps: list[tuple[fp.Real, fp.Real]]) -> list[fp.Real]:
    return [x + y for x, y in ps]


@fp.fpy(ctx=fp.FP64)
def _rows(xss: list[list[fp.Real]]) -> list[list[fp.Real]]:
    return [row for row in xss]


@fp.fpy(ctx=fp.FP64)
def _from_one(xs: list[fp.Real]) -> list[fp.Real]:
    return [xs[i] * 2.0 for i in range(1, 4)]


@fp.fpy(ctx=fp.FP64)
def _down(xs: list[fp.Real]) -> list[fp.Real]:
    return [xs[i] * 2.0 for i in range(7, 0, -2)]


# ----------------------------------------------------------------------
# The rewrite


class TestCompToLoop:
    def test_one_clause_becomes_an_allocation_and_a_loop(self):
        out = CompToLoop.apply(_one.ast)
        assert _count(out, ListComp) == 0
        assert _count(out, Empty) == 1
        assert _count(out, ForStmt) == 1
        assert _count(out, IndexedAssign) == 1
        assert _agree(_one, [1.5, 2.0, -3.0])

    def test_several_independent_clauses_nest(self):
        out = CompToLoop.apply(_product.ast)
        assert _count(out, ListComp) == 0
        assert _count(out, ForStmt) == 2      # one per clause, nested
        assert _agree(_product, [1.0, 2.0, 3.0], [10.0, 20.0])

    def test_a_tuple_binding_target_destructures(self):
        out = CompToLoop.apply(_pairs.ast)
        assert _count(out, ListComp) == 0
        assert _agree(_pairs, [(1.0, 2.0), (3.0, 4.0)])

    def test_a_row_comprehension_keeps_sharing_its_rows(self):
        """``[row for row in xss]`` is a fresh *outer* list over the *same* inner
        lists; the lowering must not deep-copy them."""
        rows = [[1.0, 2.0], [3.0]]
        assert _agree(_rows, rows)
        out = _lower(_rows)(rows)
        assert _vals(out[0]) == [1.0, 2.0]

    def test_an_assignment_target_is_filled_directly(self):
        """``ys = [...]`` writes into ``ys``.  An ``acc`` copied into ``ys``
        would leave two names on one list, and a second name is a second
        *place*: the cpp backend's ``UnboxMode.STRICT`` refuses it."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            ys = [x * 2.0 for x in xs]
            return ys

        out = CompToLoop.apply(f.ast)
        assert 'ys = fp.empty' in out.format()
        assert _count(out, Empty) == 1        # no second list to copy from
        assert _agree(f, [1.0, 2.0])

    def test_a_comprehension_with_no_target_still_mints_one(self):
        """A ``return`` has no name to fill, so the accumulator stays."""
        out = CompToLoop.apply(_one.ast, temp_id=NamedId('acc'))
        assert re.search(r'\bacc\w* = fp\.empty', out.format())

    def test_an_element_reading_the_target_keeps_its_accumulator(self):
        """The loops overwrite ``ys`` before the element runs, so an element
        that reads ``ys`` must read a list the fill would have destroyed."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            ys = [1.0, 2.0]
            ys = [ys[0] + x for x in xs]
            return ys

        out = CompToLoop.apply(f.ast, temp_id=NamedId('acc'))
        assert re.search(r'\bacc\w* = fp\.empty', out.format())
        assert _agree(f, [1.0, 2.0])

    def test_an_iterable_reading_the_target_keeps_its_accumulator(self):
        """``xs = [... for x in xs]`` fills a fresh list: filling ``xs`` would
        first copy the old list to a temp, a second name on it that the cpp
        backend's ``UnboxMode.STRICT`` refuses."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            xs = [x * 2.0 for x in xs]
            return xs

        out = CompToLoop.apply(f.ast, temp_id=NamedId('acc'))
        assert re.search(r'\bacc\w* = fp\.empty', out.format())
        assert 'xs = fp.empty' not in out.format()
        assert _agree(f, [1.0, 2.0])

    def test_a_nested_comprehension_allocates_into_its_slot(self):
        """``[[...] for ...]`` lowers in two passes: the outer one turns the
        inner into ``acc[i] = [...]``, and that slot is the place the inner's
        loops write into.  An accumulator here would be a second name on the
        list ``acc[i]`` holds."""
        @fp.fpy(ctx=fp.FP64)
        def f(rows: list[fp.Real], cols: list[fp.Real]) -> list[list[fp.Real]]:
            return [[c for c in cols] for _ in rows]

        out = f.ast
        for _ in range(3):
            if not CompToLoop.sites(out):
                break
            out = CompToLoop.apply(out, temp_id=NamedId('acc'))
        assert _count(out, ListComp) == 0
        src = out.format()
        # one accumulator only -- the outer, which is in a `return`; the inner
        # allocates into the slot the outer's loop stores to
        assert len(re.findall(r'\bacc\w* = fp\.empty', src)) == 1
        assert re.search(r'\bacc\w*\[\w+\] = fp\.empty', src)
        assert _agree(f, [1.0, 2.0], [3.0, 4.0])

    def test_an_element_reading_the_slots_base_keeps_its_accumulator(self):
        """The inner loops overwrite ``out[i]`` before the element runs, so an
        element reading ``out`` must read a list the fill would have
        destroyed."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> list[list[fp.Real]]:
            out = fp.empty(len(xs), 1)
            out[0][0] = 5.0
            for i in range(len(xs)):
                out[i] = [out[0][0] + x for x in xs]
            return out

        lowered = CompToLoop.apply(f.ast, temp_id=NamedId('acc'))
        # a temporary of its own, not a fill of `out[i]`
        assert re.search(r'\bacc\w* = fp\.empty', lowered.format())
        assert _agree(f, [1.0, 2.0])

    def test_a_comprehension_in_an_iterable_does_not_claim_the_target(self):
        """Only the assignment's own right-hand side may fill ``zs``; the
        comprehension inside its iterable is a different list.  An iterable is
        sealed, so that one is lowered by the second run."""
        @fp.fpy(ctx=fp.FP64)
        def f(xss: list[list[fp.Real]]) -> list[fp.Real]:
            zs = [r[0] for r in [q for q in xss]]
            return zs

        once = CompToLoop.apply(f.ast)
        assert _count(once, ListComp) == 1
        out = CompToLoop.apply(once)
        assert _count(out, ListComp) == 0
        assert _count(out, Empty) == 2      # one fills `zs`, one the inner list
        assert _agree(f, [[1.0, 2.0], [3.0]])

    def test_a_range_iterable_is_not_bound_to_a_temp(self):
        """A name holds a *value*, so a `range` bound to one has to be
        materialised -- and over a real bound there is no list to materialise,
        only a counted loop.  Left inline, it stays fused."""
        @fp.fpy(ctx=fp.FP64)
        def f() -> list[fp.Real]:
            return [x + 1.0 for x in range(5)]

        out = CompToLoop.apply(f.ast)
        src = out.format()
        assert not re.search(r'\bt\w* = range', src)
        assert 'range(5)' in src
        assert _agree(f)

    def test_a_range_from_zero_is_its_own_write_index(self):
        """`range(n)` counts from 0 by 1, so the target indexes the write and
        no counter is carried: each iteration writes its own element."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            return [xs[i] * 2.0 for i in range(3)]

        src = CompToLoop.apply(f.ast).format()
        assert re.search(r'for i in range\(3\):\n\s+\w+\[i\] = ', src)
        assert _agree(f, [1.0, 2.0, 3.0])

    def test_a_range_over_an_expression_binds_its_operands(self):
        """`range(len(xs))` binds `len(xs)`, not the range: evaluated once, and
        still a counted loop whose target is the write index."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> list[fp.Real]:
            return [xs[i] * 2.0 for i in range(len(xs))]

        src = CompToLoop.apply(f.ast).format()
        assert not re.search(r'\bt\w* = range', src)
        assert re.search(r'for i in range\(t\w*\):\n\s+\w+\[i\] = ', src)
        assert _agree(f, [1.0, 2.0, 3.0])

    @pytest.mark.parametrize('f', [_from_one, _down])
    def test_index_ranges_counts_the_trip(self, f):
        """With `index_ranges`, a loop over `range(a, b, s)` counts its trip
        `k` from zero and binds the target to `a + s * k`."""
        src = CompToLoop.apply(f.ast, index_ranges=True).format()
        assert re.search(r'for \w+ in range\(len\(range\([^)]*\)\)\):', src)
        assert _agree(f, [float(x) for x in range(8)], index_ranges=True)

    def test_a_non_range_iterable_still_binds(self):
        """The temp evaluates an iterable once and keeps the loop bound out of
        reach of the source name; only a `range` over atoms needs neither."""
        out = CompToLoop.apply(_one.ast)
        assert re.search(r'\bt\w* = xs', out.format())

    def test_does_not_mutate_the_input(self):
        CompToLoop.apply(_one.ast)
        assert _count(_one.ast, ListComp) == 1

    def test_temp_id_names_the_iterable_binding(self):
        out = CompToLoop.apply(_one.ast, temp_id=NamedId('src'))
        assert 'src = xs' in out.format()


# ----------------------------------------------------------------------
# A dependent clause list is left alone


class TestDependentClauses:
    def test_a_later_iterable_runs_once_per_element(self):
        """`nonempty(ys)` runs once per `a`, so never over an empty `xs`;
        bound before the loops, it raised where the program returned `[]`."""
        @fp.fpy
        def nonempty(ys: list[fp.Real]) -> list[fp.Real]:
            assert len(ys) > 0
            return ys

        @fp.fpy
        def f(xs: list[fp.Real], ys: list[fp.Real]) -> list[fp.Real]:
            return [a + b for a in xs for b in nonempty(ys)]

        assert _agree(f, [], [])
        assert _agree(f, [1.0, 2.0], [3.0])
        why = CompToLoop.refusals(f.ast, dependent=False)
        assert len(why) == 1 and 'not an atom' in why[0][1]

    @pytest.mark.parametrize('f', ['_ragged', '_ragged3'])
    def test_opting_out_leaves_a_dependent_clause_list_alone(self, f):
        """`[b for a in xss for b in a]` has length `sum(len(a) for a in xss)`,
        not a product, so lowering it costs a materialised row per outer
        element.  A consumer that would rather have the comprehension says so,
        and the pass leaves it exactly as it was."""
        func = {'_ragged': _ragged, '_ragged3': _ragged3}[f]
        assert CompToLoop.sites(func.ast, dependent=False) == []
        why = CompToLoop.refusals(func.ast, dependent=False)
        assert len(why) == 1 and 'mentions an earlier' in why[0][1]
        assert CompToLoop.apply(func.ast, dependent=False).is_equiv(func.ast)

    @pytest.mark.parametrize('f,args', [
        ('_ragged', ([[1.0, 2.0], [], [3.0]],)),
        ('_ragged3', ([[[1.0], [2.0, 3.0]], [], [[4.0]]],)),
    ])
    def test_a_dependent_clause_list_lowers_by_default(self, f, args):
        """Builds the rows, adds up their lengths, then flattens -- the rewrite
        ``expansion.rst`` prescribes.  Only the *first* clause is peeled
        per pass, so the rest become one nested comprehension that a later pass
        takes."""
        func = {'_ragged': _ragged, '_ragged3': _ragged3}[f]
        ast = func.ast
        for _ in range(8):
            if not CompToLoop.sites(ast):
                break
            ast = CompToLoop.apply(ast)
        assert _count(ast, ListComp) == 0
        assert CompToLoop.refusals(ast) == []
        got = _vals(Function(ast, runtime=func.runtime)(*args))
        assert got == _vals(func(*args))

    def test_opting_out_is_the_only_way_to_keep_one(self):
        """A pass that leaves one comprehension behind leaves its caller the
        whole comprehension problem, so declining has to be asked for."""
        assert CompToLoop.sites(_ragged.ast) != []
        assert CompToLoop.sites(_ragged.ast, dependent=False) == []

    def test_dependent_binds_its_iterable_under_temp_id(self):
        """The first clause's iterable is bound here like any other -- the rest
        go into the nested comprehension and are bound when it is lowered."""
        out = CompToLoop.apply(_ragged.ast, temp_id=NamedId('src'))
        assert 'src = xss' in out.format()

    def test_left_alone_is_not_an_error(self):
        """The pass never raises over a comprehension it does not lower; a
        caller that needs none left checks `refusals` itself."""
        out = CompToLoop.apply(_ragged.ast, dependent=False)   # no exception
        assert _count(out, ListComp) == 1

    def test_dependence_is_a_free_variable_check_not_a_syntactic_one(self):
        """`range(len(a))` mentions `a`, so it is dependent even though it is
        not the bare target."""

        @fp.fpy(ctx=fp.FP64)
        def f(xss: list[list[fp.Real]]) -> list[fp.Real]:
            return [a[i] for a in xss for i in range(len(a))]

        assert CompToLoop.sites(f.ast, dependent=False) == []

    def test_an_independent_clause_that_merely_looks_dependent_lowers(self):
        """`range(k)` reads an outer name, not an earlier target."""

        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real], k: fp.Real) -> list[fp.Real]:
            with fp.INTEGER:
                n = fp.round(k)
            return [x for x in xs for _ in range(n)]

        assert len(CompToLoop.sites(f.ast)) == 1
        assert _agree(f, [1.0, 2.0], 2.0)


# ----------------------------------------------------------------------
# Reaching a comprehension-free program


class TestFixpoint:
    def test_a_nested_comprehension_clears_after_a_second_pass(self):
        """The inner one has no statement slot until the outer is lowered."""

        @fp.fpy(ctx=fp.FP64)
        def f(xss: list[list[fp.Real]]) -> list[list[fp.Real]]:
            return [[x * 2.0 for x in a] for a in xss]

        once = CompToLoop.apply(f.ast)
        assert _count(once, ListComp) == 1      # the inner one, now in a slot
        assert _count(CompToLoop.apply(once), ListComp) == 0
        assert _agree(f, [[1.0, 2.0], [3.0]])


# ----------------------------------------------------------------------
# Refusals


class TestRefusals:
    def test_a_comprehension_with_no_statement_slot(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real], p: bool) -> list[fp.Real]:
            return [x * x for x in xs] if p else xs

        assert CompToLoop.sites(f.ast) == []
        why = CompToLoop.refusals(f.ast)
        assert len(why) == 1 and 'no statement-level position' in why[0][1]
        assert CompToLoop.apply(f.ast).is_equiv(f.ast)

    def test_naming_a_refused_comprehension_by_cursor_says_why(self):
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real], p: bool) -> list[fp.Real]:
            return [x * x for x in xs] if p else xs

        cursor, _ = CompToLoop.refusals(f.ast)[0]
        with pytest.raises(TransformDeclined, match='no statement-level position'):
            CompToLoop.apply(f.ast, where=cursor)

    def test_a_short_circuited_operand_is_refused(self):
        """The tail runs only where `c` holds; hoisted, it raised where the
        program returned `False`."""
        @fp.fpy
        def f(xs: list[fp.Real], c: bool) -> bool:
            return c and len([_needs_positive_g(x) for x in xs]) > 0

        assert CompToLoop.sites(f.ast) == []
        assert CompToLoop.apply(f.ast).is_equiv(f.ast)
        assert f([-1.0], False) is False

    def test_a_left_operand_is_not_overtaken(self):
        """The loop lands above the statement, so `g(y)` is named first;
        otherwise `h` would run before it."""
        @fp.fpy
        def f(y: fp.Real, xs: list[fp.Real]) -> bool:
            return _needs_positive_g(y) == (len([_needs_positive_h(x) for x in xs]) > 0)

        out = CompToLoop.apply(f.ast)
        assert _count(out, ListComp) == 0
        with pytest.raises(AssertionError) as before:
            f(-1.0, [-1.0])
        with pytest.raises(AssertionError) as after:
            Function(out, runtime=f.runtime)(-1.0, [-1.0])
        assert 'g' in str(before.value)
        assert str(after.value) == str(before.value)

    def test_a_slot_fill_needs_atomic_indices(self):
        """Every write repeats the indices; a non-atomic one is named once and
        the comprehension filled into a temporary instead."""
        @fp.fpy(ctx=fp.FP64)
        def f(zs: list[list[fp.Real]], i: int, xs: list[fp.Real]) -> list[list[fp.Real]]:
            zs[i + 0] = [x for x in xs]
            return zs

        out = CompToLoop.apply(f.ast)
        assert _count(out, ListComp) == 0
        assert out.format().count('i + 0') == 1
        assert _vals(Function(out, runtime=f.runtime)([[0.0]], 0, [1.0, 2.0])) == [[1.0, 2.0]]

    def test_rejects_non_funcdef(self):
        with pytest.raises(TypeError):
            CompToLoop.apply(_one)  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# The `where` contract


class TestWhere:
    def test_a_site_left_in_place_is_named_not_overtaken(self):
        """`where=1` lowers only the second comprehension, so the operand that
        runs before it is bound to a name first; `where=0` needs nothing."""
        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real], ys: list[fp.Real]) -> fp.Real:
            return len([x for x in xs]) + len([y for y in ys])

        assert len(CompToLoop.sites(f.ast)) == 2
        second = CompToLoop.apply(f.ast, where=1)
        assert _count(second, ListComp) == 1
        assert second.body.stmts[0].expr.format() == 'len([x for x in xs])'
        first = CompToLoop.apply(f.ast, where=0)
        assert _count(first, ListComp) == 1
        assert '[y for y in ys]' in first.body.stmts[-1].format()
        assert _agree(f, [1.0], [2.0, 3.0])

    def test_sites_are_comprehensions(self):
        found = CompToLoop.sites(_one.ast)
        assert all(isinstance(c, ExprCursor) for c in found)
        assert [type(c.resolve()).__name__ for c in found] == ['ListComp']


# ----------------------------------------------------------------------
# Precision: the point of the exercise is to lose nothing


class TestPrecision:
    @staticmethod
    def _probe(ast):
        from fpy2.ast.fpyast import ListTypeAnn, RealTypeAnn

        ast.args[0].type = ListTypeAnn(RealTypeAnn(None, None), 3, None)
        size = ArraySizeInfer.analyze(ast).ret_size
        fmt = FormatInfer.analyze(ast)
        ret = ast.body.stmts[-1].expr
        return (
            concrete_size(size.size) if isinstance(size, ListSize) else None,
            str(fmt.by_expr.get(ret)),
        )

    def test_the_lowered_form_matches_the_comprehension(self):
        """Element format *and* length survive, which is what makes lowering
        free: `Empty` starts at the bottom of the type and each `IndexedAssign`
        joins the stored value back in."""

        @fp.fpy(ctx=fp.FP64)
        def comp(xs: list[fp.Real]) -> list[fp.Real]:
            return [x * x for x in xs]

        assert self._probe(CompToLoop.apply(comp.ast)) == self._probe(comp.ast)


# ----------------------------------------------------------------------
# Compound statements: a sub-expression is not always a place to hoist to
#
# Regressions.  `SiteRewriter._visit_block` clears `_replaced` for every
# statement of a nested block, so a rewrite in the *enclosing* statement's own
# sub-expression was recorded and then lost -- and for a `while` condition the
# hoist is not even sound.


class TestCompoundStatements:
    def test_a_while_condition_is_refused(self):
        """A `while` condition is re-evaluated every iteration, so a loop
        hoisted before the `while` freezes it at its first value.  Measured: it
        turned a terminating loop into an out-of-bounds slice."""

        @fp.fpy(ctx=fp.FP64)
        def shrink(xs: list[fp.Real]) -> fp.Real:
            n = 0.0
            while len([x for x in xs]) > 1:
                xs = xs[1:]
                n = n + 1
            return n

        assert CompToLoop.sites(shrink.ast) == []
        why = CompToLoop.refusals(shrink.ast)
        assert len(why) == 1 and '`while` condition' in why[0][1]
        assert CompToLoop.apply(shrink.ast).is_equiv(shrink.ast)
        assert _agree(shrink, [1.0, 2.0, 3.0])

    @pytest.mark.parametrize('build', ['for_iterable', 'if_cond'])
    def test_an_evaluated_once_position_lowers_and_records_its_edit(self, build):
        """A `for` iterable and an `if` condition each run exactly once, so
        hoisting out of them is sound -- but the edit has to survive the nested
        block walk, or every later statement mis-forwards."""

        if build == 'for_iterable':
            @fp.fpy(ctx=fp.FP64)
            def f(xs: list[fp.Real]) -> fp.Real:
                a = 0.0
                for y in [x * 2.0 for x in xs]:
                    a = a + y
                return a
        else:
            @fp.fpy(ctx=fp.FP64)
            def f(xs: list[fp.Real]) -> fp.Real:
                a = 0.0
                if sum([x for x in xs]) > 0.0:
                    a = 1.0
                return a

        assert len(CompToLoop.sites(f.ast)) == 1
        log = CompToLoop.apply_with_edits(f.ast)
        assert len(log.edits) == 1, 'the rewrite fired but recorded nothing'
        assert _count(log.result, ListComp) == 0
        assert _agree(f, [1.0, 2.0, 3.0])

    def test_a_statement_after_the_rewrite_forwards(self):
        """What the edit log is for: a cursor taken before the pass still names
        the same statement afterwards."""
        from fpy2.transform import StmtCursor

        @fp.fpy(ctx=fp.FP64)
        def f(xs: list[fp.Real]) -> fp.Real:
            a = 0.0
            if sum([x for x in xs]) > 0.0:
                a = 1.0
            b = a + 1.0
            return b

        log = CompToLoop.apply_with_edits(f.ast)
        before = StmtCursor(f.ast, log.edits[0].block_path.stmt(2))
        assert log.forward(before).resolve().is_equiv(before.resolve())
