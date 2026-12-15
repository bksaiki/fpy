# Strategies: inspection at a cursor

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.  Roadmap item 6 of
[scheduling-language.md](scheduling-language.md).

## Working policy

- **Pause after each phase for review.**  Do not begin the next phase until
  the current one has been looked at.
- **Do not commit.**  The working tree stays dirty; the repository owner
  commits.
- **Run only the tests relevant to the phase.**  The full suites run once,
  after the last phase.
- **Comments stay succinct**; process notes -- what was tried, what a phase
  decided -- belong here, not in source comments.
- **Design docs are synced after the last phase**, so they never describe an
  intermediate state.  Each phase records its decisions here instead.
- **Design docs stay succinct**: only what a reader needs to understand the
  current implementation.

## Context

A schedule obtains cursors from `sites(op, f)` and `fpy2.rewrite.find`, and
aims strategies with them, alone or through `foreach` and `predicate`.  It
cannot ask what a cursor names, beyond the syntax `cursor.resolve()` returns,
so it cannot choose among the cursors it has: "unfold specials only where the
format has NaN", or "split through FP32 where the operands fit, else FP64".

The facts exist, inside analyses keyed by expression:

| fact | analysis | lookup |
|---|---|---|
| rounding context | `ContextUse` | `find_scope_from_use(e).ctx`, only for an expression that consults the context; `scopes` keyed by the node that opens each |
| inferred format | `FormatInfer` | `by_expr[e]`, a `FormatBound` |
| value class (NaN, Inf, zero, finite) | `ValueClassInfer` | `by_expr[e]`, refined by dominating branches |

The backend already asks these privately: `_Scopes` in
`fpy2/backend/unfold_round.py` reads an expression's context and its operands'
formats, and `_split_arith` uses the formats to choose an intermediate.

An operation's own `by_expr` format is its context's format; the formats a
decision reads are its operands'.  `ExprCursor` has no way to name an operand:
`ExprPath.expr(field, index)` builds the path, and `subexprs(node)` lists a
node's `(field, index, child)` triples, but nothing joins them.

Every expression evaluates under a context, whether or not it consults it:
the analysis walks each one under its scope -- the function's, or the
innermost `with` body's, or ``REAL`` for a `with`'s own context expression --
and records only the consulting ones.  A scope's context is a `Context`, a
`PartialContext` (a constructor call with arguments known only at run time,
such as ``fp.MPFixedContext(n)``), or a fresh symbolic name.  Partial contexts
have in-tree consumers outside the analysis that makes them:
`digit_bound/infer.py`, `format_infer/analysis.py`, `backend/unfold_round.py`
and `backend/cpp/emitter.py`.

Prior work: Exo 2 (§4, "Inspection") exposes syntactic properties through
cursors -- names, literal values, declared precisions -- plus navigation
(`loop.hi()`, `loop.body()`), and builds richer queries in user code; the
MLIR Transform dialect's `transform.match.structured.*` matches structural
properties (rank, dims, element bit width).  Neither offers inferred facts.
FPy already has the syntactic part (`resolve()`); the inferred facts are the
FPy-specific part.

## Design

```python
# fpy2/transform/cursor.py
class ExprCursor:
    def children(self) -> list[ExprCursor]: ...

# fpy2/strategies/inspection.py
def context_at(func: Function, where: Cursor) -> Context | PartialContext | None: ...
def format_at(
    func: Function, where: Cursor, *, digit_bounds: bool = False,
) -> FormatBound: ...
def value_class_at(func: Function, where: Cursor) -> ValueClass | None: ...
```

```python
def has_nan(g: Function, where: Cursor) -> bool:
    ctx = context_at(g, where)
    return isinstance(ctx, MPBFloatContext) and ctx.enable_nan

f = foreach(predicate(unfold_special, has_nan))(f, sites(unfold_special, f))

ops = [format_at(f, c) for c in site.children()]
```

- **A query returns what the analysis knows, in the analysis's own types.**
  The point of inspection, after Exo 2, is that a library in user space can
  make the decisions in-tree code makes; hiding a form in-tree code reads --
  a `PartialContext`, a `SetFormat` -- would make some of them impossible.
  The cost is a type test in a predicate, which is honest: a partial context
  has no `enable_nan` to read.
- **Queries filter cursors.**  They take a cursor and return a fact; choosing
  is the caller's, by a comprehension or `predicate`.  `sites` keeps its
  meaning -- what `where=None` would rewrite -- and the queries compose with
  `find` as well.
- **Each query re-runs its analysis** on `func` and looks the node up, as item
  3 decided over carrying results through rewrites.  The cursor is forwarded
  first (`func.forward`), so one taken from an earlier program works, and one
  whose expression was rewritten raises `TransformReferenceError`.
- **No caching.**  Measured on an unrolled loop with ten rounding sites:
  `ContextUse` 0.9 ms, `FormatInfer` 8.7 ms, `ValueClassInfer` 5.0 ms.
  `Function` is immutable, so a per-program cache stays sound if a schedule
  ever needs one.
- **Expression cursors only**: all three facts belong to expressions.  The
  signatures take any `Cursor`, since that is what `sites` returns (the kind
  depends on the strategy), and a statement or region cursor raises
  `TypeError` at run time.
- **`context_at` answers for any expression**: the context of its enclosing
  scope, found from the cursor's path through `ContextUse.scopes`, so the
  analysis is unchanged.  It returns the context, not its format: a decision
  also reads the rounding mode (`split_round`'s intermediates; `insert_round`
  and `split_round` refuse a stochastic context).  `None` only for a symbolic
  context -- an unannotated function's body, ``with ctx:`` over an argument --
  whose fresh name (``ctx0``) carries nothing a schedule can read.
- **`format_at` returns the raw `FormatBound`**, analysis-only forms included:
  `SetFormat` (a known finite set of values, more precise than any covering
  `Format`), `VarFormat` (an unresolved kind), and the structural
  `TupleFormat` / `ListFormat`.  The docstring lists them.
- **`children()` lists every child expression**, in `subexprs` order: an
  operation's operands, a call's arguments, a ternary's three parts.  The
  standard AST term; `operands` would refuse every non-operation.
- **`format_at` needs formats to infer**: arguments carrying no context have
  none, so run `monomorphize` first, as `split_round` already asks.
- **The backend's `_Scopes` stays.**  It works on a `FuncDef` inside the
  compiler; moving it onto these queries is a refactor outside this item.
- **Re-export `ValueClass` and `PartialContext`** from `fpy2.strategies`, so
  a schedule needs no import from the analysis layer.  Formats and contexts are
  already in `fpy2`; the analysis-only format forms stay in
  `fpy2.analysis.format_infer`.
- **Free functions, not cursor methods.**  Exo 2 puts inspection on cursors
  (`loop.hi()`), but a query needs the current `Function` to forward the
  cursor to, so a method would take it anyway (`c.context(f)`); free functions
  also match `sites` and `refusals`.

## Phases

### Phase 1 - `ExprCursor.children`

Add `ExprCursor.children()` in `fpy2/transform/cursor.py`: one `ExprCursor`
per `subexprs(self.resolve())` triple, at `self.path.expr(field, index)`.

Separate because it is the transform layer's change, reviewable on its own,
and Phase 2's operand queries build on it.

Tests, in `tests/unit/transform/test_expr_cursor.py`: the children of a binary
operation, an n-ary call and a ternary resolve to its operands in order; a
leaf has none; a child cursor forwards like any other.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/transform/test_expr_cursor.py tests/unit/transform/test_cursor.py
```

**Done.**  As planned; the order is `subexprs`', which is evaluation order.

### Phase 2 - Queries

New `fpy2/strategies/inspection.py` with `context_at`, `format_at` and
`value_class_at`; export them, `ValueClass` and `PartialContext` from
`fpy2.strategies`.  Each
checks `func` is a `Function` and `where` an `ExprCursor`, forwards and
resolves the cursor, runs its analysis on `func.ast`, and looks the node up.
`test_wrapper_contract.py` excludes the queries: they take a cursor and return
no `Function`.

Tests, `tests/unit/strategies/test_inspection.py`, each on real programs:

- `context_at` gives the enclosing scope's context at a rounding site, under
  a nested `with`, and at a comparison, which consults none; ``REAL`` at a
  `with`'s own context expression; a `PartialContext` under
  ``fp.MPFixedContext(n)``; `None` in an unannotated function;
- `format_at` of a site's children after `monomorphize` gives the argument
  formats; a `SetFormat` for a value from a short constant ``range``;
  `digit_bounds=True` runs the digit-bound inference;
- `value_class_at` excludes NaN from an operand under an ``fp.isnan`` guard's
  false arm, and is the top class without one;
- a cursor from an earlier program is forwarded; one into a rewritten
  statement raises `TransformReferenceError`;
- `TypeError` for a `FuncDef` and for a statement cursor;
- `foreach(predicate(unfold_special, ...))` rewrites only the sites whose
  context has NaN.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/strategies/test_inspection.py tests/unit/strategies/test_wrapper_contract.py
.venv/bin/mypy fpy2/strategies fpy2/transform tests/unit/strategies/test_inspection.py
```

**Done.**  Divergences: the queries take `Cursor` rather than `ExprCursor`, so
``context_at(f, sites(op, f)[0])`` type-checks; the expression-only check
moved to run time.  An `IEEEContext` has no `enable_nan` (an IEEE format
always has NaN), so the design's example predicate tests for a bounded float
context, and the filtering test uses two `MPBFloatContext`s differing in
`enable_nan`; see Open items.  The `TypeError` test caught `context_at`
reading `func.ast` before checking `func`.

### After the last phase

- `docs/source/strategies.rst`: an Inspection section after Cursors.
- `scheduling-language.md`, item 6: done, with the decisions worth keeping
  folded in; then `git rm` this document.
- Full suites and lint:

  ```
  .venv/bin/python -m pytest -n 8 tests/unit
  .venv/bin/python -m tests.infra
  .venv/bin/python -m tests.infra.backend.cpp
  PATH=$PWD/.venv/bin:$PATH make lint
  ```

## Open items

### Should `format_at` run digit-bound inference?

`FormatInfer.analyze` takes `use_digit_bounds=False` by default; the Triton
backend turns it on.  It tightens formats by solving for the digits a value
needs, at a cost: measured at 233 ms against 9 ms on an unrolled loop with ten
rounding sites, and 7.7 ms against 1.0 ms on a small fixed-point program --
with no tighter format on either.  A schedule choosing an intermediate may
want the tight bound; one asking whether a format has NaN does not.
Provisional: a keyword, `digit_bounds=False` by default, since only the caller
knows which it needs.  Reopen if every use turns it on (make it the default)
or none does (drop the keyword).

### Should a schedule ask "can this context hold NaN?" uniformly?

Contexts state their specials differently: `MPBFloatContext` and the
fixed-point contexts carry `enable_nan` / `enable_inf`, while an
`IEEEContext` has no such attribute, its format always holding both.  So a
predicate like ``ctx.enable_nan`` works on some contexts and raises on others.
`fpy2/analysis/value_class.py` already answers it uniformly:
`representable_classes(ctx)` gives the `ValueClass` flags a context can
produce.  Exporting it from `fpy2.strategies` would make the example
``ValueClass.NAN in representable_classes(ctx)``.  Provisional: leave it out
of this item.  Reopen with the first schedule that needs it across context
kinds.
