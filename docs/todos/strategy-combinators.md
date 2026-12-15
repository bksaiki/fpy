# Strategies: grouped modules and combinators

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.  Roadmap item 5 of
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

`fpy2/strategies` holds 28 strategies in 26 modules, re-exported flat from
`fpy2.strategies`.  A module is one public function: a numpy-style docstring
(the user documentation) and a body of a few lines calling its transform.
Module names are noun-first (`neg_zero_unfold.py` holds `unfold_neg_zero`)
because a module named after its function would be shadowed by it: `from
.split_round import split_round` in `__init__` rebinds
`fpy2.strategies.split_round` from the submodule to the function.  The docs
page (`docs/source/strategies.rst`) lists the strategies alphabetically.

There are no combinators: a schedule that tries a step, repeats one, or applies
one at each site writes the loop and the `try` itself.

How strategies report outcomes, which the combinators build on:

| situation | outcome |
|---|---|
| a cursor `where` naming a site the strategy refuses | `TransformDeclined` |
| an integer `where` past the admitted sites (refused sites take no index) | `TransformReferenceError` |
| a `where` whose site an earlier step consumed or rewrote | `TransformReferenceError` |
| `where=None` with nothing to do | a new `Function`, structurally equal (`FuncDef.is_equiv`) |

## Design

### Grouped modules

Each strategy moves, docstring verbatim, into one of three modules.  A group
module never shares a name with a function in it, so names stay plain and
nothing is shadowed.

```
fpy2/strategies/
    __init__.py      # re-exports every name, as now
    combinators.py   # new
    loops.py         # split, unroll_for, unroll_while, comp_to_loop, elim_iter,
                     #   unfold_enumerate, unfold_zip, fuse, hoist_invariant
    normalize.py     # to_anf, to_hoistable, single_exit, simplify, simplify_if,
                     #   close, monomorphize, inline, lift_context, drop_asserts
    rounding.py      # insert_round, elim_round, split_round, unfold_special,
                     #   unfold_overflow, unfold_neg_zero, float_to_fixed,
                     #   rescale_fixed, hoist_scale
    sites.py         # sites, refusals
```

Larger files (about 1,000 lines each, mostly docstrings) are the price of
plain names.  Borderline placements: `hoist_invariant` and `fuse` in loops,
`hoist_scale` in rounding, `lift_context` in normalize.  No strategy imports
another; `sites.py` imports 15 of them by module, so its imports follow the
move, and `iter_unfold.py`'s private `_unfold` moves with `unfold_enumerate`
and `unfold_zip`.

### Combinators

The standard set, with Exo 2's spellings where Exo has one (it is the Python
precedent: `exo/stdlib/higher_order.py`).

```python
type Strategy[**P] = Callable[Concatenate[Function, P], Function]

def attempt[**P](op: Strategy[P]) -> Strategy[P]: ...
def repeat[**P](op: Strategy[P], at_most: int | None = None) -> Strategy[P]: ...
def predicate[**P](
    op: Strategy[P], pred: Callable[Concatenate[Function, P], bool],
) -> Strategy[P]: ...
def foreach[**P](
    op: Strategy[P],
) -> Callable[Concatenate[Function, Iterable[Cursor], P], Function]: ...
def seq(*steps: Callable[[Function], Function]) -> Callable[[Function], Function]: ...
def first(*steps: Callable[[Function], Function]) -> Callable[[Function], Function]: ...
```

```python
f = attempt(split_round)(f, FP32, where=c)
f = repeat(seq(simplify_if, simplify))(f)
f = foreach(unfold_overflow)(f, sites(unfold_overflow, f))
f = first(lambda f: split_round(f, FP32, where=c),
          lambda f: split_round(f, RTO32, where=c))(f)
```

| combinator | meaning | precedent |
|---|---|---|
| `attempt(op)` | `op`, or the program unchanged if it declines | Exo `attempt`; `try` elsewhere |
| `repeat(op, at_most=None)` | `op` until the program stops changing or `op` declines; at most `at_most` passes | Stratego, ELEVATE, Lean, Exo `repeat` (until failure); rewriting's `normalize` (until unchanged) |
| `predicate(op, pred)` | `op` only where `pred(f, *args, **kwargs)` holds | Exo `predicate` |
| `foreach(op)` | `op` at each cursor of a list, in order | Exo `apply`; MLIR `transform.foreach` |
| `seq(*steps)` | each in turn | ELEVATE `seq`; Lean `;` |
| `first(*steps)` | the first that does not decline | Lean / Coq `first`; Stratego `<+` |

- **Arguments are forwarded**, as in Exo: a combinator takes a strategy and
  returns one with the same parameters, so the arguments arrive with the
  program, at the call.  Binding them beforehand (`functools.partial`) fails on
  two counts: the program is the first positional parameter, so `partial`
  binds only by keyword; and a `where` usually comes from the program being
  scheduled (`sites`, `find`), so it does not exist until the call.
- **`ParamSpec` keeps them checked**: `attempt(split_round)` is checked against
  `split_round`'s parameters, and the single-strategy combinators nest with
  `P` intact (`attempt(repeat(split_round, at_most=3))`).  A prototype
  type-checks every use above and rejects a missing argument, a misspelled
  keyword and a wrong type; only `foreach`'s own body needs a `type: ignore`,
  for the `where` it adds.
- **Failure is `TransformDeclined`.**  A `TransformReferenceError` propagates:
  it means the schedule named nothing.  So the combinators that catch failure
  (`attempt`, `first`) are for steps aimed with a cursor or at
  `where=None` -- an integer `where` aimed at a refused site names nothing.
- **`repeat` runs to a fixed point**: until a pass leaves the program
  unchanged -- `FuncDef.is_equiv` on the body and equal `FuncMeta`, since a
  pass may change only the context (`monomorphize`) -- or declines, which also
  leaves it unchanged.  It runs on the whole program and refuses a `where`:
  the first pass consumes the site a `where` names, so the second raises
  `TransformReferenceError` (a cursor) or rewrites another site (an index).  This is the transform-then-simplify loop -- the one `Simplify`
  runs internally over its sub-passes.  `at_most=None` is unbounded, as in
  Exo and Coq; `at_most=n` bounds a step that may not converge, and reaching
  `n` is a normal outcome.  `split_round` over a round-to-odd intermediate
  splits again on every pass (`rounding-axes.md`), while over a
  round-to-nearest one it converges after one; the docstring says to bound the
  former.
- **`seq` and `first` take plain steps** (`Function -> Function`), their steps
  having different parameters.  At the top level consecutive statements
  sequence; `seq` is for a sequence passed to another combinator, which only it
  can express: `attempt(seq(a, b))` returns the program from before `a` if `b`
  declines.
- **`foreach` passes `where` itself.**  Python's types cannot remove `where`
  from `P`; all 17 site-addressable strategies default it, so callers omit it,
  and `foreach` raises `TypeError` if one is passed.
- **`foreach` needs sites in separate statements.**  Strategies forward an
  ancestor's cursor (`Function.rebase`), but not into a statement a step
  rewrote: with `(x / y) / z`, rewriting one division invalidates the cursor at
  the other, and `foreach` raises the `TransformReferenceError` rather than
  skip the site and lose its work.  `to_anf` puts each operation in its own
  statement; the docstring says to run it first.
- **`apply` is avoided** as a name: FPy's transform classes have an `.apply`
  method (`SplitRound.apply`), and a free function beside it reads ambiguously.
- **No FPy-specific combinators.**  The candidates (anchored sequences, site
  filters, a checked step, a cleanup wrapper) reduce to the set above, a
  predicate, roadmap item 4's verification, or a one-line composition.  A site
  filter in particular is `foreach(predicate(op, pred))`: the predicate
  receives the `where` `foreach` passes.

## Phases

### Phase 1 - Grouped modules

Move the 28 strategies into `loops.py`, `normalize.py` and `rounding.py` as
above, with `_unfold`; delete their old modules; point `sites.py`'s imports at
the new modules; `__init__.py` re-exports the same names.  Docstrings and
bodies move unchanged; imports are merged per module.

Separate because it is a pure move: reviewable as "no function changed", which
bundling the combinators would obscure.

Tests: the existing strategy tests, unchanged; a check that every exported
function's source is byte-identical to before (`inspect.getsource`, before and
after, compared once by hand); the docs build, for autodoc.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/strategies
.venv/bin/sphinx-build -b html -q docs/source /tmp/fpy-docs
```

**Done.**  Generated by parsing each old module (`ast`), keeping its
definitions as verbatim text and merging its imports per group.  All 30
exported functions (28 strategies -- the plan first said 27 -- plus `sites` and
`refusals`) have byte-identical source.  One merged import was a duplicate:
`NamedId` came from `..ast` in `loop_split.py` and `..utils` in
`comp_lower.py`, the same class, so `loops.py` keeps the first.  The docs build
finds the 28 functions `strategies.rst` lists; `unfold_enumerate` and
`unfold_zip` were never listed there, which the page's rewrite after the last
phase fixes.

### Phase 2 - Combinators

New `fpy2/strategies/combinators.py` with `Strategy`, `attempt`, `repeat`,
`predicate`, `foreach`, `seq` and `first`, exported from `fpy2.strategies`.
`test_wrapper_contract.py` treats every lowercase export as a strategy taking
a `Function`; it excludes the combinators, which take strategies.

Tests, `tests/unit/strategies/test_combinators.py`, each on real strategies:

- `attempt` over a cursor at a refused site returns the program unchanged, and
  lets a `TransformReferenceError` through;
- `repeat` converges on `split_round` over a round-to-nearest intermediate,
  and over a round-to-odd one with `at_most=3` returns three splits; a whole-program step converges; a metadata-only change is kept; a `where`
  is refused;
- `predicate` gates a step on a condition of its arguments, and through
  `foreach` on its `where` (querying a site's format waits for roadmap item 6);
- `foreach` over `sites(unfold_overflow, f)` rewrites every site; `TypeError`
  for an explicit `where`; `TransformReferenceError` for two sites in one
  statement, and none after `to_anf`;
- `first` falls through a declined `split_round` to the next intermediate;
- `attempt(seq(a, b))` returns the program from before `a` when `b` declines;
- a nested `attempt(repeat(split_round, at_most=3))` takes the inner
  strategy's arguments.

mypy over the test file checks the `ParamSpec` typing.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/strategies/test_combinators.py tests/unit/strategies/test_wrapper_contract.py
.venv/bin/mypy fpy2/strategies tests/unit/strategies/test_combinators.py
```

**Done.**  Divergences and details: `repeat` returns the function from before
the pass that changed nothing, not that pass's output; `first` raises a
`TransformDeclined` chained to the last step's refusal.  An internal limit for
an unbounded `repeat` (raising after 100 passes) was implemented, then dropped
in review: no precedent has one, it made `at_most=None` and `at_most=100`
behave differently, and 100 was arbitrary.  `foreach`'s ignore is `type: ignore[arg-type]`.  The rollback
test uses real refusals: after `to_anf`, a round-to-odd split at the inner
division of an RTZ `(x / y) / z`, then a round-to-nearest one at the outer.

**Code review.**  Two `repeat` bugs: `is_equiv` ignores `FuncMeta`, so a
metadata-only change was discarded, and a `where` broke after one pass; both
fixed as described above, with tests that fail on the old code.  Style pass
over the moved modules: escaped quotes, one misindented call, two needless
temporaries, one long comment.  Docstring length is left for a separate pass.

### After the last phase

- **Code review**: `loops.py`, `normalize.py` and `rounding.py` moved verbatim
  in Phase 1, so the review brings them in line with the current code style
  guide.
- **Retiring this document**: after the review, `git rm` it, first folding the
  design decisions worth keeping into item 5 of `scheduling-language.md` --
  at least that there are no FPy-specific combinators, that failure is
  `TransformDeclined` alone, and that `repeat` has no internal limit.
- `docs/source/strategies.rst`: strategies under group headings (normalize,
  loops, rounding), and a combinators section.
- `scheduling-language.md`, item 5: done.
- `backend-triton.md` names the module `fpy2.strategies.if_simplify`; it
  becomes `fpy2.strategies.simplify_if`.
- Full suites and lint:

  ```
  .venv/bin/python -m pytest -n 8 tests/unit
  .venv/bin/python -m tests.infra
  .venv/bin/python -m tests.infra.backend.cpp
  PATH=$PWD/.venv/bin:$PATH make lint
  ```

## Open items

None: the discussion settled every question.
