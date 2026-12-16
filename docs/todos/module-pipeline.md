# Module: per-function updates and memoized analyses

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.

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

`fpy2/module.py` holds `Module`, the unit the backends compile: public entries
(`add`), privates discovered through their call graphs, and a memoized
call-graph view.  A module never changes a function it holds: `add` only
extends membership, and `map` builds a new module.

Two pipeline styles do not meet:

| | unit | transforms | tracks |
|---|---|---|---|
| strategies (`fpy2.strategies`) | `Function` | one function, `Function -> Function` | edit logs, cursor forwarding |
| `Module.map` | `Module` | every function, `(Module, FuncDef) -> FuncDef` | nothing |

So a schedule cannot target one function of a module, and passes share no
analysis results.  Every `map` call in `fpy2` (about fifteen, in the C++,
Triton and FPCore backends) ignores the module argument: `lambda _m, fd: ...`.

**Analysis dominates compile time, and a third of it repeats.**  Measured over
the C++ corpus (221 functions, `tests/infra/backend/cpp.py`'s `corpus()`),
timing each analysis call exclusive of the analyses it calls:

| | time | share of compile |
|---|---|---|
| compile | 8.7 s | |
| analysis | 7.5 s | 85% |
| repeated on the same `FuncDef` object | 0.9 s | 10% |
| repeated on a structurally equal `FuncDef` | 2.4 s | 27% |

The repeats are small analyses run many times: `ReachingDefs`, `DefineUse`
and `LiveVars` 8,951 calls each, `TypeInfer.check` 3,925 -- about forty runs
per function.  Most happen *inside* one pass: `Simplify` loops over its
sub-passes, each re-analyzing a function the previous one left alone.
`FormatInfer` is the largest cost (4.8 s) but mostly runs on changed
functions (0.34 s repeated).  The repeated calls take no parameters or only
hashable ones (`def_use=`); the calls passed an analysis result that cannot be
hashed (`type_info=`, `array_size=`, `value_classes=`) are mostly
`FormatInfer`, `ArraySizeInfer` and `Alias`.

**Identity is never preserved.**  `_RebindCalls` with an empty mapping, a
no-op `Simplify`, and an identity `map` each return a new `FuncDef`, and
`Simplify`'s loop keeps a sub-pass's output even when the sub-pass reports no
change.  Results are keyed by node identity (`by_expr[e]`), so a cached result
for the old `FuncDef` is useless for an equal new one: the 27% is reachable
only if a pass that changes nothing hands back its input.
`test_rewires_calls_to_transformed_callees` currently asserts the opposite, that
an identity `map` yields new `Function`s.

**Most analysis results are unhashable**: `TypeAnalysis` is a frozen dataclass
with `dict` fields, and `LiveVars`, `Defs`, `ArraySize`, `Alias`,
`ValueClass` and `Format` results are dataclasses with `eq` and no `frozen`.
Only `DefineUse`, `ContextUse` and `ReachingDefs` results hash, by identity.

**Passes look deterministic.**  The C++ corpus compiled under
`PYTHONHASHSEED=1` and `=2` emits byte-identical code for all 237 functions.

**Call targets compare by identity.**  `Call.is_equiv` compares `Call.fn` by
`Function` identity, so a caller rebuilt for a new callee never compares equal
to the old one.

**ASTs are immutable once built** (`AGENTS.md`), so a result computed for a
`FuncDef` stays valid for that object's lifetime.  `Module._rescan` exists only
to tolerate in-place AST edits, and nothing in `fpy2` calls it.

## Design

### Identity

- **A pass that changes nothing returns its input.**  `Module.map` and
  `Module.update` keep the old `Function` where `fn`'s result is structurally
  equal (`FuncDef.is_equiv` and equal `FuncMeta`, the test `repeat` uses).
  `_RebindCalls` returns its input when no call target is in its mapping.
  `Simplify`'s loop keeps a sub-pass's input when the sub-pass reports no
  change, so the next sub-pass analyzes the same object.  `StatementForm`'s
  sub-passes report nothing, so its result is covered by `map`'s comparison
  alone.
- **Passes are deterministic**: equal inputs give structurally equal outputs,
  fresh names included.  Identity preservation and the memo's byte-identity
  check both rest on it; Phase 2 checks it.
- **Staleness is identity.**  `Call.fn` is part of the AST, so a changed callee
  forces its callers to be rebuilt; "same `FuncDef`" therefore means "same
  function and same transitive callees".  No dependency tracking is needed.

### `map` and `update`

```python
class Module:
    def map(self, fn: Callable[[Function], Function]) -> Module: ...
    def update(self, func: Function, fn: Callable[[Function], Function]) -> Module: ...
```

```python
m = m.update(f, lambda g: split_round(g, fp.FP32, where=c))   # one function
m = m.map(simplify)                                            # every function
m = m.map(lambda f: f.with_ast(StatementForm.apply(f.ast)))    # a FuncDef transform
```

- **One level: `Function -> Function`.**  A transform lifts trivially
  (`f.with_ast(T.apply(f.ast))`), while a strategy cannot be lowered without
  losing its edit log; so `map` takes functions, and the compiler pipelines
  lift their transforms.
- **Closures, not forwarded arguments.**  The combinators forward because they
  return a strategy called later, whose `where` comes from the program it is
  called on.  `map` and `update` apply at once, so a closure carries
  everything -- as `seq` and `first` take plain steps.
- **`fn` names the callable** without prescribing where it comes from; `func`
  already means an FPy `Function`.
- **`update` is `map` on one function.**  Callers are rebuilt leaves-first to
  call the new version; privates are rediscovered from the publics, so a callee
  `fn` inlined away drops out; everything else keeps its identity.  A function
  registered under several names updates every entry.
- **A module records its repair.**  `map` and `update` already compute an
  old-to-new mapping to rebuild callers; the module they return keeps it, with
  a link to the module it came from.  So a handle taken before earlier updates
  resolves to its function, as a cursor resolves to its place: a rewritten
  function to its new version, an untouched one to itself, through each
  recorded repair in turn.  A function with no entry -- a callee inlined away
  -- raises `ValueError`, and so does any handle across `Specialize`, which
  builds a fresh module.  The mapping records what the module did, rather
  than inferring it from `Function.parent`, which any strategy sets.
- **Rebuilding a caller keeps its cursors.**  Rebinding `Call.fn` moves no
  statement or expression, so it is recorded as an `EditLog` with no edits and
  `exprs_preserved=True` (`Function.with_edits`), not `with_ast`: an expression
  cursor into the caller forwards and names the call to the new callee
  (checked).
- **`Module` stays a builder.**  `add` extends membership in place, which
  changes no function, so per-function results survive it; it already clears
  the module-wide `_derived` view.

### Analysis results and memoization

Each analysis is a function of its function and its parameters.  A
pre-analysis argument derived by a parameterless analysis (`def_use=`,
`type_info=`, `ctx_use=`, `partial_eval=`) only saves recomputation; one whose
analysis has parameters (`alias=`, `array_size=`, `value_classes=`) carries
them.  The minimal map:

| analysis | determined by |
|---|---|
| `DefineUse`, `Defs`, `ReachingDefs`, `LiveVars`, `CallGraph`, `Hoistability`, `Purity`, `PartialEval`, `TypeInfer.check`, `ContextUse` | `func` |
| `Reachability` | `func`, the `check_*` flags |
| `SyntaxCheck` | `func, free_vars, ignore_unknown, allow_wildcard` |
| `ArraySizeInfer` | `func, arg_sizes, seed_from_asserts` |
| `Alias` | `func, summaries, linked` |
| `Escape` | `func, summaries`, and the `alias` given |
| `ValueClassInfer` | `func`, and the `alias` given (default `Alias(func)`) |
| `FormatInfer` | `func, fn_fmt, digit_bound_params, use_digit_bounds`, the three limits, and the `array_size` and `value_classes` given; `pre_cache` is a memo, not an input |
| `DigitBoundInfer` | `func, view, params` |
| `StorageInfer.infer` | its inputs, which are other results: not keyed by a function |

- **A result records its inputs**: its `func`, its parameters, and the child
  results it was built from, as `FormatAnalysis` already keeps `type_info`,
  `ctx_use` and `array_size`.  A result is then valid for `fd` exactly when
  `result.func is fd`, and code holding one reads its children rather than
  recomputing them.
- **Analyses memoize on the `FuncDef`.**  Each `FuncDef` holds a table of its
  results, keyed by result class and parameters, and freed with it.  Not a
  weak map: every result records its `func`, which would keep a weak key alive.
  Each entry point calls `memoized(func, ResultClass, params, compute)`, which
  mypy checks: `compute` must return the result class named.
- **Nothing goes stale.**  A result hangs off the immutable input it was
  computed from, so there is no invalidation and no carry-over: a function
  `map` or `update` leaves alone is the same object, and its results come
  with it.  Strategies on a bare `Function` -- queries, `repeat` -- hit the
  memo too.
- **The key is parameters, never analyses.**  Derived arguments and memos
  (`summaries`, `pre_cache`) are left out; a parameter-carrying child
  contributes the parameters it records.  A call given an explicit
  `free_vars`, `fn_fmt` or `digit_bound_params` runs unmemoized.
- **Results are shared, so consumers must not mutate them.**  The C++ corpus
  compiled with the memo on and off must emit byte-identical code; that is the
  regression net for a consumer that writes into a result.
- **Derived arguments go, once the memo makes them free.**  `def_use=`,
  `type_info=`, `ctx_use=` and `partial_eval=` are passed at about 95 call
  sites across 26 files, and transforms and backends call `DefineUse.analyze`
  directly 41 times.  With the memo, calling the analysis returns the existing
  result, so the arguments save nothing and only admit a pre-analysis of the
  wrong function.  The parameter-carrying ones stay: they choose which
  parameters a child was computed with.  `FormatInfer`'s `PreAnalysisCache`,
  which memoizes its callee pre-analyses, may become redundant too.

### Cleanup

- **Remove `Module._rescan`**, its docstring paragraph, and its tests in
  `tests/unit/test_module.py` -- one of which writes into a registered
  function's AST.

## Phases

### Phase 1 - `Module` cleanup and the one `map`

Remove `_rescan` and its tests.  `map` takes `Callable[[Function], Function]`
and keeps each result as `fn` returns it; its callers in
`fpy2/backend/cpp/compiler.py`, `fpy2/backend/triton/compiler.py`,
`fpy2/backend/triton/normalize.py` and `fpy2/backend/fpc.py` lift their
transforms with `with_ast`, as do the tests that call `map`
(`tests/unit/test_module.py`, `tests/unit/analysis/test_format_infer.py`).
`test_transform_receives_the_module` goes with the module argument.

Separate because it is a signature change across the backends, reviewable as
"nothing behaves differently".

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_module.py tests/unit/backend tests/unit/analysis/test_format_infer.py
```

**Done.**  The call sites were sixteen, not fifteen: `Specialize`'s
argument-dropping step (`fpy2/transform/specialize.py`) also called `map`, and
ignored the module too.  Five more test files called `map` than listed
(`test_normalize`, `test_storage_infer`, `test_vectorize` under
`tests/unit/backend/triton`, and `test_specialize`, `test_inline` under
`tests/unit/transform`).  `map` raises `TypeError` when `fn` returns something
other than a `Function`.  `TestRescan` went with `_rescan`, including the
test that wrote into a registered function's AST.

### Phase 2 - Deterministic passes

Check that every pass the backends' pipelines run, and every strategy, is
deterministic: equal inputs give structurally equal outputs.  Two ways one can
fail: fresh names (`Gensym` counters, or names drawn from iteration over a
set), and iteration order over identity-hashed objects or strings, which
varies with addresses and `PYTHONHASHSEED`.  Fix what is not.  The corpus
already compiles identically under two hash seeds; what is left is each pass
applied twice in one process.

Separate because the next phases assume it: identity preservation compares a
pass's output with its input, and the memo's byte-identity check compares two
compiles that run different amounts of analysis.

Tests: each pipeline pass and strategy, applied twice to the same input over
the unit corpus, gives `is_equiv` results; the C++ corpus compiled under two
`PYTHONHASHSEED` values, and twice in one process, emits byte-identical code.
Record here each nondeterministic pass found and its fix.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_determinism.py
```

**Done.**  No pass was nondeterministic, so nothing needed fixing.  Checked
once in full: the 14 pipeline passes and 28 strategies applied twice to each
of the 237 corpus functions (9,878 applications); the 221 compiling functions
compiled twice in one process; and all 237 compiled under two hash seeds --
every pair identical.  The test samples every eighth corpus function and runs
in about 11 s: one case per pass and per strategy, a second compile, and a
compile under each of two seeds in a subprocess.  A pass that refuses a
function must refuse it the same way both times.

### Phase 3 - Identity preservation

`_RebindCalls` returns its input when no call target is in its mapping; `map`
keeps the old `Function` for an equal result; `Simplify`'s loop keeps a
sub-pass's input when it reports no change.

Separate because it changes no output but every later saving depends on it,
and it is measurable alone: rerun the corpus measurement and record the
same-object share here.

Tests: `test_rewires_calls_to_transformed_callees` inverts -- an identity `map`
keeps every `FuncDef` and `Function`; a map that changes one leaf rebuilds
exactly that leaf and its transitive callers; `Simplify.apply` of a simplified
function returns the same object.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_module.py tests/unit/strategies/test_simplify.py tests/unit/transform
```

**Done.**  `map` keeps a function `fn` leaves equal as the same object, and
`_RebindCalls` returns its input when no call target changes.  The identity
test caught one bug: a kept callee maps to itself in the repair mapping, and
counting that as a retarget rebuilt every caller; a retarget now means a
different target.  `test_returns_new_module_original_unchanged` now maps with
a real change, and `test_rewires_calls_to_transformed_callees` became
`test_a_changed_leaf_rebuilds_exactly_its_callers`, with an unrelated public
that keeps its identity.

The C++ corpus compiles byte-identically before and after (237 functions).
Repeats on the same `FuncDef` rose from 10% to 14% of compile time; repeats on
an equal one stayed at 27%.  So about 13 points of repeated analysis still run
on new-but-equal `FuncDef`s, rebuilt inside passes that report no status
(`StatementForm`'s sub-passes among them); Phase 6's memo reaches only the
same-object share.  No compile-time cost: best of three over the corpus,
14.9 s before, 15.0 s after.  (Absolute times differ from the Context table's
8.7 s, measured on an earlier tree; compare shares.)

### Phase 4 - `update`

`Module.update` as designed, callers rebuilt under an edit log; `map` and
`update` both record their repair, and `update` resolves its handle through
it.

Separate because it is the public API for strategies and depends only on
Phase 3's identity rule.

Tests, in `tests/unit/test_module.py`: `update` of a leaf rebuilds its callers
and nothing else; of a public registered under two names updates both; a
handle from two updates back resolves through the recorded repairs, to the
same object where its function was untouched; a callee inlined away, or a
handle from before `specialized()`, raises `ValueError`; inlining with
`update` drops the inlined callee from the privates; a cursor into a caller
still forwards after its callee is updated.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_module.py
```

**Done.**  `map` and `update` share `Module._rebuild`; the module it returns
keeps `_prev` and `_repair`.  `_resolve` walks back to the nearest module
holding the handle, then forward through each repair; a handle no module in
the chain holds, or one whose function drops out on the way, raises
`ValueError`.  `Specialize` needed no change: it builds its result from a
fresh `Module`, so the chain ends there.  `map` also rebuilds callers with
`with_edits` now, so its cursors forward too.  The corpus compiles
byte-identically (237 functions).

### Phase 5 - Results record their inputs

Every analysis result stores its `func`, its parameters, and the child results
it was built from (per the minimal map).  Code that holds a result and
recomputes one of its children reads the child instead.

Separate because the memo builds on it -- a result must say what it was
computed from -- and because it is a refactor of every analysis that changes
no answer, reviewable on its own.

Tests: for each analysis on a sample function, `result.func is fd`, its
recorded parameters equal the call's, and each child is the one it was given
or the one it computed; plus the analysis and transform suites unchanged.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/analysis tests/unit/transform
```

**Done.**  Each result lists its results first, then its inputs in the entry
point's argument order and under its parameter names: `ast` for the analyses
that take a block or expression too, `func` otherwise, `CallGraph`'s existing
`root`.  Where result fields have defaults (`AliasAnalysis`,
`DigitBoundAnalysis`), the inputs follow a `KW_ONLY` marker.  Every field
gained a docstring.

Not recorded: the flags that only decide whether an analysis raises
(`Reachability`'s `check_*`, `SyntaxCheck`'s `ignore_unknown` and
`allow_wildcard`); `SyntaxCheck`'s `free_vars` argument, whose name the result
already uses for the subset referenced, and which defaults to the function's;
`FormatInfer`'s `pre_cache`, a memo.  `FormatAnalysis` records
`digit_bound_params`, `use_digit_bounds` and `value_classes` through its
`digit_bound` (`params`, presence, `classes`).  `ArraySizeAnalysis.def_use`
became a property of its `partial_eval`.

Cleanup: `AliasAnalysis.param_regions()` takes no arguments, so three callers
stop passing the function and def-use; the C++ compiler's `_return_bound`
reads `class_info.func`, and its storage step uses the def-use it already
holds.  The wider removal of derived arguments stays in Phase 7.  The corpus
compiles byte-identically (237 functions).

### Phase 6 - Memoized analyses

New `fpy2/analysis/memo.py`: `memoized`, called by every entry point in the
minimal map, and the table on each `FuncDef`.  A context manager turns the
memo off, for the byte-identity check.

Separate because it is the one phase that can change results (through a
consumer mutating a shared result), so it lands alone behind the
byte-identity check.

Tests, `tests/unit/analysis/test_memo.py`: a second call on the same
`FuncDef` and parameters returns the same object; a different `FuncDef`, or a
different parameter, misses; a derived argument does not change the key; a
parameter-carrying child does; an unhashable parameter runs unmemoized; the
entries go when the `FuncDef` does; an unchanged function keeps its results
across `map`.  Plus the corpus compiled with the memo on and off, compared
byte for byte, and the measurement rerun, recorded here.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/analysis/test_memo.py tests/unit/test_module.py
.venv/bin/python -m tests.infra.backend.cpp
```

**Done.**  The table is a `_memo` slot that `FuncDef.__init__` sets to an
empty dict.  A first version used a `WeakKeyDictionary`, which never freed an
entry: each result refers to its `func`, the key, and Python has no
ephemerons.  A second used a decorator that named arguments by string
(`derived=`, `memos=`, `children=`); it was replaced by keys built in code,
named by the result class so the stored value's type is checked.

Keys: `summaries` turned out to be a memo by its own contract -- every caller
fills it with `Escape.analyze` of each callee -- so it is left out like
`pre_cache`, and `Alias` and `Escape` memoize with it.  A child absent from
the call is keyed as the default it is computed with (`Escape` and
`ValueClassInfer` key a missing `alias` as `linked=frozenset()`).
`Reachability` memoizes the analysis and runs its `check_*` assertions every
call.  `SyntaxCheck` keys `ignore_unknown` and `allow_wildcard`, which decide
whether it raises.  Not memoized: `SyntaxCheck` given `free_vars` (the
decorator, while parsing); `FormatInfer` given `fn_fmt` (may hold unhashable
values) or `digit_bound_params` (a mutable store); `DigitBoundInfer` (its
view is a `FormatAnalysis`, its params a mutable store); `Purity.analyze_expr`;
a block or expression.  Nothing checks that a child was computed for the same
function, as nothing checks a derived argument.

The C++ corpus compiles byte-identically with the memo on, off, and at the
previous commit (237 functions).  Best of three: 8.85 s before, 7.94 s after.
Runs over the corpus, memo off then on:

| analysis | off | on |
|---|---|---|
| `CallGraph` | 11,479 | 2,050 |
| `LiveVars` | 10,470 | 3,754 |
| `Reachability` | 10,117 | 3,268 |
| `DefineUse`, `ReachingDefs`, `Defs` | 9,970 | 3,254 |
| `PartialEval` | 5,103 | 1,593 |
| `TypeInfer.check` | 4,514 | 1,940 |
| `SyntaxCheck` | 3,156 | 3,156 |
| `Hoistability` | 2,532 | 1,511 |
| `ContextUse` | 2,515 | 1,281 |
| `Alias` | 2,407 | 1,193 |
| `ArraySizeInfer` | 1,704 | 1,474 |
| `ValueClassInfer` | 1,059 | 1,048 |
| `FormatInfer` | 1,010 | 1,010 |

`SyntaxCheck` and `FormatInfer` repeat on new functions or with a caller's
signature, so the memo does not reach them; the rest are the new-but-equal
`FuncDef`s Phase 3 left.  (Counts measured with the decorator version; the
keys are the same.)

### Phase 7 - Drop derived arguments

Remove `def_use=`, `type_info=`, `ctx_use=` and `partial_eval=` from the entry
points and their call sites, and the direct `DefineUse.analyze` calls that
existed only to feed them; drop `PreAnalysisCache` if the memo covers it.

Separate because it is wide (about 26 files) but mechanical, and depends on
Phase 6: before the memo, removing the arguments would recompute.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/analysis tests/unit/transform tests/unit/backend tests/unit/strategies
```

**Done.**  The derived arguments are gone from every analysis entry point,
and from 35 files of call sites and tests.  `Alias.analyze` now takes
`summaries` and `linked` by keyword, and `Escape.analyze`'s `alias` is
keyword-only, so a stale positional call is a type error, not a silent
misbinding.  Three caches the memo covers went too: `FormatInfer`'s
`PreAnalysisCache` (replaced by `_pre_analyses`, which reads the memoized
analyses), and the `pre` tables of `ArraySizeInfer`'s and `ValueClassInfer`'s
`_CalleeCache` (their `ret` tables stay: they key by call-site arguments).
Transforms' own `def_use=` parameters (`DeadCodeEliminate.apply`,
`UnnestContext.apply`, `LiftContext.apply`'s `eval_info=`) are out of scope
and stay.

The byte-identity check caught a latent bug: `StorageAnalysis.is_rebound`
excluded a definition's own assignment with `m is not d`, so a definition
from another, equal def-use run counted as a rebind.  It never fired while
the C++ compiler threaded one def-use result through every analysis; with the
memo off and nothing threaded, `set_row`, `set_column` and `test_list_comp5`
boxed lists they should not.  Now `m != d`; the corpus compiles identically
with the memo on, off, and at the previous commit.  Compile time is
unchanged (timed in alternation with the previous commit).

### After the last phase

- `AGENTS.md`: one line on memoized analyses beside the AST-immutability
  principle.
- Full suites and lint:

  ```
  .venv/bin/python -m pytest -n 8 tests/unit
  .venv/bin/python -m tests.infra
  .venv/bin/python -m tests.infra.backend.cpp
  PATH=$PWD/.venv/bin:$PATH make lint
  ```

- Retire this document: `git rm` it, folding any design decision worth keeping
  into `AGENTS.md` or the module docstring.

## Open items

### Should unhashable parameters be frozen so their calls memoize?

`free_vars` (a set) and `fn_fmt` could be frozen into hashable keys, so the
decorator's `SyntaxCheck` and a caller-pinned `FormatInfer` memoize too.
(`summaries` was settled in Phase 6: it is a memo, not a parameter.)  Phase
6's counts show neither repeats on the same `FuncDef`.  Provisional: run them
unmemoized.
