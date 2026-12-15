# Module: per-function updates and an analysis cache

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
functions (0.34 s repeated).

**Identity is never preserved.**  `_RebindCalls` with an empty mapping, a
no-op `Simplify`, and an identity `map` each return a new `FuncDef`.  Results
are keyed by node identity (`by_expr[e]`), so a cached result for the old
`FuncDef` is useless for an equal new one: the 27% is reachable only if a pass
that changes nothing hands back its input.

**ASTs are immutable once built** (`AGENTS.md`), so a result computed for a
`FuncDef` stays valid for that object's lifetime.  `Module._rescan` exists only
to tolerate in-place AST edits, and nothing in `fpy2` calls it.

## Design

### Identity

- **A pass that changes nothing returns its input.**  `Module.map` and
  `Module.update` keep the old `Function` where the pass result is
  structurally equal (`FuncDef.is_equiv` and equal `FuncMeta`, the test
  `repeat` uses); `_RebindCalls` returns its input when no call target
  changed; `Simplify.apply` returns its input when no sub-pass changed
  anything (it already tracks `changed`).
- **Passes are deterministic**: equal inputs give structurally equal outputs,
  fresh names included.  Identity preservation and the cache's byte-identity
  check both rest on it; Phase 2 checks it.
- **Staleness is identity.**  `Call.fn` is part of the AST, so a changed callee
  forces its callers to be rebuilt; "same `FuncDef`" therefore means "same
  function and same transitive callees".  No dependency tracking is needed.

### Per-function updates

```python
class Module:
    def map(self, pass_: Callable[[FuncDef], FuncDef]) -> Module: ...
    def update[**P](
        self, func: Function, op: Strategy[P], *args: P.args, **kwargs: P.kwargs,
    ) -> Module: ...
    def update_all[**P](
        self, op: Strategy[P], *args: P.args, **kwargs: P.kwargs,
    ) -> Module: ...
```

```python
m = m.update(f, split_round, fp.FP32, where=c)   # one function, by strategy
m = m.update_all(simplify)                       # every function, by strategy
m = m.map(StatementForm.apply)                   # every function, by FuncDef pass
```

- **`update` applies a strategy to one function**, arguments forwarded as the
  combinators forward them.  Callers are rebuilt leaves-first to call the new
  version; privates are rediscovered from the publics, so a callee the
  strategy inlined away drops out; everything else keeps its identity.  A
  `func` registered under several names updates every entry.  A `func` not in
  the module raises `ValueError`.
- **`update_all` is `map` for strategies**: every function, leaves-first,
  keeping each result's lineage (edit log, cursors).
- **`map` keeps FuncDef passes** for the compiler pipelines, without the module
  argument no caller uses.
- **Rebuilding a caller keeps its cursors.**  Rebinding `Call.fn` moves no
  statement or expression, so it is recorded as an `EditLog` with no edits and
  `exprs_preserved=True` (`Function.with_edits`), not `with_ast`.
- **`Module` stays a builder.**  `add` extends membership in place, which
  changes no function, so per-function results survive it; it already clears
  the module-wide `_derived` view.

### Analysis cache

- **The module owns an `AnalysisCache`**, keyed by (entry point, `FuncDef`,
  parameters).  `FuncDef` hashes by identity, so the key holds the object and
  no `id` is reused.
- **Analyses consult the active cache.**  `map`, `update` and `update_all` make
  the module's cache active (a context variable) while their passes run; a
  decorator on each analysis entry point (`analyze`, `check`, `infer`) looks
  the call up there before running it.  Every pass benefits without a new
  parameter, including the repeats inside `Simplify`.  Outside an active
  module, analyses run uncached, as now.
- **Only calls with hashable parameters are cached.**  A pre-analysis argument
  (`def_use=`, `ctx_use=`) is an analysis result, which hashes by identity, so
  a call fed from the cache hits.  A call with an unhashable parameter
  (`fn_fmt`, `digit_bound_params`, alias `summaries`) runs uncached.
- **Carry-over is identity.**  The module a `map` or `update` returns starts
  with the entries whose `FuncDef` it still holds.
- **Results are shared, so consumers must not mutate them.**  The C++ corpus
  compiled with the cache on and off must emit byte-identical code; that is the
  regression net for a consumer that writes into a result.
- **`FormatInfer`'s `PreAnalysisCache` stays**: it memoizes within one call and
  its recursion into callees, which the module cache does not replace.

### Cleanup

- **Remove `Module._rescan`**, its docstring paragraph, and its tests in
  `tests/unit/test_module.py` -- one of which writes into a registered
  function's AST.

## Phases

### Phase 1 - `Module` cleanup

Remove `_rescan` and its tests.  `map` takes `Callable[[FuncDef], FuncDef]`;
update its callers in `fpy2/backend/cpp/compiler.py`,
`fpy2/backend/triton/compiler.py`, `fpy2/backend/triton/normalize.py` and
`fpy2/backend/fpc.py`, and the tests that call `map`.

Separate because it is a signature change across the backends, reviewable as
"nothing behaves differently".

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_module.py tests/unit/backend
```

### Phase 2 - Deterministic passes

Check that every pass the backends' pipelines run, and every strategy, is
deterministic: equal inputs give structurally equal outputs.  Two ways one can
fail: fresh names (`Gensym` counters, or names drawn from iteration over a
set), and iteration order over identity-hashed objects or strings, which
varies with addresses and `PYTHONHASHSEED`.  Fix what is not.

Separate because the next phases assume it: identity preservation compares a
pass's output with its input, and the cache's byte-identity check compares two
compiles that run different amounts of analysis.

Tests: each pipeline pass and strategy, applied twice to the same input over
the unit corpus, gives `is_equiv` results; the C++ corpus compiled under two
`PYTHONHASHSEED` values, and twice in one process, emits byte-identical code.
Record here each nondeterministic pass found and its fix.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_determinism.py
```

### Phase 3 - Identity preservation

`_RebindCalls` returns its input when no call target changed; `map` keeps the
old `Function` for an equal result; `Simplify.apply` returns its input when
nothing changed.

Separate because it changes no output but every later saving depends on it,
and it is measurable alone: rerun the corpus measurement and record the
same-object share here.

Tests: an identity `map` keeps every `FuncDef` and `Function`; a map that
changes one leaf rebuilds exactly that leaf and its transitive callers;
`Simplify.apply` of a simplified function returns the same object.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_module.py tests/unit/strategies/test_simplify.py tests/unit/transform
```

### Phase 4 - `update` and `update_all`

`Module.update` and `Module.update_all` as designed, with callers rebuilt
under an edit log.

Separate because it is the public API for strategies and depends only on
Phase 3's identity rule.

Tests, in `tests/unit/test_module.py`: `update` of a leaf rebuilds its callers
and nothing else; of a public registered under two names updates both; of a
function not in the module raises `ValueError`; inlining with `update` drops
the inlined callee from the privates; a cursor into a caller still forwards
after its callee is updated; `update_all(simplify)` equals mapping
`Simplify.apply` and keeps lineage.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/test_module.py
```

### Phase 5 - Analysis cache

New `fpy2/analysis/cache.py`: `AnalysisCache`, the context variable, and the
decorator, applied to every analysis entry point in `fpy2/analysis`.  `Module`
owns a cache, activates it in `map` / `update` / `update_all`, and carries
surviving entries into the module each returns.

Separate because it is the one phase that can change results (through a
consumer mutating a shared result), so it lands alone behind the
byte-identity check.

Tests, `tests/unit/analysis/test_cache.py`: a second call on the same
`FuncDef` and parameters returns the same object; a different `FuncDef`, or a
different hashable parameter, misses; an unhashable parameter bypasses; no
caching outside an active module; carry-over keeps exactly the surviving
`FuncDef`s.  Plus the corpus compiled with the cache on and off, compared
byte for byte, and the measurement rerun, recorded here.

```
.venv/bin/python -m pytest -n 8 -q tests/unit/analysis/test_cache.py tests/unit/test_module.py
.venv/bin/python -m tests.infra.backend.cpp
```

### After the last phase

- `AGENTS.md`: one line on the analysis cache beside the AST-immutability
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

### Should strategies outside a module get the cache too?

The cache activates only inside `Module` operations, so a schedule run on a
bare `Function` (the inspection queries of
item 6 of [scheduling-language.md](scheduling-language.md#6-inspection-for-conditional-schedules), a `repeat` loop) still
re-analyzes.  A `Function`-level activation would reach them, at the cost of a
second owner for cache lifetime.  Provisional: modules only.  Reopen if
strategy-heavy schedules show the same repeat share as the compiler.
