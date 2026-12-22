# Compilation time: cut redundant work

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.

## Working policy

- **Pause after each phase for review.**  Do not begin the next phase until
  the current one has been looked at.
- **Do not commit.**  The working tree stays dirty; the repository owner
  commits.
- **Run only the tests relevant to the phase.**  The full suites run once,
  after the last phase.
- **One heavy job at a time**: a test suite, a timing run, or a profile.
- **Keep or reject on measurement.**  Each change is prototyped and kept only
  if total compile time on the 58 MMA-Sim designs gets better: one paired
  round against the previous phase (the two trees alternating design by
  design), since unpaired runs on this machine drift ~15% between runs of one
  tree.  Beside it, the analyses computed (`profile.py`), which are counts and
  do not drift.  A rejected change is recorded here with its numbers.
- **Generated code stays byte-identical**, except where a phase says
  otherwise.
- **Comments stay succinct**; process notes belong here, not in source
  comments.
- **Design docs are synced after the last phase**, so they never describe an
  intermediate state.
- **Design docs stay succinct**: only what a reader needs to understand the
  current implementation.

## Context

Baseline: `main` at 9e04e651.  Profiled on all 58 designs, both backends
(about 236 s with the profiler on), shares of total compile time:

| where | share |
|---|---|
| format inference with digit bounds, once per compile (Triton 18.5%, C++ 12.8%) | 31% |
| analyses rerun on a function a pass rebuilt unchanged | ~30-35% |
| Triton `_compile_one`: `Simplify` (650 calls), `normalize_module`, tiling | 11%, 10%, 2% |
| `Specialize` (Triton 7.5%, C++ 2.6%) | 10% |
| the harness's `designs.prepare` (normalize, `Simplify`), before `CppCompiler` | ~11% |

(The rows overlap: the reruns happen inside the others.)

**Reruns.**  Analysis results are memoized on the `FuncDef` object
(`fpy2/analysis/memo.py`), and no pass returns its input when it changes
nothing.  Where the rerun functions were built:

| built by | rerun analysis time |
|---|---|
| `UnfoldZip`/`UnfoldEnumerate` (inside `StatementForm`) | 6.7% |
| `Monomorphize` | 5.1% |
| `Hoistable` (inside `StatementForm`, and the backends) | 3.4% |
| `DeadCodeEliminate` | 2.7% |
| `FuncInline` | 2.5% |
| `RescaleFixed` | 2.1% |
| `Specialize` | 1.9% |

By analysis: reaching definitions 10%; `DefineUse`, format inference,
partial evaluation, liveness and type inference 2-2.5% each.

**`Specialize`.**  Each round re-expands every spec from scratch
(`Monomorphize`, `ValueClassInfer`, `FormatInfer`) and compares the result
with the last round's; the last round only confirms, and costs 2.3% (Triton)
and 1.3% (C++).  Triton makes about 27 specs per design (1,573, 97 of them
duplicate bodies), then inlines every one.

## Design

### A pass returns its input when its output is the same

After a pass, `_same(out, func)` -- `is_equiv` and `meta`, the check
`Module._rebuild` already makes -- and the input is returned where it holds,
so every analysis of it is a memo hit.  One helper, called at each pass's
entry point.  Measured: 0.4% of compile for 1,111 checks on five designs, 705
of them equal.

Chosen over copy-on-write in the base visitor (a node with no changed child
returned as is): that is exact too, but a larger refactor, and a changed
function would share subtrees with its input, which every node-keyed table
spanning two functions would need auditing for.  And over a change flag per
pass: a missed flag returns the old program.

`is_equiv` was audited: every node compares its semantic fields (operator
class, literal values, call targets, argument types; `meta` covers context,
free variables and properties), and ignores locations and the `func` symbol a
named operator was written with.  Two gaps, fixed first:

- `Assign` ignores its `type` annotation.
- `ForeignVal` compares with Python `==`, so `1`, `1.0` and `True` are equal:
  it should require the same object, or the same type and `==`.

Returning the input can make two specs share one `FuncDef`, which today
collapses two `Function`s in a `Module` (`cleanup-followups.md`, "Analysis
memo"); that is fixed with it.

### The other changes

- **`Monomorphize`** rebuilds functions whose types do not change (80 of 141
  applications on five designs came back equal by `_same`); with the check in
  place, find whether anything more is needed.
- **`Specialize`'s fixpoint** is detected on each round's inputs -- the types
  and values each spec is derived from -- rather than by expanding again.
- **Triton's per-spec `Simplify`** before inlining: each spec is inlined once,
  and the inlined kernel is simplified again.
- **Triton: inline first, then monomorphize once**, instead of specializing
  every call and inlining each spec.  Different but equivalent output is
  acceptable here; then the GPU agreement tests run.

## Phases

### Phase 0 - Profiler and baseline

`evaluation/compilation/profile.py`: time per pipeline stage (inclusive) and
per pass and analysis (exclusive), and with `--repeats`, analysis reruns by
the code that built the function.  A baseline profile and a plain
`compile_times.py` run of 9e04e651 stored under `evaluation/results/optimize/`.

Separate because every later phase is measured with it.

`python evaluation/compilation/profile.py --smoke`

**Done.**  Baseline (9e04e651, from a `git archive` snapshot, on battery):
C++ 94.7 s, Triton 132.9 s, 227.8 s wall; 4 refusals (the two `amd.cdna1`
designs, both backends).

### Phase 1 - Equal output returns the input

1. `is_equiv`: `Assign` compares `type`; `ForeignVal` requires the same object
   or the same type and `==`.  Tests for both.
2. The `Module` collapse of two `Function`s sharing a `FuncDef`, fixed, with
   its test.
3. The helper, called at each pass's entry point; code that relies on a new
   object found first (`EditLog`'s cursor rebasing).

Separate because it is the largest change, and the others are measured after
it.

`python -m pytest -n 4 tests/unit/test_module.py tests/unit/rewrite tests/unit/strategies tests/unit/transform tests/unit/analysis/test_partial_eval.py`

**Done.**  Kept: 223.2 s -> 195.4 s (0.875); C++ 0.91, Triton 0.85.  On
power, paired: 134.7 s -> 115.2 s (0.855); C++ 0.85, Triton 0.86.  Analyses
computed 167,534 -> 101,171 (reaching definitions 19,226 -> 9,430).
Generated code byte-identical on all 58 designs.

- The helpers are `same_program` and `reuse` in `fpy2/analysis/memo.py`;
  `Module` and the `repeat` combinator use `same_program` instead of their own
  copies.
- One place instead of each `apply_with_edits`: `EditLog` makes a result that
  is the same program as its source the source.  The other 17 entry points
  call `reuse`, before their `SyntaxCheck` so it hits the memo too.
- `RenameTarget` keeps copying: `FuncInline` splices its result into the
  caller and rewrites its `return`, so an uncopied callee would be shared, or
  mutated.  No other code mutates or splices a pass's output.
- `Module` derives its call graph over `Function`s (`_reached`), not
  `FuncDef`s.
- Tests: `test_inline`'s expected ASTs lacked the parameter annotations
  inlining writes (hidden by the `Assign` gap); the opaque-pass cursor test
  now uses a program each of its passes rewrites, and a new test covers an
  opaque pass that changes nothing.

### Phase 2 - `Monomorphize`

What Phase 1 leaves of its reruns, and whether returning its input there
needs more than the check.  Rejected if Phase 1 already covers it.

**Rejected.**  Phase 1 covers it: reruns of functions `Monomorphize` built
fell from 5.3% to 1.0% of compile.  What is left are equal outputs for spec
keys that differ only in what is pinned after it, which only recognizing
equal functions built apart would catch.

After Phase 1, reruns within one compile are ~11% of compile, by the code
that built the function: `Specialize` 4.0% (Phase 3), `FuncInline` 2.6%,
`DeadCodeEliminate` 2.4%, `Monomorphize` 1.0%, `Module.map` 0.7%.  On three
designs, 790 `FuncDef`s were analyzed for 516 distinct programs.

### Phase 3 - `Specialize`'s fixpoint on inputs

`fpy2/transform/specialize.py`: `Specialize.apply` stops when a round's inputs
equal the last round's, without expanding again.

`python -m pytest -n 4 tests/unit/transform/test_specialize.py tests/unit/backend`

**Done, changed.**  The confirming round cannot be dropped: round r+1 reads
round r's output, so knowing it repeats round r takes the comparison the
shape check already makes, one round later; a round from the source never
passes it.  What goes is its copy: with Phase 1, `Monomorphize` returns the
last round's specs themselves, so a round whose shape matches returns its
input module instead of rebuilding, and the backend's analyses of the specs
hit the cache.  Analyses computed 101,171 -> 97,764; paired against Phase 1,
C++ 52.6 s -> 50.1 s (0.95), Triton 71.5 s -> 71.5 s.  Generated code
byte-identical.

### Phase 4 - Triton: no `Simplify` per spec

`fpy2/backend/triton/compiler.py`, `_compile_one`.

`python -m pytest -n 4 tests/unit/backend/triton`

### Phase 5 - Triton: inline first

A prototype first; the output may change, and then the GPU agreement tests
run.

`python -m pytest -n 4 tests/unit/backend/triton`

### Phase 6 - Reaching definitions

Re-profiled after Phase 1; done only if what is left of it is still large.

`python -m pytest -n 4 tests/unit/analysis`

### After the last phase

- `cleanup-followups.md`, "Analysis memo": the entries this resolves removed.
- `mypy fpy2`, `ruff check fpy2`.
- `python -m pytest -n 4 tests/unit`, `python -m tests.infra`,
  `python -m tests.infra.backend.cpp`.
- Final timing against the baseline: total and compiler-only (without
  `designs.prepare`).

## Open items

None open.  Settled on 2026-12-21: equal output returns the input, over
copy-on-write and change flags; a paired run for gains inside the noise; the
`Module` collapse fixed here; compiler-only time reported beside the total;
Phase 5's output may change, with the GPU agreement tests in this PR.
