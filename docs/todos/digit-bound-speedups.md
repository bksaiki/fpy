# Digit-bound inference: speedups

Implementation plan.  Phases 1-4 are done.  One phase per commit.

Format inference and digit-bound inference form a reduced product iterated to
a fixpoint (`digit-bound.md`, section 7).  The plan that built it, with every
phase's measurements, is in git history:
`git log --diff-filter=D -- docs/todos/digit-bound-fixpoint.md`.

## Working policy

- **Pause after each phase for review.**  Do not begin the next phase until
  the current one has been looked at.
- **Do not commit.**  The working tree stays dirty; the repository owner
  commits.
- **Run only the tests relevant to the phase.**  The full suites run once,
  after the last phase.  `pytest -n 8`, never `-n auto`.
- **Comments stay succinct.**  Process notes belong here, not in source.
- **Design docs are synced after the last phase**; each phase records its
  decisions here.
- **Keep this plan in sync**: a changed decision updates every section it
  touches, not just the phase's notes.

## Measuring

    .venv/bin/python evaluation/compilation/compile_times.py -j 4 \
        --results evaluation/results/<run> --dump evaluation/results/<run>/models

Generation only, over the MMA-Sim designs (56 generate on both backends).
`-j 4`, not more: the machine has 7 GB.  Compare runs made back to back, on
power, from exported trees (`git archive`): seconds vary by about 10% between
identical runs, and by more across power states; `checks` by about 0.3%;
every other count is exact.  Diff the `--dump` models: a speedup changes none.

## Where the time goes

Back to back, on power; models of all three identical:

| commit | backend | gen s | solver s | stores | constraints | queries | checks |
|---|---|---|---|---|---|---|---|
| before the product (`ee6be277`) | cpp | 173.6 | 69.2 | 168 | 258,915 | 2,388 | 32,422 |
| before the product (`ee6be277`) | triton | 388.7 | 141.7 | 1,623 | 383,053 | 8,132 | 184,427 |
| Triton `Specialize` change only (`18c4be13`) | cpp | 162.0 | 62.5 | 168 | 258,915 | 2,388 | 32,444 |
| Triton `Specialize` change only (`18c4be13`) | triton | 215.1 | 36.3 | 56 | 93,628 | 846 | 49,694 |
| the product (`412c84e4`) | cpp | 230.6 | 97.2 | 168 | 350,537 | 4,468 | 44,954 |
| the product (`412c84e4`) | triton | 231.5 | 41.8 | 56 | 125,416 | 1,591 | 54,225 |

The review's soundness fix after `412c84e4` (a fact literal implies nothing,
so each fact-dependent constraint is stated twice) adds 22% constraints and
about 20% solver time, separately measured.

On C++ the product costs, against `18c4be13`:

- **Pipelines nobody reads.**  Two of its three pipeline runs per design are
  `Specialize`'s, which reads digit bounds only at calls -- and no C++ spec of
  these designs has one.
- **A second round.**  154 of 180 pipeline runs take two passes with digit
  bounds (Triton: 51 of 58).  The second re-asks every point; about 6,100 of
  6,200 re-asked objectives come back unchanged, at two checks each.
- **The view-independent encoding.**  Guarded joins (+24% constraints), the
  fact-guarded copies (+22%), and replaying them onto index-set copies.

### Probes for this plan (on `e179b2a5`, outside the repository)

- **A: `Specialize` without digit bounds for specs with no call to an FPy
  function**, every C++ design: 0 of 120 `Specialize` analyses have such a
  call; pipeline runs 168 -> 56, queries 4,468 -> 1,592, checks 45,105 ->
  14,705 (-67%), solver time -68%; models identical.
- **B: constraints guarded by a fact literal never established**, 9 C++
  designs: 16,737 of 63,274 (26%) -- `finite` 14,030, `nodigits` 2,446,
  `zero` 261.  None became active later: no fact was established after a
  constraint it guards was stated.

## Which pipelines ask for digit bounds

A *pipeline run* is `FormatInfer.analyze(..., use_digit_bounds=True)`.
`Specialize` reads its analysis only at calls (`fa.by_call`): a callee's spec
key (`_bounds_key`) and the `bound_params` its emit replays.  So its digit
bounds are demanded exactly at the call edges the backend keeps, and only in
specs that make calls.

- **Triton keeps none**: `normalize_module` inlines every callee, and the
  emitter's own pipeline states every relation.  Its `Specialize` runs
  without digit bounds (`backend/triton/compiler.py`).
- **C++ keeps every one**: a spec is compiled once for every call sharing its
  key, so which calls share one must be decided with their relations, in
  `Specialize`.  A spec that calls no FPy function decides nothing of the
  kind, and goes without (Phase 1).

## Stating a fact's constraints when it holds

Today a constraint true only of a value's finite (or digitless, or zero, or
exactly integral) instances is stated twice up front: once under the
always-sound guard (`high(t)`, `not_neg_inf(v)`, or none for the guarded
joins' weaker form), and once under the fact literal (`_unless_finite`, the
guarded joins of `_visit_branches`, `_emit_logb` / `_emit_grid` /
`_emit_finite` for `IfExpr`, `_skip_non_finite`'s stand-ins, `_exact_int`'s
equality).  Where the fact never holds, the second copy is inert: 26% of
constraints (probe B).

Instead, each fact site keeps the statements its fact guards.  Where the
fact holds when one is made, it is stated at once (the store drops the held
literal, so it is unguarded, as today).  Otherwise it waits on the site, and
`_establish` states the waiting ones when the walk's view or a later
`refine` proves the fact; `refine` already replays index-set copies after
appending.  The always-sound copies are unchanged.

- **Sound**: a waiting statement is stated exactly when it would have become
  active; before that it was a constraint under a literal no query assumes.
- **View-independent**: which constraints exist depends on when facts are
  established, but not what they prove.  The symmetric test (walk with A and
  refine with B, against B then A) checks answers, so it still applies.

## Phases

`DB_TESTS`:

    .venv/bin/python -m pytest -n 8 tests/unit/analysis/test_digit_bound.py \
        tests/unit/analysis/test_digit_bound_oracle.py \
        tests/unit/analysis/test_digit_bound_backends.py \
        tests/unit/analysis/test_format_infer.py

Every phase diffs `--dump` models against the previous phase's: identical.

### Phase 1 - `Specialize` asks for digit bounds only for specs with calls

**Done.**  As planned.  Measured back to back with `e179b2a5`: models
identical; C++ generation -36%, solver time -61%, checks -67%; Triton
unchanged.  This affects only `Specialize`'s own analysis of each spec: every
emitted function is still analyzed with digit bounds at emit.

- `transform/specialize.py`, `_expand`: `use_digit_bounds and bool(calls)`,
  with `calls = CallGraph.analyze(mono).call_sites[mono]` (calls to FPy
  functions; `FormatInfer.analyze` builds the same graph for its recursion
  guard).
- `tests/unit/transform/test_specialize.py`,
  `TestDigitBoundsOnlyWhereACallReadsThem`: a spec without calls makes no
  store (2 before); one with a call makes one.

Separate because it is the largest saving (probe A) and stands alone.

Tests:

    .venv/bin/python -m pytest -n 8 tests/unit/transform/test_specialize.py \
        tests/unit/backend/cpp

Measure; record a row below.

### Phase 2 - Fact constraints stated when the fact holds

**Done.**  Where it diverged:
- `_when(facts, state)` makes a statement once every fact holds -- now, or
  when `_establish` proves the last -- and `_where_finite` / `_where_rules_hold`
  state the always-sound copy beside it.  A waiting statement (`_Waiting`)
  runs in the walk's scope of when it was made (binders, loops, arms), since
  `refine` runs it after the walk.  `_unless_finite` and `_finite_guard` are
  gone; `_zero_arms` and `_stand_in` take facts, not literals.
- Loop variables reach a waiting statement as default arguments of a small
  typed function; mypy cannot infer lambdas with defaults.
- The test, `test_finiteness_a_later_round_proves_reaches_the_copies`, asks
  each magnitude assuming nothing, after a fact only a later view proves: it
  fails if what waited is never made.  Whether late statements reach
  index-set copies it cannot show: on small programs a copy's own query
  brings in its `high`, which makes the always-sound copy active anyway.
  Late statements take the replay `refine` already used for restated
  format bounds (`_refine` -> `_replay_all`).
- Measured back to back with Phase 1: models identical; constraints -23%
  (C++) and -23% (Triton); solver time -15% and -11%; checks unchanged.

- `infer.py`: `_FactSite` keeps its waiting statements; a helper states one
  at once where its fact holds and queues it otherwise; `_establish` states
  the queue when it establishes the literal.  Every fact-guarded statement
  above goes through the helper; `_unless_finite` returns only the
  always-sound guard plus the queued copy.
- Tests: a fact established only by a later `refine` (a `_RefinedView`
  proving it) bounds the value at an index-set copy as one proved by the
  walk does; `TestTheWalkIsIndependentOfItsView`; `DB_TESTS`.

Separate because it changes when constraints are stated, which Phase 1 does
not touch.

Measure; record a row below.

### Phase 3 - Measure and decide

Done: measured below; profiled; found a proxy for solver-bound programs.

**Where C++ generation goes** (all designs, Phase 2, each pass's own time):
solver queries 24%, partial evaluation ~24% (its interpreter compiles a
Python function per folded constant), reaching definitions 11%, digit-bound
constraint generation 6%.  Triton: partial evaluation 19%, solver 17%,
`TypeInfer` 13% (69,781 runs).  Only the solver belongs to this plan (see
"Not planned").

**Solver-bound programs.**  Closed-source examples on v0.3.1 (`ee6be277` plus
cleanup) spend 90% of generation in the solver; no design here comes close.
The proxy: `amd.cdna2.bf16_1k`'s tree sum unrolls with `L`, so scaling it
(`replace(CATALOG[...], L=n, k=n)`, built by `generator.build`) grows one
component, and solver time grows about quadratically:

| L | gen s | solver s | share | constraints | checks | ms per check |
|---|---|---|---|---|---|---|
| 4 | 2.2 | 0.9 | 41% | 1,874 | 352 | 2.5 |
| 16 | 20.6 | 11.4 | 55% | 7,130 | 1,364 | 8.3 |
| 32 | 75.4 | 46.8 | 62% | 14,138 | 2,708 | 17 |
| 64 | 314.1 | 212.4 | 68% | 28,154 | 5,398 | 39 |

At L=16 one component holds 6,358 of the constraints and nearly every
check.  An objective costs 9.1 checks on average: from the first model's
value (about 0) the search doubles up to past the answer, then bisects back
(277 takes 18).  A SAT check's model sits at the asked bound (64 of 838 are
above it), so jumping ahead from models gains little.  Checks are 7.0 of the 11.4
solver seconds; the rest (encoding, reading models) is not yet broken down.

**Probe C: bounds propagation.**  Interval propagation over the constraints a
query sees (guards held or assumed; `LE_MAX` bounds its left side by the
largest right side) gives a sound upper bound for every variable at once.
Against the solver's maxima, on the constraints stated when each query ran:

| design | objectives | exact | above (by) | checks per objective |
|---|---|---|---|---|
| cdna2, L=16 | 150 | 134 | 16 (253) | 9.1 |
| `amd.cdna3.fp8` | 258 | 234 | 24 (140-681) | 3.4 |
| `amd.cdna2.f16` | 48 | 39 | 9 (58-253) | 5.5 |
| `nv.blackwell.nvfp4` | 74 | 68 | 6 (1-255) | 3.1 |

None below.  Converges in 2-7 rounds.  An exact bound settles its objective
in one check (`_bisect`'s `above` path); at L=16 that is about 300 checks
instead of 1,364.  The probe's propagation, in plain Python over every
constraint per assumption set, took 1.5 s there: the real one must be
per component and incremental.

### Phase 4 - Propagated bounds start the search

Done.  `_Bounds` (`solver.py`) keeps interval bounds per variable over the
constraints whose literals are all held; the rest wait on one literal not
held, and `establish` adds them.  The store only appends and facts are only
established, so the bounds only tighten: each addition propagates from the
current bounds.  A query with assumed literals layers their constraints over
the bounds (`_Bounds.under`, cached per literal set until the next
statement).  `maximize` passes the lower of the propagated bound and a stale
maximum as `above`, which `_bisect` now checks first: an exact one costs one
check.  `reaches` refutes past the propagated bound without a check.

- **Sound**: every propagation step is a deduction from constraints that
  hold, so stopping anywhere leaves sound bounds; `_REVISIONS` stops a cycle
  no solution satisfies, which tightens forever.
- **The ceiling, checked once.**  Where propagation gives no finite bound,
  `_bisect` asks whether the objective passes `_ceiling` before doubling.
  The ceiling sums every constant in the store (about 2^420 on Triton
  designs), so an unbounded objective doubled for ~420 checks; it now takes
  one.  Answers unchanged: past the ceiling was already `inf`.
- **Models identical** on the suite.
- **Model reads.**  `_bisect` reads the first model's value (`into.model()`,
  ~20 ms on the proxy's component; `eval` is negligible).  A confirmed bound
  reads none: at L=16, 150 reads (2.9 s) -> 16 (0.3 s).
- Propagation is about 22% of solver time on `amd.cdna3.fp8` (C++).  An
  objective whose bound is loose (8-10% of them) still bisects from it:
  `amd.cdna3.fp8` 22 objectives, 217 checks.

Proxy (`amd.cdna2.bf16_1k` scaled):

| L | checks | solver s | gen s |
|---|---|---|---|
| 16 | 1,364 -> 294 | 10.0 -> 2.8 | 18.8 -> 11.8 |
| 32 | 2,708 -> 582 | 44.2 -> 9.9 | 71.5 -> 37.7 |

### Measurements

| after | backend | gen s | solver s | stores | constraints | queries | checks |
|---|---|---|---|---|---|---|---|
| `e179b2a5` (main) | cpp | 176.7 | 84.5 | 168 | 427,958 | 4,468 | 45,200 |
| `e179b2a5` (main) | triton | 186.9 | 36.7 | 56 | 152,959 | 1,591 | 54,377 |
| Phase 1 | cpp | 113.8 | 33.2 | 56 | 158,882 | 1,592 | 14,719 |
| Phase 1 | triton | 186.1 | 36.0 | 56 | 152,959 | 1,591 | 54,407 |
| Phase 2 | cpp | 102.5 | 26.9 | 56 | 121,707 | 1,592 | 14,815 |
| Phase 2 | triton | 175.2 | 31.7 | 56 | 117,126 | 1,591 | 54,325 |

A later session, on battery (same commit, 152 s against 102.5 s):

| after | backend | gen s | solver s | stores | constraints | queries | checks |
|---|---|---|---|---|---|---|---|
| Phase 2 | cpp | 152.2 | 41.2 | 56 | 121,707 | 1,592 | 14,755 |
| Phase 2 | triton | 239.7 | 44.4 | 56 | 117,126 | 1,591 | 54,325 |
| Phase 4 | cpp | 147.0 | 32.9 | 56 | 121,707 | 1,592 | 7,165 |
| Phase 4 | triton | 234.2 | 30.0 | 56 | 117,126 | 1,591 | 7,744 |

### After the last phase

Done: design docs synced; unit (5,267 passed, 152 skipped), `tests.infra`,
`tests.infra.backend.cpp` and lint pass.

- Design docs: `digit-bound.md` -- section 4's format bounds and section 7
  (a fact's constraints are stated once it is established); the solver's
  search (Phase 4: propagated bounds start it, the ceiling is checked once).
- Full suites and lint, once:

      .venv/bin/python -m pytest -n 8 tests/unit
      .venv/bin/python -m tests.infra
      .venv/bin/python -m tests.infra.backend.cpp
      make lint

## Open items

### The closed-source report

On v0.3.1: 831 s of compilation, 433.8 s in z3's `check()` (37,000 calls,
11.7 ms each, for 9,858 maximizations) and 333.7 s reading models (one per
maximization, ~34 ms).  Phase 4 targets both.  Asked for: the same counts
on this branch, with `confirmed`.

### When is a remaining candidate worth a phase?

Phase 3's decision rule.  Below the 10% run-to-run noise a gain cannot be
measured, let alone defended.  Provisional: a candidate earns a phase if a
probe shows at least 10% of C++ or Triton generation; otherwise it goes under
"Not planned" with its number.

## Not planned

- **Starting a search from the objective's propagated lower bound instead
  of a model.**  Sound -- every solution is at or above it, so "can it reach
  it?" replaces the first check -- but after Phase 4 every search that still
  reads a model has no finite lower bound (`msb` has none): 0 reads saved on
  the proxy, `amd.cdna3.fp8`, `amd.cdna2.f16` (C++), `amd.cdna3.bf16`,
  `nv.blackwell.nvfp4` (Triton).  Searching down from the upper bound
  instead costs more checks than the read.  The read is z3's
  `Z3_solver_get_model` (all of its ~20 ms); `model.compact=false` takes it
  to 15 ms, but it is a process-wide setting, and Phase 4 left 16 reads
  (0.3 s of 2.6 s) on the proxy at L=16.

- **Partial evaluation, `TypeInfer`, reaching definitions: the next
  branch.**  Not digit-bound work.  Partial evaluation folds each constant by
  compiling and running a Python function (108k evaluations, 18.5 s of C++
  generation, of 21 distinct folds on two designs) and reruns on unchanged
  functions (3,381 runs, 2,201 functions; `ContextUse.analyze` 2,039 of
  them, from `DeadCodeEliminate`'s loop, `ArraySizeInfer._is_exact`,
  `RescaleFixed`).  Fold by the interpreter's operator tables instead, and
  pass the analyses through.
- **z3's low-level API for building terms**: about 4-5% of a design, below
  the 10% rule.
- **Per-component change tracking**: about 5% of C++ generation, below the
  10% rule; Phase 4's confirmations make a re-asked point one check anyway.

- **`refine` skipping bounds the store already proves.**  It skipped 2,189
  bounds, but every run that took two passes still did -- each first
  `refine` appended a bound the store did not prove -- and the checks cost
  2,560 more queries.  The second round is the fixpoint's real cost.
- **Solving every point in one optimization.**  One solution is not each
  point's maximum; box optimization is one per point, and z3's `Optimize`
  measured 2-3x slower than bisection.
- **Starting a search from a format bound's constant.**  It sits far above
  most answers, where bisecting down costs more than doubling up from the
  model's value (2.45 checks per objective).  Searches start from a previous
  answer instead.
- **Incremental `Specialize`, caching callee walks, reusing `Specialize`'s
  analyses at emit.**  With Triton's `Specialize` off digit bounds, none has a
  workload: rounds run format inference alone, callees are walked only at C++
  call edges, and emit's analysis has other inputs (`bound_params`, escape
  summaries).
