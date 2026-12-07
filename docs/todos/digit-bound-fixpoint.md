# Format and digit-bound inference: a reduced product iterated to a fixpoint

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.

## Working policy

- **Pause after each phase for review.**  Do not begin the next phase until
  the current one has been looked at.
- **Do not commit.**  The working tree stays dirty; the repository owner
  commits.
- **Run only the tests relevant to the phase.**  The full unit suite runs
  once, after the last phase.  `pytest -n 8`, never `-n auto`.
- **Comments stay succinct.**  Process notes (what was tried, what a phase
  decided, why an order was chosen) belong here, not in source comments.
- **Design docs are synced after the last phase**, so they never describe an
  intermediate state.  Each phase records its decisions here.
- **Design docs stay succinct**: only what a reader needs to understand the
  current implementation, without process notes.

## Context

`FormatInfer.analyze(..., use_digit_bounds=True)`
(`fpy2/analysis/format_infer/analysis.py:3590-3610`) runs a fixed pipeline:

```
first = FI pass (no digit bounds)
db    = DigitBoundInfer.analyze(func, view=first)   # one walk; builds the store
final = FI pass (digit_bound=db)                     # meets each rounding
return final
```

Nothing flows back into digit-bound inference after `final`.  The docstring's
justification -- the first pass "supplies exactly the format bounds
digit-bound inference never tightens" -- is false: `_meet_digit_bounds`
narrows magnitude and can produce `SetFormat{0, -0}`, and FI then propagates
that through its own rules to sites the digit-bound rules bound more loosely.

**Witness** (`f(x: FP32, z: FP16)`, run by hand, rounds beyond 2 on a fresh
store whose terms are bounded by the previous FI pass):

```python
n = logb(x) + 5;  with MPFixedContext(n, RTZ): r = round(x)   # r is always 0
y = r + z                                                     # y == z exactly
m = logb(z) - 8;  with MPFixedContext(m, RTZ): w = round(y)
```

| FI round | `round(y)` format | digit bounds (prec, exp, mag) |
|---|---|---|
| 1 | `REAL` | -- |
| 2 (today's result) | fixed, `nmin=-32` | 160, -31, 128 |
| 3 | fixed, `nmin=-25` | 40, -24, 15 |
| 4 | = round 3 | = round 3 |

Round 2 proves `r` digitless, FI's exact add gives `y` `z`'s format, and the
format bound `msb(y) <= 15` is one the digit-bound add rule (`max(...) + 1`)
cannot derive.

Beyond precision, the current structure is ad hoc in ways that cost time:

- **Mid-walk queries.**  `_merge_arms` -> `_floor` (`infer.py:1443-1450`)
  asks the solver during the walk, and every `DigitBoundStore._add`
  (`store.py:90`) clears all of `_answers` and `_decisions`, so the memo is
  rebuilt from nothing after each one.
- **Cold bisection.**  `_bisect` (`solver.py:460`) finds its upper end by
  doubling from a model value, ignoring the upper bounds the store already
  proved (the format bounds) and any earlier answer.
- **FI shapes the walk.**  About 25 `self.view.*` reads decide which terms and
  constraints exist, and `_format_bound` reads the view at mint time.  A fact FI
  learns later can only reach DB by re-walking.

## The principle

Format inference (FI) and digit-bound inference (DB) are each sound alone.
Every fact one hands the other is sound, so:

- **Exchanged facts are constraints, appended, never retracted.**  A format
  bound looser than one already stated is redundant, never wrong.  No rollback.
- **Each round is met with the last**, so the sequence of FI results is
  descending.  Monotonicity is enforced, not assumed: FI's widening and set
  thresholds need not be monotone in their inputs.
- **Every round is a sound place to stop.**  The fixpoint is the target; the
  iteration cap only trades precision for time.
- **Answers only decrease.**  With constraints only added, an earlier
  maximum stays a proven upper bound, and an `unsat` stays `unsat`.  Both are
  reused, not discarded.  This is the store's monotonicity, which holds by
  logic; it assumes nothing of FI.

## The walk: independent of what the loop refines

The walk emits the same system whatever FI proves later.  FI facts enter only
as constraints, which `refine(view)` appends each round.  Every read of FI
falls in one of three classes:

| class | reads | treatment |
|---|---|---|
| **bound** | `logb_range`, `int_range` | a **format-bound site**: a bound on a term, restated each round. |
| **fact** | `has_digits`, `has_finite`, `has_non_finite`, an `IfExpr` arm `== 0`, `_exact_int`'s range | a **fact literal**: the walk emits the always-sound constraint, plus the stronger one guarded by the literal.  `refine` establishes the literals FI proves. |
| **identity** | `int_value` (constants, range keys, `2 ** k`, zero tests, loop counters), `int_range` *being known* (whether a value term exists), `_live_arms` (index-space sharing), `view_of_call` | which terms and spaces exist.  Read from FI round 1, which DB does not influence, so it is an input, not a guess. |

Example, an `if` merge (`infer.py:1674-1683`) of `v = r` / `v = z`:

```
msb(v) <= max(msb(r), msb(z))          # always
nodigits_r  ->  msb(v) <= msb(z)       # inert until `refine` asserts nodigits_r
```

A fact literal is a Boolean the store establishes (holds everywhere); it is
never defined arithmetically.

The walk's structural code reads only a `FixedView` (identity reads).  The
round-1 `FormatView` is read only where a site is created, to state its first
bounds and facts, exactly as `refine` restates them.  Stating them then, not
after the walk, lets the store drop established literals from the guards of
the constraints that follow (Phase 5a).

A format-bound site records the term, what bounds it (`_BoundKind`), the arms
around it and its lower guard; its upper guard is `_high_where_finite`.  A
fact site records its literal, its location and its `_Fact`.
`refine(view) -> bool` appends only format bounds strictly tighter than the
site's last and literals not yet established, recursing into callees
through `by_call` and `view_of_call`; it returns whether it appended
anything.

## Solving

- **Epochs.**  The store alternates: the walk and each `refine` only state
  constraints; each FI pass only queries.  An epoch begins at the first query
  after anything was stated (`DigitBoundStore._dirty`), and every cached
  answer carries the epoch it was computed in.  Within an epoch the store does
  not change, so a cached answer is exact.  A query during a walk is refused.
- **Stale answers are upper bounds.**  An answer from an earlier epoch
  warm-starts the re-solve; a stale `False` from `reaches` is still `False`.  A
  degraded answer (a timeout's `inf` or `True`) is never reused as a
  refutation.
- **Stable keys.**  Answers are keyed by `(term, assumptions)`, where the
  assumptions are the caller's, before closure: established literals enter
  every closure, so a closed set changes whenever one is established.
- **What a check assumes.**  A literal that holds everywhere is a fact of
  the solver, not an assumption: a constraint stated after it holds drops it
  from its guard (`DigitBoundStore._add`), and one stated before has it stated
  once into its component's solver (`Solver.establish`).  A check passes only
  the rest of what its component's guards name (`_ComponentSolver._assumed`).
- **Warm-started bisection.**  `maximize` takes a proven upper bound per
  objective: a stale answer.  `reaches(bound)` sat means the answer is
  `bound`; otherwise bisect in `[model value, bound)`, with no doubling.
  Format bounds' constants are not used: they sit far above most answers,
  where bisecting from them costs more than doubling from the model value
  (doubling is 2.45 checks per objective, measured).
- **Lazy, per point.**  FI's `_meet_digit_bounds` asks `bounds(e)` where it
  reads one, so exactly the points FI consumes are solved.  Each point is its
  own maximization: maxima of different points are attained by different
  solutions, and each point is asked under its own literals (`query_at`).  Reuse
  comes from the shared incremental per-component solvers, the epoch's exact
  cache, and warm starts.

## The loop

```
first = FI(None)
db    = walk(func, first)          # identity from round 1; round-1 bounds and
                                   # facts stated as sites are made; no queries
prev  = first
repeat up to cap:
    cur = FI(db, ceiling=prev)                 # query epoch: lazy, warm-started;
                                               # every bound met with prev's
    if not db.refine(cur): return cur          # nothing new appended: fixpoint
    prev = cur
return cur
```

`ceiling=prev` meets each definition's and expression's bound with the
previous round's as it is computed, so downstream rules see the tighter
bound.  Inside a loop fixpoint this is sound: the previous round's phi bound
covers every iteration.

## Metrics

Recorded by `evaluation/compilation/compile_times.py`, per design and backend
(`cpp`, `triton`), and summed:

| metric | source |
|---|---|
| wall seconds | existing |
| stores | `len(solvers)` under `solver_factory`: one per pipeline run |
| variables | new `SolverStats.variables`: distinct solver variables |
| constraints | existing `SolverStats.constraints` |
| queries | existing `SolverStats.queries`: `maximize` + `reaches` calls |
| checks | new `SolverStats.checks`: satisfiability checks, i.e. solver calls |
| confirmed | new, from Phase 8: stale answers confirmed by one check |
| solver seconds | existing `SolverStats.solver_time` |
| degraded | existing `SolverStats.degraded` |
| rounds | from Phase 9, by a probe outside the repository: passes with digit bounds per pipeline run |

Command (generation only; no C++ or Triton compilation):

    .venv/bin/python evaluation/compilation/compile_times.py -j 4 \
        --results evaluation/results/digit-bound-fixpoint/<phase> \
        --dump evaluation/results/digit-bound-fixpoint/<phase>/models

`-j 4`, not more: the machine has 7 GB.

### Measurements

Totals over the 56 designs both backends generate (`amd.cdna1.{bf16,f16}` are
refused by both).  `compile_times.py -j 4` on an idle machine; generation
seconds summed per design.  Snapshots and tables under
`evaluation/results/digit-bound-fixpoint/<phase>/` (git-ignored).  `checks`
varies by about 0.3% between identical runs (z3's models depend on process
history), and seconds by about 10% (Phases 2 and 3, each run twice); every
other count is exact.  Phases 1-5d ran on battery; Phase 7 on, on power, which
raises the clock: seconds compare only within each group.  "5d (on power)"
is Phase 5d's code rerun beside Phase 7, the later phases' time baseline.

| after | backend | gen s | solver s | stores | variables | constraints | queries | checks | degraded | rounds |
|---|---|---|---|---|---|---|---|---|---|---|
| Phase 1 (baseline, `60e14ebd`) | cpp | 120.4 | 46.2 | 168 | 144,599 | 258,915 | 2,388 | 32,344 | 0 | 2 |
| Phase 1 (baseline, `60e14ebd`) | triton | 260.1 | 95.4 | 1,623 | 241,521 | 383,053 | 8,132 | 184,765 | 0 | 2 |
| Phase 2 (Triton `Specialize`) | cpp | 125.9 | 48.8 | 168 | 144,599 | 258,915 | 2,388 | 32,510 | 0 | 2 |
| Phase 2 (Triton `Specialize`) | triton | 162.7 | 27.2 | 56 | 52,699 | 93,628 | 846 | 49,740 | 0 | 2 |
| Phase 3 (no queries in the walk) | cpp | 129.7 | 50.6 | 168 | 144,599 | 258,915 | 2,388 | 32,198 | 0 | 2 |
| Phase 3 (no queries in the walk) | triton | 189.8 | 31.9 | 56 | 52,699 | 93,628 | 846 | 49,774 | 0 | 2 |
| Phase 5a (fact literals) | cpp | 217.8 | 79.1 | 168 | 158,190 | 274,576 | 2,388 | 32,168 | 0 | 2 |
| Phase 5a (fact literals) | triton | 281.0 | 42.9 | 56 | 57,945 | 99,578 | 846 | 49,682 | 0 | 2 |
| Phase 5b (guarded joins) | cpp | 233.7 | 92.4 | 168 | 179,133 | 339,487 | 2,388 | 32,068 | 0 | 2 |
| Phase 5b (guarded joins) | triton | 280.5 | 47.3 | 56 | 65,832 | 122,186 | 846 | 49,700 | 0 | 2 |
| Phase 5c (view-independent walk) | cpp | 235.2 | 92.9 | 168 | 179,133 | 339,487 | 2,388 | 32,146 | 0 | 2 |
| Phase 5c (view-independent walk) | triton | 249.1 | 42.4 | 56 | 65,832 | 122,186 | 846 | 49,654 | 0 | 2 |
| Phase 5d (held literals as facts) | cpp | 194.4 | 74.6 | 168 | 179,133 | 339,487 | 2,388 | 32,118 | 0 | 2 |
| Phase 5d (held literals as facts) | triton | 221.7 | 36.6 | 56 | 65,832 | 122,186 | 846 | 49,692 | 0 | 2 |
| Phase 5d (on power) | cpp | 158.9 | 59.9 | 168 | 179,133 | 339,487 | 2,388 | 32,286 | 0 | 2 |
| Phase 5d (on power) | triton | 177.9 | 27.8 | 56 | 65,832 | 122,186 | 846 | 49,678 | 0 | 2 |
| Phase 7 (epochs) | cpp | 159.1 | 58.3 | 168 | 179,133 | 339,487 | 2,388 | 32,216 | 0 | 2 |
| Phase 7 (epochs) | triton | 172.0 | 26.4 | 56 | 65,832 | 122,186 | 846 | 49,670 | 0 | 2 |
| Phase 8 (warm start) | cpp | 160.0 | 59.2 | 168 | 179,133 | 339,487 | 2,388 | 32,250 | 0 | 2 |
| Phase 8 (warm start) | triton | 190.6 | 29.7 | 56 | 65,832 | 122,186 | 846 | 49,736 | 0 | 2 |
| Phase 9 (loop) | cpp | 182.4 | 76.6 | 168 | 179,133 | 350,537 | 4,468 | 44,892 | 0 | see Phase 9 |
| Phase 9 (loop) | triton | 194.4 | 33.9 | 56 | 65,832 | 125,416 | 1,591 | 54,191 | 0 | see Phase 9 |
| Phase 10 (cleanup) | cpp | 222.7 | 94.9 | 168 | 179,133 | 350,537 | 4,468 | 44,889 | 0 | as Phase 9 |
| Phase 10 (cleanup) | triton | 248.1 | 45.4 | 56 | 65,832 | 125,416 | 1,591 | 54,173 | 0 | as Phase 9 |

## Phases

Common test set, `DB_TESTS`:

    .venv/bin/python -m pytest -n 8 tests/unit/analysis/test_digit_bound.py \
        tests/unit/analysis/test_digit_bound_oracle.py \
        tests/unit/analysis/test_digit_bound_backends.py \
        tests/unit/analysis/test_format_infer.py

**Output snapshot.**  Every phase diffs `--dump` against the previous phase's.
Phases 2, 4, 5, 7, 8 and 10 must produce identical output.  Phases 3 and 9
may only tighten (6 was dropped).  Any loosening is a bug.

### Phase 1 - Baseline and regression net

**Done.**  Where it diverged:
- `checks` is counted in `_ComponentSolver._record`, which every backend's
  check passes through (z3, z3-opt, cvc5), so no `evaluation/sensitivity/`
  backend changed.  `variables` is counted in `_ComponentSolver.assume`.
- `--dump` writes `<dir>/cpp/<design>.cpp` and `<dir>/triton/<design>.py`
  (the kernel's source).
- `evaluation/sensitivity/tests`: only `test_z3_opt_solver.py` runs here;
  the other two need `matplotlib` and `cvc5`, which this environment lacks.
- The test is `TestRefinementReachesAFixpoint` on `_zero_then_sum`; today it
  gives precision 160, magnitude 128.
- Snapshot: `evaluation/results/digit-bound-fixpoint/phase1/models/`,
  identical to the models measured before the plan.


- `solver.py`: `SolverStats.checks` (counted in `_ComponentSolver._check`)
  and `SolverStats.variables` (counted where a backend first encodes a
  variable, e.g. `Z3Solver._to_z3`).  `evaluation/sensitivity/` backends
  updated to match.
- `compile_times.py`: columns `stores`, `variables`, `checks`, `degraded`;
  `--dump DIR` writes each generated model.
- `test_digit_bound.py`: the witness, `TestRefinementReachesAFixpoint`,
  asserting `round(y)`'s magnitude `<= 15` and precision `<= 40`;
  `xfail(strict=True)` until Phase 9.
- Record the baseline row and snapshot.

Separate because every later phase is measured and diffed against it.

Tests: `DB_TESTS` and `.venv/bin/python -m pytest evaluation/sensitivity/tests`.

### Phase 2 - Triton: `Specialize` without digit bounds

**Done.**  As planned.  All 112 models identical to Phase 1's; C++ counts
unchanged (`checks` within run-to-run noise).  `tests/unit/backend/triton`
skips the tests that launch kernels here (no `torch`), with and without the
change.

- `backend/triton/compiler.py:138`: `Specialize.apply(module, size_key=True,
  use_digit_bounds=False)`, with a one-line comment saying why.

`Specialize` reads its analysis only at calls (`fa.by_call`: the callee's
spec key and `bound_params`), so its digit bounds are demanded only at call
edges the backend keeps.  Triton keeps none: `normalize_module` inlines every
callee, and the emitter runs the pipeline, digit bounds included, on the one
kernel.  C++ keeps every call edge (it never inlines), so it keeps them.

Separate because it stands alone and removes most of the repeated pipeline
runs before the refactor below is measured.  Measured before the plan
(outside the repository): Triton pipelines 1,623 -> 56, walks 6,133 -> 56,
checks 184,396 -> 49,840, solver 95.0 s -> 25.4 s; all 56 kernels identical.

Tests:

    .venv/bin/python -m pytest -n 8 tests/unit/backend/triton \
        tests/unit/transform/test_specialize.py

Regenerate every model and diff against Phase 1's snapshot: identical.
Record a measurement row.

### Phase 3 - No solver queries during the walk

**Done.**  Renamed after it landed: `_floor` -> `_minimum`, and the merges'
lower bounds are `_merges` / `_bound_merges_below`.  Where it diverged:
- A callee's walk runs inside its caller's, so the merges' lower bounds are
  stated by the top-level walk (`DigitBoundInfer.analyze` ->
  `_bound_merges_below`), its callees' included, not at the end of each walk.
- They are stated after `_replay_all`, so `_bound_merges_below` replays
  again: index-set copies get them, as they did when stated mid-walk.
- The assertion is `DigitBoundStore.walking`, a count of walks in progress,
  checked by `maximums` and `reaches`; not debug-only.
- Models identical, and every count but `checks` unchanged: no lower bound
  came out tighter on this suite.

- `infer.py`: `_merge_arms` records `(m, ift, iff, facts)` instead of calling
  `_floor`; `_DigitBoundInferInstance.analyze` states `m >= lo` for each after
  `_replay_all`.  A floor computed over the whole system is at least the
  mid-walk one, so this can only tighten.
- Assert in `DigitBoundStore` (debug) that no query runs before the walk
  ends.

Separate because epochs (Phase 7) assume a walk that only states
constraints.

Tests: `DB_TESTS`.

### Phase 4 - Audit; format-bound sites

**Done.**  Where it diverged:
- A site records a `_Reading` (`LOGB_ABOVE`, `LOGB_BELOW`, `INT_RANGE`;
  renamed in 5c to `_BoundKind`: `LOGB_UPPER`, `LOGB_LOWER`), not a value:
  `_format_bound(t, of, reading, low)` reads it from the walk's view, and
  `refine` re-reads it from a later one.  Guards are the walk's: the arms
  at creation, `_high_if` from the walk's view.
- `refine` is a field of `DigitBoundAnalysis`, like `assume_at`: it needs
  the walk to replay index-set copies (`_replay_all`) after appending.
  `_callees` became a dict by call, so `refine` finds each callee's view.
- Tests: `TestRefineRestatesFormatBounds`.  Restating round 2's view into
  the walked system already gives the witness's round-3 bounds (magnitude 15,
  precision 40), with no re-walk.
- Models identical, every count unchanged.  Seconds rose about 60% on the
  first run, under memory pressure; run back to back with Phase 3's code,
  Phase 4's was the faster.

The audit, every `self.view` read in `infer.py`:

| read | where | decides | class |
|---|---|---|---|
| `logb_range` | `_fresh_interval`, `Round`/`Cast` grid, `Logb` value, call return | a bound on a term | **bound**: site |
| `int_range` | `_fresh_value` | a value term's range | **bound**: site |
| `int_range` is known | `_value_uncached` (3 cases) | whether a value term is minted | **identity** (revised in 5c, from "mint by type") |
| `int_value` | `_value_uncached`, `_def_value` | a constant instead of a value term | **identity** (revised in 5c, from `lo = hi = c`) |
| `int_range` | `_exact_int` | the exact integer rule, or a fresh value | **fact** |
| `has_non_finite` | `_high_if` (now `_high_where_finite`), `_fresh_value` | a bound's guard | **fact** |
| `has_digits`, `has_non_finite` | `_visit_branches` | which arms a phi joins | **fact** |
| `int_value(a) != 0` | `_live_arms` | which arms an `IfExpr` joins | **fact** |
| `has_finite` | `_visit_return` | whether a return joins | **fact** |
| `int_value(v) == 0` | `_zero_paths` | which comparisons are zero tests | **identity** |
| `int_value(p.first) == 2` | `_exp2_arg` | `2 ** k` stated exactly | **identity** |
| `int_value` | `_part_key`, `_at_index` | index-set keys | **identity** |
| `int_value == 0`, `== 1` | `_counts` | a loop counter, so index spaces | **identity** |
| `view_of_call` | `_visit_call` | whether a callee is walked | **identity** |

No read fits none.  Two differ from the design table: `int_value(e) == 0`
in `_zero_paths` and `_counts` is identity (it shapes guards and index
spaces), not fact; and `_exact_int`'s `int_range` is a fact the table missed.

- Classify every `self.view.*` read in `infer.py` as bound, fact or
  identity; record the table here.  A read fitting none is a finding, raised
  before continuing.
- `infer.py`: a `_FormatBoundSite` record (term, of, side, guards);
  `_format_bound` appends one and states it from the round-1 view.
  `DigitBoundAnalysis.refine(view) -> bool` restates format-bound sites as
  described above.
- No caller calls `refine` yet; output identical.

Separate so the format-bound mechanism lands before the walk's reads move onto
it.

Tests: `DB_TESTS`, plus a unit test that `refine` on the round-1 view appends
nothing and on a tighter view appends exactly the tighter bounds.

### Phase 5 - View-independent walk

Split in three commits, 5a-5c.  Settled before starting:
- **A fact literal is established in the store**, not the solver: the
  literals that hold (`_holding`) join every query's closure.  No solver
  protocol change.  Phase 7 keys its cache by the caller's assumptions,
  before closure, since establishing a literal changes the closed set.
- **A fact literal has no binder keys** (format inference's fact holds at
  every index), and implies the existing literals it entails (`high(t)`,
  `not_neg_inf(v)`) through `store.imply`.  Index-set copies rename those but
  keep the fact literal, so a copy is bounded as the original is.
- **Constants are round 1's.**  A constant term comes from FI round 1's
  `int_value`, an identity read; a singleton a later round derives
  (`r` in `{0}`) reaches the store as a format bound on a value term, where
  one exists.  (This replaces "constants split by source": round 1 is
  already a fixed input, whatever it folded.)

Fact reads and their encoding:

| fact read | always stated | guarded by the fact |
|---|---|---|
| `has_non_finite` in `_high_where_finite`, `_fresh_value` | the bound under `high(t)` / `not_neg_inf(v)` | `finite(loc)` implies those literals |
| `has_digits`, `has_non_finite` in `_visit_branches` | the bracket over every arm | `nodigits(A)` -> the bracket over the other |
| `int_value(a) != 0` in `_live_arms` | the merge of both arms | `zero(A)` -> the other arm |
| `has_finite` in `_visit_return` | the join of every return | `nofinite(r)` -> the join without `r` (stand-ins) |
| `int_range` in `_exact_int` | a fresh value variable | `exact(e)` -> it equals the exact term |

#### Phase 5a - Fact literals, asserted

**Done.**  Where it diverged:
- The first run doubled variables and constraints and took 4.5x the solver
  time.  Three fixes, each kept:
  - `DigitBoundStore.instance` copied a variable met through a guard literal
    with all its constraints.  A literal is a free Boolean, so such a copy now
    replays only its implications (`_IndexSet.through_literal` remembers it
    across replays).
  - `_ComponentSolver._assumed`: a check passes only the literals its
    component's guards name, not the whole closure (z3-opt too).
  - The store keeps the literals that hold everywhere (`_holding`, grown by
    `_hold`), and `_add` drops them from a guard.  `_asserted` is gone.
- What remains: established facts now activate every constraint they guard,
  where before a constraint stated before its fact was active only if a
  query's own literals implied its guard.  More is active, so C++ solver time
  is about 1.3x Phase 4's; Triton's is within noise.  Models identical.
- `_active` mints an `X` variable wherever a finiteness guard exists, which
  is now everywhere: about 9% more variables.

- `DigitBoundStore`: an asserted set, `establish(lit) -> bool`, and
  `closed()` closing over it.
- `infer.py`: `_Fact` (as `_BoundKind`) and `_FactSite`; `finite(of)` for the
  two `has_non_finite` reads that choose a guard; `refine` asserts a fact
  site's literal where the view proves it.

Tests: `DB_TESTS`.  Snapshot identical; record a measurement row (queries
now carry the asserted literals).

#### Phase 5b - Dropped arms and returns as guarded joins

**Done.**  Where it diverged:
- Each site mixes identity with constraints.  `_live_arms` stays, read
  from the walk's view, only for identity (`_unify_elements`,
  `_one_space`); a single syntactic return still shares its terms as `ret`.
- Literals: `zero(loc)` (`IfExpr` arms), `nodigits(loc)` (phi arms),
  `nofinite(loc)` (returns), beside 5a's `finite(loc)`.
- Phi: a bracket over every written arm, plus, per arm `A`,
  `nodigits(A) ->` the other arm's bracket, under `high(phi)` and, with
  `finite(A)` too, without it.
- Returns: not 2^k - 2 guarded merges but stand-ins (`_skip_non_finite`,
  `_stand_in`): each return's term, short of the result's under
  `nofinite(r)`, so one `max` / `min` over them skips every such return.
  A stand-in varies over its term's index spaces, or replay would share it
  across copies.
- `_all` is generic.  Models identical; constraints 24% over 5a, C++ solver
  time 17%.

The `_visit_branches`, `_live_arms` and `_visit_return` rows above.

Tests: `DB_TESTS`.  Snapshot identical; record a measurement row.

#### Phase 5c - Value terms; `FixedView`

**Done.**  Where it diverged:
- `view_of_call` is still read through `self.view`: whether a callee is
  walked is identity, but the callee's walk needs its full view.
- `_exact_int` returns `None` where the range decides; `_range_exact` and
  `_resolved_ctx` are module-level, so `_Fact.EXACT_INT` reads any view; the
  exact rules moved into `_exact_value`.
- Renamed `_Reading` -> `_BoundKind` (`LOGB_UPPER`, `LOGB_LOWER`,
  `INT_RANGE`; `read` -> `bounds`).
- Tests: `TestTheWalkIsIndependentOfItsView`, with `_RefinedView` (one
  analysis's identity reads, another's bounds and facts).  Its exactness case
  (`_exact_by_range`, an add under a saturating 8-bit fixed context) fails on
  5b's walk and passes here.
- Models identical; every count equal to 5b's: on this suite no integer
  result's exactness depends on its range, and every fresh value already had
  one.

- `_exact_int`: where exactness depends on the integer range (bounded
  fixed-point and float contexts), the value is a fresh variable with
  `exact(e) -> v = exact term`, stated as two guarded inequalities.  Where
  the context alone decides, as today.
- Whether a value term exists stays round 1's (`int_range` known): identity.
  `_fresh_value` always records its `INT_RANGE` site, so a later round can
  bound the term.
- `FixedView` protocol: `int_value`, `int_range` known, `view_of_call`, and
  the structural analyses (`type_info`, `ctx_use`, `array_size`, `scopes`).
  `FormatView` extends it.  The walk's structural code reads `self.fixed`;
  `self.view` is read only by `_restate` and `_establish`.
- No `refine(first)` after the walk: the walk states round-1 bounds and
  facts as it makes their sites (see "The walk").

Tests: `DB_TESTS`, plus a symmetric test: walking with view A and refining
with B gives the same bounds everywhere as walking with B and refining with
A, for two views agreeing on identity reads.  Snapshot identical; record a
measurement row.

#### Phase 5d - Held literals as solver facts

Not in the first plan: after 5c, C++ generation was 1.8x Phase 3's.  A
profile of `amd.cdna3.fp8` put half the growth in z3py converting
assumption literals (z3's search itself unchanged) and a third in the walk.

- `Solver.establish(literal)`: `_ComponentSolver` states a held literal once
  into each solver whose constraints it guards (`_state`, `_units`, backend
  hook `_encode_literal`), and `_assumed` no longer passes held literals.
  `DigitBoundStore._hold` calls it for each literal that comes to hold.
- `DigitBoundStore.imply` finds a duplicate in a set of the rules stated,
  not by scanning every rule sharing a premise.
- z3-opt keeps passing held literals (its optimizers do not state them);
  cvc5 gets `_encode_literal`.

Tests: `DB_TESTS` and `test_z3_opt_solver.py`.  Snapshot identical.

**Done.**  Models identical.  C++ generation 235 s -> 194 s, solver 93 s ->
75 s; Triton 249 s -> 222 s, solver 42 s -> 37 s.  C++ solver time is still
1.5x Phase 3's: the rest is 5b's 24% more constraints, to encode and search,
and the walk's replay of them.

### Phase 6 - Precision format bounds

**Dropped.**  `lsb - msb >= 1 - p` is true of every value, but a list's (or a
loop's) `lsb` is one solver variable for every element, and a rule between it
and a scalar (`lsb(sum) >= lsb_x`) is sound only because that variable may
sit below every element's grid.  Coupling it to `msb_x` lets one variable pair
stand for the largest element's magnitude and the finest element's grid at
once: the oracle found `P(sum(xs)) = 276` above the store's bound on 70
programs.  Restricted to values outside every binder, it was sound and
tightened no model (C++ 1% more constraints).  A per-element digit term beside
the shared `lsb`, with every grid rule twinned over it, would express it; that
is a change to the summary encoding, not to this plan.

- `FormatView.prec(of)` and `FormatAnalysis.prec`: a format's digit count,
  where finite.
- Format-bound sites of side precision: `msb - lsb + 1 <= p`.

### Phase 7 - Epochs; stale answers kept

**Done.**  Where it diverged:
- No assertion of the alternation beyond the walk's: an epoch begins at the
  first query after a statement (`_query_epoch`, `_dirty`), whatever stated
  it -- `_add`, `imply`, `establish` -- so nothing else needs refusing.
- `SolverStats.confirmed` moved to Phase 8, which is what fills it.
- Tests: `TestEpochs` (reused within an epoch; a maximum asked again after a
  statement; a refutation reused across one, with no check).
- Models identical; no measurable change in time or checks, run back to
  back with 5d's code (the plan's one round asks each point once).

- `DigitBoundStore`: an epoch counter, advanced when the store switches
  between stating and querying.  `_answers` and `_decisions` entries carry
  their epoch; `_add` no longer clears them.  An entry from the current epoch
  is returned; a stale maximum is kept for Phase 8; a stale `False` decision is
  returned as is.
- Cache keys use the caller's assumptions, before closure (see "Solving").
- No solver protocol change.

Separate because it changes the store's invalidation contract, on which
Phases 8-9 rely, without changing any answer.

Tests: `DB_TESTS`; record a measurement row.

### Phase 8 - Warm-started bisection

**Done.**  Where it diverged:
- Only stale answers warm-start.  On four designs a maximum took 4.9 checks:
  1 to find a model, 2.45 doubling, 1.45 bisecting.  A stale answer
  replaces the last two with one check when it is still exact; a format
  bound's constant, far above most answers, would replace doubling with a
  longer bisection.
- `confirmed` counts a warm start settled in one check;
  `compile_times.py` reports it.
- Models identical; `confirmed` is 0 everywhere: with one round, nothing is
  asked again after a statement.  Phase 9 is what re-asks.

- `SolverStats.confirmed`: stale answers confirmed unchanged by a single
  check, the cost the epoch reopen condition (below) measures.
- `Solver.maximize(objectives, assuming, above=None)`: `above[i]` a proven
  upper bound or `None`.  `_bisect` with a bound: `reaches(bound)` sat ->
  `bound`; else bisect in `[model value, bound)`.
- `DigitBoundStore.maximums` passes the stale answer.
- `evaluation/sensitivity/` backends accept and may ignore `above`.

Tests: `DB_TESTS`, `.venv/bin/python -m pytest evaluation/sensitivity/tests`,
plus `TestBisection` cases: an exact `above` costs at most two checks, and a
loose one gives the same answer as none.  Record a measurement row.

### Phase 9 - The loop

**Done.**  Where it diverged:
- `_meet` (`format_infer/analysis.py`), by `match` on both bounds: lists and
  tuples elementwise, sets intersected, a set filtered by membership in a
  format, two formats through `_narrowed`; otherwise the first bound.
- The ceiling reaches callees through `FormatAnalysis.by_call`.
- `FormatInfer.REFINE_ROUND_LIMIT = 8` counts passes with digit bounds.
- Rounds are counted by a probe, not a `compile_times.py` column: they
  happen inside `FormatInfer.analyze`, which nothing there observes, and a
  counter in it would serve only the report.
- Tests: the witness passes without its `xfail`; `TestMeet`.
- Models identical: the loop tightened nothing on this suite.  C++ queries
  2,388 -> 4,468, checks 32,250 -> 44,892, solver 59 s -> 77 s.  Of the
  re-asked objectives, about 6,100 of 6,200 came back unchanged
  (`confirmed`), at two checks each: nearly all the added checks.  This is
  the epoch item's reopen condition (see "Settled after review").
- Rounds (passes with digit bounds, by a probe): C++ 24 runs 1, 154 runs 2,
  2 runs 3; Triton 6 / 51 / 1.
- Profile of `amd.cdna3.fp8` against Phase 1's commit, on power: +18% in
  all; solving nearly flat (twice the queries, each check cheaper after
  5d); the growth is replay in the walk (+0.9 s, 5a-5c's constraints) and
  the second round (+1.3 s: a pass, its queries, `refine`).

#### Phase 9b - `refine` skips what the store proves (tried, dropped)

A second round looked like the store's own conclusions coming back.  A
prototype (outside the repository) appended a format bound only where the
store reaches past it: it skipped 2,189 bounds, but every run that took two
passes still took two -- each first `refine` appended at least one bound the
store did not prove -- and the decisions cost 2,560 more queries.  The second
round is the fixpoint's real cost, not redundant work.

- `_FormatInferInstance(ceiling=...)`: each `_set_def_bound` and each
  expression visit meets its bound with the ceiling's.  A `FormatBound` meet:
  scalars through `_narrowed`; tuples and lists elementwise; a `SetFormat`
  filtered by membership in the other.
- `FormatInfer.analyze` runs the loop above.
- The witness's `xfail` is removed.

Tests: `DB_TESTS`, plus consumers:

    .venv/bin/python -m pytest -n 8 tests/unit/transform/test_specialize.py \
        tests/unit/transform/test_round_elim.py tests/unit/backend/cpp \
        tests/unit/backend/triton

Record a measurement row; snapshot may tighten.

### Phase 10 - Delete what the principle makes unnecessary

**Done.**  Where it diverged:
- `_meet_digit_bounds`'s `REAL_FORMAT` branch was redundant on its own:
  `_narrowed` meets the top format with the digit bounds' format exactly as
  it did.
- `_prec` inlined; `_type_of` narrows by the key's type.
- The renames go by identifier token (strings and comments untouched),
  `*name*` references in docstrings with them; the z3 and cvc5 backends'
  `_lit` / `_lits` became `_literal` / `_literals` too.
  `partial_eval.py`'s own `_lit` is another class's, left as it is.
- Building z3 terms through z3's low-level API is deferred: a performance
  rewrite, not something the principle made unnecessary.  After Phase 9,
  building component solvers is about 17% of a profiled `amd.cdna3.fp8`.
- Models and every count identical to Phase 9's.  Seconds ran 22-28%
  higher with no change in work, on power: run-to-run noise beyond the 10%
  measured earlier, which the final back-to-back measurement controls for.

Each candidate is removed only if the snapshot is unchanged without it:

- `_meet_digit_bounds`'s `fmt == REAL_FORMAT` replace branch: the ceiling
  meet covers it.
- The `FormatInfer.analyze` and `infer.py` docstrings' two-pass rationale.
- Building z3 terms through z3py (`Z3Solver._to_z3`, `_encode`): about 4 s
  of a profiled `amd.cdna3.fp8`; z3's low-level API would skip most of it.
  Engineering, not design; measure after Phase 9 first.
- `DigitBoundStore._prec`, which only shares one `maximums` call between
  `prec` and `digit_bounds`: inline it into both.
- `_type_of`'s `type: ignore[arg-type]` (`infer.py`), which predates this
  plan: narrow the dict by the key's type instead.
- Names in code this plan did not write, to match the code it did: a
  parameter `of` (an expression or definition a fact is about) becomes `loc`,
  and `lit` / `lits` become `literal` / `literals`.  `of` is in
  `digit_bound/infer.py` (`FormatView` and the walk's helpers) and
  `FormatAnalysis`'s view methods; `lit` in `store.py`, `solver.py`,
  `z3_solver.py` and `infer.py`, and the `evaluation/sensitivity/` backends.

Tests: `DB_TESTS` and the Phase 9 consumer set.

### After the last phase

**Final measurement, done.**  Exported trees, back to back, on power; models
of all three identical (112 each).

| commit | backend | gen s | solver s | stores | constraints | queries | checks |
|---|---|---|---|---|---|---|---|
| `ee6be277` (Phase 1) | cpp | 173.6 | 69.2 | 168 | 258,915 | 2,388 | 32,422 |
| `ee6be277` (Phase 1) | triton | 388.7 | 141.7 | 1,623 | 383,053 | 8,132 | 184,427 |
| `18c4be13` (Phase 2) | cpp | 162.0 | 62.5 | 168 | 258,915 | 2,388 | 32,444 |
| `18c4be13` (Phase 2) | triton | 215.1 | 36.3 | 56 | 93,628 | 846 | 49,694 |
| `412c84e4` (final) | cpp | 230.6 | 97.2 | 168 | 350,537 | 4,468 | 44,954 |
| `412c84e4` (final) | triton | 231.5 | 41.8 | 56 | 125,416 | 1,591 | 54,225 |

Phase 1 and 2 run the same C++ code and differ by 7%: the noise.  The
refactor itself (Phase 2 to final): C++ generation +42%, solver +56%;
Triton +8%, +15%.  With Phase 2, Triton generation is 40% under the
baseline, C++ 33% over.  The C++ cost: the second round (154 of 180 runs),
5b's guarded joins (+24% constraints) and their replay.  Measured levers:
per-component change tracking (about 5% of C++ generation) and z3's
low-level API (deferred; building solvers is about 17% of a design).


- Final measurement: Phase 1's commit (`ee6be277`, the baseline), Phase 2's
  (Triton's `Specialize` change alone) and the last, each from an exported
  tree, run back to back on power with `compile_times.py -j 4`; models of
  the three diffed.  Phase 2 against the last isolates what the refactor
  itself costs or saves.

- Design docs: `docs/todos/digit-bound.md` (a section on the product: the three
  classes of FI reads, format-bound and fact sites, rounds; section 5 on
  epochs, stale answers and warm starts); the module docstrings of
  `format_infer/analysis.py` ("Analysis pipeline") and `digit_bound/infer.py`;
  `FormatInfer.analyze`'s docstring.
- Full suites and lint, once:

      .venv/bin/python -m pytest -n 8 tests/unit
      .venv/bin/python -m tests.infra
      .venv/bin/python -m tests.infra.backend.cpp
      make lint

## Open items

None.

## Settled after review

- **Round cap:** 8 (as `Specialize._MAX_ROUNDS`), no error on reaching it,
  rounds reported.  Stopping is always sound.
- **Reuse across pipeline runs** (`Specialize` rounds, C++ emit, Triton's
  two runs): out of scope.
- **Tighter DB rules** for the gaps the loop exposes (e.g. a zero operand
  relating `r + z` to `z`): separate work; the loop stays for generality.
- **The walk is independent of what the loop refines.**  Bounds and facts
  are constraints appended each round; only identity reads come from FI
  round 1.  Replaces freezing structural reads at round 1.
- **Cache invalidation is by epoch, not by component.**  A stale answer
  costs one confirming check even where no new constraint touched its
  component; per-component versions would skip it, at the price of a second
  union-find or a solver protocol change.  Reopen if Phase 9's measurements
  show `confirmed` checks a significant share of solver time.  Measured after
  Phase 9 (a probe): of the points asked again in a later round, 49% (C++)
  and 46% (Triton) sit in a component nothing touched since, at two checks
  each -- 13% of C++'s checks and 3% of Triton's, about 5% of C++
  generation.  Kept by epoch; revisit if the final measurement shows Phase
  9's cost matters.
- **No batched solve.**  Maximizing every point in one optimization returns
  one solution, not each point's maximum; box optimization is N
  optimizations (`Optimize`, 2-3x slower than bisection); points differ in
  their literals; and an all-bounds closure exists only for difference
  constraints, which `max`/`min`, guards and three-variable terms exceed.
  Epochs and warm starts give the reuse batching was meant to.
- **Pipeline-level reuse** (`pipeline-reuse.md`): Phase 2 is its one
  change.  `Specialize` keeps digit bounds wherever the backend keeps call
  edges (C++).  Caching callee walks is not planned: after Phase 2, a walk
  of a callee happens only at a C++ call edge.
- **Established facts activate what they guard** (option (a) of 5a's open
  item).  Their cost was z3py passing them as assumptions, not the search;
  Phase 5d states them as solver facts instead.
