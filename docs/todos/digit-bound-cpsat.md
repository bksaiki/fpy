# Digit-bound inference: a CP-SAT backend

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.

## Working policy

- **Pause after each phase for review.** Do not begin the next phase until the
  current one has been looked at.
- **Do not commit.** The author of the change leaves the working tree dirty;
  commits are made by the repository owner.
- **Run only the tests relevant to the phase.** The full unit suite runs once,
  at the end, after the last phase.
- **Comments stay succinct**, and notes about *process* (what was tried, what
  a phase decided, why an ordering was chosen) belong in this document, not in
  source comments.

## Context

`_ComponentSolver.maximize` (`fpy2/analysis/digit_bound/solver.py`) finds each
maximum with `_bisect`, a sequence of z3 satisfiability checks.  Usually that
is fast.  On a component with many `lhs <= max(...)` constraints (`Rel.LE_MAX`,
a disjunction), single checks can take seconds and some hit the 10 s limit.
That costs time and, through `Status.UNKNOWN`, precision.

Synthetic systems shaped like the store's (add, phi, mul, round): one
component, 120 objectives, 2 cores.

| Constraints (`<= max`) | Method | Median / objective | Worst | Total |
| --- | --- | --- | --- | --- |
| 125 (58) | z3 bisection, 10 s/check | 4.9 ms | 204 s | 295 s, 17 checks timed out |
| 125 (58) | CP-SAT, 1 worker | 3.9 ms | 14 ms | 0.5 s |
| 232 (122) | CP-SAT, 1 worker | 10.5 ms | 85 ms | 1.6 s |
| 232 (122) | z3 bisection | — | — | 10 objectives unfinished after 4 min |
| 34 | z3 bisection / CP-SAT 1 worker | 0.89 ms / 1.06 ms mean | | |

Caveats: that bisection had no propagated starting bound (the repo's has one),
and the systems had no guards and only bounded inputs.  All 189 CP-SAT answers
cross-checked against z3 matched.

Goal: decide whether the digit-bound store should switch from z3 bisection
to OR-Tools CP-SAT.  `CpSatSolver` answers `maximize` with CP-SAT and lives in
`fpy2` beside `Z3Solver` as a candidate default.  z3 stays the default until
the sensitivity run settles the question; switching is a later change.

Existing pieces the backend builds on:

- `Z3Solver` (`fpy2/analysis/digit_bound/z3_solver.py`): `_bisect`,
  `_reaches`, and `reaches` stay on z3.
- `Z3OptSolver` (`evaluation/sensitivity/z3_opt_solver.py`): the template.  It
  subclasses `Z3Solver`, overrides only `maximize`, and keeps one optimizer per
  component root together with the number of `self._group[root]` constraints
  already encoded.
- `DigitBoundStore.closed` (`store.py`) always includes the held literals in
  the `assuming` it passes, so `_guarding(vs, assuming)` contains every held
  literal that guards the component.

## Design

### Class

```python
class CpSatSolver(Z3Solver):
    def __init__(self, timeout_ms=10_000, keep_trace=False, *, confirm=True, workers=1): ...
```

- `run.py` constructs backends with `timeout_ms=` and `keep_trace=`, so the
  constructor keeps both.
- `'cp-sat'` is the hybrid (`confirm=True`); `'cp-sat-pure'` is
  `partial(CpSatSolver, confirm=False)`.
- `workers=1` follows the repo default of one thread.

### Per-component model

Each component root gets one `CpModel`, built lazily.  Alongside it the solver
keeps that model's variables by `_Var.index`, its literals by number, a cache
from `Term` to CP-SAT expression, and `n`, the number of `self._group[root]`
constraints it has encoded.  Before each solve, `self._group[root][n:]` is
encoded.  This works because a component's list is only ever appended to:
`_union` extends the surviving root's list.  An absorbed root's model is never
used again.

### Encoding

| Store | CP-SAT |
| --- | --- |
| variable | `new_int_var(-_RANGE, _RANGE, name)`, `_RANGE = 2**40` |
| guard literal | `new_bool_var(name)` |
| `Term` | `LinearExpr.weighted_sum(vars, coeffs) + const` |
| `LE` | `add(lhs <= rhs)` |
| `EQ` | `add(lhs == rhs)` |
| `LE_MAX` | fresh bool `b_i` per rhs term; `add_bool_or(bs)`; `add(lhs <= rhs_i).only_enforce_if(b_i)` |
| guard | `.only_enforce_if([...])` on the `LE`/`EQ`, or on the `add_bool_or` of an `LE_MAX`; nothing when the guard is empty |

Held literals are never stated into the model.  For each solve, every literal
in `self._guarding(vs, assuming)` (a set that includes the held ones) is fixed
with `with_domain(Domain(1, 1))`, and set back to `Domain(0, 1)` afterwards.
They are not passed as CP-SAT assumptions: under assumptions CP-SAT searches on
one thread with weakened presolve, and it stalled (see Phase 1).

### `maximize`, per objective `t`

The whole call runs inside `with self._query(named)`.  For each objective:

1. The base `maximize` computes `vs`, `literals` and `start`, then calls the
   `_ComponentSolver._maximum` hook, whose default bisects.  `CpSatSolver`
   overrides only that hook.
2. If `t` has no variables, answer `t.const`.
3. If `self._ceiling(t) * _MARGIN > _RANGE` (`_MARGIN = 2**10`), answer with
   `self._bisect(self._solver_for_vars(vs), t, literals, start)` and count a
   fallback.
4. If `confirm`, `start is not None` and
   `self._reaches(self._solver_for_vars(vs), t, start, literals)`, increment
   `stats.confirmed` and answer `start`.
5. Otherwise solve with CP-SAT: `clear_objective`, `maximize(expr)`, fix the
   query's literals, then a fresh `CpSolver` with
   `num_workers = workers` and `max_time_in_seconds = timeout_ms / 1000`.
   Pass the status through `self._record`.

| CP-SAT status | Answer | `_record` |
| --- | --- | --- |
| `OPTIMAL`, value `v` (read with `solver.value(expr)`, an exact int) | `inf` if `v > _ceiling(t)`, else `v` | `SAT` |
| `INFEASIBLE` | `-inf` | `UNSAT` |
| `FEASIBLE` / `UNKNOWN` | `start`, or `inf` if `start` is `None` | `UNKNOWN` |
| `MODEL_INVALID` | `_bisect`; count it as invalid | `UNKNOWN` |

A solve stopped early is never answered with its incumbent, because the
incumbent is a value below the true maximum.  A query with k objectives costs
k solves.

### Range rule (settled; accepted gap)

CP-SAT needs a finite domain for every variable.  If the domain cuts off the
true maximum, CP-SAT still reports `OPTIMAL`, with a value that is too low.

- Every variable gets `±2**40`.  Step 3 keeps `_RANGE` at least `2**10` times
  `_ceiling(t)`.  The margin was chosen, not derived.
- When the domain cuts off the maximum, the reported value is huge (an
  unbounded `y` came back as exactly `2**40`).  Any value above `_ceiling(t)`
  is answered `inf`, the threshold `_bisect` already uses.
- The remaining gap is accepted by the owner.  A low but plausible answer
  requires values to grow to about `2**40` through the constraints alone, for
  example a doubling chain about 40 deep.
- CP-SAT rejects a model whose domains sum past int64.  At `±2**40` that leaves
  room for about 4M integer variables per component.

## Phases

### Phase 1 - `CpSatSolver` and its unit tests

**Done.**

- `fpy2/analysis/digit_bound/cpsat_solver.py`: `CpSatSolver` as designed
  above.  Export it from `__init__.py` and add it to that module's docstring.
- `pyproject.toml`: add `ortools` to `dependencies`.  `evaluation/pyproject.toml`:
  pin `ortools==9.15.6755`, then update `evaluation/uv.lock` with `uv lock`.
  First confirm that a wheel exists for the venv's Python; the brief does not
  say which Python 9.15 was tested on.  Measure `import fpy2` time before and
  after (see the open items).
- `SolverStats`: add `fallbacks` and `invalid`.  `run.py` already records every
  field, so the counts reach the results with no special case.
- `tests/unit/analysis/test_digit_bound_cpsat.py`, every test run with
  `confirm=True` and with `confirm=False`:
  - The answer cases from `tests/unit/analysis/test_digit_bound_backends.py`
    (`TestAnswers`, `TestMaximizeAll`), restated against a handed
    `CpSatSolver`.  The plugin cannot cover these because they hand the store
    a `Z3Solver` themselves.
  - A guarded `le_max`, a two-literal guard, and `ge_min`.
  - Parity through `eq`: `x == 3 - 2*y` with `x <= 100` gives a maximum `x` of 99.
  - Constraints stated after a query, and components merged after a model
    exists (as `test_an_optimizer_learns_what_comes_after_it`).
  - Unbounded gives `inf`, unsatisfiable gives `-inf`, and a constant
    objective gives its constant.
  - A ceiling above `_RANGE / _MARGIN` is answered by bisection and counted as
    a fallback.
  - A zero time limit degrades to `start` or `inf`, and `stats.degraded`
    counts it.
  - Invalid count is 0 throughout.

Why it is its own phase: this is the entire new mechanism, and nothing
registers it yet, so existing runs cannot change.

```sh
pytest -n 8 -q tests/unit/analysis/test_digit_bound_cpsat.py
mypy fpy2 && ruff check fpy2
```

What happened:

- **Assumptions stalled.**  In `test_a_guarded_max[pure]`, a two-variable model
  hit the full 10 s limit when the guard was passed as an assumption.  CP-SAT
  knew the bound was `<= 2` but climbed the objective one unit at a time from
  `-2**40`.  With the literal fixed in the model instead, it solves in 0.5 ms.
  Assumptions also force single-threaded search, which made `workers` have no
  effect.  The literals are now fixed with `with_domain` (see Design).  The test
  fixture uses a 2 s limit and asserts `degraded == 0`, so a stall fails fast.
- **New `_maximum` hook.**  Added to `_ComponentSolver` so `CpSatSolver` does
  not copy the start-bound logic.  z3's behaviour is unchanged:
  `test_digit_bound.py` and `test_digit_bound_oracle.py` both pass (282 tests).
- **No single-term `LE_MAX` case.**  `store.le_max` already turns it into `le`.
- **The fallback test reuses an existing case.**  A `1 << 50` constant in an
  unrelated component pushes `_span`, and with it every objective's ceiling,
  past `_RANGE / _MARGIN`.  `_span` is global, so a large design may fall back
  often.  Watch the fallback count in the sensitivity run.
- **ortools 9.15.6755 has a wheel for Python 3.14.**  It pulls in pandas,
  protobuf, absl-py, immutabledict, python-dateutil and tzdata.  Relocking
  `evaluation/uv.lock` also refreshed its stale `fpy2` entry (0.3.1 to 0.3.2).
- **`import fpy2` is about 65% slower.**  Cumulative `-X importtime` went from
  0.39 s to 0.65 s (wall 0.50 s to 0.84 s).  Of that, 250 ms is
  `ortools.sat.python.cp_model`, and 190 ms of that is pandas, which `cp_model`
  imports at module level.  See the open item.

### Phase 2 - differential test against z3

- In `test_digit_bound_cpsat.py`: seeded random systems built
  from the store's shapes (affine `le`/`eq`, `le_max`, `ge_min`, guards with
  implications, unbounded inputs).  Each system is stated into a `Z3Solver`
  store and a `CpSatSolver` store.  Every `maximums` answer must match whenever
  z3's `stats.degraded == 0`.
- Keep it to seconds: a few dozen small systems by default.  A marker or
  environment variable enables a larger sweep.

Why it is its own phase: this is the soundness net for the range rule and the
encoding.  The generator is a review on its own, and a failure here should
send us back to Phase 1 rather than ship alongside it.

```sh
pytest -n 8 -q tests/unit/analysis/test_digit_bound_cpsat.py
```

### Phase 3 - register the backends

- `evaluation/sensitivity/backends.py`: add `'cp-sat': CpSatSolver` and
  `'cp-sat-pure': partial(CpSatSolver, confirm=False)`, and extend the
  docstring.
- `evaluation/sensitivity/report.py`: entries in `NAMES`
  (`'CP-SAT (Z3 confirm)'`, `'CP-SAT'`), `METHODS` (`'Confirm + CP-SAT'`,
  `'CP-SAT'`), and `MACROS` (`'cpsat'`, `'cpsatpure'`: letters only).
- Mention the new backends in `evaluation/README.md` (the `sensitivity` row)
  and in `evaluation/sensitivity/README.md`.
- Leave alone: `default_solver`, the `Solver` protocol, `store.py`, `infer.py`,
  and `config.SENSITIVITY_BACKENDS`.

Why it is its own phase: it is the only change that existing tooling sees.

```sh
cd evaluation
uv run pytest -n 8 -q sensitivity/tests
for b in cp-sat cp-sat-pure; do
  PYTHONPATH=sensitivity uv run pytest -p solver_plugin --digit-bound-solver $b -n 8 -q \
    ../tests/unit/analysis/test_digit_bound.py ../tests/unit/analysis/test_digit_bound_oracle.py
done
uv run sensitivity/run.py --smoke -b z3 cp-sat cp-sat-pure
```

### After the last phase

```sh
make lint && ruff check evaluation/sensitivity
pytest -n 8 tests/unit
cd evaluation && uv run sensitivity/run.py -b z3 cp-sat cp-sat-pure   # long; announce first; -j 1 (timing)
```

Record the results here:

- Which test levels pass.
- For each backend: compile time, solver time, and the slowest query.
- `stats.confirmed` relative to `stats.queries`, plus fallbacks, invalid, and
  `stats.degraded`.
- Hybrid against pure: which is faster, and on which designs.
- Every design whose C++ differs from z3's output, the query that differs, and
  which side is right.
- The largest `_ceiling` seen.  `_span` sums over the whole store, so a large
  design may cross `2**30` and fall back.  If fallbacks are common, report
  that and leave `_ceiling` as is.

## Open items

### Should `ortools` be a hard dependency, imported with `fpy2`?

With `CpSatSolver` exported from `__init__.py`, `import fpy2` loads `ortools`
(and its protobuf) even though z3 stays the default.  The alternative is an
optional extra with a lazy import, which costs a guarded import and a skip in
the tests.  If CP-SAT becomes the default, a hard dependency is what we would
want anyway.

Provisional: a hard dependency, imported at the top of `cpsat_solver.py`, as
the brief has it.  Reopen if Phase 1 measures a noticeable increase in
`import fpy2` time, or if the switch is rejected.

Reopened by Phase 1: `import fpy2` rose from 0.39 s to 0.65 s, mostly pandas
loaded through `cp_model`.  One cheap middle option: keep the hard dependency
but import `cp_model` inside `CpSatSolver.__init__` and its methods, so only a
store that uses CP-SAT pays the cost.

### Should `_Bounds` narrow variable domains?

The brief allows narrowing a domain only to bounds `_Bounds` has proven, but
does not require it.  Bounds proven under held literals hold everywhere, so
narrowing is sound and may speed up CP-SAT.  The cost is that `_bounds` keeps
tightening after a variable is created, so narrowing means tracking those
updates and adding constraints for them.

Provisional: no narrowing, every variable at `±_RANGE`.  Reopen if CP-SAT
solve time dominates on the full run.
