# Digit-bound inference: speed follow-ups

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.

## Working policy

- **Pause after each phase for review.**  Do not begin the next phase until
  the current one has been looked at.
- **Do not commit.**  The working tree stays dirty; the repository owner
  commits.
- **Run only the tests relevant to the phase.**  The full suites run once,
  after the last phase.
- **One heavy job at a time**: a test suite, a timing run, or a design
  comparison; never in parallel.
- **Timing is one run of the new tree** against the previous phase's stored
  numbers (the first, Phase 1's, paired with `main`); a difference inside the
  same-tree spread (5% on totals) is noise.  A search change is also judged by z3's
  work (the per-check delta of its `rlimit count`), which does not depend on
  the clock.
- **Comments stay succinct**; process notes belong here, not in source
  comments.
- **Design docs are synced after the last phase**, so they never describe an
  intermediate state.  Each phase records its decisions here instead.
- **Design docs stay succinct**: only what a reader needs to understand the
  current implementation.

## Context

`docs/todos/digit-bound.md` lists six future optimizations.  Each was
prototyped against `main` (6e8e736c) on five slow designs (`nv.blackwell.nvfp4`,
`nv.ampere.tf32.f32`, `amd.cdna3.tf32`, `nv.volta.f16.f16`,
`amd.cdna2.bf16_1k`), both backends.  Where a compile's time goes:

| phase | share of compile |
|---|---|
| digit-bound queries (z3 checks ~55% of them, encoding ~20%, `saturate` ~8%) | 40% |
| digit-bound interpreter | 5% |
| format inference itself | 9% |
| everything else (other analyses, transforms, emitters) | 46% |

What each idea measured:

| idea | result | verdict |
|---|---|---|
| terms through z3's C interface | all 58 designs: solver time 0.71-0.74, compile 0.94 (medians); formula counts identical | Phase 1 |
| reuse the last model across searches | checks 730 -> 656, z3 work -5%; compile within noise | Phase 2 |
| `saturate`'s candidate indices without `Term` arithmetic | identical on all 176 calls; 0.50 -> 0.11 s | Phase 3 |
| smaller components | a query's slice, guard variables left free, is nearly its component (median 1,117 of 1,179 formulas) | dropped |
| take back a failed map loop | the 8 failed loops state 0 formulas | dropped |
| decide "not a map loop" from the text | failed attempts cost 0.01 s | dropped |
| liveness from the function's own analysis | 0.04 s in all | dropped |
| keep several models (8, or every one since the solver changed) | fewer checks (569 at most), but z3 work +4% to +12%: other models send later checks down other paths | dropped |
| bisection jumps to a model's value; "one past the first value" first | z3 work unchanged | dropped |
| z3 settings (`SimpleSolver`, `arith.solver=2`, relevancy 0, no models) | none faster | dropped |

**Not in this plan.**  About 20% of compile is analyses rerun on a function a
pass rebuilt unchanged: results are memoized per `FuncDef` object, and no pass
returns its input when it changes nothing (1,170 of 1,350 applications).
That is a separate PR (`cleanup-followups.md`, "Analysis memo").

## Design

Each change rests on a property, not a tuned threshold, and none changes an
answer: Phases 1 and 3 build the same system, and Phase 2 finds the same
maxima.

### Terms through the C interface

*Principle*: the encoder's operands are well-sorted by construction (each node
kind fixes its operands' sorts), so z3's dynamic conversion and sort checks
of every operand are redundant work.

`Z3Solver._build`, `_sum` and `_add` call `z3.Z3_mk_*` and
`z3.Z3_solver_assert` on the operands' ASTs and wrap the result once
(`z3.BoolRef`/`z3.ArithRef`), past the Python layer's conversion and checks
of every operand.  Variables, literals, functions and checks stay as they
are.  The encoding is the same: no unit coefficients, no zero constants.
`Z3OptSolver` (`evaluation/sensitivity`) keeps `Optimize.add`, since `_add`
is only ever given a `z3.Solver`.

### Model reuse

*Principle*: a model is a witness.  A model of a solver's formulas in which
every literal a query assumes is true is a run the query ranges over, so the
objective's value in it is reached: a lower bound on the maximum, never more.
It stays a witness only while the solver's formulas are the ones it was found
for.

`Z3Solver` keeps each solver's last satisfiable model and drops it when the
solver is given a formula (`_add`, which a component merge also goes
through).  Only the last: no count to tune, and it measured best (above).  A
search first reads it:

- the objective at or past the cap: the answer is the cap, with no check;
- otherwise the cap is asked as now, then one past the model's value --
  refuted, that is the answer -- then halving.

The answer is the same maximum: a model only ever supplies a value reached.
The hook is `_ComponentSolver._modeled`, `None` by default, so the other
backends search as now.

### Candidate indices by coefficients

*Principle*: the same algebra on a cheaper representation.  An index term is
affine, so the arithmetic is on its coefficients; a `Term` is built only as
the answer, and an index term is a pure function of its coefficients, so it is
built once.

`Elements.candidates` solves `a*j = v - (u - a*s)` for each pair of reads.  It
builds a `Term` for the right-hand side and decomposes it again, for every
pair; instead it subtracts `u`'s coefficients (all but `s`'s) from `v`'s, and
builds the index term only for a new combination, cached by its coefficients
(without the cache: 0.27 s, not 0.11).
Atoms are compared by equality, not identity (an `IntVar` is not always one
object).  The candidates, and their order, are unchanged.

## Phases

### Phase 1 - Terms through the C interface

**Done.**  Generated code identical on all 58 designs (same 4 refusals, same
formula counts).  Paired with `main` (6e8e736c), one round: C++ 101.1 -> 96.6
s, Triton 133.5 -> 126.8 s (median ratios 0.95, 0.96); solver time 26.6 ->
21.8 s and 33.8 -> 25.8 s (0.74, 0.73).  These numbers are the baseline for
Phase 2.

`fpy2/analysis/digit_bound/z3_solver.py`: `_build`, `_sum` and `_add` as
above; small module helpers for an AST array and the two wrappers.  The
module docstring says why.

Separate because it is the largest win and touches only the backend's
encoding; Phase 2 builds on the same file.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_backends.py tests/unit/analysis/test_digit_bound_rules.py tests/unit/analysis/test_digit_bound_oracle.py evaluation/sensitivity/tests/test_z3_opt_solver.py`

Then the design comparison: `evaluation/compilation/compile_times.py --dump`
against `main`'s dump, identical; and the paired timing on all designs.

### Phase 2 - Model reuse

**Done**, with one change from the design above: the model is not taken
after each satisfiable check but read where z3 still holds it -- the last
check was satisfiable and the solver has not been given a formula since
(`Z3Solver._modeled_by`).  Taking every model cost more than it saved on
Triton, whose many satisfiable checks' models are never read.  Paired with
Phase 1 on the five designs:

| | C++ total / solver | Triton total / solver | z3's work | checks |
|---|---|---|---|---|
| every model taken | 0.97 / 0.95 | 1.05 / 1.15 | -16% | 730 -> 654 |
| the last check's model, read where held | 1.02 / 1.03 | 0.98 / 0.90 | -29% | 730 -> 670 |

Neutral in time, as the open item expected; less of z3's work.  Generated
code identical on the five designs.  Each of the two soundness tests fails
with its guard removed (the formula drop; the literal check).

`fpy2/analysis/digit_bound/solver.py`: `_search` asks `_modeled` first, as
above; `_modeled` (default `None`).  `z3_solver.py`: the last satisfiable
model kept per solver, dropped in `_add`; `_modeled` reads it.

Separate because it changes the search, which the backend tests pin by check
counts; and it is the one change measured as marginal, so it is judged on its
own.

Tests in `test_digit_bound_backends.py`: a cap the last model reaches costs no
check; the model is not read once the solver is given a formula, nor where a
literal the query assumes is false in it.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_backends.py tests/unit/analysis/test_digit_bound_oracle.py`

Then z3's work and the paired timing on the five designs, against Phase 1.

### Phase 3 - Candidate indices by coefficients

**Done**, without the cache of built index terms: since a `Term` is
canonical, each index term is one `Term.from_coeffs` (formerly the private
`_build`) call, 0.16 s against 0.10 s with the cache -- 0.2% of compile, not
worth the state.  Beside `main`'s `candidates` in one process, the same
candidates in the same order on all 176 calls, 0.43 -> 0.13 s.  Generated
code identical on all 58 designs, with the same formula counts.

`fpy2/analysis/digit_bound/elements.py`: `candidates` as above; the cache of
built index terms on `Elements`.

Separate because it is independent of the solver, and its check is different:
the same candidates in the same order, so the same system.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_oracle.py tests/unit/analysis/test_format_infer.py`

Then the design comparison (identical, and the same formula counts).

### After the last phase

**Done.**  `digit-bound.md` synced; mypy, ruff and the unit suite (5880
passed) clean; `evaluation/sensitivity` as on `main` (13 mypy errors there
too; its tests need `matplotlib`).  All 58 designs, `cdcad8b1` in one run
against `main`'s numbers from Phase 1's run (not interleaved, so drift
between the runs is in it):

| | total compile | solver time |
|---|---|---|
| C++ | 103.3 -> 88.5 s (0.86; median 0.86) | 27.3 -> 19.9 s (0.73; median 0.67) |
| Triton | 135.8 -> 121.6 s (0.90; median 0.91) | 34.1 -> 24.2 s (0.71; median 0.68) |

No design slower than 1.06.

- `docs/todos/digit-bound.md`, "Future optimizations": remove the two
  implemented (models, C interface) and the four dropped; keep what is left
  with its measured share.  The C interface and model reuse get one line each
  under "Design decisions".  "Open questions" gets one line: a store into a
  row of a list of unknown length abandons its statement (no precision lost
  on the designs).
- `mypy fpy2 evaluation/sensitivity` and `ruff check fpy2`.
- `python -m pytest -n 4 tests/unit` and
  `python -m pytest evaluation/sensitivity/tests` (needs `matplotlib`, which
  the venv lacks today).
- Design comparison against `main` and paired timing on all designs.

## Open items

None open.  Settled on 2026-12-20:

- **Model reuse is built**, though marginal (checks -10%, z3's work -5%,
  compile within noise).  Reopen only if Phase 2's paired timing is slower
  than Phase 1 beyond the same-tree noise.
- **z3's ctypes layer** (`z3.Z3_mk_*`, `.as_ast()`, `ctx.ref()`) is a
  dependency to take: lower than z3's documented API, but the version is
  locked in `uv.lock`, and the backend tests exercise every node kind.
- **The abandoned row stores get a line, not a phase.**  On the five designs,
  Triton's `out[i][j] = ...` into a parameter of unknown length is abandoned
  five times.  Letting those stores through (unsound: the most a fix could
  recover) leaves the generated code identical and nearly doubles the Triton
  systems (`nv.blackwell.nvfp4`: 2,120 -> 3,790 formulas).  A fix would replay
  a store into every row read at an equal index; not worth it yet.
- **The work stays on `digit-bound`.**
