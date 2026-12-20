# Digit-bound inference: rebuild as symbolic execution

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.

## Working policy

- **Pause after each phase for review.**  Do not begin the next phase until
  the current one has been looked at.
- **Do not commit.**  The working tree stays dirty; the repository owner
  commits.
- **Run only the tests relevant to the phase.**  The full suites run once,
  after the last phase.
- **One heavy job at a time.**  The unit suite, a long check, or one review
  agent; never in parallel, and no agent starts agents of its own.
- **Comments stay succinct**; process notes -- what was tried, what a phase
  decided -- belong here, not in source comments.
- **Design docs are synced after the last phase**, so they never describe an
  intermediate state.  Each phase records its decisions here instead.
- **Design docs stay succinct**: only what a reader needs to understand the
  current implementation.

## Context

`fpy2/analysis/digit_bound/` (5,100 lines) bounds the precision of values
rounded at run-time positions; `docs/todos/digit-bound.md` is its contract.
It summarizes: one set of variables stands for every iteration and every list
element, related through index spaces, with copies (materialization) and
replay for any fact across two indices.  Format inference reads it as a
reduced product iterated up to `FormatInfer.REFINE_ROUND_LIMIT` (8) rounds.
The doc's own open question ("values across iterations") is where it loses
precision, and each benchmark has needed a rule of its own.

A prototype by another agent replaces the model with **bounded symbolic
execution** over z3.  Its final version, `digit-bound/digit-bound-ixfn-v6.zip`
(untracked), is the reference for this plan: `ixfn/` is 2,961 lines in six
files (`core`, `rules`, `rounding`, `lists`, `exec`, `solve`), plus
`adapter.py`, which swaps it in for `DigitBoundInfer`, and its checks.
Reproduced on 2026-12-18 against `main` (776cf18f):

| check | current | prototype (v6) |
|---|---|---|
| 58 MMA-Sim designs | 56 compile | the same 56; C++ identical on 50, the other 6 (`amd.cdna3.*`) with overflow-assert constants 1-2 bits tighter |
| raw bounds on the designs, 369 real-valued expressions | | 226 tighter, 143 same, 0 looser |
| integer-valued sites on the designs | 319 bounded | not answered (final formats never looser) |
| 135 oracle shapes | | 0 looser final formats |
| 18 rewrites of one kernel bounded | 6 | 18 |
| format-inference rounds needed | up to 8 | 1 |
| unit suite swapped in (without `test_digit_bound.py`) | | 5 fail: 4 assert a precision it beats, 1 counts the old solver's stores |
| analysis call, 58 designs | 20.2 s | 21.4 s |
| compiling the 56 | 51.0 s | 49.1 s |
| format inference on a call chain, depth 5 / 6 | 18.4 s / > 60 s | 7.2 s / 14.5 s |

The precision is robust to program form -- inlined, lowered, rewritten --
which is what schedules (`fpy2/strategies`) need: a rewrite should not lose a
bound.

**Soundness.**  Four adversarial reviews (`digit-bound/REVIEW*.md`) found 10,
8, 6 and then 2 bugs, each a real run outside a reported bound; all but the
last two are fixed in v6, with their programs in `bugs.py`.  The current
analysis is sound on every one except `sum_inf`, and faults on `exp_scale`.  The two
left, both sound in the current analysis:

| # | bug | where | fix |
|---|---|---|---|
| A | an `ANY` value given an integer range by format inference is taken to be finite, though the format has ±inf (`logb` after a havocked loop or a call analysed apart) | `Exec.resolve` | finite only where `not view.has_non_finite(e)`, as `Exec.input` does |
| B | a stepped `range` states `lo <= v < hi` outright, so every run takes the range non-empty | `Exec.range`, `some` | `hold`, not `state` |

The prototype's checks: `check_rules.py` (each rule against `fpy2.ops`),
`check_reference.py` (shortcuts off), `sound.py` (every bound against runs),
`check_model.py` (every run is a model of the system), `check_callees.py`
(callee expressions call by call), `mutate.py`, and the `mixgen`/`pairgen`
generators.  The code does not follow `~/.claude/CODE_STYLE.md`, and it builds
z3 terms directly rather than going through the solver interface
(`solver.py`).  So the plan reimplements it; nothing is moved in as-is.

## Design

### Model

One abstract run of the function builds one constraint system; each bound is
a bisection over solver checks, relying only on refutations.  As v6 has it
(HANDOFF.md section 2):

- A number is its kinds (finite, NaN, zero) and, where it has digits, the
  positions of its first and last digit.  An integer the program computes
  with (index, length, `logb`) is followed exactly, with flags for `±inf`.
- **The guard**: the conditions under which evaluation runs.  `state(c)`
  holds outright, `hold(c)` where the guard does.  Rules are total, so they
  are stated outright, and the same operation on the same operands is one
  value (`once`).
- **One rounding rule**: an operand is of exactly one case (NaN, infinity,
  zero, wrong sign, below the smallest, past the largest, none); what the
  context does in each is asked of the context object.  No context class is
  named.
- **Lists** are objects whose contents are a function from index to element;
  a store makes "the old list except element `k`, where the guard at the
  store holds".  Facts about every element are stated at the index terms in
  play, each under its range.  A length is an `int` or a solver term.
- **Loops**, in the first way that applies: once at a generic index (a map,
  checked at run time by poisoning what an iteration binds), unrolled up to a
  budget, or the loop rule (the body once from a forgotten state).
- A statement with no rule is **abandoned**: what it binds becomes `ANY`,
  every list it could store into is forgotten.
- A **call** is evaluated in the caller's system, or apart once the system
  holds `WORK` (600) constraints.
- **Caches**: every table may only identify what stands for one run-time
  value under one guard, and every table keyed by a term id holds the term
  (HANDOFF.md section 10's audit).

### What changes from the prototype

- Project style: annotated classes, `match` with `case _` raising, no
  `getattr`, no module-level caches keyed by `id`.
- Every query goes through the solver interface, as the current analysis's
  do.  Its constraint language -- linear integer terms, `LE`/`EQ`/`LE_MAX`,
  guards that are conjunctions of literals -- grows to what the new analysis
  states: boolean structure over conditions (`and`, `or`, `not`, implication),
  `if`-terms, and an uninterpreted function per list.  Bounds stay
  refutation-only (`reaches`).
- Bugs A and B fixed, with their programs as tests.  So are two loop-rule
  bugs v6 shares (Phase 4b's review): a store through a name before the body
  rebinds it to a new list, and stores into a new list the body returns.
- Where `find` is undecided, `maximum` answers format inference's cap; v6
  answered `inf`.
- `_STORES` becomes `Escape.analyze(fn.ast).written` (memoized).
- `refine` and the round loop go: one run of the interpreter after format inference's first
  pass (`FormatInfer.analyze`'s `pass_`, `ceiling`, `REFINE_ROUND_LIMIT`,
  `DigitBoundAnalysis.refine`).
- A store into a host list is refused: foreign values are immutable,
  contents included.  Enforcing that in the front end and interpreter is a
  separate change.
- `Specialize` gets a continuation for a call analysed apart (v6 gives it
  none, so a spec of such a call has no bounds).
- Only `Rounding.KEEPS_VALUES_IN_FORMAT = True`'s rule; no switch.
- An expression that is an integer on every run gets no bound: format
  inference has its range.  The current analysis bounds 319 such sites on the
  designs; answering them gave 53 tighter raw bounds, the same C++, and 20%
  more time.  Revisit if a consumer needs one.
- No `classes` parameter: value classes stated as facts changed no final
  format on the designs, shapes, rewrites, corners, exits, review programs or
  60 mixed programs.
- `sum_inf` and `sum_nan` (a `sum` under a context that substitutes a finite
  value for an infinity or a NaN) are unsound in the current analysis too,
  and it faults on rounding under an `ExpContext` (`exp_scale`); neither is
  fixed there, but each is `xfail` until the switch.

### Kept as today

- `DigitBoundInfer.analyze(func, view, params)` and
  `DigitBoundAnalysis.bounds(e)` stay the entry and the read; `by_call` stays.
- The solver interface's protocol and its users' names: `Solver`,
  `MeasuredSolver`, `SolverStats`, `Z3Solver`, `solver_factory`.
- Top-level list parameters are assumed not to alias each other, as today
  (`Alias.analyze(..., linked=frozenset())`).
- The soundness theorem of `digit-bound.md` section 5, restated: every run
  has a model of the system that agrees with it on every expression it
  evaluated.

## Phases

### Phase 1 - Bound-level oracle

**Done.**  The regression net, through the public `bounds(e)` only, so it holds
whatever implementation is behind it.  `digit_bound_oracle.check_bounds` runs
a program on adversarial inputs, or a fixture's own, and holds every finite
non-zero value against `bounds(e)`:

- the function's own expressions, and each callee's at its call site, through
  `by_call` (the store-level `check`'s compiler already compiles each callee
  under its call site's analysis);
- after analysing the function `analyses` times in one process (2; `two-sr`
  takes 4), with `memo.disabled()` so each is computed afresh.

It runs over `SHAPES` and the existing generator; `digit_bound_fixtures.py`
(every review program but `glob`, which stores into a host list; the
prototype's `exits` and `corners`; the last review's two); and
`digit_bound_generators.py` (`mixgen` as `mixed`, `pairgen` as `pairs`).

Found on the current analysis beyond `sum_inf`: it faults on `exp_scale`
(`_overflow_lands_finite` asks an `ExpContext` for a negative maximum), as do
7 of 40 `mixed` programs; 6 of 60 `pairs` programs are `sum_inf`.  Until the
switch, those three fixtures are strict `xfail`s (`FIXTURES_PENDING`), and the
tests draw no `ExpContext` and no substituted-value `sum`
(`MIXED_CONTEXTS`, `PAIRS_REDUCTIONS`).  Precision targets, strict `xfail`s:
10 of the 18 rewrites (the current analysis keeps 8, not 6;
`REWRITES_PENDING`) and `arm-inf-other` at 9 digits.

458 pass, 14 `xfail`, 98 s.  With v6 swapped in, the 14 pass and only bugs A
and B fail: the net sees what the switch must keep and what it must fix.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_oracle.py`

### Phase 2 - The solver interface

**Done.**  `solver.py`'s language grows; the protocol (`assume`, `establish`,
`maximize`, `reaches`), `SolverStats`, `solver_factory` and `Constraint` are
unchanged, so the old store and `evaluation/`'s backends run as before.

- **Terms** stay affine, over *atoms*: a variable, `Ite` (an `if` term), or
  `App` (an uninterpreted function `Fn` of integer terms).
- **Formulas**: `Lit` (a literal), `Cmp` (`t <= 0`, `t == 0`), `And`, `Or`,
  `Not`, or a `bool` where settled.  `Fact(formula, guard)` states one, beside
  `Constraint`.
- **`TermManager`** mints variables, functions and literals from one count,
  and builds each node once, so equal nodes are one object (compared by
  identity) -- what the prototype got from z3's hash-consing.  Its builders
  fold constants; `lt`/`gt` are `le`/`ge` shifted by one.
- **A query assumes literals only**, as before: the analysis names a
  condition by a literal `g` and states `g <=> cond`.
- **Components** take in nodes, functions and formula literals, each node
  joined to its parts once, without recursion; a `Fact`'s guard literals join
  too (an old `Constraint`'s do not, as before).  Interval propagation reads a
  `Fact`'s top-level comparisons.  `False` stated outright refutes every query.
- `Z3Solver` encodes nodes iteratively: a chain of `Ite` can be deeper than
  Python's stack (a test builds 3,000).

Literals held by `establish` are stated for a `Fact`'s guard, not for those
inside its formula; the new analysis states such facts directly.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_backends.py tests/unit/analysis/test_digit_bound_oracle.py`

### Phase 3a - Values and rules

**Done.**  The pieces with no interpreter in them, by composition rather than the
prototype's chain of mixins (the behaviour is the prototype's, rule by rule):

- `system.py`: `System` -- the `TermManager`, the solver (`default_solver`, so
  `solver_factory` reaches it), the guard (`state`, `hold`, `assume`, `under`,
  `guarded`, `truth`, keyed by node identity) -- and `Num`, with the number
  makers (`num`, `named`, `const`, `special`, `integer`, `digits`,
  `merge_nums`).  What is known outright stays an `int` or `bool`.
- `arith.py`: `Arith`, the exact rules and value numbering (`once`, `unique`).
  The predicates are one method each; `Remainder` is an enum.
- `rounding.py`: `Rounder`, the one rounding rule, and `probe`.  Cases and
  outcomes are enums.  A wrapping context is found by asking it, not by
  reading an `overflow` attribute: two values past the largest, `2 ** t`
  apart, closer than any wrap's modulus, land apart only where it wraps.  The
  rounding mode is `Context.rounding_mode()`.  `KEEPS_VALUES_IN_FORMAT` is
  gone; its rule is the only one.

`test_digit_bound_rules.py` is the prototype's `check_rules.py` with the last
review's operands of known sign against one-sided and asymmetric formats:
satisfiability through the solver's own refutations (each check's pins under
a literal of its own).  A sample of operands and contexts by default (139
tests, 49 s at 8 workers); every one with `DIGIT_BOUND_RULES=full`.  A rule
weakened by one digit (`mul`'s last digit) gives 183 violations.

Building z3 terms through its Python API is most of the time here, as it
will be for the analysis: measure in Phase 6 before tuning the encoder.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_rules.py`

### Phase 3b - Control and calls

**Done.**  Symbolic execution over the scalar half of the language, beside the
old analysis:

- `interpret.py`: `Interpreter` -- statements, branches and their join, early
  returns, `while` and `for` over a `range` (unrolled up to `UNROLL` and
  `BUDGET`, else the loop rule), abandoned statements, `with` (a run-time
  position assumed finite and an integer), calls in place and, past
  `CALL_DEPTH` (3, provisional), apart.  A list is `ANY` until Phase 4:
  reading one gives a value with format inference's facts, a store into one
  changes nothing followed; `Range` iterates a `range` without one.  Bug A is
  fixed in `resolve`, bug B in `range` (`hold`).
- `symbolic.py`: the queries (a guard's condition is named by a literal
  stated equal to it, so a query assumes literals only), and what format
  inference reads -- `SymbolicDigitBound.analyze`, `SymbolicAnalysis`
  (`bounds`, `by_call`, `refine`), and `Params`/`resume` for a specialised
  callee.
- `tests/conftest.py`: `--digit-bound=new` swaps it in for `DigitBoundInfer`.
- `test_digit_bound_model.py`: every run of the fixtures, shapes and
  generated programs is a model of the system (252 pass).  One evaluation of
  a loop's body stands for each iteration, so the values a loop's
  expressions took are claimed one at a time.  Reintroducing the second
  review's bug 1 (`sub` numbered as `add`) fails it.

With `--digit-bound=new`, each file alone at `-n 4`: the oracle's bounds tests
pass but for the 8 rewrites that need lists and the 3 pending fixtures, which
it passes; `test_format_infer.py` fails 24, all precision, no fault;
`test_specialize.py` fails 6 -- 4 read `by_expr`, the old store's, which
Phase 6 replaces, and 2 precision.

`CALL_DEPTH` is not measured here: `calls_exp.py`'s callees are all lists.
The adversarial review moves to the end of Phase 4, covering both.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_model.py tests/unit/analysis/test_digit_bound_rules.py`

### Phase 4 - Lists and the heap

**Done.**  `lists.py`: `Lists` -- list objects and their `Contents`, the heap,
reads (an element named by uninterpreted functions of the index; a boolean
field as `f(j) = 1`, the solver's functions being integer-valued),
conditional stores, `Either`, facts about every element and `saturate`,
`total`, `extreme`, `any_all`, and `merge`, which now holds lists.
`interpret.py` gains map loops (poisoning, `plan`), comprehensions element by
element and lazily, rows, strangers and host lists, slices, `zip`,
`enumerate`, `range` as a list.  `Escape.analyze(...).written` replaces
`_STORES`: a call stores into its caller's lists only where it may write a
parameter.  The prototype handles a length as an `int` or a term on the same
paths, so lists of unknown length came along (Phase 5's design is in).

Each file alone at `-n 4`, with `--digit-bound=new`: every bounds test of the
oracle passes, the 13 pending (the 10 rewrites, `sum-inf`, `sum-nan`,
`exp-scale`) as strict passes and `arm-inf-other` at 9 digits; 252 model
checks pass; `test_format_infer.py` fails the 4 that assert a precision it
beats; `test_specialize.py` fails 4, each reading `by_expr`, the old store's.

Found here: a module-level cache in `symbolic.py` kept every interpreter alive
(now on the analysis), and the oracle's precision test read `by_expr` (now
format inference's own).

**Time is the open problem** (Phase 4b): format inference on the fused-sum
tree takes 5.8 s at 4 leaves and 39 s at 8 (v6: 1.7 s, 2.2 s).  Nearly all of
it is z3's own checks (595 checks, about 8 ms each, at 4 leaves): the system is
harder than v6's, not slower to build.  `SimpleSolver` saves about 15%.

`python -m pytest -n 4 tests/unit/analysis/test_digit_bound_oracle.py tests/unit/analysis/test_digit_bound_model.py`

### Phase 4b - Time

Find why each check costs more than v6's, and fix what the measurements
support.  Suspects, each measured alone on the call chains and fused-sum
trees (`calls_exp.py`'s programs) and the 58 designs:

- a boolean field of an element as `f(j) = 1` over an integer function, where
  v6 had boolean-valued functions: the solver language may need them;
- each query's guard named by a literal stated equal to it, where v6 passed
  the guard to z3 as assumptions;
- components merged through formula literals;
- `SimpleSolver` for `Solver`.

Then check `BUDGET` against the knob rule (Open items), and end with one
adversarial review, of 3b, 4 and this phase.

Separate because it changes no answer: every bound the same as after Phase 4.

**Done.**  The gap was the port's departures
from v6, not the interface; each was closed by doing what v6 does:

- Calls: `CALL_DEPTH` (`k`) dropped for v6's `WORK`.  With `k` = 3 the 8-leaf
  tree took 21.6 s (v6 1.75 s): every depth-1 call stays in one system.
  With `k` = 0 it was faster than v6 but lost cross-call bounds (12
  `test_format_infer.py` and 9 `test_specialize.py` failures, against 4 and 4).
- Encoding: `Cmp` without unit coefficients or zero constants; `Implies`,
  `Iff`, `Select` and boolean `Pred` nodes, encoded as z3's own; an element's
  name stated one equation at a time, as v6 did, so `WORK` counts the same.
- Queries: v6's search for a maximum (the cap first, then a value past the
  floor from a model, growing steps that move the bottom to each model's
  value, then halving), through a new solver primitive `find`.
- Measured and not taken: `SimpleSolver`, guards passed as assumptions
  rather than named by literals.

Format inference with digit bounds, one process each, on mains power:

| program | current | v6 | new |
|---|---|---|---|
| fused-sum tree, 4 / 8 / 16 leaves | 0.4 / 0.9 / 2.1 s | 1.2 / 2.1 / 2.7 s | 1.4 / 1.9 / 2.5 s |
| call chain, depth 4 / 5 / 6 | 5.8 / 20.3 / 125 s | 4.6 / 8.5 / 19.2 s | 4.8 / 9.3 / 17.9 s |
| 58 designs, analysis cache off | 79.8 s | 30.6 s | 32.8 s |
| 58 designs, cache on (best per design, summed) | | 18.0 / 20.9 s | 20.1 / 21.3 s |

Peak memory on the designs: current 371 MB, v6 403 MB, new 367 MB.

The review found three unsound bounds, each now a fixture (`scatter`,
`store-before-made`, `returns-made`).  A map loop took a store index
`g + idx[g]` as the iteration's own, shifted: `affine` treats an `App` or
`Ite` atom as a constant (v6 refused them); now the offset may hold only
variables older than `g`, which no iteration's value can be (`once` can hand
back a variable an earlier loop over the same `g` made).  The loop rule
forgot nothing through a name the body stores through before rebinding it to
a new list (`_stored` dropped names bound to new lists); the lists to forget
are now what the names hold on entry, worked out once.  The loop rule dropped
the lists its body made, so a returned one read as made; the body now runs in
`Lists.at_heap`.  Every format on the 58 designs is unchanged.  With the
cache on, the current analysis takes 18.7 s a round: on the designs the new
analysis is no faster than today; it is on the chains.

### Phase 5 - Lists of unknown length

Mostly done in Phase 4: what is left is the Triton kernels' tests with
`--digit-bound=new`, and any rule they show missing.

`python -m pytest -n 4 tests/unit/backend/triton --digit-bound=new`

**Done.**  No rule was missing.  The one failure was `unfold_round._within`
reading the old analysis's store; it now reads `bounds(e).mag`, the same
maximum, which both analyses give.  236 pass under each analysis; the 152
that need `torch` were skipped.

### Phase 6 - Switch over

Format inference calls the new analysis, one round.  `Specialize` keys and
binds specs through the new `DigitBoundParams` (the caller's analysis and each
run of the call; a spec is re-run in the caller's system), including the
continuation for a call analysed apart.  A call site can run both in place and
apart (in place until `WORK` is passed in an unrolled loop): a spec must
cover both kinds of run, not only the runs in `inst.calls` (Phase 4b's
review).  The C++ compiler is unchanged; the 6
`amd.cdna3` designs' overflow-assert constants tighten, which is expected.
Confirm no consumer reads an integer site's bound (`Specialize`'s `_terms`,
Triton's `_within`).

Tests: the 4 precision expectations it beats are updated (each checked by
hand: 10 digits for 11, 13 for 14, 11 for 24, a sum of constants), the
store-count test goes, and Phase 1's `xfail`s pass: `FIXTURES_PENDING`,
`REWRITES_PENDING` and the `arm-inf-other` marker go, and the generator tests
draw every context and reduction again.

Separate because it is the only phase that changes compiled output.

**Done.**  Format inference calls the new analysis (the
`--digit-bound=current` option swaps the old one back until Phase 7); it
imports it lazily, as `alias.py` does `escape`, since the new analysis reads
format inference's formats.  `Specialize` and the C++ compiler take the new
`Params`; `_drop_dead_args` drops each run's argument with its parameter (it
reindexed a key, so a spec would have been resumed with one argument too
many).  A call site with any run analysed apart gives its spec no
continuation: the spec is analysed on its own, as that run was.

The switch showed a time cliff v6 shares (HANDOFF.md section 12): a branch
merging into a value carried around an unrolled loop doubles the cases a
refutation walks each iteration (`TestStability`'s program: 0.8, 1.9, 8, 42 s
at 2, 4, 6, 8 elements; 0.76 s with the current analysis).  Fixed by a bound
on the value: `Num.arms` counts the arms its merges add up to (a merge, its
arms' together; a rule's result, its largest operand's), and a merge past
`Lists.ARMS` (16) is joined to `ANY`, as the loop rule leaves a name.  Now
bounded (7 s at 8 and 9 s at 16 elements, on battery), and every format on
the 58 designs is unchanged.  The prototype's suggestion, the product of the
operands' counts, joined at an `amd.cdna2.bf16_1k` flush test (independent
flushes summed count 2^6) and loosened four of its formats.  Past the bound
the 19 digits on `acc` are lost.  `many-arms` covers the join;
`TestStability`'s list is 2 long.

Tests: the four precision expectations, each checked by hand -- 10 digits
for 11 and 13 for 14 (both exact), and the sum of four MX_E4M3 constants,
now bounded by their actual sum (131/128) rather than an element's maximum.
`TestAnchorsAcrossACall`'s "unrelated position", `logb(x * 3)`, is related
(`logb(x)` + 1 or + 2; 11 digits, tight), so it now takes `logb(y)` of a second
argument and keeps 24.  The `xfail`s and the generators' restrictions are
gone, the generators' `contexts` and `reductions` parameters with them.  No
store-count test was left outside the old analysis's own files;
`test_digit_bound.py` puts the old analysis back for its tests until Phase 7.
No consumer reads an integer site's bound: `_terms` keys on the runs, and
`_within` falls back to formats where `bounds` is `None`.

Format inference with digit bounds on the 58 designs, on mains power: 71.6 s
with the current analysis and 29.6 s with the new, analysis cache off; 19.6 s
and 22.7 s with it on.

Compiled output: the C++ of the 58 designs differs from the current
analysis's only in the 6 `amd.cdna3` designs' overflow-assert constants, each
2-4x tighter.  `amd.cdna1.bf16` and `amd.cdna1.f16` are refused under both
(no storage for `e_fdpa`'s `s85`).  `python -m tests.infra.backend.cpp`
passes.

`python -m pytest -n 4 tests/unit/analysis tests/unit/transform/test_specialize.py tests/unit/backend`

### Phase 7 - Remove the old implementation

`store.py`, `spaces.py` and the old walk in `infer.py`, and whatever of the
solver interface only the old store used; `test_digit_bound.py`, porting any
rule test that is not already an oracle shape, and the store's tests in
`test_digit_bound_backends.py`; the `--digit-bound` test option; the
`classes` parameter.

`python -m pytest -n 4 tests/unit/analysis`

**Done.**  `infer.py`, `store.py` and `spaces.py` are deleted (`Bounds` moved to `symbolic.py`),
and with the old names free the new analysis takes them: `DigitBoundInfer`,
`DigitBoundAnalysis`, `DigitBoundParams`.  Format inference runs it in one
round (`REFINE_ROUND_LIMIT` and `refine` gone; the second pass still meets the
first's formats).  The `--digit-bound` option, its `conftest.py`, the
`classes` parameter, and the oracle's store checker (`check`, its two tests)
are gone.

`evaluation/sensitivity/tests/test_z3_opt_solver.py` and the solver tests in
`test_digit_bound_backends.py` built their constraints with `DigitBoundStore`;
both now state `Fact`s on a `TermManager` (the store's cache and term settling
had tests of their own, which went with it).  Kept for `evaluation/`:
`FormatInfer.analyze`'s `value_classes` parameter, now ignored
(`observe.py` passes it), and `Constraint`/`Rel`/`establish`, which only
`z3_solver.py`'s encoding, the tests and the cvc5 backend use (Phase 8).
`evaluation/sensitivity/README.md` still names the store's cache and
`test_digit_bound.py`.  `_Counting`'s loop-binder tracking in
`digit_bound_oracle.py` served only `check`: Phase 8.

`test_digit_bound.py`'s tests: the store's, index spaces', the old walk's and
`refine`'s go; solver behaviours not covered elsewhere (`TestTerm`, bisection
corners, `above=`, propagated bounds) move to `test_digit_bound_backends.py`;
programs not yet shapes become eight `SHAPES`, and 30 precision claims a
`TARGETS` table in `test_digit_bound_oracle.py`.  Two claims are not met:
a strided part after `CompToLoop` (24 digits where the comprehension form
gets 12: the gather loop's counter is not related to the index), and
`ys[k] = round(xs[k + 1])` under `MPFixedContext(e - 12)`, where `k + 1` is
itself rounded at a run-time grid, so the statement is abandoned (the old
analysis took the index as exact).

### Phase 8 - Clean up as a fresh implementation

Review the analysis and its tests as if written fresh: no answer changes
(every bound and every compiled design the same as after Phase 7).  Two
commits: 8a, then 8b-8d together.  Each unit test is kept only if it can catch a bug, tests
something no other test does, and exercises a feature of the analysis.

#### 8a - Tests

No source changes.  First the regression net for what no test reaches: the
loop rule forced (`UNROLL`, `BUDGET` lowered) with a precision target;
calls analysed apart (`WORK = 0`); a specialised callee's soundness
(`resume`); a solver that cannot decide; an analysis that fails outright;
and rule precision (with constant operands, one result shape).  Then cut
what duplicates or tests nothing of the analysis: `fma` (it is
`plus(mul(a, b), c)`), duplicate shapes, the `interpreter_agrees` tests,
the digit-bound flag where results do not depend on it; one harness checks
both bounds and models, so each program is analysed once; pinned runs
become `FIXTURES`; `digit_bound_oracle.py` loses the binder tracking that
served `check`.  The backends tests of `maximize` wait for 8b, which
replaces it.

**Done.**  `digit_bound_oracle.check` runs each program once and checks both
bounds and models (`test_digit_bound_model.py` deleted); a probe claiming a
wrong exponent on straight-line code fails it.  `generate` and `load` moved to
`digit_bound_generators.py`; 16 seeds by default.  New: the loop rule past
`UNROLL` (7 loops) and past `BUDGET` after one iteration (6 `for` loops; a
`while` never checks the budget), calls apart (`WORK = -1`), Specialize's
copies checked against their own analyses (`check(callees=)`), an undecided
backend (solver and end to end), and a failed analysis leaving the formats.
Each new test was probed to reach its path.  Cut: shapes `inner-write`,
`covered-to-callee`, `inner-cover` (subsets of others), `fused` (= rewrite
`base`), `stochastic` (= fixture `at-random`), `sum-of-one-float`; rewrite
`range2`; target `selections:min`; rules `fma`, three of six comparisons,
two of four contexts for an operation then its rounding (all with
`DIGIT_BOUND_RULES=full`); in `test_format_infer.py` the six interpreter-only
counterweights, the baseline beside `BoundsThroughAMax`, two of three
desugared frames, the inline C++ variants, the gathered aligned sum, one
rescale and one overflow-lowering parameter, and the digit-bound flag where
results do not depend on it (`NegationOfZero`, `AValueThatCanOnlyBeZero`,
`_RUNS`).  Kept against the review: the literal-in-loop and list-merge
variants (different interpreter paths), the rounding shapes (the
interpreter's `rounds` shortcut, which the rules tests do not reach), the
pinned runs in `test_format_infer.py` (they check format inference's meet).
Not added: a precision target through the loop rule (running-max falls back
to format inference's 24 digits, a limitation, not a feature), and rule
precision with constant operands (trivial for folded rules, false for the
approximate ones; `carries` and the targets pin rule precision end to end).
`tests/unit/analysis`: 1691 passed.

#### 8b - The solver interface

The analysis asks `assume`, `reaches` and `find`; the maximum search it
runs is `symbolic._Queries.maximum`, while `Solver.maximize` (`_bisect`,
`above=`, `confirmed`) is unused.  One search, `Solver.maximize(objective,
assuming, floor, ceil)`, and `Solver.satisfiable(assuming)` in place of the
witness variable.  Delete `Constraint`/`Rel.LE_MAX`, `establish` and held
literals, and `Fact.guard`.  `evaluation/sensitivity`'s z3-opt backend
overrides the new `maximize`; cvc5 encodes formulas (it encoded only
`Constraint`, so could not run the new analysis); `compile_times.py` drops
`confirmed`.

#### 8c - The rules

`arith.py`, `rounding.py`: a `terms` attribute for the ~115
`self.sys.terms.` chains; one `CompareOp` switch; `interpret._kept` and
`rounding.plain_specials` merged; `num_of` and `Lists.as_num` merged.

#### 8d - Structure

Split `Lists` (index terms and the heap; values and `merge`; facts about
every element and `saturate`; the reductions beside the rules); the
syntactic helpers out of `interpret.py`, reusing `live_vars`; `symbolic.py`
(`DigitBoundParams.store` -> `interpreter`, `_Lazy` -> `cached_property`);
no local aliases; "store" out of docstrings.

`python -m pytest -n 4 tests/unit/analysis tests/unit/transform/test_specialize.py tests/unit/backend`,
and after 8b and 8d the same C++ on the 58 designs.

**Done (8b-8d, one change).**  `solver.py` keeps `Term`/`Formula`, the
`Solver` protocol (`assume`, `satisfiable`, `reaches`, `find`, `maximize`)
and `_ComponentSolver`, which now owns the encoding of every node but the
backend's leaves (`_var`, `_new_literal`, `_truth`, `_sum`, `_build`), the
components and the search (ported unchanged from `_Queries.maximum`);
`z3_solver.py` is the leaves.  A search with no ceiling stops at `BIG`
(2^20).  `find` is refuted by propagated bounds without a check, as `reaches`
was.  `stats.queries` now counts questions, not checks.  `Lists` split into
`lists.py` (heap, index terms, values, `merge`), `elements.py` (facts about
every element, `saturate`) and `reductions.py` (`sum`, `max`/`min`,
`any`/`all`); the syntactic helpers moved to `syntax.py`, reusing
`subblocks`, `Id.names()`/`TupleBinding.names()` and `LiveVars` (`carries`).
`gen`/`cur_gen` -> `born_at`/`generation`; `Lists(sys)`.  `num_of` merged
into `Lists.as_num` (both now loosen; the same answers on the designs).
`evaluation/`: z3-opt answers `maximize` with one `Optimize` check, clamped
as the search clamps; cvc5 implements the leaves (`QF_UFLIA`); on 8 shapes
z3, z3-opt and cvc5 give the same bounds; the z3-opt test was rewritten (5
tests).  Backends tests 48 -> 30 (the multi-objective, `above`,
`establish` and `confirmed` tests went with what they tested).  The 58
designs: C++ and Triton identical to HEAD, the same 2 + 53 refusals with the
same reasons; checks 3114 -> 3111 (the `find` shortcut).  `fpy2/`: +1202
-1481.  `tests/unit/analysis` 1674 passed; `transform`, `backend`,
`strategies` 2925 passed (152 skipped); `evaluation/sensitivity/tests` 20
passed.  No timing yet: on battery.

#### Final checks

Triton refused 53 of the 58 designs (`main`: 2): it inlines and tiles, so a
cell's code sits inside loops over lists of unknown length, and there the
analysis lost the alignment `sum` needs (2^282 for 2^25 on
`nv.volta.f16.f32`).  Three causes, each a forget wider than what can
change:

- `stores_into` counted a name the statement rebinds before storing through
  it, so a list made inside a nested body read as "any list".  Now only
  names live on entry.
- A refused store into a row (`row[j] = d`, a row of a list of lists of
  unknown length) forgot every list in the statement fallback.  The
  parameters do not alias, so it reaches only that list's rows: `stored`
  now says so (`Effects`: lists whose contents are lost, lists whose rows'
  contents are), and the fallback forgets what `stored` gives.
  `Lists.rows` maps each list-of-lists parameter to the lists it may hold.
- A loop rebinding `row = out[i]` and storing through it read as "any list";
  now the rows of `out`, where `out` is a parameter list of lists.

Fixing them made the fp4/fp8 designs take minutes: one component of 13k
formulas, every check timing out.  The cell was evaluated 8 times.  Two
causes: a map loop failed whenever its body forgot a list (now: a list the
body forgot and never read -- of a list of rows, whose rows it never read --
is forgotten after the loop), and `map_loop` forced the names a nested map
loop left, evaluating its last iteration (now read when needed).
`nv.blackwell.nvfp4`: 19.5k formulas -> 2.4k, no slow check.  Keeping a
forgotten list's rows was unsound where the loop stores into the list itself
(fixture `rebind`); hence the two kinds in `Effects`.

Tests: five in `TestNestedLoopsKeepRelations` (each fails before), four
oracle shapes (`nested-list-store`, `refused-row-store`,
`row-store-in-loop`, `row-store-in-map`).  The designs: Triton identical to
`main`, C++ identical to before the fix (so to `main` but the 6
`amd.cdna3` overflow constants), 2 refusals each, nothing degraded.  Paired,
on mains, `main` then new: C++ 55.9/56.2 s vs 55.1/56.2 s, Triton 76.4/77.9 s
vs 78.0/78.1 s; per-design median 0.92 (C++), 0.99 (Triton); at worst 1.6x
on a few designs, each under a second more (`nv.blackwell.nvfp4`).
`tests/unit` 5867 passed; `tests.infra`, `tests.infra.backend.cpp` (compile
and run) and `make lint` pass.

### After the last phase

- If the new analysis is kept: rewrite `docs/todos/digit-bound.md` for it --
  sections 3, 4 (Lists, Control, Calls), 6 and 7 for the new encoding, each
  rule with its obligation; drop the open questions it settles -- and list
  its future optimizations there (e.g. taking back a failed map loop's
  formulas, liveness from the function's own analysis).
- Delete `digit-bound/`.
- `python -m pytest -n 4 tests/unit`, `python -m tests.infra`,
  `python -m tests.infra.backend.cpp`, `make lint`.
- Every design through both backends against `main`
  (`evaluation/compilation/compile_times.py --dump`, each tree in turn): the
  same refusals, Triton's kernels and C++ the same but where tighter, and
  paired timings at parity.

## Open items

### Should a join past `ARMS` keep relations to the integers in scope?

Joined to `ANY`, a value keeps only what format inference has, so `scan`
loses its 19 digits past the bound (its last digit against the grid `n`).
The prototype's proposal (HANDOFF.md section 12): at a join, ask the solver
for the greatest `msb(v) - x` and `x - lsb(v)` for each integer `x` in scope
and state them of the fresh value -- a relational join, needing the solver
during the interpretation, which nothing does yet.  Provisional: `ANY`;
reopen if a design loses a bound to the join.

### Is each of the analysis's knobs principled?

v6 has fixed budgets: `UNROLL` (64 iterations) and `BUDGET` (1,500
constraints a loop may add before the loop rule), `WORK` (600 constraints),
`Lists.DEPTH` (2 generations of index terms a "for every index" fact is
stated at; now `Elements.DEPTH`), `SUM_UNROLL` (1,024 elements of a sum rounded at each step), and
`RUNGS` (the positions an integer's first digit is placed between).  `WORK`
was keyed on the whole system, so a call's precision depended on what came
before it.  The rule to hold each knob to: a budget is keyed on the construct
it limits, so a construct is analysed the same wherever it appears; each is
a named constant with its reason, not a setting; switches kept only for
measuring (`NAMED`, `FUNCTIONS`, `KEEPS_VALUES_IN_FORMAT`) are dropped.
`BUDGET` counts the loop's own constraints, but how many a body adds depends
on what is known on entry.  Provisional: port each as such a constant, with
`BUDGET` checked against the rule in Phase 4b.  `WORK` stays as prototyped
although it breaks the rule: keyed on depth instead, the same programs ran
12x slower or lost cross-call bounds (Phase 4b).  `BUDGET` also stays: it
counts the loop's own facts, keyed on the loop except for what folds on
entry.  Neither fires on the 58 designs or in any unit test (Phase 4b), so
`apart` and the budget's fall to the loop rule are exercised only by the
`calls_exp.py` programs.

### Do `evaluation/`'s other solver backends learn the new forms?

`evaluation/` is not modified by this plan.  Its imports keep working: the
solver interface stays (Phase 2).  But `evaluation/sensitivity`'s z3-opt and
cvc5 backends encode only the old store's constraint forms; on the new
analysis's constraints they can only degrade (`inf`, by the protocol), so the
solver comparison runs but measures nothing until they are extended.
Provisional: a separate change to `evaluation/`, after Phase 6.  It also
lets `FormatInfer.analyze`'s ignored `value_classes` go (`observe.py` passes
it), and fixes `sensitivity/README.md`'s mentions of the store (Phase 7).
Settled in 8b for the backends: z3-opt and cvc5 encode every form; the
`value_classes` and README items remain.

### Does going through the interface cost time?

v6's timings call z3 directly.  The interface adds an encoding step per
constraint, which the current analysis already pays.  Provisional: measure in
Phase 6 against v6's numbers; reopen if compiling the 56 designs is
noticeably slower than today.

### How long does a spec keep its caller's analysis?

The new `DigitBoundParams` holds the caller's whole analysis so a spec can
continue its system.  That keeps every caller's solver terms alive for the
duration of `Specialize`.  Provisional: as prototyped (peak memory compiling
the 58 designs: 150 MB, against 160 MB today).  Reopen if memory shows up in
the corpus or MMA-Sim compile.
