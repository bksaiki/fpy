# Format precision: closing the gaps of issue #375

Implementation plan.  Each item of #375 was reproduced by a probe; what
follows is the phase breakdown, one phase per commit.  Every item and both
gaps found along the way are fixed; where a fix's design is not settled, the
question is under Open items, not decided in a phase.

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
- **Design docs stay succinct**: only what a reader needs to understand the
  current implementation, without process notes.
- **Keep this plan in sync**: a changed decision updates every section it
  touches, not just the phase's notes.

## Context

Format inference (`analysis/format_infer/analysis.py`) bounds each value's
format; the digit-bound store (`analysis/digit_bound/`, design in
`digit-bound.md`) bounds relations between exponents, and the two run as a
reduced product.  #375 lists ten places where they lose precision.  Probing
each (FP32 operands unless noted; "digits" is the store's precision bound):

| # | item | where it is lost | probe |
|---|---|---|---|
| 1 | min/max bounded on both sides | store | `max(a, b)` of two 9-digit values at one position: 278 digits (`a + b`: 11).  An integer `max` is stated `>=` each operand, never `<=` their max. |
| 2 | a running max/min bounds every iteration | store | `e = max(e, logb(x))` over `xs`, then `MPFixedContext(e - 8)`: open (`max([logb(x) for x in xs])`: 9 digits).  `for`, `while`, and `min` alike. |
| 3 | an arm leaving a value non-finite is ruled out where it is finite | store | `if c: d = inf` else `d = e`, then `with MPFixedContext(d - 30)`: open (both arms `d = e`: bounded).  `fp.inf()` under FP32 is all of FP32 by design (the stored type), so its arm is not known to have no finite value. |
| 4 | `abs(x) >= c` on an arm bounds `logb(x)` below | store | format gives `logb(x)` [0, 127] on the arm; the store bounds `msb(x)` only through an explicit `logb(x)`: two FP16 roundings there sum to 41 digits, 27 with the bound.  `abs(x) < 1` gives `logb(x) <= 0`, not `-1`. |
| 5 | finiteness follows the operands | store; value classes | no `high(msb)` literal holds for a finite-typed parameter, a literal, a merge, a loop-built list's read.  Value classes: a comprehension's elements are `TOP` (`[1.5 for x in xs]`). |
| 6 | `x + z` is `x` where `z` is only zeros or NaN | format | `z` in `{+0}`: FP16's shape kept.  `{-0}`, `{+0, -0}`, `{+0, -0, NaN}`: widened to fixed point over FP16's whole range. |
| 7 | `2**k * round(2**-k * x)` stays in x's range | format; store | `x` FP16 (65504): format `+-491520`; store `mag = 18`, two binades past `x`'s: the FP32 product is exact but is assumed to carry. |
| 8 | tuple fields keep their relations | store | `a + b`: 10 digits; after `u, v = (a, b)` or `u, v = [(a, b)][0]`: 279.  `for q, k in pairs: q * 2**-k`: 554 (an exact shift of 9 digits).  A callee returning `(a, b)`: `u + v` and `fst(p) + snd(p)` both 279. |
| 9 | a zero-only format is `{0}`; its `logb` is `-inf` | format | `logb` of `{+0, -0}` or of an `MPBFixedFormat[0, 0]`: all of FP32.  `x + z`, `z` the `[0, 0]` format: as item 6. |
| 10 | relations reach callees more than one level down | `Specialize` | replayed as the C++ backend does: `outer -> leaf`: 11 digits; `outer -> mid -> leaf`: open. |

Two more, found probing:

| | gap | probe |
|---|---|---|
| A | an explicit `round(v)` keeps `v`'s format floor, not its digit bound | `round(a)` at `e - 20`, `a` 9 digits at `e - 8`: 22 digits.  Under `REAL`, `round(a + b)`: 279 (`a + b`: 10). |
| B | a rounding that can only give zero is not `{0}` | an FP16 value truncated (`RTZ`) at a `2**17` grid: `+-16.7M`. |

Already right, and so not in this plan: format inference clamps `min`/`max`
on both sides (`exact_select`: with finite operands, `max(x, y) >= -8` where
`x >= -8`); a relation reaches three levels into format inference's own
per-call analyses; finiteness follows the operands in format inference.

## Decisions

- **The probes become the regression net first**, as strict xfails, so each
  phase turns its own green and nothing else.
- **Every new store rule gets an oracle shape** in
  `test_digit_bound_oracle.py`, which runs the program on adversarial inputs
  and holds every value against the store: a rule that is too strong fails
  there, not in a model.
- **Zeros are one case in format inference.**  A format holding only zeros,
  with or without NaN, is the set of those values; the arithmetic that
  special-cases `{+0}` (`exact_binop`'s `_is_zero_set`) takes any such set,
  under IEEE's signed-zero rules: `x + (-0)` is `x`, `x + (+0)` is `x` but
  `-0` gives `+0`, NaN joins as NaN.  `logb` of a zero is `-inf`.
- **A selection is one of its operands**: its grid is at least the least
  operand grid (the rule `IfExpr` has), and an integer `max` is at most the
  greatest operand as well as at least each (`le_max`; dually `min`).
- **A carried value the body never decreases bounds its exit from below by
  every iteration's.**  The store models a loop as one generic iteration,
  so the selection rule alone gives the exit only the last iteration's
  operand; reaching every iteration takes induction, which is monotonicity:
  where the store proves `body >= phi` (one query, after the walk), the exit
  is at least the body's value, as a summary over the loop's binder -- every
  iteration's (digit-bound.md, "Pointwise and summary") -- and so at least
  whatever the body is at least there.  Dually a body that never increases.
  This covers `max(e, v)`, a `max` under a branch, and a counter, with no
  pattern.
- **An arm that makes a value non-finite is untaken where it is finite**:
  where format inference proves an arm's definition of `d` has no finite
  value, `high` of `d`'s phi leaves the other arm alone for every phi of the
  branch -- the `_untaken` the store already applies to an arm reached only
  where `d` is non-finite (`_arm_non_finite`).
- **`Specialize` analyzes a spec under its caller's binding**
  (`digit_bound_params=params_for[key]`), so the params it records for its
  own calls carry the relation one level further, and by induction every
  level.

## Phases

`TESTS`:

    .venv/bin/python -m pytest -n 8 tests/unit/analysis/test_format_infer.py \
        tests/unit/analysis/test_digit_bound.py tests/unit/analysis/test_digit_bound_oracle.py \
        tests/unit/analysis/test_value_class.py

### Phase 1 - The probes as tests

One test per row above, beside the tests of the analysis it is about, each
asserting the bound the fix should give, `xfail(strict=True)` naming #375.
Store items assert on `DigitBoundAnalysis.bounds`; format items on
`FormatAnalysis.by_def`; item 10 on a spec's bounds replayed as
`CppCompiler._analyze_all` does.  Each store program also joins `SHAPES` in
`test_digit_bound_oracle.py`, which must pass now: the store is sound on
them today, and a later phase must keep it so.

Separate because every later phase is measured against it.  `TESTS`, and
`tests/unit/transform/test_specialize.py`.

**Done.**  Where each went:

| file | tests |
|---|---|
| `test_digit_bound.py` (programs in `test_digit_bound_oracle.py`, which it already imports from) | items 1, 2, 3 (both arms), 4 (store), 5 (store), 7, 8, A |
| `test_format_infer.py` | items 6, 9, B, `inf()` (3), 4's `abs(x) < 1` (in `TestMagnitudeRefinement`) |
| `test_value_class.py` | 5's comprehension (in `TestFiniteSources`) |
| `tests/unit/transform/test_specialize.py` | 10, with the one-level chain as a passing control |

Each bound is what a straight-line equivalent reaches today: `a + b` in
place of `max(a, b)` (11), `max([...])` in place of a running max (9), the
kept arm alone (11), `a * 1` in place of `round(a)` (11).  Every xfail was
run with `--runxfail` to check it fails on its assertion.  Sixteen store
programs joined `SHAPES`, and the oracle passes on all of them.

- The finite-typed parameter is FP4 (`MX_E2M1`), not fixed point: the
  oracle draws inputs through `Format.zero()`, which only float formats have.
- The call chain is no oracle shape: the oracle analyzes callees inline, so
  it never reaches `Specialize`; Phase 10's soundness is the C++ suite's.
- Item 5: no program was found where a missing literal costs a bound -- a
  parameter's or constant's bound is absolute, and a query's own `high`
  reaches the values it reads.  Phase 7's test asserts the literals.

### Phase 2 - Zeros in format inference

Items 6, 9 and B, all in `format_infer/analysis.py`:

- a helper turning a format that holds only zeros (and NaN) into its
  `SetFormat`, applied where a format enters arithmetic (`to_abstract`'s
  callers in `exact_binop`/`exact_unop`/`exact_logb`);
- `_is_zero_set` and `exact_binop`'s add/sub cases over every zero set, with
  the signed-zero rules above;
- `exact_logb` of a zero set: `{-inf}`;
- a rounding whose operand's magnitude is below half a quantum (to nearest)
  or below one (toward zero) gives the zero set (B);

Separate: format inference only, and the store's zero-arm rules
(`NO_DIGITS`) read these formats -- later phases build on them.  `TESTS`.

**Done**, except `inf()`:

- `_zeros` turns a zero-only format, or set, into its set at the entry of
  `exact_binop` and `exact_logb`; it replaces `_is_zero_set`.  `z * x`
  (`_times_zeros`) now also gives `-0` where `x` can be `-0`, which the
  `{+0}` rule missed.
- `_rounds_to_zero` holds only short of an overflow (`_may_overflow` on the
  finite range): a wrapping context is not monotone, and `round_SINT64` of
  FP32's largest value wraps to exactly zero
  (`TestRoundIntoAFixedScope` caught it).  A special operand adds what it
  rounds to, or nothing where rounding it raises, as a fixed-point context
  does.
- `inf()`/`nan()` keep the scope's format under a concrete context:
  `TestSpecialConstants` records why -- the format is the stored type, and
  `{+inf}` would retype an `FP64` function's result as the smallest float
  holding an infinity.  So item 3's arm assigning `inf()` is Phase 6's,
  through value classes, and the `inf()` test is dropped.
- `TestOverlapKeepsTheScopeSpecials`' first case rounded FP16 at a `2**128`
  quantum, which now gives `{+0, -0}` and no longer reaches the overlap; its
  quantum is `2**11`.

### Phase 3 - Selections in the store

Item 1, in `digit_bound/infer.py`: `_emit_grid` takes `Min`/`Max` with
`IfExpr`; `_value_uncached`'s selection case adds `le_max` (for `max`) or
`ge_min` (for `min`) beside the per-operand bounds.  Phase 1's oracle
shapes (`selections`, `int-max`) cover it.  `TESTS`.

**Done.**  The value bound needs every operand's term, as `_msbs` does: one
over some of them is one the dropped operand never had to satisfy.  `max(a,
b)` and `min(a, b)` at the shared position: 278 digits to 11; `d = max(i, i
+ 3) - i`: 278 to 4.  Oracle at 128 generated programs: all hold.  Mutation
check: stating `m <= each operand` fails `int-max` and four existing zip
and return shapes; stating the grid at least every operand's fails the
same four.

### Phase 4 - Monotone carried values

Item 2.  In `_visit_for` and `_visit_while`, for each carried scalar phi:
ask the store whether the body's term minus the phi's is at least zero
(`store.maximum` of `phi - body`, in each channel the phi has: `value`,
`msb`, `lsb`); where it is, state the exit term at least the body's
representative (at most, for a body that never increases).  The query runs
after the body is walked, so it sees the body's own constraints.  Tests:
the running `max` and `min` probes in `for` and `while`, a `max` under a
one-armed `if`, and a counter; oracle shapes for each, and one whose body
can decrease, which must state nothing.  Depends on Phase 3: the body's
`max(phi, v) >= phi` is that phase's rule.  `TESTS`.

**Done**, but for `while` (Phase 5), with three departures:

- A carried integer had no value at all: `_bracket` relates a loop phi's
  digits, never its value, and `_def_value` finds none for a phi.  So
  `_carried_values` mints one at the top of each iteration, before the body
  reads it, and `_carry` one past the loop, both fresh and bounded by the
  phi's integer range.  Not bracketed by the iteration before and the last:
  that copies the body's value and every constraint it is built from, and
  measured 1.5 s to 10 s on `inner-read-after-cover`.  The monotone rule
  needs neither.
- The query runs after the walk (`_bound_carried`, beside
  `_bound_merges_below`): the store refuses a query during one.  It does not
  replay: a copy without the bound is only weaker, and `_replay_all` is not
  idempotent -- each call copies the copies of the call before (six instances
  and 34,000 variables on that shape).  Analysis time is then `main`'s
  (1.45/1.79/1.69 s against 1.53/1.61/1.69 s on three slow shapes).
- The value channel only.  A grid term bounds `G` from below, so `body.lsb >=
  phi.lsb` says nothing of the next iteration's; no rule bounds `msb` below,
  so that channel is never provable.

Tests: running `max` (9 digits) and `min` (10) end to end; a `max` under a
one-armed `if`, a counter, and a body either way (nothing stated), each
asked of the store directly.  The `while` test asks the store directly too,
since its iterations reach no list read with a value; it stays an xfail.
Oracle at 128 generated programs: all hold.  Mutation check: the rule
without its proof fails `either-way` and `running-min`.

### Phase 5 - Widening one carried value at a time

Item 2's `while` case, in `format_infer/analysis.py`.  A loop of unknown
trip count runs `_fixpoint` until the iteration limit, then widens every
join in the loop, and under widening `_bound_if_fits` gives the scope's
format.  A counter (`i += 1`) always reaches the limit, so every other
carried value widens with it: `e = max(e, logb(xs[i]))`, and even `e =
max(e, 3)`, end at `RealFormat()`, though a `max` of two `[-149, 127]`
values never leaves `[-149, 127]`.  The walk then finds no integer range for
`e`, mints it no value, and Phase 4's rule has nothing to bound.

Widen per phi, the textbook operator: at the limit, a phi whose bound still
changed in the last step widens; one that did not keeps its bound, and the
body runs again without widening, until no phi changes.  Each extra step
widens at least one more phi or ends, so the loop ends within one step per
phi past the limit.  A widened phi is the top, so nothing computed from it
grows, and `_bound_if_fits` needs no bail-out for it.

Separate: format inference's loop handling, for every program -- Phase 4 is
the store's side.  Tests: a counter beside `e = max(e, 3)` and beside `e =
max(e, logb(xs[i]))` keeps `e`'s range; Phase 4's `test_a_while_loop` turns
green; the existing widening tests (`test_loop_iter_limit_zero_widens_immediately`,
`test_nested_loop_widen_propagates_inward`, the body-revisit tests) still
end.  `TESTS`, then `.venv/bin/python -m tests.infra.backend.cpp`, since any
loop's formats may change.

**Done**, with narrowing.  Per-phi widening alone regressed every rounded
accumulator (`x += 1` under `INTEGER`; five unit tests and the C++ suite's
`while` programs failed storage selection): the old widening's bail-out to
the scope's format had happened to bound it, and widening to the top does
not.  So `_narrow` follows the widening (Cousot and Cousot): the body runs
on the widened bound and the phi takes the join of what comes back, kept
only where it lies inside the bound it ran on -- a post-fixpoint, so sound
-- for at most `_loop_iter_limit` steps (none at a limit of 0, which keeps
`test_loop_iter_limit_zero_widens_immediately`).  The body is evaluated
without widening throughout: `_join` and an indexed store no longer widen,
and `_bound_if_fits` has no bail-out; the store record still widens past the
limit, as no phi holds it.  `test_nested_loop_widen_propagates_inward`
asserted the old propagation and is now `..._widens_only_what_grows`.  Unit
suites (analysis at 128 oracle seeds, transform, strategies, backend) and
the C++ suite pass.

### Phase 6 - What an arm proves

Items 3 and 4, in `_visit_branches` and the arm literals:

- an arm whose definition of `d` has no finite value is untaken under
  `high` of `d`'s phi, for every phi of the branch: where format inference
  proves it (`NO_FINITE`, a `_when` as `kept_alone` is), or value-class
  inference does (`inf()` under a concrete context, whose format stays the
  scope's -- Phase 2);
- on the arm of `abs(x) >= c`, `c` a positive constant, `msb(x) >=
  floor(log2 c)` under the arm's literal; on `abs(x) < c`, `msb(x) <=
  ceil(log2 c) - 1`;
- `format_infer`'s `_refined`: `abs(x) < c` bounds `logb(x)` by
  `ceil(log2 c) - 1`, not `ceil(log2 c)`.

`TESTS`.

**Done**, with five departures:

- Format inference cannot say `abs(x) < 1` bounds `logb(x)` by `-1`: its
  bounds straddle zero by convention (`pos_bound >= 0 >= neg_bound`), so
  `[-149, -1]` has no format.  The store needs no rule for it: `x`'s refined
  format reaches a rounding on the arm (`mag = -1`), now a passing test.  So
  `_bound_by_test` states the lower side alone, from the test's syntax,
  under the arm's literal (no format reading, keeping the walk independent
  of its view).
- Item 4's bound needs a float rounding to carry its operand's binade:
  `lsb(y) >= msb(x) - p + 1` (`_emit_grid`), sound for a normal, subnormal,
  zero or infinite result, not under saturation, which lands below.
- `inf()` under FP32 was `TOP` to value classes too: `_rounded` named any
  concrete context's every class.  A value that can only be infinite or NaN
  now rounds to what the context makes of it.
- A merge with an only-infinite arm had no value, so `MPFixedContext(d - 30)`
  had no position: `_finite_arm_value` gives it the other arm's, where its
  value is finite.  The arm is untaken under `d`'s `msb` literal and, for an
  arm only infinite, under its value's finiteness, which is what a `with`
  establishes (`_left_non_finite`).
- Mutation checks: the grid rule a digit too strong fails `rescaled`; the
  test's bound a binade too strong fails the new `abs-at-least-tiny`, whose
  threshold is FP32's least value -- no other input sits on a test's
  binade.  The merge value's guard is not observable: the oracle reads a
  value only where it is an integer, and an infinite merge's is not.

Suites: unit (analysis at 128 oracle seeds, transform, strategies,
backend) and C++ pass.  Three slow oracle shapes analyze in 2.1/2.2/1.8 s,
from 1.5/1.6/1.7 s on `main`.

### Phase 7 - Finiteness from the operands

Item 5.  The store establishes `high(msb v)` where `v` exists wherever the
function runs and is finite there: a parameter whose declared format has no
infinity or NaN, a constant.  A phi's `high` follows from its arms', a
loop-built element's from the values stored.  Value classes: a
comprehension's element class is its body's.  The tests assert the
literals hold for a parameter, a literal, a merge and a loop-built read, and
the comprehension's class.  `TESTS`.

**Done.**  The design doc's literals are false where their value does not
exist, so "holds everywhere" is right only for what exists everywhere;
elsewhere finiteness follows by implication.  What was missing, and the
rule each got:

- A constant (`RationalVal`): its `high` is established where its terms are
  minted -- where it does not run, its virtual value is itself, finite.
- A parameter of a top-level walk: its `high` (every element's, for a list)
  is implied by format inference's FINITE fact (`_finite_params`).  The doc
  bars a fact from implying a literal because the literal would flow back to
  values computed elsewhere; a parameter is computed from nothing here and
  exists everywhere.  Not in a callee's walk, whose parameters share the
  caller's terms.
- A merge and a built element already follow their sources (`_bracket`,
  `_build`); they lacked only finite sources.
- Value classes: a comprehension's elements are its body's class, recorded
  at the assignment as an `empty`'s are (one list per region, scalar
  elements).

Mutation checks: every parameter finite without the fact fails
`call-format-bound`.  Dropping the callee exclusion is not observable: the
oracle reads finite values only, and the exclusion matters where a caller's
argument is infinite.  Suites: unit (analysis at 128 oracle seeds,
transform, strategies, backend) and C++ pass.

Fixed after Phase 10, when the benchmark found every Triton store 5.5 times
larger (bisected to this phase): `_finite_params` minted terms for every
parameter before the walk, which the store otherwise mints only for one it
reads -- a Triton kernel has many it does not.  The rule now attaches where a
parameter's terms are minted (`_def`), and the stores are `main`'s size.

### Phase 8 - Tuple fields

Item 8: a tuple-valued definition keeps one `Terms` per field, as a built
list of tuples does (`_built_fields`): a `TupleExpr` makes them,
destructuring (`_visit_assign`'s `TupleBinding`, `_bind_iter`) shares them,
`Fst`/`Snd` read them, and a literal or comprehension list of tuples keeps
them per element.  A returned tuple keeps them across the call:
`_merge_returns` merges each field across the returns, and `_visit_call`
gives the call's result those fields.  Phase 1's oracle shapes cover each
probe.  `TESTS`.

**Done.**  `_fields` (a tuple's) and `_elt_fields` (a list of tuples'
element's) hold each field's terms, flat: a nested tuple stays
format-bounded.  Made by a `TupleExpr` -- each element's value named first,
since `value_of` is lazy and a field can be a position -- a `Var`, an
assignment, a list literal whose elements name the same terms, a one-clause
comprehension whose element corresponds with its clause, and a call (the
callee's `ret_fields`).  Read by destructuring, `fst`/`snd`, iteration
(`_bind_iter`, as `_element` reads: the representative or a copy), and an
element read: at a covering index, or at any where the fields do not vary
with the list's elements.  Several returns merge field by field
(`_merge_return_fields`, `_one_of`).  Probes: 279 and 554 digits to 10 and
9.  New oracle shapes `pairs-at-index` and `returned-pairs-merged`: reading
a varying field as the representative fails the first, keeping one return's
fields the second.  Suites: unit (analysis at 128 oracle seeds, transform,
strategies, backend) and C++ pass.

### Phase 9 - Rescaling

Item 7.  The store: a float rounding format inference proves exact
(`rounds_exactly`) does not carry -- a fact literal like `EXACT_INT`, for
reals.  Format inference: see Open items.  `TESTS`.

**Done.**  `_Fact.EXACT` holds where format inference proves a rounding
leaves its result as it is (`FormatView.rounds_exactly`, `RoundElim`'s
test); under it `_no_carry_where_exact` drops the carry, in `_active`'s
carrying branches (a single rounding, not a fold) and an explicit
`round`/`cast`'s.  The FP32 product was not the only carry: `2 ** k` had no
unrounded format, so it never rounded exactly either; `unrounded_format` now
gives `Exp2` and a base-two `Pow` theirs (`exact_exp2`).  Store: `mag` 18 to
16, `msb(x) + 1`, the truth (65504 rounds to 65536).

Format inference does not read the store's magnitude (Open items, closed):
here the store's bound is the looser -- `mag = 16` is `|y| < 2 ** 17`, the
format's is `+-122880` (from `+-491520`, the MX rounding's own format having
narrowed) -- since the store counts binades.  The value bound `65536` needs
`k` related to `x`, which no format states.

Three tests pinned the old carries: `TestRoundingAwayFromZeroLeavesTheBinade`
asserted values with a carry charged on an exact `x * exp2(-15)` (its
docstring said so); the differences it claims hold (`a + b` 2 against
`abs(a)` 1, `ceil` 2 against `trunc` 1).  Triton's
`test_ldexp_is_refused_where_the_context_would_round` expected a refusal
that existed only because `2 ** n` was never exact outside `REAL`; it now
compiles, the power from exponent bits and the product an FP32 multiply,
and the test asserts no `ldexp` stands in for it.  Mutation check: no carry
anywhere fails five shapes, among them `underflow-mul` and `stochastic`.

### Phase 10 - Relations through `Specialize`

Item 10: `Specialize.apply`'s spec loop passes `params_for.get(key)` to
`FormatInfer.analyze`.  Test: the three-level chain's leaf keeps 11
digits.  `TESTS` and `tests/unit/transform/test_specialize.py`; then the
C++ backend suite, since spec keys may split differently:
`.venv/bin/python -m tests.infra.backend.cpp`.

**Done** as planned: the spec loop passes `params_for.get(key)` to
`FormatInfer.analyze` where the spec has calls and relations are on, so a
spec's walk continues its caller's system and the params it records for its
own calls name terms related to the entry's.  Which callers may share a spec
is still `_terms`' key split.  The two- and three-level chains keep 11
digits.  Suites: unit (analysis at 128 oracle seeds, transform, strategies,
backend) and C++ pass.

### Phase 11 - A rounding keeps its operand's digits

Gap A: `_emit_grid`'s `Round`/`Cast` case bounds the grid by the operand's
term, not only its format floor, where that is sound (see Open items).

A prototype first: the operand's term wherever the operand varies over the
same index spaces as the rounding, held against the oracle on list-read
shapes (an element read at a constant, at `a + s * k`, at a binder the
invariant refuses, inside a builder) and on generated programs
(`DIGIT_BOUND_SEEDS=256`).  It is kept only if the oracle finds no failure;
otherwise this phase records the failing shape here and the format floor
stays.  `TESTS`, and the oracle at 256 seeds:

    DIGIT_BOUND_SEEDS=256 .venv/bin/python -m pytest -n 8 \
        tests/unit/analysis/test_digit_bound_oracle.py

**Done**, kept.  The grid is at least the operand's `lsb` term, for every
rounding: rounding never makes a value's digits finer -- one already
representable is itself, any other takes the context's coarser grid.  The
operand's term was avoided because it "can vary with a list index", but
`_grid_ge` already makes the grid vary with whatever its bound does, and a
list's representative bounds every element, so reading it for one element
is weaker, not wrong.  A `round` under `REAL` also had no `msb` rule; it is
the identity, so `msb(y) <= msb(x)`.

Oracle: four new shapes round a list read at a constant, at `2 * k + 1`,
in a builder, and in a loop the list's index is refused; a grid one too
strong fails all four, reading the representative instead of the element
fails none (it is sound).  Of 256 generated programs, 254 hold and 2 (seeds
209, 233) run out of memory -- in the analysis, and on `main` too (Phase
13).  The prototype doubles seed 233's store (203,426 to 412,855
variables, 17.6 s to 35.6 s); MMA-Sim's cost is measured with the rest.

At 256 seeds the oracle needs memory: with `-n 8` the two seeds exhausted
WSL's 7 GB.  Run it capped, a process at a time per seed (`ulimit -v`,
two workers).

Fixed after Phase 12, when the full suites ran (the crash had cut them
short): an operand term varying with a list's index -- `round(z)` over
`zs` -- made the grid vary with it (`_grid_ge`), and a `sum` over the
results lost the grid they share: `TestPartialFramesBoundAFilledList`'s sum
went from 13 digits to 43.  So the original caution was right about
precision, if not soundness.  The term is used only where it varies with
nothing (`_varies`), which keeps both probes; `test_an_unrelated_position_
stays_unbounded` now finds `x`'s own 24 digits, and asserts that, not the
top.  The two probe tests had kept their xfail marks.

### Phase 12 - Faster model extraction

Not a precision gap: the closed-source report on v0.3.1 put 40% of
compilation in reading values out of z3 models (333.7 s of 831 s), and the
digit-bound branch measured that cost in `Z3_solver_get_model` (~20 ms a
read), down to ~15 ms with `model.compact` off.  Turn it off for the
digit-bound solver (`digit_bound/z3_solver.py`).  Compaction only shrinks
the model's interpretation; the values read are the same, so models and
answers must not change.

See Open items: the parameter is process-wide.  Test: a store query answers
the same with it on and off.  Measure z3 time (checks, model reads) and
generation back to back with Phase 11, C++ and Triton, models identical.

**Done**, per solver: `Z3Solver._new` sets it on each solver it makes, which
z3 honors -- the same speed as `set_param`, and no other z3 user's models
change (Open items, closed).  On four designs, every value read identical:

| | model reads | default | off |
|---|---|---|---|
| C++ | 43 | 0.15 s (3.6 ms each) | 0.11 s (2.6 ms) |
| Triton | 103 | 0.19 s (1.8 ms each) | 0.14 s (1.4 ms) |

A read is 25-30% cheaper, but reads are now rare: v0.3.1's 40% in model
reads came before the digit-bound branch's propagated bounds, which settle
most maxima in one check.  Test: `test_an_uncompacted_model_answers_alike`
(the fused sum, compacted and not).

### Phase 13 - The store's blowup on two generated programs

Found running the oracle at 256 seeds (Phase 11): generated programs 209
and 233 make stores far out of proportion to themselves -- seed 233's 70
expressions mint 203,426 variables and 348,153 constraints (1 GB, 17 s),
seed 209 exhausts 2.5 GB -- on `main` as on the branch.  The default 32
seeds never reach them.  The likely cause is copying: a read at another
index or iteration replays every constraint reachable from what it copies
(`_copy`, `store.instance`), and copies of copies chain.  Not confirmed.

First find the construct: reduce seed 233's program to the smallest that
still blows up, and count instances and replayed constraints per copy key.
Then fix it in the store, or record why a program of that shape is
inherently that large.  Test: the reduced program as an oracle shape, its
variable count asserted near its size, and seeds 209 and 233 under the
memory cap.  `TESTS`, and the oracle at 256 seeds, capped.

**Done.**  The construct: a list written in place in a nested loop (`for r:
for i: l0[i] = xs[i] * ys[r]`), which makes it a region summary of values
read from `ys`, beside loops that draw copies over `ys` too.  Each copy
duplicated every constraint naming what it renamed -- the ones earlier copies
had made included -- so seed 233's eight copies duplicated 345, 557, 945,
... 19,648 constraints, each about twice the last.  Alone each part is
small (76, 65, 164 variables); with `l0` built by one loop instead, 235.
Scaled, the nested `l0` with 1, 2, 3 carried blocks: 31,800 variables, then
out of memory; without it, 200, 424, 704, 1,040.

The fix (`store.instance`): a copy does not duplicate a constraint another
copy made.  Sound -- leaving a constraint out only weakens.  A narrower rule
(duplicate one when every copy variable in it is renamed too) kept more but
not the blowup: a copy's variables share what they copy's index spaces, so
the store cannot tell a chain of copies from a mixture.  The 1-3 blocks:
168, 327, 514 variables.  Precision: MMA-Sim's 112 models are identical,
and against `main` its stores are a quarter smaller (constraints -24% C++,
-27% Triton) and the solver a fifth faster (-19%, -26%).  One relation is
lost, one that runs through a copy of a copy:
`test_a_concatenation_carries_its_operands_reach`'s sum, 13 digits to 43,
keeping its reach; it asserts that now, and `digit-bound.md`'s open question
records it.  `TestACopyDoesNotDuplicateADuplicate` holds the reduced program
under 1,000 variables (without the fix it exhausts 3 GB), and it is an
oracle shape.

### PR review

The correctness review found five unsound rules this branch added, each
confirmed by a run the store contradicts; each is now a regression test that
fails on the unfixed code (an oracle shape, or a unit test where no run
shows the false claim).

| rule | the false claim | fix |
|---|---|---|
| `abs(x) >= c` bounds `logb(x)` (Phase 6) | `abs` rounds: under `MPFixedContext(-1, RTP)`, `abs(2**-24) >= 1` | only where format inference proves the `abs` exact (`_Fact.EXACT`) |
| a rounding's grid is its operand's, and a float's is `msb(x) - p + 1` (Phase 11) | an overflow under `RTZ` lands on the largest finite value: FP16 rounds `2**20` to 65504 | neither where an overflow can land finite (`_overflow_lands_finite`, which rounds twice the largest value) |
| tuple fields of a list's element (Phase 8) | a list written through an alias keeps the fields it was built with | none from a region summary or mid-build, as for scalars |
| a monotone carried value is at least every iteration's (Phase 5) | a loop that never runs has only a virtual iteration: over `[]`, the counter is 0, not at least 1 | only for a `for` over a list of known non-zero length; a `while`'s value is bounded by the one before only |
| a spec analyzed under its call's relations (Phase 10) | a second call proving less shares it, and its callees' specs: one `_leaf` spec, claimed 22 digits, also served a path needing 201 | a spec already analyzed keeps its relations; a call proving less gets its own |

The `while` running max loses its store bound (`test_a_while_loop` asserts
that now); format inference's narrowing (Phase 5) still bounds it.

Found while fixing, and left alone: format inference refines `|x| <= c`
from `abs(x) <= c` even where the `abs` rounds (`_implied_magnitude`), so
it claims `|x * 1| <= 1` where a run gives 1.9.  It predates this branch.

Structure: `store.finite`, `CompareOp.negate` (shared with format
inference's table), `_alias_fields`; `_same_fields` is `==`; the store marks
a replay's additions by index range rather than a flag; `_narrow` runs the
body once per step.

### After the last phase

**Measured after Phase 10** (`compile_times.py -j 4`, exported trees back
to back with `main`; 56 designs each backend compile, the same 2 refused):

| | C++ `main` | C++ branch | Triton `main` | Triton branch |
|---|---|---|---|---|
| generation | 81.8 s | 87.2 s (+6.6%) | 151.8 s | 152.8 s (+0.7%) |
| solver | 19.4 s | 21.2 s (+9.6%) | 21.2 s | 21.8 s (+2.7%) |
| z3 checks | 7,161 | 7,308 (+2.1%) | 7,757 | 8,222 (+6.0%) |
| constraints | 121,707 | 131,102 (+7.7%) | 117,126 | 127,535 (+8.9%) |
| variables | 67,551 | 67,551 | 65,832 | 65,832 |

All 112 models are identical: no gap #375 lists arises in MMA-Sim's
designs.  An earlier run of the same C++ code measured +4.2% generation and
+2.1% solver, so the C++ differences are within run-to-run noise.

- `digit-bound.md`: section 4's selection rule and monotone carried values, the arm rules,
  finiteness's base cases, tuple fields, a rounding's grid; section "Calls
  and returns": the replay through `Specialize`.
- Format inference's module docstring: zero sets.
- Benchmark against `main`, back to back from exported trees
  (`evaluation/compilation/compile_times.py -j 4 --dump`), C++ and Triton:
  solver time (z3 checks and seconds) and generation time, and every model
  that changes, each checked to be narrower.
- Full suites and lint, once:

      .venv/bin/python -m pytest -n 8 tests/unit
      .venv/bin/python -m tests.infra
      .venv/bin/python -m tests.infra.backend.cpp
      make lint

## Open items

### Should a read of a region summary have a value?

A list written in a `while` loop is a region summary, and a read of it has
no value term, so an iteration's value does not reach code past the loop
through the list (found probing item 2).  Not in #375.  Provisional: left
out; reopen if a program needs it.

### How far do tuple fields go?

Per-field terms for a scalar tuple are local.  A list of tuples carried by a
loop and a nested tuple each need their own case.  Provisional: Phase 8
covers what the probes do (a tuple, a literal list of tuples, a
comprehension of pairs, a returned tuple); the rest stay format-bounded and
are listed here as they turn up.
