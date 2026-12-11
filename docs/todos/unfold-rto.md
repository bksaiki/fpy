# `unfold_rto`: round-to-odd from nearest-even in the C++ backend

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

The C++ backend has no round-to-odd: its op table (`fpy2/backend/cpp/target.py`)
dispatches FP32/FP64 arithmetic only under the modes `fesetround` sets (RNE,
RTZ, RTP, RTN; RNE alone with `enable_fenv=False`).  `unfold=DOUBLE_ROUND`
(`fpy2/backend/unfold_round.py`) recovers an unsupported operation by
proposing native intermediates (`UnfoldTarget.intermediates`, today FP32 and
FP64 under RNE) to `SplitRound`, which owns the double-rounding rules.  An
RNE intermediate serves only nearest targets (the per-operation rules), so
today:

| program | today |
|---|---|
| `div`, `sqrt` under a directed or saturating FP16 / FP8 target | refused (`backend-cpp.md`, "No round-to-odd level") |
| directed arithmetic with `enable_fenv=False` | refused |
| arithmetic under `IEEEContext(11, 64, RTO)` | refused |

A round-to-odd intermediate fixes all three: Figure 8 composes RTZ and RAZ
(and RNE, RNA) targets over it at any operation.  mpfx computes round-to-odd
at a native precision from nearest-even operations, and mpfx-lean
[#34](https://github.com/bksaiki/mpfx-lean/pull/34) (`Mpfx/Eft.lean`)
proves it: the nearest-even operation, an error-free transformation, and
`round_finalize(h, l)` -- `h` if `l = 0` or `h` is odd, else `h`'s neighbor
toward `l`.

## Design

### A backend lowering, not an FPy rewrite

`round_finalize` needs `h`'s neighbor and parity: facts about a format,
which FPy admits only through rounding.  The FPy program already says what
is meant -- an operation under a round-to-odd context -- so computing it
from nearest-even operations is the backend's job.  FPy gains no
operations.

### Emit only what is known correct

A lowering is emitted only where its theorem is proved and its conditions
are established by format inference; anything else is declined, and the
operation keeps today's refusal.  So:

- operations: `add`, `sub`, `mul`, `div`, `sqrt`, `fma`, and `add3` (see
  below).  Not `add4`: unproved, and `distill4`'s output is not sorted as
  its C++ comment claims (with cancellation in `s0 + s1`, `p = 3` input
  `(-3/32, -3/4, 1/8, 1)` gives `(1/8, 5/32, 0, 0)`).
- no overflow: declined unless format inference rules it out.
  `addOverflow` (proved, not in the C++) is out of scope.
- native precision only: FP32 or FP64 under RTO.

### Conditions, from format inference

Every theorem states its conditions on `F`, the round-to-odd format, and
the operands' formats `Fᵢ = A(pᵢ, eᵢ, Bᵢ)`.  `AbstractFormat` carries
exactly these: `exp` is the minimum unnormalized exponent (Lean's
`F.exp`, FPy's `expmin`, not `emin`), and `pos_bound`/`neg_bound` give
`Bᵢ` (take the larger magnitude).  `M` is `F`'s bound and `emin` its
`exp`.

| op | Lean | conditions |
|---|---|---|
| `+`, `−` | `add_eq`, `sub_eq` | `B₁ + B₂ ≤ M` |
| `×` | `mul_eq` | `B₁·B₂ ≤ M`, `e₁ + e₂ ≥ emin` |
| `fma` | `fma_eq` | `B₁·B₂ + B₃ ≤ M`, `e₁ + e₂ ≥ emin` |
| `√` | `sqrt_eq` | `e₁ ≥ emin + 2p − 1`, `e₁ ≥ 2·emin + 4p`, `p ≥ 2`, `M ≥ 9`; `x > 0` |
| `/` | `div_eq` | `K = e₁ − ⌈log₂ B₂⌉`: `K ≥ emin + 2p − 1`, `K + e₂ ≥ emin + p − 1`, `B₁ ≤ 2^e₂·M`; `y ≠ 0` |
| `x + y + z` | `add3_eq` | `B₁ + B₂ + B₃ < M`, `p ≥ 2` |

An operand format unbounded where a condition needs a bound or an
exponent declines.  Non-finite operands, `y = 0` and `x ≤ 0` go to the
nearest-even operation first, as in mpfx: their results do not depend on
the rounding mode, and FPy's round-to-odd agrees (`inf + -inf` and
`sqrt(-1)` are NaN; `1 + -1` is `+0`).

### Round-to-odd intermediates

`SplitRound` takes `IEEEContext(11, 64, RTO)` (and FP32) as an ordinary
candidate: `double_round_ok` holds for RNE, RTZ and RAZ targets over it
(FP32, FP16, BF16 and E4M3 checked), and its bounded range is covered by
`SplitRound._within`, the exact result staying inside the intermediate --
which the no-overflow condition already requires (for `div`, `sqrt` and
`fma`, through a magnitude bound; Phase 4).  (`_composes_special`
fails for saturating and RTZ targets under IEEE overflow to `±inf`, so it is
not relied on.)  No change to `derive_intermediate`, which stays unbounded
for its other callers.

### `add3` from an exact sum

FPy's `sum` rounds after every addition.  A correctly rounded `x + y + z`
is written as an exact sum under `REAL` rounded once under the round-to-odd
context; the emitter recognizes that shape.

### Testing: what Lean covers and what it does not

Lean proves that the *model* -- nearest-even rounding into `F`, then
`nextUp`/`nextDown` -- equals round-to-odd under each theorem's
hypotheses.  Tests cover the gaps between that model and what runs:

| gap | caught by |
|---|---|
| the predicate states the Lean hypotheses (`expmin` vs `emin`, `K`, asymmetric bounds) | Python model, exhaustive at small precision, plus boundary cases (Phase 1) |
| the C++ is mpfx's algorithm; its bit-level finalize is `nextUp`/`nextDown` (`h = ±0` with `l ≠ 0` is not) | the inline code against the model at native precision (Phase 2), and review against `engine_eft.hpp` for states native tests cannot reach |
| the machine does nearest-even in `F`: no FMA contraction, no extended precision | inline code with no bare `a * b + c`; `FLT_EVAL_METHOD == 0` asserted; a contraction-flag test (Phase 2) |
| the wiring: dispatch, declines, `SplitRound` composition | compiled programs against the interpreter, bit for bit (Phases 3-5) |

The model (Phase 1) implements `round_finalize` with `next_up`/`next_down` and parity
as Lean does, not with mpfx's bit trick, so comparing the C++ with it tests
the trick.

## Phases

### Phase 1 - Conditions and the Python model

- New `fpy2/analysis/format_infer/eft.py`, beside `double_round.py` (both
  are rules stated on `AbstractFormat`): `EftOp` (`ADD`, `SUB`, `MUL`,
  `DIV`, `SQRT`, `FMA`, `ADD3`) and `eft_ok(op, ctx, formats) -> bool`, the
  conditions above for an RTO context `ctx` and the operands' formats.
- New test support `tests/unit/analysis/eft_oracle.py` (as `digit_bound_oracle.py`): `eft_round(op, ctx,
  *xs) -> Float`, mpfx's algorithm over FPy's number library --
  nearest-even in `ctx`'s format, `two_sum`, `distill3`, ... -- finished by
  `round_finalize` with `next_up`/`next_down` and parity.  An oracle, not
  library code: the compiler never runs it.

The oracle for every later phase, and the only place the predicate's
translation of the hypotheses is tested: the C++ cannot run at `p = 3`, the
predicate and algorithm can.

Tests, `tests/unit/analysis/test_eft.py`:

- **soundness**: for small `MPBFloatContext`s (`p = 2..5`, a few
  `emin`/bounds) and every operand tuple of small operand formats,
  `eft_ok` accepts ⇒ `eft_round` equals the interpreter's RTO;
- **must-accept**: each condition at its boundary is admitted and one step
  past it is declined (`B₁ + B₂ = M` for `+`, division at the least `K`,
  `√` at the `e₁` bounds, Phase 4's FP8 cases) -- this pins `≤` against
  `<`, and catches a predicate that is sound only by over-declining;
- **must-decline**: the edge cases mpfx-lean's TODO records (`h = ±0` with
  opposite `l`, `fma` with only `|xy| ≤ M`, `add3` at `M`);
- the decline rate on the soundness sweep, reported, not asserted.

`.venv/bin/python -m pytest -n 8 -q tests/unit/analysis/test_eft.py`

**Done.**  Diverged from the plan:

- `eft_ok(op, ctx, *formats)` dispatches to one rule function per
  operation with its own parameters, so `EftOp` carries no arity.
- The oracle returns NaN where an intermediate is not finite: the C++ is
  undefined there (a debug assertion), and returning `h` made the `fma`
  overflow case from mpfx-lean's TODO look right.
- Known failures: the `fma` and `add3` cases from the TODO, and a product
  below `F`'s last digit (its error rounds to zero).  The TODO's
  `h = ±0` with `l` of the opposite sign is a fault of the C++ bit
  manipulation, which the oracle does not model; Phase 2 covers it.
- Boundary cases put one condition at its edge with the others slack:
  `div` and `sqrt` first had cases where a second condition also failed,
  which hid an off-by-one.  Two cases check that operands outside `F`
  decline.  Twelve planted mistakes (comparisons, off-by-ones, the
  exponent, dropped conditions, dropped containment) each fail the suite.
- Soundness: binary operations exhaustive for `p = 2..4`, sampled at
  `p = 5`; `sqrt` exhaustive; `fma`, `add3` sampled.  About 14 s.  The
  decline report shows `div` and `sqrt` declining most at these formats,
  their conditions keeping values far from the subnormals.

### Phase 2 - Inline C++

New `fpy2/backend/cpp/rto.py`: `emit_rto(op, ty, args, out, fresh)` writes
mpfx's sequence for one operation as statements at the use site, into
fresh temporaries, and returns the name holding the result -- the emitter's
way of placing statements before an expression (`writer.add_line`,
`_fresh_temp`).  No shared helpers, so the backend keeps "no runtime".
C++11 (the infra compiles `-std=c++11`): bit casts through `std::memcpy`;
products and their errors only through `std::fma`, so contraction has
nothing to fuse; `static_assert(FLT_EVAL_METHOD == 0)` at each site.
`CPP_HEADERS` gains `<cfloat>` and `<cstring>`.

Separate because the generated code can be checked against the model
before the emitter calls it.

Tests, `tests/unit/backend/cpp/test_rto.py`: one C++ function per operation
and type whose body is `emit_rto`'s code, compiled with `-Wall -Wextra
-Werror` and run against `eft_round` at FP32 and FP64 on edge tables
(subnormal boundary, `max`, binade boundaries, ties, signed zeros,
specials) and random and spread operands meeting `eft_ok`; the same build
under `-ffp-contract=fast` gives the same bits.

`.venv/bin/python -m pytest -n 8 -q tests/unit/backend/cpp/test_rto.py`

**Done.**  Diverged from the plan:

- Inline code rather than `CPP_HELPERS` entry points, per review: the
  backend's documented design is that emitted code depends on nothing of
  ours beyond the standard library.
- Six planted transcription slips: five fail the tests (one as a build
  error under `-Werror`).  The sixth -- the sign of `e1` in `add3`'s last
  `two_sum` -- changes an admitted result in 9 of 16,000 cases at `p = 3`,
  3 at `p = 4`, 1 at `p = 5`, and in none of thousands of FP64 cases from
  any generator tried: native-precision tests cannot reach it.  Lines like
  it are checked by review against `engine_eft.hpp`, so `rto.py` stays a
  literal transcription (a shortcut computing that `two_sum`'s first output
  alone was reverted, and its unused second output is discarded with
  `static_cast<void>`).
- Operands spread across up to two significands' width reach `add3`'s
  second-pass errors (both nonzero about half the time at FP64; clustered
  operands never do).

### Phase 3 - Dispatch under round-to-odd contexts

Under an FP32/FP64 RTO active context, the emitter's `_dispatch` emits
`Add`, `Sub`, `Mul`, `Div`, `Sqrt`, `Fma` through `emit_rto` where
`eft_ok` admits the operands' formats (`format_info.by_expr`); not
admitted falls through to today's refusal.  The op table does not change:
its signatures name a single call, and this is a sequence of statements.  `UnfoldTarget` gains the same check
(`admits`), so `unfold_round._classify` does not report an admitted RTO
operation as a site -- otherwise `DOUBLE_ROUND` would split it again
(RTO over RTO is admissible).  `is_native_ctx` stays false for RTO: a cast
into RTO storage is not its rounding.

Tests: emission tests in `tests/unit/backend/cpp/test_emit_rto.py`;
programs under `IEEEContext(11, 64, RTO)` compiled and run against the
interpreter, bit for bit, on Phase 2's edge tables; declined sites keep the
refusal text.

`.venv/bin/python -m pytest -n 8 -q tests/unit/backend/cpp/test_emit_rto.py tests/unit/backend/cpp/test_op_table.py`

**Done.**  `rto_op`, `rto_type` and `rto_admits` (`fpy2/backend/cpp/rto.py`)
are the one decision the emitter and `UnfoldTarget.admits` share.
Diverged from the plan:

- A round-to-odd block sets the hardware to nearest-even
  (`_fenv_scope(RM.RNE)` in `_visit_context`), since the error-free code
  assumes it; nothing is emitted where the mode is already nearest-even,
  including under `enable_fenv=False`.  The compiled tests cannot pin this:
  for the operations tried, a faithful `h` with a correctly signed error
  already gives round-to-odd through the bit-level final step, so directed
  hardware (RTZ around a division, RTP around an addition) still produced
  the right bits.  An emission-order test pins it instead.
- Tests: programs under FP64 RTO with FP32 operands and under FP32 RTO with
  FP16 operands, compiled with `-Werror` and run against the interpreter
  (1,500 inputs each); one inside an RTP block; a declined program keeps
  its refusal; `unfold_round.sites` reports a declined operation and not an
  admitted one.  A broken final step fails eight of the nine compiled
  programs (the ninth, inside RTP, was then made exact: `t - a`).
- An exact operation under the context (FP32 × FP32 into FP64) is emitted
  as plain arithmetic by the existing exactness path, before the block;
  `x * y * x` exercises the multiplication.
- A loop condition with an admitted operation: the pipeline hoists the
  loop-invariant operation out, so `_emit_inline`'s guard is not reached.

### Phase 4 - Round-to-odd intermediates for `DOUBLE_ROUND`

The cpp `_target` (`fpy2/backend/cpp/unfold_round.py`) offers FP32 and FP64
RTO as intermediates after the RNE ones -- RNE first, since for nearest
targets it needs no error-free transformation at all; `_split_arith` skips a candidate
that `admits` refuses at the site, so `SplitRound` is never handed an
intermediate the emitter would then refuse.

Separate because it changes what `DOUBLE_ROUND` compiles for existing
programs.

Tests: the Context table's rows, each now compiled and bit-exact --
`test_lowered_roundtrip`-style, exhaustive over FP8 operands (E4M3, E5M2;
`div` and binary arithmetic pairwise, `sqrt` unary) under RTZ, RAZ and
saturating targets, through an FP32 RTO intermediate (`fma` over sampled
triples: all 256³ is about 16M runs); directed arithmetic
with `enable_fenv=False`; RNE targets still take an RNE intermediate.

`.venv/bin/python -m pytest -n 8 -q tests/unit/backend/cpp/test_lowered_roundtrip.py tests/unit/backend/cpp/test_eft_double_round.py`

**Done.**  Diverged from the plan:

- `SplitRound._within` gained a magnitude bound for results with no exact
  format (`_magnitude`): a quotient is at most `B₁ / 2^e₂`, a square root
  `max(B₁, 1)`, an `fma` `B₁·B₂ + B₃`.  Without it the round-to-odd
  intermediate unlocked only RAZ targets: for RTZ and saturating ones the
  boundary probes fail (the intermediate overflows to `±inf`), and `_within`
  had no exact format to read for `div` and `sqrt`.  The Design section's
  claim that `_within` covers them was wrong until this.  A side effect:
  `div` and `sqrt` under a saturating FP16 target now compile through the
  RNE intermediate, whose probes failed the same way.  Tests in
  `test_split_round.py` (`TestBoundedQuotient`): admitted inside FP32,
  refused past a `2^30` bound.
- `test_unfold_round.py`'s `test_a_directed_target_without_an_exact_rule_refuses`
  pinned the refusal this phase lifts; it now checks the split lands under
  FP32 RTO.
- `fma` is not in the tests: FP8 products and sums are exact in FP32, so
  no split happens.
- The tests check the composition, not the round-to-odd values: dropping
  the sticky bit in `round_finalize` fails none of them.  For `div` and
  `sqrt` of `p`-digit operands the exact result is never within about
  `2^-2p` of a target value unless equal to it (Roux), so any faithful
  intermediate this wide rounds the same.  Phases 2 and 3 cover the values.
- Exhaustive over FP8 pairs (E4M3 under RTZ and RAZ, E5M2 under RTZ and
  saturating; `add`, `sub`, `mul`, `div`, `sqrt`), against the single
  rounding; RNE targets keep the RNE intermediate; `enable_fenv=False` sets
  no mode.  About 14 s.

### Phase 5 - `add3`

The emitter recognizes `round(x + y + z)` under an RTO native context, the
additions under `REAL`, admitted by `eft_ok(ADD3, ...)`, and emits
`emit_rto(ADD3, ...)`.

Separate because pattern recognition is its own risk, and nothing else
depends on it.

Tests: emission and declines; compiled against the interpreter on edge
tables, including cancellation and the `add3`-at-`M` case declined.

`.venv/bin/python -m pytest -n 8 -q tests/unit/backend/cpp/test_emit_rto.py`

**Deferred.**  FPy states a correctly rounded `x + y + z` only as
`with REAL: s = x + y + z` followed by `round(s)` under the round-to-odd
context -- two statements linked by `s`.  Where the lowering would matter
(FP32 operands under FP64 RTO), the exact sum has no C++ storage, so the
program is refused at storage selection, before the emitter; with FP16
operands the sum is exact in `double` and the rounding is a no-op.
Recognizing the `round` is not enough: the backend would have to fuse the
two statements -- give `s` no storage, drop its definition, and check by
reaching definitions that `x`, `y`, `z` are unchanged at the use -- or
rewrite the pair into a backend-private node.  `eft_ok` and `emit_rto`
support `ADD3` (Phases 1-2); it becomes reachable if FPy gains an
expression for "exact, then rounded once".

### After the last phase

- `docs/todos/backend-cpp.md`, "No round-to-odd level": round-to-odd at
  native precision, the operations, and that the rest still refuses.
- The C++ backend's user-facing notes on compiler flags: the emitted code
  needs IEEE nearest-even in `float`/`double` (no `-ffast-math`, no
  flush-to-zero).
- Full suites and lint:

  ```
  .venv/bin/python -m pytest -n 8 tests/unit
  .venv/bin/python -m tests.infra
  .venv/bin/python -m tests.infra.backend.cpp
  PATH=$PWD/.venv/bin:$PATH make lint
  ```

## Open items

### Does `eft_ok` belong in format inference?

It is a rule on `AbstractFormat`s, like `double_round_ok`, so
`fpy2/analysis/format_infer/eft.py` groups it with its kind; its only
caller is the C++ backend.  Provisional: format inference.  Reopen if it
grows backend-specific inputs (target types, flags).
