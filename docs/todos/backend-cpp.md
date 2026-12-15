# C++ backend — design notes & open TODOs

The cpp backend (`fpy2/backend/cpp/`) compiles FPy to C++ end-to-end across
scalar arithmetic, control flow, lists, tuples, in-place mutation, the `<cmath>`
family, and rounding-context boundaries. Unit coverage lives at
`tests/unit/backend/cpp/`; the differential harness is
`tests/infra/backend/cpp.py`.

Module layout:

- `compiler.py` — public `CppCompiler`, pipeline orchestration.
- `emitter.py` — AST walker that produces C++ source.
- `ops.py` — the shape of a signature table (`CppOp`, `ScalarOpTable`).
- `target.py` — the default signature tables and `is_native_ctx`.
- `unfold_round.py` — this backend's answers to `fpy2/backend/unfold_round.py`:
  which contexts are native, and which intermediates to offer.
- `storage.py` — the C++ format ladder, `CppStorageDomain`, and the
  format-to-`CppType` translation.
- `variables.py` — names, declaration sites, and `binds_by_reference`, keyed by
  the classes `StorageInfer` found.
- `unbox.py` — which lists may drop the `std::shared_ptr` handle, from the
  region facts in `AliasAnalysis` and `analysis.region_sizes`.
- `types.py` — `CppScalar` / `CppList` / `CppTuple` and source formatting.
- `utils.py` — header preamble.  There is no runtime: `CPP_HELPERS` is empty,
  and every spelling the emitter produces is `std::`.

Read the design before changing anything; [Open issues](#open-issues) is at
the bottom.

Everything C++-specific lives here. Analyses this backend depends on but does
not own have their own documents: `round-elim.md`, `array-size-symbolic.md`.

The emitter's input is in **statement form** (`fpy2.transform.StatementForm`, run
in `specialize()`): hoistable, with every comprehension, `zip` and `enumerate`
lowered. Every expression sits where a statement may be inserted above
it, and the three positions a statement must never escape — a `while` condition,
a ternary arm, a short-circuited operand — hold atoms.  Operands are *not*
flattened; the emitter mints its own name where it reads one twice
(`_bind_operand`), and `_emit_inline` refuses if a statement would ever escape
its guard.

The correctness criterion: *if the compiler succeeds, the emitted C++ must
compile and must behave as the FPy interpreter does wherever FPy's semantics are
defined.* A refusal is always acceptable — the compiler may be limited — so a
shape it cannot handle should raise, never miscompile.

The qualifier is load-bearing. FPy has undefined behavior, and the interpreter's
checks are not the contract: it raises on an out-of-range subscript and on a
mismatched-length `zip`, but neither is promised, so the backend owes nothing
there. Nothing currently violates the criterion as stated.

**Storage *contains* a format; it does not equal it.** `choose_storage` picks the
smallest ladder type holding a format, which is right for storing a value and
wrong as a *rounding*. Conflating the two miscompiles, so the rule is worth
stating once: a `static_cast` into a context's storage is
that context's `round` only when the whole *context* is one the op table
dispatches on (`target.is_native_ctx`). Comparing formats is not enough, because
a format carries neither the overflow rule nor the random bits — a saturating
`IEEEContext(8, 32)` and a `-128..127` context under `ASSERT` are format-equal to
`FP32` and `int8_t` respectively, and neither behaves like the cast. Anything
else must be lowered explicitly or refused; see [Native lowering](#native-lowering).

**An expression's storage can disagree with its declaration's.**
`_storage_for_expr` answers from `format_info.by_expr`, while a variable is
*declared* with what `StorageInfer` chose for its coalesced class — and the two
are not the same type. Anything deciding whether a cast is needed has to read the
one the operand is actually emitted as, or the cast silently goes missing.
`_emit_min_max` takes its target from the active context for this reason, oddly
for an operation that does no rounding: `library_core.max_e` puts an `int16_t`
accumulator beside an `int64_t` `logb`, and an operand-derived target leaves
`std::max` with two types to deduce from.

## Design

### Storage vs. rounding

The core insight is that **storage type and rounding format are separate**:

- **Rounding format** (`FormatInfer`): the smallest format that bounds an
  expression's value at runtime. Per-expression.
- **Storage format**: the C++ type that *holds* the value. Per-definition. Must
  contain the rounding format of everything assigned into that variable.

We pick the smallest valid storage from a fixed ladder: `int{8,16,32,64}_t` /
`uint*` / `float` / `double`. Unbounded integer formats fall back to `int64_t`;
non-abstractable / `REAL_FORMAT` results are rejected with an error naming the
offending expression.

Two things complicate the per-expression story, both documented separately: a
list also has a *representation* (handle or value — `unbox.py`), and where
several expressions reach one place they must agree on one C++ type
(`emitter._emit_at`).

### SSA rebinds → fresh C++ variables

The emitter is free to give every SSA def its own C++ variable. The one
constraint is that defs denoting the same runtime object share storage —
`reaching_defs.same_object_defs` is that rule, and `StorageInfer` unions
over it. Argument and free-variable defs anchor a class to the bare source name;
other classes for the same name take `_1`, `_2`, … suffixes.

Per-class declaration shape:

- **`declare_at_assign`** — the lowest-index writer is the declaration site, so
  the type folds into the assign (`double t = (a + b);`).
- **`hoists_before`** — a class with writers in disjoint `if`/`else` branches
  where the variable did not exist before the `if` (the merge phi is
  `is_intro=True`). No single writer dominates, so the emitter hoists
  `T name{};` just before the responsible `IfStmt`.

### Operation type matching

C++ has no ad-hoc polymorphism for primitive numeric ops, so `ops.py` enumerates
supported signatures per FPy op, parameterized by *argument C++ types* and
*output context*. At an op site the emitter matches the active rounding context
(`ContextUseAnalysis`) against the signature's `out_ctx`, and each operand's
storage against `in_ty`. On a miss it falls back to the all-active-context
signature and casts every operand in.

**Every** conversion is an explicit `static_cast` — no reliance on implicit
promotion, even for lossless widenings. Two paths:

- `_maybe_cast` — *implicit* casts (op-dispatch fallback, comparison
  cast-to-supremum). **Rejects** a lossy conversion, telling the user to wrap the
  operand in `fp.round(...)`. So FP64 → FP32 fails to compile until the rounding
  is written in the source.
- `_explicit_cast` — *user-explicit* casts (`Round`, subscript `size_t`). Emitted
  unconditionally; the user already accepted the conversion.

### Context boundaries

The active context at every `FuncDef` / `ContextStmt` comes from
`ContextUseAnalysis`.

**Validation is gated on use.** A scope is validated only when some primitive op
actually dispatches under it. Scopes with no uses are skipped entirely — no
validation, no `fesetround` — so a program with no rounding-context use needs no
supported function-level context, and `with UnsupportedCtx:` compiles as long as
nothing inside dispatches under it.

When a scope is used:

- The context must be concrete; a symbolic context variable is rejected at its
  introduction site.
- **Float contexts** need an `fesetround`-supported mode (RNE / RTZ / RTP / RTN).
  `_current_rm` tracks the mode the live `fenv` is guaranteed to hold, and a
  matching mode makes a `with` a C++-level no-op. It is seeded from the
  function-level scope, which is a **precondition on the caller**: an emitted
  kernel is entered with the RM its top-level annotation names, or with
  `FE_TONEAREST` when that annotation names no FP mode (absent, `REAL`, or
  integer). Either way no entry `fesetround` is emitted. `None` = unknown — a
  context nothing resolved, or an RM `fesetround` cannot express — is the one
  case where a nested concrete `with` must set the mode unconditionally.
- **Integer contexts** need a mode libm rounds to an integral value in one call
  (RTZ / RTN / RTP / RNA / RNE). The cast performs no rounding of its own; the
  value is made integral in the float type first, which is exact.

`Round` / `Cast`: both bypass the op table, so both carry its discipline
themselves (`_require_cast_is_round`) — see the storage-versus-format rule at the
top.

- `Round(arg)` under a **native** context is `static_cast<target>(arg)`, whose
  rounding mode comes from the surrounding `fesetround` boundary. A **literal**
  argument is folded at compile time instead (`_fold_rounded_literal`) — C++ has
  no exact-real literal, so this is the only way an inexact constant is
  representable at all, and it also gets the mode the program asked for rather
  than whatever `fesetround` last left behind.
- `Round(arg)` under a **fixed-point** context goes to `_emit_integral_round`.
  Both storages round by libm (`trunc`/`floor`/`ceil`/`round`/`nearbyint`);
  integer storage then casts the integral value, which converts rather than
  rounds. `RTZ` is the one mode needing no call, the cast already truncating.
  Either way the bound is asserted, on the *rounded* value — `100.7` is in bounds
  under `RTZ` even though `100.7 > 100`, and under `RTP` an operand inside the
  bound can round to one outside it.
  An unbounded context in its own storage asserts the *storage*'s bound, the
  format stating none — which is what lets an `unfold_overflow`-rewritten
  `SATURATE` program keep its mode, since the rewrite rounds under the unbounded
  counterpart.
  `_emit_integral_round` can also **decline**, and then the bare cast below it is
  the rounding — which it only is under `RTZ`, so `_require_cast_is_round`
  refuses any other mode a `Round` brings there. A `Cast` is exempt:
  `_assert_fixed_exact` asserts the conversion exact, and an exact conversion
  has no mode.
  Of the overflow *rules*, `ASSERT` needs no behavior and `WRAP` is performed by
  `_emit_wrapping_float_to_integer` — but only where
  `_type_range_is_the_format`, i.e. the C++ type holds exactly the values the
  format does; a storage merely wide enough would wrap a step further out.
  `SATURATE` and `OVERFLOW` are refused, and `unfold_overflow` turns `SATURATE`
  into program text. It cannot do the same for `WRAP`, whose overflow value
  varies with the operand rather than being a constant — which is why `WRAP`
  needs a lowering at all.
  The `FE_TONEAREST` precondition `nearbyint` carries belongs to the *spelling*
  (`_integral_one_call`), not to the rounding: a path emitting no call — an
  already-integral operand, or `RTZ` — does not carry it, and one that does must
  not be able to skip it.
- `Cast(arg)` — the node `fp.cast` and `fp.round_exact` both parse to — is the
  same cast plus a runtime assertion that it was lossless. Under a native context
  a storage round-trip *is* that claim, NaN-aware for FP operands. Under a
  fixed-point context it is not, since storage is wider than the format, so
  `_assert_fixed_exact` adds the specials, representability and bound tests,
  even for a same-type cast.

### Pipeline

`CppCompiler.specialize()`, then `analyze()` per spec:

```
Module
  → FreeVarElim                # codegen has no closure environment
  → EnumerateElim ; ZipElim    # (optimize) fuses; match surface syntax, so first
  → Specialize                 # one FuncDef per (callee, ctx, arg formats),
                               # and per arg lengths under `arrays`
  → Hoistable ; ReduceFusion   # (optimize) fuse any/all; skips proven lengths
                               # under `arrays`
  → StatementForm              # fix(Hoistable ; UnfoldEnumerate ; UnfoldZip ; CompToLoop)
  → RoundElim                  # (optimize)
  → unfold_round ; StatementForm   # (unfold != NONE) see "Recovering from ..."
  → Simplify                   # (optimize) fold, copy-propagate, delete debris
  → hoist                      # (optimize) HoistInvariant ; HoistScale
per spec:
  → DefineUse, ContextUse, ArraySizeInfer, TypeInfer
  → Alias                      # what may refer to what
  → ValueClassInfer            # what a value cannot be (NaN, zero, negative)
  → FormatInfer                # rounding format per def/expr
  → StorageInfer               # one storage format per runtime object
  → VariableAlloc              # names and declaration sites for its classes
  → Escape                     # what a callee retains
  → Unbox                      # handle or value, per alias region
  → emit C++
```

`Specialize` means a callee's formats follow its call site — so a callee called with a wider
list is automatically instantiated wider, which is the workaround
*A narrower value meeting a wider place* relies on.

### Translation-unit preamble

`CppCompiler.compile` returns a function definition only, so single-function
tests can use exact-string equality. Callers wanting a full translation unit
pull `headers()`, `helpers()`, or `prelude()`. `helpers()` is **empty** —
everything is emitted in standard-library spellings at the use site
(`std::shared_ptr<std::vector<T>>`, `std::array`), including the IEEE
`minimum`/`maximum`. It is kept as a
method so callers need not care whether the backend currently emits any support
code. Headers track exactly what the emitted code uses.

## Open issues

### An operand emitting statements must not escape its guard

Closed twice over: `Hoistable` empties the positions where it could happen — a
`while` condition, a ternary arm, an `and` / `or` tail — and `_emit_inline`
refuses if one ever reaches the emitter anyway, comparing the writer's line count
around the emission rather than guessing from the syntax. `test_statement_form.py`
runs the three witnesses with both passes monkeypatched to the identity, since
`Hoistable` alone would let every witness pass without witnessing anything.

An `if` / `if1` condition is deliberately *not* gated: it runs once, just before
the branch, so its statements belong in the enclosing block — which is why
`_emit_guarded_block` takes its condition already emitted.

### A chained comparison's tail has no slot

In `a < b < c`, `c` runs only where `a < b` held, so `Hoistable` seals it and
nothing lowers it. A comprehension, `zip` or `enumerate` there would reach the
emitter unlowered, so `_check_comparison_tails` in `compiler.py` refuses it and
suggests splitting the comparison with `and`. (Lowering it in place would be
unsound: it runs the tail unconditionally.)

The fix is unfolding the chained comparison into an `and` chain, which
`Hoistable` already lowers (see *Unfold the rest* in
[backend-independence.md](backend-independence.md)). When that lands, delete the
guard and its test (`test_a_chained_comparison_tail_is_refused`).

### `Simplify` evaporates a static witness

`Simplify` runs under the default `optimize=True`, so a test program whose
result is fully determined compiles to `return <constant>;`. An emitter witness
has to take a parameter, or read its own result more than once, or it pins
nothing.

### `Simplify` can also dissolve an emitter *refusal*

`_require_tonearest` refuses `RNE` / `RTE` spelled with `std::nearbyint` when an
enclosing scope set another mode: the call follows the dynamic `fenv` mode, so it
is round-to-nearest only under `FE_TONEAREST`.

`UnnestContext`, which `Simplify` runs, lifts a `with` out of the *end* of its
parent. That closes the parent's `fesetround` scope before the call, and the
program then compiles — correctly:

```c
const auto _tmp1 = std::fegetround();
std::fesetround(FE_TOWARDZERO);
float t = static_cast<float>(x);
std::fesetround(_tmp1);                        // the RTZ scope ends here
auto&& _tmp3 = std::nearbyint(t * 0.5) * 2;    // so this runs under the caller's mode
```

which the kernel's precondition says is the mode the top-level context names —
`FE_TONEAREST` for `REAL`. So this is a widening, not a regression: an equivalent
program the emitter can take.

The consequence is for *witnesses*. A test for this refusal needs something after
the inner block that keeps the outer scope live, and it has to survive
optimization: an identity round folds away, the inner `with` becomes the last
statement, and the refusal disappears.
`test_toward_even_inherits_the_fe_tonearest_precondition` uses `z = t * y` —
real RTZ arithmetic — for exactly that reason. Same shape as
[§`Simplify` evaporates a static witness](#simplify-evaporates-a-static-witness),
one level up: there the *value* evaporates, here the *diagnostic* does.

**The principled fix is to stop refusing.** `_fenv_scope` already emits a
save/set/restore, so the call could be wrapped in `_fenv_scope(RM.RNE)` instead,
and the enclosing mode would stop mattering. Not done, and not scoped here.

Worth recording while it is in view: `RTE` is a *directed* mode —
`RoundingMode.to_direction` gives it `nearest=False`, against `RNE`'s `True` — yet
it is spelled with a nearest primitive. That works because for a value strictly
between two integers the even neighbour *is* the nearest even integer, so
`nearbyint(t * 0.5) * 2` lands on it; the `|t - e| == 1` guard covers the one
case where the two notions part, an exactly-representable odd integer, which must
not move. The `FE_TONEAREST` precondition therefore belongs to the spelling, not
to the mode. This path is bit-exact against the interpreter: `float_to_fixed`
turns the `fp16_rte` target of `test_lowered_roundtrip` into an
`MPBFixedContext` with `rm=RTE`, so the roundtrip covers it from both FP32 and
FP64 sources.

### `ANF` is not in this pipeline

`fpy2.transform.ANF` flattens every operand to a name. The cpp pipeline does not
run it: it gains no program, and naming a power stops `_emit_scale_by_pow2`,
which matches a *syntactic* `Pow` as an operand of a `Mul`, from emitting
`std::ldexp(x, n)`. Instead the emitter mints a name where it reads an operand
twice (`_bind_operand`; `EXPECTED_MINTS` in `test_corpus_profile.py` pins the
sites). Two alternatives stay rejected:

- **Resolving the power through its name** in the emitter
  (`defining_expr(scale)`) is *unsound*: `StorageInfer` gives two definitions of
  one source name a single C++ variable, so re-emitting the exponent at the
  product reads whatever a later branch put there. `k = n; p = 2 ** k; if c: k =
  m; return x * p` computed `x * 2**m`. Pinned by
  `test_the_exponent_is_not_re_read_at_the_product`.
- **Teaching `ANF` not to name a `Pow`** would let one backend's peephole
  restrict a backend-independent pass, and only for the shape that happened to
  have a test — `_fold_rounded_literal`, `_concrete_int_of` and
  `_range_counter_scalar` match syntax the same way.

The pass remains available as `fpy2.strategies.to_anf`.

### Unchecked subscripts are not a bug

An out-of-range subscript is undefined in FPy. `_visit_list_ref`,
`_visit_list_slice` and `_visit_indexed_assign` emit raw `xs[i]`, and that is the
intended lowering. The interpreter raises on `xs[10]` over a shorter list, but
that is an artifact of how it is written, not a promise the language makes.

Recorded because the shape invites the opposite conclusion: the emitted code
looks like it disagrees with the interpreter, so it reads as violating the
criterion above. It does not — that applies where FPy's semantics are *defined*.
Do not add a checked-subscript helper on this reasoning.

Were bounds checking ever wanted, it would be a debug-build feature like the
rounding assertions, and it would want the array-size work first: the checks
worth keeping are the ones `array-size-symbolic.md`'s size equalities cannot
discharge statically.

### `std::abs` has no answer at a signed type's minimum

`abs` of a two's-complement minimum is one past the format's positive bound, so
`std::abs(INT32_MIN)` is undefined and `std::abs(INT64_MIN)` with it. The
operand's own widening handles the narrow rungs — `AbstractFormat.__abs__` takes
the larger *magnitude*, so `abs` of an `int32_t` is bounded by `2**31`, no
signature under `SINT32` is an identity, and the emitted call is
`std::abs(static_cast<int64_t>(a))`.

`INTEGER` is where it still bites: the row `std::abs: (int64_t) -> INTEGER` is
an identity under an unbounded context for every operand, so it is always taken,
and there is no wider integer to widen into. `std::fabs(static_cast<double>(a))`
is exact at `INT64_MIN` — a power of two — and lossy everywhere past `2**53`, so
it is not the answer either. The row is unsound at exactly one value, and
`unsafe_cast_int` does not gate it; the same shape applies to every `INTEGER`
row, whose `int64_t` storage can overflow where the context cannot.

### Casts: the third question

A value is converted at many kinds of place — a return, a slot store, a
container field, an operand rebind, a loop target, a callee argument — and the
functions deciding what to emit at one do not all agree:

| path | used at | scalar | list element type | boxing |
|---|---|---|---|---|
`_emit_at` / `_convert_storage` | places | cast, never refuses | rebuild if unboxed, refuse if boxed | unboxed→boxed free; reverse refused |
`_maybe_cast` | implicit casts | **refuses if lossy** | — | — |
`_adapt_result` | callee results | — | refuse on mismatch | refuse if boxed; unboxed→boxed via `make_shared` |
`_adapt_arg` | call arguments | — | refuse on mismatch | **boxed→unboxed via deref**; reverse refused |

That reads as a pile of special cases. It is one model with **three questions**:

| # | question | asked by |
|---|---|---|
| 1 | what type does the **place** hold? | `StorageInfer`, `choose_storage` |
| 2 | what type does the **expression** have? | `format_info.by_expr`, `_storage_for_expr` |
| 3 | does every **value** fit? | `_value_fits` |

The first two are the storage/format distinction stated at the top. The third is
what soundness turns on: `scalar_fits_in` asks whether the types nest,
`bound_fits_in_scalar` asks whether the values do, and the two disagree by
design. `round_SINT64(x: FP32)` is the standing example — storage `int64_t`,
expression type `int64_t`, value 24 significand bits, which a `float` holds
exactly. `scalar_fits_in(S64, F32)` is `False` and the conversion is exact.
A guard that asks the first where it means the third is a defect.

Both guards that *refuse* — `_require_no_narrowing` and `_maybe_cast` — route
through `_value_fits`, which `test_internal_invariants.py` pins. `_emit_deduced`
asks only whether to spell a cast and never refuses, so it needs no test.

`_convert_storage` is the one that cannot ask: its `at` is the container the
field or element is taken from, so the bound in hand is a `ListFormat` where the
question is about an `int8_t`. It does see narrowing scalars — `_rebuild_list`
sends it a list element, and the tuple-field recursion sends `int64_t → uint8_t`.
Both are exact today, but only because the storage and format lattices agree on
those programs, and nothing there checks that they do: `example_set` at
`list[SINT8]` emits `static_cast<int8_t>(x[i])` out of an `int16_t`, exact
because `x`'s `int16_t` is `uint8 ⊔ int8` in the *storage* lattice while the
return element came from the *format* lattice, where `{0,1} ∪ SINT8 = int8`.
Peeling the container's bound to the depth being converted at is what would let
it ask. Until then the invariant is "two analyses agree here", not "this cannot
narrow".

The wider fix — one predicate per *place kind*: return, argument, slot store,
container field, operand rebind, callee result — stays deferred: it touches the
most delicate part of the emitter. Worth doing when something next changes
representation handling. Out of scope with it:

- The remaining unchecked place kinds. Several are exact by construction
  (`_call_arg`'s literal spelling, `range` bounds) and the rest are unreachable
  while `Specialize` keys a callee on its call-site types.
- The unspelled implicit narrowings. `_emit_at`'s scalar early return and
  `_require_bridgeable`'s scalar pass-through both emit nothing where the rule
  says every conversion is an explicit `static_cast`. All are exact in value
  today. The loop target (`_foreach_decl`) is the interesting one — there is
  nowhere to put a cast, and `for (int8_t x : xs)` over a `std::vector<double>`
  is two storages for one datum with none spelled.
- `_narrow_result`'s unguarded float-to-integer conversions. Dead today — the
  operands come from integer storage — but `ValueClassInfer` claims NaN is
  possible for a value whose storage is `uint8_t`, so the class analysis and the
  storage ladder already disagree in the direction that would make these
  undefined.

### Forbidding `fesetround`

*Done, behind `CppCompiler(enable_fenv=False)`.* Changing the hardware rounding
mode is a known performance cliff, so a caller may rule it out.

It is not a change to how anything is emitted. It narrows `target.fp_rms` to
`RNE` — the mode the process already runs in, which is the only one an operation
can be under if nothing ever sets one — and every consequence follows from
there: the op table loses those signatures, `is_native_ctx` stops claiming those
contexts, and `unfold_round` therefore sees them as sites. So the flag's own
refusals are ones `unfold` already removes, and `enable_fenv=False` with
`unfold=ROUNDINGS` compiles the same *roundings* with the mode stated as
arithmetic instead. `<cfenv>` is dropped from the headers, which is what a
reader checks the promise against.

Float-to-integer roundings are untouched, and deliberately so: `std::trunc` /
`floor` / `ceil` / `round` do not consult the rounding direction, and
`std::nearbyint` is `RNE` here for exactly the reason the flag exists — nothing
changes the mode, so `_entry_rm` answers `RNE` unconditionally and
`_require_tonearest` is satisfied by construction.

**Arithmetic under a *directed* mode recovers only toward or away from zero.**
`SplitRound` will not compose a nearest intermediate with a directed target, but
Figure 8 composes RTZ and RAZ over a round-to-odd one, which `DOUBLE_ROUND`
offers (see "Round-to-odd at native precision" below).  RTP and RTN have no such
rule: `with FP32(rm=RTP): a / b` stays a refusal.

### Recovering from an unsupported rounding instead of refusing

*Done, behind `CppCompiler(unfold=UnfoldMode....)`* — `ROUNDINGS` for
the second row alone, `DOUBLE_ROUND` for both. Every refusal in this area
names the operator that fixes it; the flag runs them instead. Detection is
`fpy2/backend/unfold_round.py`, which asks this backend's answers
(`fpy2/backend/cpp/unfold_round.py`, from `is_native_ctx`) on the specialized
AST — before the analyses the emitter needs, and before the format inference
the rewrite exists to make succeed. Two rows:

| unsupported | recovery |
|---|---|
| *arithmetic* under a non-native context | `SplitRound` through a native intermediate: compute wide, re-round to the target |
| the rounding that leaves, and any other | `UnfoldSpecial → UnfoldOverflow → FloatToFixed → RescaleFixed` |

The first row is a deliberate double rounding, safe for a specific reason:
`SplitRound` is gated on the correct-double-rounding rules, so it applies only
where the two roundings compose to what the single one gave, and declines
otherwise. That is the difference between this and computing wide and
truncating.

**What it buys is coverage, not a smaller backend.** `_emit_integral_round`,
`_emit_integral_value` and `_bound_test` all still fire after the sequence — the
libm call and the bound assertion are the emitter's work either way. The gain is
that programs which refused now compile, bit-exactly:
`test_lowered_roundtrip` drives all fourteen targets through the flag, and
`TestArithRoundtrip` covers `sqrt`, `/` and `+` under three of them.

It never costs a diagnosis: where the rewrite leaves a program that still
fails, it fails further along than the original would have, so
`compile_module` asks the unrewritten one and reports that — unless the
unrewritten one's only complaint is the refusal this flag answers
(`CppEmitError.unfold_answers`), which would advise the mode already in
effect.

**Round-to-odd at native precision.** Arithmetic under an FP32 or FP64
round-to-odd context (`+`, `-`, `*`, `/`, `sqrt`, `fma`) is emitted inline from
nearest-even operations, as mpfx's error-free transformations
(`fpy2/backend/cpp/rto.py`): the nearest-even result, its exact error, and a
final step on the bits.  It is emitted only where `eft_ok`
(`fpy2/analysis/format_infer/eft.py`) admits the operands' formats -- the
hypotheses of mpfx-lean's `Mpfx/Eft.lean` -- and otherwise refused; a
round-to-odd block sets the hardware to nearest-even.  The code assumes IEEE
nearest-even arithmetic in `float` and `double`: no `-ffast-math`, no
`-ffp-contract=fast`, no flush-to-zero.

`DOUBLE_ROUND` offers FP32 and FP64 round-to-odd as intermediates after the
nearest ones, where the emitter would admit the operation; `SplitRound` accepts
the bounded intermediate by a bound on the result's magnitude (`_magnitude`).
So `div` and `sqrt` under an RTZ, RAZ or saturating target compile.  Still
refused: operations with no error-free transformation (`exp` anywhere), and
`MPFloatContext(pmax=13, rm=RTO)` from `derive_intermediate`, which is not
native.

What is left:

- **What `DOUBLE_ROUND` costs** is unmeasured: `FloatToFixed` states a
  value-class branch per site, and the corpus does not exercise it, the flag
  being off there.
- **A user-written fixed-point target never benefits.** The row is reachable
  only from inside the flow, where `FloatToFixed` produces a bounded context at
  a known position over an operand `UnfoldSpecial` has classified. A
  hand-written one fails for two reasons outside this work: `UnfoldOverflow`
  states no rule for `WRAP` or for an unbounded format, and `RescaleFixed`'s
  shift lands under a context the storage ladder has no entry for — the same gap
  that makes `MPFixedContext(-1)` refuse with no site at all.
- **Arithmetic needs its operands in the target format.** The per-operation
  rules hold for operands the target represents, so `x + y` under `FP16` wants
  `FP16` arguments; a program holding `FP32` values and rounding to `FP16` per
  operation is the natural shape and reaches no rule. What it needs is a rule
  quantified over the operand format.
- **A transcendental has no rule at all.** `exp` keeps its refusal under a
  nearest target; the only remaining route is exactness, which needs a
  correctly-rounded implementation to compare against.

### A narrower value meeting a wider place

Where several values reach one place — a `return`, a ternary arm, a list's
elements, a tuple's field — that place admits one C++ type, while `format_infer`
bounds each expression by *its own* values. Reconciling the two is a **storage**
question, so it lives in `emitter._emit_at`: it builds a *constructor* at the
place's type and converts anything else (`_convert_storage`).

> Do not push this into `format_infer` by overwriting each contributor's
> `by_expr` entry with the join. Sound, strictly less precise, and it makes a
> backend-independent analysis answer a C++ question: `[1.5, 2.5]`
> and `[3.0]` both came out bounded by `{3/2, 5/2, 3}`, so `round_elim`,
> `const_fold`, error analysis and the FPCore backend all paid for a decision
> only this backend cares about.

**What cannot be converted.** A *shared* list cannot be rebuilt: converting
allocates, a new allocation is a different object, and sharing exists precisely
so FPy's aliasing survives. `_convert_storage` refuses and `_refuse_unsharing`
writes the message. Unboxed → boxed is fine and is done — a value has no aliases
to lose. A callee's result is the same refusal from the other side: its
representation is fixed by the callee's own body.

The refusal has to be ours rather than the C++ compiler's, because reference-bound
names are spelled `const auto&` — *nothing in the emitted text states the element
type*, so only C++ would object, and only sometimes.
`test_a_shared_narrower_list_is_refused` pins the shapes.

Four `[32_64]` matrix instantiations refuse today:
`_gen_return_param_or_literal`, `_gen_ternary_param`, `_gen_list_into_tuple`,
`_gen_comprehension_of_rows`. The discriminator is not fresh-vs-shared — a fresh
narrower local compiles, because storage assignment unifies it with the return
type. It is whether the narrower value's storage is fixed by something outside
the function: a parameter's ABI, a callee's return, or a reference binding.

**The workaround is real and pinned.** Widening at the *call site* is enough:
`Specialize` then instantiates the callee at the wider argument format
(`test_widening_the_call_site_is_a_real_workaround`).

Three things considered and not done:

- **Raise the definition instead of converting at the place.** It gains only
  "return an FP32 list parameter or an FP64 literal list", and it has to skip
  exactly the values with no storage of their own to raise; getting that set
  wrong is a *silent* miscompile for the `const auto&` reason above. Raising a
  *parameter* also changes the ABI, which is fine for an entry point and wrong
  for a function compiled code calls.
- **Closing the callee-result case properly** is harder than propagating a floor
  across the call edge: a callee's return format is a *function* of its parameter
  formats, so a caller can only ask for parameter formats that *produce* a wider
  return. That is inverting the callee's body, and for many callees no answer
  exists — one returning `[1.5]` cannot be widened by any argument.
- **A language answer.** A returned list's element format is arguably part of
  what the function *is*; a signature claiming `-> list[fp.Real]` at FP64 while
  returning an FP32 parameter could be rejected by `TypeInfer` rather than by
  storage selection.

### What stays boxed

A list is a plain `std::vector<T>` wherever `fpy2.analysis.alias` proves nothing
can observe the difference, and keeps the `std::shared_ptr<std::vector<T>>` handle otherwise. **Every
signature list level in the corpus comes out unboxed**, so both shapes below
are ones the corpus does not contain — which is why they are written down.
`test_corpus_profile.py` pins the count (`EXPECTED_LEVELS`, `EXPECTED_BOXED`)
*and* the corpus size (`EXPECTED_COMPILED`): an empty result only means
something while the corpus is that large.

**A list a local name and a container both hold.** *Settled.* A name read
exactly once, by the construction that takes its value, hands the value over
rather than holding it alongside: `AliasAnalysis.consumed_defs`, discounted by
`referrers_after_moves`. Both disjuncts of the boxing decision take the
discount, and `_shares_storage` needs it on both halves of
`slots = referrers - len(by_name)` or `slots` absorbs the name back.

The unit is the *object*, not one definition. A list a loop fills reaches its
consumer through a phi over the allocation and the stores, all one runtime
object per `same_object_defs`, so the whole class is recorded — a write-through
is a use of the name but not a second *read*, and `referrers_after_moves` drops
a name only when every definition of it is consumed.

The discount asserts a *transfer*, so `_emit_deduced` emits `std::move` under
the same condition. C++ will not: implicit move covers `return xs;`, not `xs`
inside the returned expression. Whether it matters depends on the
representation — for `std::vector` it is O(1) against an O(n) copy; for
`std::array<T, K>` it is element-wise and the gain is only the lost allocation.

Soundness needs the construction to provably run once for that value, and a
sibling-statement check alone does not give that. Three guards: the use must not
re-execute (a `while` condition is an expression, so it repeats *within* a
block), its definition must be a sibling statement, and the value must not leave
through a phi *outside* its own object — a phi is not a use site, so sole-use
says nothing about the read after a merge that carries the value elsewhere.
`std::array` hides all three, since moving from one leaves it readable, so every
runtime test uses an unsized list whose `vector` move empties the source.

**A projection whose slot is replaced.** *Deliberate.* `row = xss[i]` binds a
reference, which is what lets `for a, b in zip(...)` over nested lists unbox at
all. A C++ reference follows the *slot* while FPy keeps referring to the list that
was in it, so any `xss[i] = <list>` anywhere in the function rules it out.
Function-wide by choice: nothing else in the analysis is flow-sensitive.

**A materialized `range` is copied into the name bound to it.** *Open.*
`std::vector<int64_t> t = _tmp1;` — from `[... for ... in range(len(xs))]`,
which `ZipElim` produces. `CompToLoop._inlinable` keeps a `range` out of a name
so it stays a counted loop, but only where its operands are atoms, and
`len(xs)` is not one. It is pure, though — no fill changes a length — so the
gate is stricter than the property it tests for; accepting a `Len` / `Size` /
`Dim` of an atom fuses these.

**Not planned:** interprocedural precision beyond retention — a caller-driven
representation choice with the callee specialized per argument representation. It
needs one body per representation vector and nothing has measured a gain that
justifies it. If ever wanted, the representation must join the specialization key
rather than be patched on after, since storage is decided per spec.  One case
does, through the key: a caller's value classes clear the NaN and infinities
from a callee parameter's format (`_without_specials` in `Specialize`).

### Aliasing: what still refuses

`format_infer` consumes `Alias` and replays a region's inserts against every bound
written through it, so a store through one name widens all of them. Two shapes
still refuse:

- **A callee's list parameter.** Widening it moves the signature out from under
  the call site. The call-site workaround above does not apply, because here the
  argument is the *narrower* one.
- **A list aliased through a tuple**, in the backend. `_gen_list_into_tuple` gets
  a sound bound, but the emitter computes a stale element type for the tuple
  field and wants a `float` somewhere.

Two imprecisions, neither unsound: flow-sensitivity comes from an *exclusion*
(the two defs `reaching_defs` already refreshes are skipped) rather than by
construction — the alternative is for `IndexedAssign` to refresh a def for every
may-alias, which would benefit every analysis. And `Alias` runs without escape
summaries, so a callee that provably does not retain its argument still forces a
widening at the caller.

### Whether integer narrowing earns its keep

The backend narrows a `RealType` value to an integer type when its bound says
every value is a small integer — `acc = 0.0` becomes `uint8_t`. An integer holds
neither a signed zero nor a NaN, so the narrowing is gated on the bound
excluding both, in the analysis rather than here.

What remains is a question of size, not correctness: some of the corpus's list
element types are value-narrowed reals, plus scalars like
`uint8_t acc` inside FP64 functions. Dropping it would trade smaller objects for
emitted code that says `double` wherever FPy says real. *Integer*-typed FPy
values keep integer storage regardless; `range(...)` needs an integer list and
must stay one.

### Casts pile up where every node picks its own type

A guarded `fp.logb(x) - 10` emits

```cpp
int8_t exp = static_cast<int8_t>((static_cast<int16_t>(static_cast<int8_t>(std::ilogb(x))) - static_cast<int16_t>(10)));
```

where `static_cast<int8_t>(std::ilogb(x) - 10)` is meant. `_try_widen` already
picks the narrowest qualifying signature (`int16_t`); what is missing is
folding a narrow-then-widen pair. Each node converts its result to its own
storage and its parent converts it back. Cast minimization is a separate pass
from type selection.

### The `signbit` tie a sign-aware zero would drop

`_emit_ieee_min_max` keeps the `a == b && signbit(a)` term wherever both
operands can be zero. `ValueClass.ZERO` does not carry the sign, so a value like
`fp.logb`'s, which is only ever `+0`, cannot say so. Splitting it the way `INF`
is split into `POS_INF` / `NEG_INF` would drop the term.

### A tuple definition carries no class

`ValueClassAnalysis.bound_of` gives a `ListClass` for a list and a `ValueClass`
for a scalar. `t = (a, b)` gets neither, so only a tuple built at a `return`
narrows per field. No case wants it yet.

### When `ReduceFusion` pays, and when it costs

`ReduceFusion` replaces `any`/`all` over a comprehension with a running
accumulator, skipping the intermediate `list[bool]`. Whether that is a win
turns on the list's *representation*: fusing is much faster where the list
would be a `std::vector<bool>` (bit-packed) and slower where it would be a
`std::array<bool, K>`.

**So the pass runs only where the length is not proven.** It runs after
`Specialize`, which proves the lengths, and with `arrays` on (proven lengths as
`std::array`) it skips a comprehension of proven length. Fusing also hides a
guard's refinement from format inference: `if any([fp.isnan(s) for s in xs]):
return ...` refines `xs` past it, the fused `acc = acc or b` loop does not, so a
callee can be specialized on a NaN-capable argument where the length is
unproven.

Spelling a vector's `bool` element `uint8_t` would remove the cliff and make
materializing win everywhere — declined, since it would make one FPy type spell
its element two ways depending on representation.

**The other reductions do not want fusing.** `Sum` / `AMin` / `AMax` allocate
too, but their element is a float, so the unsized form is a plain
`std::vector<float>` with no bit-packing to pay for, and `sum` is already at the
latency of a serial add chain that fusing does not shorten. A fused `AMax` can
be slower: its accumulator must survive an opaque call such as `logbf` and so
spills every iteration.

### Narrowing inside `std::accumulate`, so `Sum` can fuse

`ReduceFusion` fuses `any` / `all` over a comprehension into one loop, skipping
the intermediate vector. `Sum` / `AMin` / `AMax` pay the same allocation cost but
are not fused, because the fused shape needs an implicit narrowing inside
`std::accumulate` that `_maybe_cast` rejects at an ordinary assignment. Today
`sum([x * x for x in xs])` still materializes:

```cpp
std::vector<double> _tmp1 = std::vector<double>(0);
for (double x : xs) { _tmp1.push_back((x * x)); }
return std::accumulate(_tmp1.begin(), _tmp1.end(), static_cast<double>(0));
```

The emitter side is the blocker; see `fpy2/transform/reduce_fusion.py`'s module
docstring for the transform side.

### A slot store's refusal is untested

`_emit_at(..., cannot_convert=True)` refuses a value whose own storage cannot
reach the slot's. No test exercises the refusal: `format_infer`'s alias replay
widens a slot's element to take the store before the check runs, so a
candidate witness compiles instead.

Not evidence the check is wrong — evidence the storages agree by the time
anything asks. A witness needs a slot whose element storage is fixed by
something outside the store: a parameter's ABI, or a callee's return.

### No integer remainder compiles

Neither spelling of a remainder survives codegen under an integer context, so a
program that computes one cannot be compiled at all:

```
n % f        -> no signatures for op: Mod
fp.fmod(n,f) -> no matching signature for Fmod under MPFixedContext(...): ['int64_t', 'int64_t']
```

`_make_binary_table` builds `Add` / `Sub` / `Mul` / `Div` as operators, which
get integer *and* float signatures, and everything in `_BINARY_CMATH` — `Fmod`
among them — through `_fp_binary`, which is floating-point only.  `Mod` has no
entry at all.  The only spelling that compiles today is `n - (n / f) * f`,
which is correct but obscure and leans on `/` truncating.

**This is reachable from a transform, not just from hand-written source.**
`SplitLoop`'s dynamic path emits a remainder under `fp.INTEGER` for both `PEEL`
and `STRICT` — `Fmod`, or `Mod` with `use_fmod=False` — so such a split over a
list whose length is not statically known does not compile.  The static path
computes the remainder in Python, and `MASK` needs none, so it only bites when
the length is unknown — which is the case a real kernel has.

Two fixes, independent:

- **`Fmod` for integers** — a signature emitting `%`, correct because both
  truncate.  Small, and it is what unblocks `SplitLoop`.
- **`Mod`** — floored, so C++'s `%` is wrong on negatives; it needs a runtime
  helper (`((p % q) + q) % q`) mapped as a `CALL`.  An optimization is
  available where both operands are provably non-negative, but nothing proves
  that today: `ValueClass` does not track sign (`FINITE` is "either sign"), and
  `FormatInfer` discards it — `Len` with an unknown size returns
  `_INTEGER_FORMAT`, so even `len(xs)` comes back `neg_bound=-inf`.  Giving
  `Len` a non-negative bound would be one rule and would cover the loop
  transforms, at the cost of re-measuring everything that consumes those
  bounds.

## Comprehension lowering: in the pipeline

`StatementForm` (`fpy2/transform/statement_form.py`) runs `Hoistable`, the
derived-iterable unfolds and `CompToLoop` to a fixpoint, so no comprehension,
`zip` or `enumerate` reaches the emitter: each of `_visit_list_comp`, the `Zip`
case and the `Enumerate` case is a tripwire that names a backend bug. Its
docstring says why the fixpoint is needed and why it terminates.

## Native lowering

`CppCompiler(unfold=...)` rewrites a rounding the op table cannot spell into
integer arithmetic that compiles to plain C++ with no support library — see
*Recovering from an unsupported rounding instead of refusing*. The sequence is
`_LADDER` in `fpy2/backend/unfold_round.py`, after `Specialize`:

```
unfold_special    NaN / infinity / zero -> branches on the operand
unfold_overflow   IEEEContext      -> MPSFloatContext + bound checks
float_to_fixed    unbounded float  -> MPFixedContext at a position from logb
rescale_fixed     MPFixedContext   -> position zero, integer values
```

`unfold_special` goes first: it states the specials once, outside, so
`float_to_fixed` emits no ladder of its own (value classes read the branches)
and `logb` is computed once. `unfold_overflow` precedes `float_to_fixed`, so the
latter sees an unbounded format and does the position axis alone.
`unfold_neg_zero` is not in the sequence: the zero branch has already said what
each zero rounds to. Each operator finds its sites by *active context*, so a
rounding under a `with` and one under the function's annotation are the same to
it. `test_lowered_roundtrip.py` checks the sequence bit-exact against the
interpreter from `FP32` and `FP64` sources across fourteen targets.

The ideas it rests on:

- **Integer rounding needs no integer type.** `std::trunc` and friends are
  `double -> double`, so the rounding stays in a float type: it keeps the
  signed zero, needs no integer wide enough for the value, and covers all eight
  FPy modes — five as one libm call, `RAZ` / `RTO` / `RTE` composed.
- **A context's unrepresentable values compile to assertions**, derived from
  the context's flags and from the operand's value class
  (`fpy2/analysis/value_class.py`), so neither a format admitting NaN nor an
  operand a branch already ruled out gets a guard.
- **A width comes from a branch, not only from a format.** The scale-in
  `(2 ** -exp) * x` is bounded only because `|x| < infval` (the bound check)
  and `logb(x) >= emin` (the subnormal branch) refine it —
  `FormatInfer._refined`.
- **A scale is `ldexp`, not `pow`**: `std::pow(2, n)` is not required to be
  exact (`_emit_scale_by_pow2`).

Open:

- **Gap 1: cosmetics.** Redundant casts on integer literals, e.g.
  `static_cast<double>(16777216) * static_cast<double>(x)`.
- **Gap 2: a parameterized recipe** — one entry point taking a function, a
  location and a target descriptor, for a caller lowering by hand. Tracked as
  item 7 of [scheduling-language.md](scheduling-language.md).
- **Where should the integer width come from?** The bound check keeps the
  operand below `infval`, so the rescaled integer fits `pmax + 1` bits; the
  transform *asserts* this rather than the analysis deriving it.
- **Is the scaled form the right final shape?** It costs two scalings per
  rounding. Reinterpreting the float's bits and shifting the significand, as a
  hand-written soft-float does, would remove `ldexp`, `logb` and the float
  round-trip entirely.

## Out of scope

- Linking an external multi-precision library.
- Emitting exact arithmetic where format inference reports `REAL_FORMAT`; those
  programs are rejected with an error naming the symbolic expression.
- `with FP64 as ctx:` — binding the active context to a name.

