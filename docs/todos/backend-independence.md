# Roadmap: a backend-independent lowering pipeline

## Goal

Move decisions out of `emitter.py` into passes and analyses, so that each one
becomes something a consumer other than this emitter can see, test and reuse.
`round_elim`, the FPCore backend and the scheduling language all lose the work
otherwise, and the C++ backend pays for it in the most delicate code it has.

*Backend-independent* means expressible without target knowledge, not run by
every backend: hoistable form is a normalization FPCore would decline.

Judge a candidate by what it buys, in this order:

1. **Whole classes of reasoning removed.** In hoistable form every expression
   sits where a statement may be inserted above it, so "where does the temporary
   go" bugs are unreachable rather than fixed.
2. **Decisions testable without a C++ string.** `StorageInfer` runs against a
   synthetic domain; the region facts are asserted on the graph directly.
3. **Reuse by a second backend** — contingent on one existing. Do not let it
   justify work on its own.

Not a line-count goal: moving a decision into a pass rarely shrinks the
emitter, which still consults the result.

### The rule the boundary follows

Every derived form in [expansion](../source/dev/expansion.rst) and
[builtins](../source/dev/builtins.rst) admits two rewrites:

- the **unfold** — the definition read left to right. Total, unconditional,
  target-independent, and it *deletes* the emitter's case for that form.
- the **fuse** — a rewrite recognizing a shape the unfold would pessimize, and
  producing something better. May decline; declining costs speed, never
  compilability.

Fuse first (each matches surface syntax, so it must precede anything that
rewrites that syntax), then unfold what the fuses left, then the emitter sees
core forms only. Comprehensions, `zip` and `enumerate` already work this way
(`EnumerateElim` / `ZipElim`, then `StatementForm`). The emitter is still the
total fallback for the rest: `_emit_sum`, `_emit_any_all`, `_emit_amin_amax`,
`_emit_min_max`, `_visit_list_slice`.

**What legitimately stays in the emitter is what FPy has no syntax for.**
`2 ** n * x` cannot be strength-reduced at FPy level because FPy has no `ldexp`
(`_emit_scale_by_pow2` matches a syntactic `2 ** n`); `for i in range(a, b)`
cannot be fused at FPy level because FPy has no counted loop that is not a list.

| emitter group | FPy-level target |
|---|---|
| reductions — `sum`, `any`/`all`, `amin`/`amax` | the derived fold |
| `min` / `max` | derived `maximum` / `minimum` |
| slice | `[xs[i] for i in range(a, b)]` |
| chained comparison | `t1 = a; t2 = b; (t1 < t2) and (t2 <= c)` |
| `range` | **none** for the iterated position |
| pow2 peephole | **none** — FPy has no `ldexp` |

### Precision is the acceptance test for an unfold

An unfold that deletes an emitter case and costs an analysis its precision has
not moved work into the pipeline; it has moved it into `REAL_FORMAT`, which has
no storage and so is a refusal. So every unfold owes a precision argument. The
pattern: lowering a *pure* `and`/`or` chain cost `ValueClassInfer._implied` the
`And` it read to drop a runtime guard, and the fix was to teach the analysis
the lowered ladder rather than to weaken the gate.

Both analyses that decide storage read surface nodes directly. `FormatInfer`
special-cases `Sum` (`n − 1` exact pairwise adds through `AbstractFormat`),
`Min` / `Max` / `AMin` / `AMax` (the join of the operand formats, with no
widening to the active scope), and every integer-producing op. `ArraySizeInfer`
has `ListComp`, `Range` and `ListSlice` cases. Most survive the unfold, because
the lowered form recomputes the same join:

| unfold | what the analysis loses |
|---|---|
| slice → comprehension | nothing — both give `ListFormat(elt)` |
| `min` / `max` → the derived branches | nothing *if* the phi over the arms joins the same operands; the arms are `e1` and `e2` themselves, so it should |
| `sum` → an accumulator loop | nothing **while the length stays statically known** — a `for` over a proven length is driven exactly that many times, the same simulation the `Sum` rule performs |

**The risk is concentrated in `ArraySizeAnalysis`.** `FormatInfer` falls back to
a fixpoint with widen-mode joins — and so to `REAL_FORMAT` — for exactly the
loops whose length it cannot prove, so "nothing" above means "nothing, while
the length survives the rewrite". A lost length also changes a signature
(`std::array` becomes `std::vector`), not just a loop.

So the acceptance test for each unfold is not the emitted C++: it is that
`ArraySizeInfer` proves the same lengths after the rewrite as before, and that no
function's `fn_fmt` moves to `REAL_FORMAT`. The corpus alone cannot show either;
the test needs a witness set whose lengths come from *proven-length parameters*,
one per size shape the unfolds construct. The remaining precision gap in
`ArraySizeInfer` is [array-size-symbolic.md](array-size-symbolic.md), which this
makes a prerequisite.

## Rules the existing passes rely on

### Hoistable form

`fpy2/transform/hoistable.py`. Every expression sits where a statement may be
inserted above it: a temporary goes in a slot executed *exactly as often, and
under exactly the same condition, as the expression it names*. The cpp pipeline
runs it inside `StatementForm` (see *Pipeline* in
[backend-cpp.md](backend-cpp.md)). `fpy2/transform/anf.py`, which flattens every
operand to a name on top of it, is available as `fpy2.strategies.to_anf` and is
not in the cpp pipeline.

- **Lower on a syntactic gate.** Every lowering fires when an operand is not an
  atom — never on a prediction of what an emitter wants, which would leave the
  pass unable to state its own postcondition.
- **A normalization turns every downstream syntactic match into a def-use walk.**
  `DefineUseAnalysis.defining_expr` is that walk (`ValueClassInfer._implied`,
  `ArraySizeInfer._const_int` / `_len_size` / `_affine`). Its result belongs to
  the *assignment*: read it, but do not re-emit it or compare it structurally
  against a node from elsewhere.
- **Naming materializes.** A pass that deletes or folds after one that names
  leaves the name behind (`RoundElim` collapsing `fp.round(0.0)` to a literal
  leaves a `uint8_t` binding), which is why `Simplify` runs last.

### Storage inference

`fpy2/analysis/storage_infer.py`; its module docstring is the contract. **The
join is n-ary and must never be folded**: containment over the domain is not a
join-semilattice, so a binary `join(a, b)` folded over a class is both less
precise and less total than one search over the whole class.

Two deliberate imprecisions, both future work:

- **The class join stays monotone.** A partly-bottom bound still contributes the
  domain's first member at its empty slots, because the join is over storages
  rather than bounds. Joining bounds first and choosing storage once is strictly
  more precise, and changes emitted output.
- **Widening stays minimal containment**, right for a scalar (a rung too narrow
  costs one upcast) and wrong for a list element (`std::vector<float>` and
  `std::vector<double>` are unrelated types, so converting costs a rebuilt
  list, `_rebuild_list`). Fixing it needs a policy per structural position.

### `zip` owes an assert

`UnfoldZip` emits `assert len(ys) == len(xs)` for each iterable past the first.
Unequal lengths are undefined, so it is a claim, not a check — and it is what
carries `zip`'s strictness: `ArraySizeInfer` reads an assert as an equality, so
a proven length on one iterable still reaches the others (and the ABI).
`enumerate` needs no carrier. The fuses (`ZipElim` / `EnumerateElim`) run first,
since the unfold destroys their pattern. The analyses keep their `Zip` /
`Enumerate` cases: the unfolds are optional operators outside the cpp pipeline.

## Open

### A total unfold for every surface form

**Unfold the rest**, each straight from the definitions, each placed after its
fuse and gated on [the precision test](#precision-is-the-acceptance-test-for-an-unfold):
slice, the chained comparison, `sum` / `any` / `all` / `amin` / `amax`, and
`min` / `max`. Three pay for more than the deletion:

- the **chained comparison** is a position `Hoistable` leaves sealed, so a
  comprehension, `zip` or `enumerate` in its tail is refused
  (`_check_comparison_tails` in `compiler.py`). Unfolding it makes hoistable
  form total over everything but an `assert` message, which is never evaluated.
- **`min` / `max`** lowered to the derived definition puts the NaN and
  signed-zero branches where `ValueClassInfer` can discharge them per site, the
  way `unfold_special` already prunes a branch for a class its operand cannot
  hold. `_emit_ieee_min_max` open-codes all of them unconditionally.
- **`sum`** dissolves *Narrowing inside `std::accumulate`, so `Sum` can fuse* in
  [backend-cpp.md](backend-cpp.md): an FPy-level accumulator is an ordinary
  variable `StorageInfer` gives a class like any other. Unfold it only where the
  length is proven, or `FormatInfer` widens the accumulator instead of
  simulating the adds.

Moving these to FPy level also removes the `_bind_operand` mints in
`_emit_ieee_min_max`, `_emit_sum` and `_visit_list_slice`, since a loop names
its own temporaries.

Two smaller gaps the unfolds make conspicuous:

- **No CSE.** A lowered comprehension reads `len(t)` twice (allocation and
  loop bound).
- **`CompToLoop._inlinable` materializes `range(len(xs))`.** It requires every
  operand of the `range` to be an atom, which a `Len` is not — so the range
  becomes a `std::vector<int64_t>` filled and then iterated, where `range(4)`
  stays a counted loop. Accepting a `Len` / `Size` / `Dim` of an atom — a pure
  read, and no fill changes a length — fixes it.

### `Hoistable` at the front

`Hoistable` runs *after* `Specialize`, so it normalizes each spec rather than
each source function, and every pass before it works without a statement slot.
Moving it to the front is the right shape — it lets `CompToLoop`, `RoundElim`
and the unfolds mint a temporary without reasoning about conditional
evaluation — but it turns "establishes the invariant" into "every later pass
preserves the invariant", which nothing states or checks.

Hoistable form is a fixpoint, so re-running it is idempotent: put it at the
front *and* keep it where it is, and the second run is a no-op wherever the
invariant survived. A difference between the two is a bug report about the pass
in between.

### A name holding a list is a second place

Any pass that names an aggregate turns `return ([n, n], 1.0)` into
`xs = [n, n]; return (xs, 1.0)`. A name read once by the construction that takes
it is a transfer, not a second place (`AliasAnalysis.consumed_defs`; see *What
stays boxed* in [backend-cpp.md](backend-cpp.md)). A name genuinely read more
than once is a second place by any reading. `UnboxMode.STRICT` turns it into a
refusal rather than a slower program, so it is what any future naming pass must
be measured against.

## Parked, with reasons

### Round and cast lowering

An FPy-level pass rewriting a position-zero fixed round into a libm-shaped op
plus an `AssertStmt` on the bound. The extractable content is the mode table
(five modes are one libm call, three composed) and the two-sided bound. Parked
because the lowering never fires on the corpus, so it is a maintenance win, not
a behaviour one.

It also has a prerequisite with no other consumer: `FormatInfer` bounds
`nearbyint`, `trunc`, `floor`, `ceil` and `roundint` at the active *scope's*
format — `_visit_unaryop` has an exactness rule for `Abs`, `Neg`, `Logb` and
`Exp2` and none for these — so under `REAL` the result is `REAL_FORMAT` and has
no storage. No transformation constructs those nodes today.

### Conversion insertion

Little to insert. Scalar casts come from op dispatch, where C++ converts at
the point of use and no slot is needed, and `_emit_at`'s construct-at-want path
picks a constructor's type argument, not a node a pass could hoist out. What
remains is `_convert_storage`'s list rebuild and its refusal.

### `_shares_storage` and the unbox traversals

Generic in shape but calibrated to this emitter: `_shares_storage` counts only
names that get their own storage, and that set is `binds_by_reference`.
Extracting it takes the binding rule as a parameter with one implementation.
Likewise `_regions` / `_at_depth` / `_fields` / `_stamp` in `unbox.py`: what is
backend-specific is only the type read and the type built, so splitting means a
higher-order traversal with one consumer.

## Staying in the backend

- `types.py`, `ops.py`, `target.py` — what C++ can spell, and how.
- Declaration and binding shape, list and array spelling, control-flow printing.
- `fenv` boundaries. Generic in principle — any target with a global
  rounding-mode register — but there is one such target.
- The representation alphabet in `unbox.py` — handle, value, fixed array — and
  the C++ questions asked of it.
- `UnboxMode` as a policy knob.
