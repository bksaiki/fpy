# Round-elimination transform: follow-ups

## Context

`fpy2/transform/round_elim.py` rewrites expressions whose implicit
rounding to the active context is provably an identity:

- **Arithmetic ops** (`Add` / `Sub` / `Mul` / `Abs` / `Neg`) whose
  unrounded format is contained in the scope's get hoisted into a
  `with fp.REAL:` preamble.  Each non-`Var` operand is first bound to a
  fresh `_tN` under the original context.
- **Explicit `Round` / `Cast` nodes** whose argument's bound is contained
  in the target context collapse to the argument — a node-level rewrite
  that fires anywhere, including positions where hoisting is not allowed.
  `RoundAt` and `RoundInt` are not handled.

The decision is `unrounded_format` followed by `round_is_identity`, both
in `fpy2/analysis/format_infer/analysis.py`, plus a check that the
unrounded format is *strictly* tighter than the scope's.  The bounds are
branch-refined, so a comparison against a literal can make a rounding
eliminable inside the arm where it holds.

Hoists fire only on expressions in `Hoistability.strict`
(`fpy2/analysis/hoistability.py`) — those evaluated once, unconditionally,
whenever their statement runs.  Run `to_hoistable` (and `comp_to_loop` for
comprehensions) first to open ternary arms, `and`/`or` tails and `while`
conditions; the cpp pipeline does, via `StatementForm`.

The bind-everything scheme produces redundant copies (`_t = literal`,
per-op REAL blocks for nested eliminations), left to `ConstFold`,
`CopyPropagate` and `DeadCodeEliminate`.  Idempotence follows: a second
pass sees only `Var`-argument ops under REAL, none of which hoist.

## Open items

### Composing with `insert_round`

`_is_eliminable` hoists only where the unrounded format is strictly
tighter than the scope's: an unbounded scope (e.g. `fp.INTEGER`) makes
`round_is_identity` vacuously true while giving downstream consumers
nothing to narrow with, and the cpp backend's storage selection cannot
pick a type for a saturated format.  Those are cases `insert_round` may
produce, so applying the two to a fixpoint is not obviously terminating.

### Extend to `Sum`

Widening the candidate set in general is item 3 of
[rounding-axes.md](rounding-axes.md); `Sum` and `Call` need more than a
`match` case in `unrounded_format`.

`Sum(xs)` rounds at each step of its fold.  `_sum_bound` in
`format_infer/analysis.py` already simulates the unrounded fold
(`n - 1` exact additions in `AbstractFormat`) and checks containment.
Expose it as a public helper (`exact_sum(elt_fmt, n)`) and handle `Sum`
in `unrounded_format` and `_is_eliminable`.  The hoist shape is the
binary-op one.

### Extend to `Call` to known FPy `Function`s

A call's return value is implicitly rounded to the caller's context.
When the callee is a known `Function` and format inference recorded its
sub-analysis (`FormatAnalysis.by_call[call_node]`), the return format is
available; if it fits the caller's scope, the round on the call is the
identity — hoist the call into REAL.  Only the *return* round is
eliminated, not the callee's interior rounds.

### Hoist out of a comprehension's first iterable

A list comp's first iterable is evaluated once, in the enclosing scope,
so it is strict; later iterables may reference earlier targets and are
not.  `Hoistability`'s `_visit_list_comp` seals all of them.  Unsealing
the first is a change to `fpy2/analysis/hoistability.py`, which every
hoisting pass would see.  Low priority: `comp_to_loop` already gives it a
slot.

### Return the post-rewrite `FormatAnalysis`

`RoundElim.apply` runs `FormatInfer` to decide the rewrites but returns
only the `FuncDef`.  A consumer wanting the tighter formats re-analyzes
the output; a variant returning both would save that call.  Add it when
a consumer asks.

### Lift fully eliminable function bodies to `fp.REAL`

When every rounded op in a body is eliminated, the function runs under
REAL.  Replacing its `ctx` with `fp.REAL` and dropping the per-op
hoists would simplify the AST.  Cosmetic: semantics are already
equivalent.

### Per-value `SetFormat` rounding in format inference

`_FormatInferInstance._bound_if_fits` gives up on a `SetFormat` that does
not fit the scope (see its TODO).  Rounding each value
(`{C.round(v) for v in F.values}`) would let `fp.round(1/3)` become a
singleton set rather than the scope's format, so RoundElim eliminates
more.  The per-value work needs a bound — a cap on the set size, or a
fallback past an iteration count — since it runs inside loop fixpoints.
