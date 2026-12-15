# Roadmap: growing the scheduling language

Scheduling infrastructure worth building, in the order it pays off. Sources:
Exo 2 (Ikarashi et al., ASPLOS '25, arXiv:2411.07211), ELEVATE's strategy
combinators, the MLIR Transform dialect, and the Roly-poly guided-scheduling
study (arXiv:2107.12567).

## 1. One failure contract

**Done.** `TransformDeclined` (refused, program unchanged, message says why) and
`TransformReferenceError` (a `where` that names nothing), under
`TransformError`, defined in the transform layer and re-exported from
`fpy2.strategies`.

Still outside it: `Monomorphize`'s conflict `ValueError`s, which are
caller-supplied contradictions rather than references.

## 2. Discoverability: candidate listing and step diffs

Candidate listing is **done**: `sites` / `refusals` (`fpy2/strategies/sites.py`).
Open:

- A way to see what a step did: a pretty-printed before/after diff of the FPy
  source.
- `docs/source/strategies.rst` is an API dump with no ordering guidance, though
  ordering matters ("run `unfold_special` first" lives only in docstrings). Use
  Exo 2's Appendix A shape: one row per operator — *operator | before ⇝ after |
  conditions under which it declines*.

## 3. Locations that survive rewrites

**Done**: cursors with forwarding (`fpy2/transform/cursor.py`,
`Function.forward`).

Open: forwarding does not carry an analysis result.
`fpy2/analysis/value_class.py` keys results by expression identity and every
visitor rebuilds every expression, so carrying one needs the old-node →
new-node correspondence threaded through `DefaultTransformVisitor`. Re-running
the analysis suffices until a use appears.

## 4. Patterns produce references

**Done**: a `fpy2.rewrite` match carries a cursor, `find` / `find_all` name a
location by shape, and `Rewrite` takes `where`, reports an edit log, and fails
with `TransformReferenceError` / `TransformDeclined`.

Open: **verification**. Nothing checks that a user rule's `l` and `r` compute
the same thing. The existing probes test whether a *format's* rounding is
reproduced, not two expressions, so this needs interpreting both sides on
sampled inputs.

## 5. Combinators, in user space

**Done**: `attempt`, `repeat`, `predicate`, `foreach`, `seq` and `first`
(`fpy2/strategies/combinators.py`), with Exo 2's spellings where Exo has one.

- Arguments are forwarded (`ParamSpec`), not bound with `partial`: the program
  is the first positional parameter, and a `where` comes from the program being
  scheduled.
- Failure is `TransformDeclined` alone. A `TransformReferenceError` names
  nothing and propagates.
- `repeat` runs a whole-program step until the body and `FuncMeta` stop
  changing, with no internal limit (as in Exo and Coq); `at_most` bounds a step
  that may not converge. It refuses a `where`, whose site the first pass
  consumes.
- `foreach` needs its sites in separate statements: a cursor inside a
  rewritten statement does not forward. `to_anf` guarantees this.
- No FPy-specific combinators: the candidates (anchored sequences, site
  filters, a checked step, a cleanup wrapper) reduce to these, a `predicate`,
  or item 4's verification.
- No traversal language (`topDown` / `bottomUp`): FPy's transforms are flat
  and statement-level.

## 6. Inspection for conditional schedules

**Done**: `context_at`, `format_at` and `value_class_at`
(`fpy2/strategies/inspection.py`), plus `ExprCursor.children()` for operands.
A query reads a cursor that `sites` or `find` produced and returns a fact about
it, so a schedule filters cursors with a comprehension or `predicate`.

- A query returns what the analysis knows, in the analysis's own types: a
  `PartialContext`, a raw `FormatBound` (`SetFormat` included).  A library in
  user space can then make the decisions in-tree code makes; partial contexts
  have four in-tree consumers.
- `context_at` answers for any expression, since every expression evaluates
  under a context: the innermost `with` body's, or the function's, or
  ``REAL`` in a `with`'s own context expression.  `None` only for a symbolic
  context, whose fresh name says nothing.
- Each query re-runs its analysis on the program it is given, with no cache
  (`FormatInfer` about 9 ms on a ten-site program; digit bounds, behind
  `digit_bounds=`, about 25 times that).
- The queries take any `Cursor`, as `sites` returns, and refuse a
  non-expression one at run time.  Free functions, not cursor methods: a query
  needs the current `Function` to forward to.

Open:

- `digit_bounds=False` is provisional.  Make it the default if every use
  turns it on; drop it if none does.
- A uniform "can this context hold NaN?": `IEEEContext` has no `enable_nan`,
  while `representable_classes(ctx)` in `fpy2/analysis/value_class.py`
  answers for every context.  Export it with the first schedule that needs it
  across context kinds.

## 7. The recipe as a parameterized function

The parameterized recipe in *Native lowering* of
[backend-cpp.md](backend-cpp.md#native-lowering). Modeled on Exo 2's
`optimize_level_1`: one entry point taking the function, a location and a
target descriptor, built from the public operators, with deviations as hooks.
Along the way:

- a strategy wrapper for `Specialize`;
- re-export `SplitLoopStrategy` / `ForUnrollStrategy` from `fpy2.strategies`, so
  no schedule needs a second import from the transform layer.

## Not planned

- **SMT equivalence checking.** Too slow; probes (`try_round` / `same_value`)
  cover rounding semantics.
- **E-graphs / sketch-guided search.** Schedules here are short; item 4's
  patterns already serve as postcondition asserts.
- **Cost estimation and autotuning.** The objective (exactness, then code
  shape) is not a scalar.
- **A GUI.** Items 1 and 2 are its textual equivalents.
