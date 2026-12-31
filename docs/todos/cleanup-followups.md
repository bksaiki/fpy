# Cleanup follow-ups

Open items left by the 2026-11 code review and cleanup (#369, #370).

## Semantics questions

- **FPCore `precision integer` ignores `round`.** `FPCoreContext.to_context`
  (`fpc_context.py`) maps it to `INTEGER` (round toward zero) whatever the
  `round` property says. Should it honor it, as `MPFixedContext(-1, rm)`?
- **Float and fixed contexts round NaN and infinity differently.** In
  `_round_at`, the MP fixed contexts keep a NaN's sign (whether NaN is enabled
  or substituted) and drop the infinity's sign when substituting `inf_value`;
  the float contexts do the opposite. Decide which is intended. The answer
  also decides whether `MPBFloatContext` can wrap `MPSFloatContext` (and
  `MPBFixedContext` wrap `MPFixedContext`), which would remove the duplicated
  `_round_at` prologues and `__init__` validation.
- **RTO overflow.** `MPBFloatContext` and `MPBFixedContext` round an RTO
  overflow to infinity (`_overflow_to_infinity`: any direction but RTZ), while
  `ExpContext` rounds it to `maxval` (RAZ and RTE only).

## Bugs

- **GCC moves floating-point operations across `fesetround`.**  At `-O2`,
  even with `-frounding-math` (GCC bug 34678), the C++ backend's `with`
  blocks under a non-default mode can miscompile: `with FP64: s = x / y`
  then `with FP32(rm=RTZ): u = round(s)`, `x = 13839190·2⁻²³`,
  `y = 9970599·2⁻²¹`, gives `11643387·2⁻²⁵` for `11643386·2⁻²⁵`, the
  conversion scheduled after the mode is restored.  At `-O0` it is right.
  Round-to-odd blocks inside directed ones share it, relying on the same
  switch to nearest.  Needs a barrier the optimizer respects around each
  mode change.

- **Format inference refines from `abs(x)` as if it were exact.**
  `_implied_magnitude` reads `abs(x) <= c` as `|x| <= c`, but `abs` rounds
  under its context: under `MPFixedContext(-1, RTZ)`, `abs(1.9) <= 1`, and
  the arm claims `|x * 1| <= 1`.  Refine only where the `abs` rounds exactly,
  as digit bound's `_bound_by_test` does.

- **A callee shadowed by a local passes the parser and fails at run time.**
  The parser resolves a name in function position in the Python environment,
  but the interpreter looks it up by name, locals first: `g = 1; return g(x)`
  parses and type checks, then calls `1`.  Either reject a callee name bound
  in the body, or resolve every call statically.

## Small fixes

- **`AllocSite.kind` is a `str` used as an enum** (`analysis/alias.py`; compared
  with `'param'` in `alias.py` and `value_class.py`). Make it an `Enum`.
- **`fpc.py` `_check_comparable` reruns type inference after a failure.** A
  `TypeInferError` leaves `_type_info` as `None`, so every later comparison
  retries it. Cache the failure.
- **Merge `SiteRewriter.found` and `found_exprs`** (`transform/utils.py`) into
  one list, as `refused` is. `_claim` then needs no `isinstance` split, and
  `list_sites`/`list_refusals` share one dispatch.

## Analysis memo

- **Equal functions built apart miss the memo.**  A pass returns its input
  when its output is the same program, but two equal functions built
  separately -- `Monomorphize` specs whose keys differ only in what is pinned
  later -- are analyzed twice.  On three designs, 790 `FuncDef`s were
  analyzed for 516 distinct programs.  Recognizing them needs equality over
  types and call targets, and results that point at the other function's
  nodes.
- **Reaching definitions copies its map at every assignment** and resolves
  one per statement, ~4% of compile, nearly all first computations;
  persistent maps would cut it.
- **Unhashable settings run unmemoized.** `SyntaxCheck` given `free_vars` (a
  set) and `FormatInfer` given `fn_fmt` could memoize with frozen keys; neither
  repeated on the same `FuncDef` over the corpus, so not yet worth it.

## In code

- `analysis/format_infer/analysis.py` `_bound_if_fits`, the `SetFormat` case:
  `# TODO: we can round each value in the set individually`.
