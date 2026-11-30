# Cleanup follow-ups

Open items left by the 2026-11 code review and cleanup (commits `92bf97c2` through `43f05ad9`).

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

## Small fixes

- **`AllocSite.kind` is a `str` used as an enum** (`analysis/alias.py`; compared
  with `'param'` in `alias.py` and `value_class.py`). Make it an `Enum`.
- **`fpc.py` `_check_comparable` reruns type inference after a failure.** A
  `TypeInferError` leaves `_type_info` as `None`, so every later comparison
  retries it. Cache the failure.
- **Merge `SiteRewriter.found` and `found_exprs`** (`transform/utils.py`) into
  one list, as `refused` is. `_claim` then needs no `isinstance` split, and
  `list_sites`/`list_refusals` share one dispatch.

## In code

- `analysis/format_infer/analysis.py:2415`: `# TODO: we can round each value in
  the set individually`.
