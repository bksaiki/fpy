# Pipeline reuse: run format and digit-bound inference once per emitted function

Settled; no phases of its own.  Its one change is Phase 2 of
`digit-bound-fixpoint.md`.

## Context

A *pipeline run* is `FormatInfer.analyze(..., use_digit_bounds=True)`: FI,
one digit-bound walk, FI again (`digit-bound-fixpoint.md`).  Generating the
MMA-Sim models runs it from three places:

| caller | runs per design (Triton / C++) |
|---|---|
| `Specialize._expand` (`transform/specialize.py:743`), once per spec per round | 4-45 / 2 |
| Triton emit (`backend/triton/emitter.py:653`), on the inlined kernel | 1 / -- |
| C++ emit (`backend/cpp/compiler.py:601`), per emitted spec | -- / 1 |

Triton's `Specialize` runs 3 rounds of 9-15 specs.  Each spec's pipeline also
walks its callees once per call site: 6,133 walks for 1,623 runs.

`Specialize` asks for digit bounds (`use_digit_bounds=True`, the default) so
that a spec's key carries the relational bounds its call proves, and so
`bound_params` can replay a caller's relations when C++ emits the callee
separately (`specialize.py:738-741`).

**Measured** (`60e14ebd`, 56 designs that generate; harness outside the
repository wrapping `compile_times.generate`; seconds under load, counts
load-independent):

| | backend | gen s | solver s | pipelines | walks | checks |
|---|---|---|---|---|---|---|
| today | triton | 257.2 | 95.0 | 1,623 | 6,133 | 184,396 |
| `Specialize` without digit bounds | triton | 152.3 | 25.4 | 56 | 56 | 49,840 |
| today | cpp | 113.8 | 43.7 | 168 | 168 | 32,454 |
| `Specialize` without digit bounds | cpp | 78.6 | 15.8 | 56 | 56 | 10,164 |

With digit bounds off in `Specialize` only, **all 56 Triton kernels and all
56 C++ models are byte-identical** to today's.  The remaining pipeline is the
emit's, one per design.

## The rule

`Specialize` reads its analysis only at calls (`fa.by_call`): a callee's spec
key (`_bounds_key`) and the `bound_params` its emit replays.  `partial_eval`
and `array_size`, the rest it reads, do not depend on digit bounds.  So its
digit bounds are demanded exactly at the call edges the backend keeps.

- **Triton keeps none.**  `normalize_module` (`backend/triton/normalize.py:123`)
  inlines every callee, and the emitter runs the pipeline, digit bounds
  included, on the one kernel: a relation across a former call edge is a
  relation inside that function.  `Specialize` runs without digit bounds.
- **C++ keeps every one.**  The backend never inlines.  A spec is compiled
  once for every call sharing its key, so its emit can assume only the
  relations all those calls prove (`params.assume`, intersected), and which
  calls share a key must be decided where specs are: in `Specialize`.
  Without them a callee's rounding loses the caller's relations -- the fused
  sum's `n = e_max - F - 1`, passed into `t_fdpa`, is the case digit bounds
  exist for.  `Specialize` keeps digit bounds.

The MMA-Sim suite cannot show the C++ half: `prepare`
(`examples/mmasim/designs.py:170`) inlines with Triton's `normalize_module`
before the C++ backend runs, so no design has a call edge at emit.

## Not planned

Each was a candidate before the measurements above; none has a workload once
the Triton change lands.  Reopen when one shows up.

- **Incremental `Specialize`** (re-analyze only specs whose inputs changed):
  where digit bounds are off, its rounds run FI alone.
- **Callee walk once, instantiated per call site**: after the Triton change, a
  callee is walked only at a C++ call edge.
- **Reusing `Specialize`'s analyses at emit**: they differ in inputs
  (`bound_params`, escape summaries), and emit is the one run left.

## Open items

None.
