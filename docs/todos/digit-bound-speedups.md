# Digit-bound inference: speedups

Format inference and digit-bound inference form a reduced product iterated to
a fixpoint (`digit-bound.md`, section 7).  The plan that built it, with every
phase's measurements, is in git history:
`git log --diff-filter=D -- docs/todos/digit-bound-fixpoint.md`.  This page is
what is left to make it faster.

## Measuring

    .venv/bin/python evaluation/compilation/compile_times.py -j 4 \
        --results evaluation/results/<run> --dump evaluation/results/<run>/models

Generation only, over the MMA-Sim designs (56 generate on both backends).
`-j 4`, not more: the machine has 7 GB.  Compare runs made back to back, on
power, from exported trees (`git archive`): seconds vary by about 10% between
identical runs, and by more across power states; `checks` by about 0.3%;
every other count is exact.  Diff the `--dump` models: a speedup changes none.

## Where the time goes

Back to back, on power; models of all three identical:

| commit | backend | gen s | solver s | stores | constraints | queries | checks |
|---|---|---|---|---|---|---|---|
| before the product (`ee6be277`) | cpp | 173.6 | 69.2 | 168 | 258,915 | 2,388 | 32,422 |
| before the product (`ee6be277`) | triton | 388.7 | 141.7 | 1,623 | 383,053 | 8,132 | 184,427 |
| Triton `Specialize` change only (`18c4be13`) | cpp | 162.0 | 62.5 | 168 | 258,915 | 2,388 | 32,444 |
| Triton `Specialize` change only (`18c4be13`) | triton | 215.1 | 36.3 | 56 | 93,628 | 846 | 49,694 |
| the product (`412c84e4`) | cpp | 230.6 | 97.2 | 168 | 350,537 | 4,468 | 44,954 |
| the product (`412c84e4`) | triton | 231.5 | 41.8 | 56 | 125,416 | 1,591 | 54,225 |

The review's soundness fix after `412c84e4` (a fact literal implies nothing,
so each fact-dependent constraint is stated twice) adds 22% constraints and
about 20% solver time, separately measured.

On C++ the product costs, against `18c4be13`:

- **A second round.**  154 of 180 pipeline runs take two passes with digit
  bounds (Triton: 51 of 58).  The second re-asks every point; about 6,100 of
  6,200 re-asked objectives come back unchanged, at two checks each.
- **The view-independent encoding.**  Guarded joins (+24% constraints), the
  fact-guarded copies (+22%), and replaying them onto index-set copies.

Profile of `amd.cdna3.fp8` against `ee6be277` (+18% in all): solving nearly
flat -- twice the queries, each check cheaper -- with the growth in replay
(+0.9 s) and the second round (+1.3 s).

## Which pipelines ask for digit bounds

A *pipeline run* is `FormatInfer.analyze(..., use_digit_bounds=True)`.
`Specialize` reads its analysis only at calls (`fa.by_call`): a callee's spec
key (`_bounds_key`) and the `bound_params` its emit replays.  So its digit
bounds are demanded exactly at the call edges the backend keeps.

- **Triton keeps none**: `normalize_module` inlines every callee, and the
  emitter's own pipeline states every relation.  Its `Specialize` runs
  without digit bounds (`backend/triton/compiler.py`).
- **C++ keeps every one**: a spec is compiled once for every call sharing its
  key, so which calls share one must be decided with their relations, in
  `Specialize`.  The MMA-Sim designs cannot show this half: `prepare`
  (`examples/mmasim/designs.py`) inlines before the C++ backend runs.

## Follow-ups

Most promising first; each its own change, measured as above.

1. **State a fact's copy only once the fact is established**, unguarded
   then, from the walk or `refine` (which already replays index-set copies).
   The walk still records every fact site.  Removes the inert copies: +22%
   constraints.
2. **`Specialize` asks for digit bounds only for specs with calls to FPy
   functions**: a spec without calls never reads them.  Two of C++'s three
   pipelines per MMA-Sim design would drop; with digit bounds off in C++'s
   `Specialize` altogether, before the product, pipelines fell 168 -> 56 and
   solver time 64%, models identical.
3. **z3's low-level API for building terms** (`Z3Solver._to_z3`, `_encode`):
   building component solvers is about 17% of a design.
4. **Per-component change tracking**: of the points a later round asks
   again, 49% (C++) and 46% (Triton) sit in a component nothing touched
   since -- 13% of C++'s checks, about 5% of its generation.

## Tried, or not worth it

- **`refine` skipping bounds the store already proves.**  It skipped 2,189
  bounds, but every run that took two passes still did -- each first
  `refine` appended a bound the store did not prove -- and the checks cost
  2,560 more queries.  The second round is the fixpoint's real cost.
- **Solving every point in one optimization.**  One solution is not each
  point's maximum; box optimization is one per point, and z3's `Optimize`
  measured 2-3x slower than bisection.
- **Starting a search from a format bound's constant.**  It sits far above
  most answers, where bisecting down costs more than doubling up from the
  model's value (2.45 checks per objective).  Searches start from a previous
  answer instead.
- **Incremental `Specialize`, caching callee walks, reusing `Specialize`'s
  analyses at emit.**  With Triton's `Specialize` off digit bounds, none has a
  workload: rounds run format inference alone, callees are walked only at C++
  call edges, and emit's analysis has other inputs (`bound_params`, escape
  summaries).
