# Triton backend

`fpy2/backend/triton/` compiles FPy to Triton kernels.  Its test bed is
`evaluation/common/mma/compile_triton.py`, which compiles each MMA-Sim design as an
`m x k` by `n x k` matmul and, with `-r DRAWS`, compares every output bit for
bit with the interpreter.

## Status

The designs are `DESIGNS` in `examples/mmasim/designs.py`.  Both `amd.cdna1.*`
are refused, as in C++: 280-525 bits of exact sum, which no storage holds
(`_EXPECTED_REFUSALS` in `tests/infra/backend/mmasim.py`).
`evaluation/dse/llm/` runs an LLM through the designs, and
`evaluation/common/mma/bench/speed.py` times them; bit-accurate models of newer
hardware on an older GPU run far below its FP16 peak.

## The shape of a kernel

- **A local list is a register tile.** A list of static length `N` is a
  `[BLOCK, P]` tile, `P` the largest power of two in `N`, plus the `N - P`
  elements past it as per-row values.  A loop over a list's elements runs
  once across the tile's lanes and once per tail element.
- **A list indexed only at fixed indices is all tail**: one name per
  element, so an access is a rename, not a select across the tile.  A
  static loop that indexes a register list is unrolled by the emitter, which
  fixes its target in each copy.  A slice whose elements copy consecutive
  elements of a kernel argument is read from the argument.
- **Reductions run across the lanes.** `max` / `min` / `any` / `all` always
  do; `sum` does under `REAL`, where every partial sum is exact in its
  storage, and otherwise folds left to right.  An aligned slice of a tile is
  a row of it reshaped.
- **Sizes and the grid.** `m`, `n` and `k` are kernel arguments.  `j` is
  `program_id(0)` in blocks, `i` is `program_id(1)` in blocks of `block_m`,
  and the loop over blocks of `k` runs at runtime.  `launch` without a block
  tunes block and warps.

Rules the backend keeps:

- **The emitter flattens `if` statements**, after the analyses, which read
  their guards.  Path sensitivity is read at `if` statements only, never an
  `IfExpr`: a backend may evaluate both of its arms.
- **The Triton contract**, stated on `_Emitter.mask`: a value an inactive row
  computes may be garbage, provided it is masked off before it is observed.
- **A directed rounding is a cast**, not unfolded: libdevice's conversions
  into `f32`, then truncation onto a narrower format with `f32`'s exponents.
  Unfolded, the analysis loses the format, and the store check refuses.
- **Directed and round-to-odd arithmetic** at FP32 and FP64: libdevice's
  `<op>_rz` / `_rd` / `_ru`, and the launcher's `_fpy_<op>_ro` built from
  `_rd` and `_ru`.  `DOUBLE_ROUND` offers all of them as intermediates, so
  `SplitRound` admits a directed target through the same mode, and a target to
  nearest through round to odd.  Round to odd is exact only inside the range,
  so the emitter refuses it unless the operands bound the result
  (`_odd_in_range`): never `/`.

## What is left

- **TPU k = 256 compile time** is minutes per design, most of it in
  `TritonGPUCoalesce`, which grows with tensor-pointer loads times ops
  squared; most ops are the 64 unrolled copies of `partial`'s special-value
  arms.  Directions: fewer ops per copy (the uniform-condition item below
  would skip the special-value arm), or fewer tensor-pointer loads.  A list
  read at a lane index (`parts`, `merge_pairs`) stays a tile, so its
  fixed-index writes are still one select each.
- **Chained scale reads are not proven in bounds.**  A block-scaled design
  runs as one kernel at any `k`, chained over its scales (`_chained` in
  `examples/mmasim/designs.py`), but nothing relates the scales' length `s` to
  `k`; `matmul` in `evaluation/common/mma/core/kernels.py` checks the scales'
  shape on the host.
- **A loop-carried integer counter widens its loop's other phis**: a chain
  stepping `i` over `len(A)` with `t = t + 1` leaves its accumulator `REAL`
  (no storage), so `_chained` steps over the scales instead.
- **FPy's compile time:** size inference runs in both tiling and the
  emitter.
- **The grid's second axis** is `cdiv(m, block_m)` programs, capped at
  65,535 by CUDA; grouping program ids as the matmul tutorial does would
  lift it.
- **cdna3.bf8's even and odd gathers** run one element at a time.  A lane
  loop needs `CompToLoop` to loop over the count, which breaks digit bound's
  gather pairing, keyed on a loop whose target is the index.
- **A uniform condition.** The special-value arm runs on every row even
  where no row in the program is special; a real `if` on a condition the
  whole program shares would skip it.
- **What a generated design still hits** (`evaluation/common/mma/tests/test_triton.py`'s
  `REFUSED` pins them):
  - *A chain of FMAs with a separate join* (CDNA3's, `cdna3-fma`):
    `round_down_at(t, e - F2 - 2) + round_down_at(c, e - F - 1)` adds two
    roundings at runtime positions, and the exact add is bounded only where
    digit-bound inference ties `t`'s magnitude to `e`.  A tree does
    (`cdna3-tree` agrees); a chain does not: each rounded add is related
    only to the iteration before (`digit-bound.md`, "Control"), so its exit
    is bounded at `e + 30` where `e + 4` fits, unrolled or not.
  - *An exact sum rounded once:* `round(sum(xs))` of products and an FP32
    accumulator spans ~500 bits, which no storage holds ("`sum` is exact,
    and no storage holds its elements and partial sums"): CDNA1's E-FDPA
    and an exact sum of FP8 products (`exact-e8m13`).  **Not planned:** it
    needs error-free transformations to carry the sum across storages.
- **Not blocking a design:** iterating a pointer-backed list (`for t in
  xss[r]`); a `zip` over slice expressions, which `ZipElim` leaves since it
  takes names; a row of a slice, refused.

## Open items

### Which loop is the row axis, and who picks?

`vectorize._rows` picks by rule: the innermost tileable loop of runtime
count, else the outermost tileable one; the grid's second axis and the lanes
follow.  Trying tilings is part of the point of Triton, so it should be a
knob.  **Provisional:** a `TritonCompiler` option naming loops, as the
scheduling language does (`scheduling-language.md`).

### When is a tail too long?

A list of `2P - 1` elements is a tile of `P` and a tail of `P - 1`.  Padding
to the next power of two trades that for idle lanes, which is slower at
`L + 1`.  **Provisional:** no bound; every list in the designs has a tail
of at most one.

### Shape-matching, both ways

`TileResult.tiled` exists so the emitter need not recognize a tile by shape,
and `_emit_tile` then destructures that output by shape.  One should give.

### Unbounded `INTEGER` is `int64`

It wraps past `2 ** 63`, where FPy does not, breaking the compile-or-refuse
contract only there.  **Provisional:** leave it; refusing every `INTEGER`
would refuse every index.

### An element guard for a list allocated in a loop

Digit bounds' "every element is finite" is one literal for every
iteration's list, so a value stored in an earlier iteration could be bounded
by a later one's check.  It behaves as a definition guard does inside the
loop, and `_one_list` blocks it after the loop; no probe gave a wrong bound.

### Should `_Unhoistable` refuse rounding a special it cannot hold?

It checks poles and bounded-format overflow, but not a `round` of an infinity
or NaN under a context without one, which raises: `SimplifyIf` can turn a
guarded `round(x * 1024)` at `x = inf` into a raise.  Only the opt-in
`fpy2.strategies.if_simplify` runs it.  **Provisional:** a refusal keyed on
`enable_inf` / `enable_nan`.

### `max` / `min` of an `fp16` value and a Python float?

`tl.maximum` promotes a tensor to a Python float's `fp32`, unlike
arithmetic, so the result is `fp32` where its storage says `fp16`.  Typing
the literal is consistent but made 55 designs 3-20% slower: their
exponents, stored `fp16` for `-inf` and NaN, then run in `fp16` with
conversions.  **Provisional:** left untyped; the speed belongs to storage
selection for registers.  Reopen when a runtime loop writes such a result
into a tile.

### Integer indices by storage inference, or by conversion at the use?

Conversion at the use (`_index`) is local and always correct, at one
integer conversion per use; storage inference would need two storages for a
value used both as an index and in float arithmetic.  **Settled:** at the
use; `int32` where the bound fits, else `int64`.  Reopen if conversions show
in the kernels' speed, or a large-tensor launch disagrees.

### Should formats track that a value cannot be zero?

A constant like `16` is possibly `+0`, which makes a signable factor's
product possibly `-0`.  A zero-free flag touches every arithmetic rule.
**Settled:** no.  Reopen if `-0` forces float or refused storage in real
programs.

### One integer-valued analysis for `FormatInfer` and `array_size`?

`array_size._is_int_valued` copies a small rule set `FormatInfer` already
encodes.  **Settled:** the copy.  Reopen if the two drift.
