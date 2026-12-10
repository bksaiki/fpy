# `unfold_rto`: round-to-odd arithmetic from nearest-even (parked)

Parked until we decide what the language needs to express it.

## The idea

mpfx-lean [#34](https://github.com/bksaiki/mpfx-lean/pull/34) (`Mpfx/Eft.lean`)
proves that, in a float format `F`, round-to-odd arithmetic is computed by
nearest-even operations in `F`, an error-free transformation, and a final
step, `round_finalize(h, l)`: `h` if `l = 0` or `h` is odd, else `h`'s
neighbor toward `l`.  Each theorem holds under conditions on the operands'
formats `A(p, e, B)`, which format inference already computes:

| op | condition (operands `xᵢ ∈ Fᵢ`, all values of `F`) |
|---|---|
| `+`, `−` | `F₁ ⊕ F₂` within `F`'s bound |
| `×` | `F₁ ⊗ F₂` within the bound, exponent `≥ F.exp` |
| `fma` | `B₁B₂ + B₃ ≤ M`, `F₁ ⊗ F₂`'s exponent `≥ F.exp` |
| `√` | `e₁ ≥ emin + 2p − 1` and `e₁ ≥ 2·emin + 4p`, `p ≥ 2` |
| `/` | a lower bound `2^K` on the quotient, with three inequalities on `K`, `e₂`, `B₁` |
| `x + y + z` | `B₁ + B₂ + B₃ < M` |
| `+` past the bound (`addOverflow`) | `M` odd |

`unfold_rto` would rewrite an operation under `with F(rm=RTO)` into that
sequence, declining where a condition fails.

What it unlocks: `SplitRound`'s round-to-odd intermediate becomes
compilable on a target with only nearest-even arithmetic -- the C++
backend's "No round-to-odd level" (`backend-cpp.md`): `div` and `sqrt`
under a directed or saturating target, and directed arithmetic with
`enable_fenv=False`.

## What blocks it

`round_finalize` needs two facts about `F`'s representable values: the
neighbor of `h` and whether `h` is odd.  No current operation names
either.  We want the rewrite's output to be plain FPy, so something must be
added, or the facts derived -- without admitting operations we do not need.

Leaning so far:

- Relative to the *active context's* representable values.
- Edge cases follow C++ (`nextafter`): `next_up(max)` is `+∞`,
  `next_up(−∞)` is `−max`, NaN stays NaN?
- Analyses should do something reasonable with whatever is added.

## Open questions

The number library now answers the first two for its own operations
(`OrdinalFormat.next_*`, `ulp_*`, `dist`): `next_up(x)` is the least value
of the format greater than `x`, so off the format it is RTP, and a next
value is a strict directed rounding -- it differs from RTP/RTN only on
representable values; all four directions exist (`up`, `down`, `above`,
`below`).  What the language exposes is still open.

### What do the neighbor operations mean off the representable values?

`unfold_rto` only applies them to values of `F` (`h` is a nearest-even
result).  A language operation must answer for every real.

- The least representable value strictly greater than `x` (and dually)?
  Total, independent of the rounding mode, and the result is always
  representable.  Off the representable values it is RTP (RTN).
- C++'s "convert, then step" depends on the rounding mode and can skip a
  value.
- Defined on representable values only, undefined elsewhere?

### Which neighbors: toward ±∞ or away from / toward zero?

`next_up`/`next_down` (RTP/RTN off the representable values) or
`next_above`/`next_below` (RAZ/RTZ)?  Round-to-odd is symmetric in sign,
and the step away from zero has no power-of-two edge.

### New operations, library primitives, or library functions?

- **New operations** (`next_up`, `next_down`, `is_odd`): match the Lean
  model exactly and compile to `nextafter` and a last-bit test.  Each costs
  a parser entry, interpreter case, type rule, three analyses and three
  backends.  Is the set of operations already too large?
- **Library primitives** (`fpy_primitive`, beside `frexp`, `max_p`,
  `min_n`): the language does not grow, but no backend emits a primitive
  today.  Is a backend-emission mechanism for primitives worth having on
  its own?
- **Library functions in current operations**: `ulp(x) =
  exp2(max(logb(x) − p + 1, qmin))` (Goldberg's definition, `p` and
  `qmin` from `max_p`/`min_n`), then `x + copysign(ulp(x), x)` away from
  zero and an oddness test on `x / ulp(x)`.  Every analysis already
  understands `logb`, `max` and `exp2`.  Is defining these through
  arithmetic acceptable, or does it hide what they mean?
- **Nearest-even only**: the successor by Rump, Zimmermann, Boldo and
  Melquiond (2009), `RN(x + RN(RN(φ|x|) + η))`.  Needs its own proof.

### How is oddness defined, and where?

Only on representable values?  Through the significand (`x / ulp(x)`), the
last digit, or ties-to-even (`RNE` sends the midpoint of a value and its
neighbor to the even one)?

### Can the output compile?

`h ± step` must stay in `F`'s storage.  Format inference alone cannot see
that the step is `h`'s own; the digit bound has to relate them.  What rule
does each candidate need?

### What does `round_finalize` cost?

About six operations against mpfx's two bit operations.  Acceptable, or
does a backend need to recognize the pattern?

### Does FPy's round-to-odd overflow match mpfx's?

FPy's `MPBFloatContext` rounds a round-to-odd overflow to infinity; see
`cleanup-followups.md`, "RTO overflow".  This only matters for
`addOverflow`.
