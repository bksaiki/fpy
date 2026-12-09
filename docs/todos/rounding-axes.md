# Roadmap: the rounding axes

## Goal

Make the number of roundings in a program a schedulable axis, in both
directions — insert a rounding that changes nothing, and expand one rounding
into two that compose to the same answer. The first axis is closed in both
directions; the second lacks only `merge_round`.

Rules and terminology follow the double-rounding paper, *When Double Rounding
is Correct*: format containment is §5.1, the correct-double-rounding table is
§5.2 Figure 8, format inference is §6.1, and the canonicalize/finitize pair is
§6.2. **The proofs are the source of truth** where this page and they disagree:
[Mpfx/DoubleRounding.lean](https://github.com/bksaiki/mpfx-lean/blob/main/Mpfx/DoubleRounding.lean).

## Where we are

| Paper | FPy |
|---|---|
| Abstract format 𝒜(p, exp, b) (§4.2) | `AbstractFormat` (`format_infer/format.py`) |
| ⊕ / ⊗ (§6.1) | `AbstractFormat.__add__` / `__mul__`, plus `exact_binop`, `exact_unop`, `exact_select`, `exact_logb`, `exact_exp2` |
| 𝒜-Contains-Prec and 𝒜-Contains-Sub (Fig. 7) | `AbstractFormat.contained_in` — condition 3's fallback (`pos_bound <= 2^(exp + other.prec)`) *is* 𝒜-Contains-Sub |
| Format inference (§6.1) | `FormatInfer` / `FormatAnalysis` (`format_infer/analysis.py`), including loop fixpoints, call edges, and branch refinement |
| Canonicalization (§6.2, left to right) | `RoundElim` / `elim_round` — see [round-elim.md](round-elim.md) |
| Finitization (§6.2, right to left) | `RoundInsert` / `insert_round` |
| Correct double rounding (§5.2, Fig. 8) | `double_round_ok` (`format_infer/double_round.py`) |
| Splitting one rounding into two (§5) | `SplitRound` / `split_round` |
| *Beyond the paper:* per-operation double rounding (Roux 2014) | `double_round_op_ok` |

Two places where FPy is *ahead* of the paper, and which every new operator has
to respect:

- **Special values.** The paper sets them aside (§4.1). `AbstractFormat` carries
  `has_pos_inf` / `has_neg_inf` / `has_nan` / `has_neg_zero`, and
  `specials_contained_in` is a separate condition of containment: the finite
  values fitting does not make a rounding an identity, and a `-0.0` reaching a
  format without one is a wrong answer rather than an imprecise one.
- **Value sets.** `SetFormat` bounds an expression by a finite set of values,
  strictly stronger than any 𝒜, and it is what makes many roundings provably
  redundant in practice.

## The two axes

Borrowing the vocabulary of [rounding-operator-basis.md](rounding-operator-basis.md),
where `unfold_overflow` and a proposed `fold_overflow` are the bound axis:

**The rounding axis** — one rounding against none. Closed, and §6.2 with it.

```
elim_round     rounded op  ->  with fp.REAL:      exists
insert_round   with fp.REAL:  ->  rounded op      exists
```

**The double-rounding axis** — one rounding against two.

```
split_round    rnd_F1,rm1  ->  rnd_F1,rm1 . rnd_F2,rm2    exists
merge_round    rnd_F1,rm1 . rnd_F2,rm2  ->  rnd_F1,rm1    missing
```

**Widening is not on either axis, and not in FPy.** §8's operand promotion
makes a heterogeneous operation uniform-precision so a library like SoftFloat
can implement it. Promoting an operand to a format that contains it inserts a
rounding that is a verified identity, so `elim_round` removes it again, and no
analysis, backend or interpreter result distinguishes the promoted program
from the original. Uniform precision is a property of the *target*, so
widening belongs to native lowering — see *Native lowering* in
[backend-cpp.md](backend-cpp.md#native-lowering).

### Which axis a redundant second rounding belongs to

The dividing line is whether the *final* format is narrower than the
intermediate.

**Widening, then a no-op.** The second rounding is an identity, so this is pure
containment (§5.1) and `elim_round` already does it:

```python
@fp.fpy(ctx=fp.REAL)
def f(x: fp.Real) -> fp.Real:
    with fp.FP16:
        y = fp.round(x)
    with fp.FP32:
        return fp.round(y)      # -> return y
```

`FP16` is contained in `FP32`, so `round_is_identity` fires and `RoundElim`
collapses the round to its argument.

**Widening, then narrowing.** The second rounding changes the value, and the
question is whether the intermediate perturbed the final answer. This is the
only case Figure 8 exists for, and `elim_round` correctly leaves it alone:

```python
    with fp.FP64:
        y = fp.round(x)
    with fp.FP32:
        return fp.round(y)      # untouched: FP64 is not contained in FP32
```

So the double-rounding axis matters only below the containment boundary.

## Remaining work

### 1. `merge_round`

Collapse a nested rounding into a single one when a double-rounding rule
holds. `elim_round` removes only roundings that are *identities*; `merge_round`
removes roundings that change the value but not the final answer.

It has hand-written inputs: an FP32 sum, product, quotient or root computed in
FP64 and re-rounded to FP32 is sound by the per-operation rules, though Figure 8
refuses RNE-RNE at every width.

**The predicates exist**, and it needs all three, since merging is splitting
read right-to-left: `double_round_ok`, `double_round_op_ok`, and the
exact-intermediate check `SplitRound._exact_result`. The operation rules need
every operand representable in the *final* format, which for a merge is the
outer one.

What is left is site detection: survey how a nested rounding is spelled in real
programs — `Round` over `Round`, `Cast` over arithmetic, `RoundAt` over a
rounded operand, nested `with` blocks, an assignment across a scope boundary —
and build the spellings that occur.

### 2. The §6.3 recipe

Canonicalize (`elim_round` to fixpoint, then `merge_round`), then finitize
(`insert_round`, `split_round` against an environment's format list). A
documented composition and a worked example, not a new operator; the MX dot
product of §2 and §8 is the example.

### 3. Candidate sets

`split_round` takes any real-valued operation (`_NOT_SPLITTABLE` in
`fpy2/transform/split_round.py` lists the exceptions), since the rules quantify
over an arbitrary real and what produced it does not matter. The same argument
applies to the rounding axis, which still takes only `Add` / `Sub` / `Mul` /
`Abs` / `Neg` (plus `Round` / `Cast`):

- `insert_round`: widen `_ROUNDABLE` in `fpy2/transform/round_insert.py`.
- `elim_round`: widen the type tuples in `_is_eliminable` / `_hoisted`
  (`fpy2/transform/round_elim.py`), and `unrounded_format`
  (`format_infer/analysis.py`) for each operation it does not yet name.
  `unrounded_format` already handles `exp2` and `2 ** k`, which
  `_is_eliminable` excludes. `Sum` and `Call` need more than a `match` case —
  see [round-elim.md](round-elim.md).

`min` / `max` stay out: they *select* an argument and return it with its own
format, so there is no rounding to give or remove.

### 4. Bounded intermediates

`split_round` with a bounded intermediate requires the composition to agree on
specials and on the first value past the intermediate's range
(`SplitRound._composes_special`), or the exact result to stay inside that range
(`SplitRound._within`). So a tight intermediate that saturates is declined even
where the split is exact for an RTZ target. Admitting it needs the overflow
boundary per mode pair, which Figure 8 does not cover: its theorems are
`RoundsFinite`.

## Open questions

- **`split_round` is not idempotent.** The operation lands under an RTO
  intermediate, and RTO over RTO is admissible, so each pass splits again — one
  more block every time, values unchanged. A recipe that reaches a fixpoint has
  to bound this operator explicitly, as it must bound `unroll`.
- **Stochastic contexts.** A stochastic rounding returns a representable value
  unchanged but still draws random bits (`RealFloat._round_at_stochastic`), so
  adding or removing one shifts every later draw. `insert_round` declines a
  stochastic target; `elim_round` does not check, and removes a stochastic
  `fp.round` of a representable value. Decide whether the random stream is part
  of a program's meaning, and make the two agree.
- **`elim_round` takes no `where`.** It applies whole-program and does not
  forward cursors, so it cannot join a per-rounding recipe of the kind
  `_lower_at` in `tests/unit/backend/cpp/test_lowered_roundtrip.py` builds.
  `RoundElim` uses its own `_Ctx` accumulator rather than `SiteRewriter` and
  hoists, so it cannot claim `exprs_preserved=True`; forwarding, not site
  listing, is the work. See item 3 of
  [scheduling-language.md](scheduling-language.md).
