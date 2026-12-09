# Ordinals, distance, next values and ulps in the number library

Implementation plan.  The design is settled; what follows is the phase
breakdown, one phase per commit.

## Working policy

- **Pause after each phase for review.**  Do not begin the next phase until
  the current one has been looked at.
- **Do not commit.**  The working tree stays dirty; the repository owner
  commits.
- **Run only the tests relevant to the phase.**  The full suites run once,
  after the last phase.
- **Comments stay succinct**; process notes -- what was tried, what a phase
  decided -- belong here, not in source comments.
- **Design docs are synced after the last phase**, so they never describe an
  intermediate state.  Each phase records its decisions here instead.
- **Design docs stay succinct**: only what a reader needs to understand the
  current implementation.
- **Tests stay minimal**: one property test or one table per phase, in
  `tests/unit/number/test_context.py` `TestOrdinalContext`, beside the
  existing per-operation tests.

## Context

`OrdinalFormat` numbers its representable values (`to_ordinal`,
`from_ordinal`), extends that to every finite value by
`to_fractional_ordinal`, and steps between them with five operations --
`next_up`, `next_down`, `next_away_zero`, `next_towards_zero`,
`next_towards(y)` -- which `Context` and `Float` delegate to (`format.py`,
`context.py`, `floats.py`).  `metrics.ordinal_error` is
`|to_fractional_ordinal(x) − to_fractional_ordinal(y)|`.

Today, on FP32:

| case | today |
|---|---|
| `next_*` of an `x` not representable | error |
| `next_up(max)` | `from_ordinal`'s raw `ValueError` |
| `next_up(−∞, allow_inf=True)` | `TypeError`: `_next_towards` calls `to_ordinal` without `infval` |
| `next_up(−min)` | `+0` (IEEE 754: `−0`) |
| `next_away_zero(±0)` | error (C: `±min`) |
| `next_towards(x, x)` | error (C: `x`) |
| `to_ordinal(x, infval=True)`, `from_ordinal(n, infval=True)` | map `±∞` to `±(ord(max) + 1)` |
| `MPBFloatFormat.to_fractional_ordinal` past `max` | keeps counting in the unbounded format |
| ulps | none |

`RealFloat.next_*` (`reals.py`) is a raw value's step, with no notion of a
format, and is out of scope.

## Design

The neighbors are part of rounding's specification: for `x` not
representable, every rounding mode picks one of `next_down(x)` and
`next_up(x)` (RTP/RTN, RAZ/RTZ the pair by sign, nearest by distance, RTO
the odd one).  So everything here is defined wherever rounding is, on the
*format*: the context's overflow rule does not apply (under `SATURATE`,
RTP gives `max` past it; `next_up` gives `infval`).

### Scope and inputs

- **Ordinal formats only**, as `Float._ordinal_ctx` checks today.
- **Inputs:** any finite `x` that `Context.round` accepts (`Real |
  RealFloat | str`).
- **Non-finite inputs raise.**  Infinities and NaN have no ordinal, so no
  ordinal, distance, neighbor or ulp; mapping an infinity (say to
  `±infval`) is the caller's job.
- **`infval`** is the bounded format's own "next value after the maximum"
  (`SizedFormat.infval`): `max` plus its binade spacing, in every bounded
  format, with or without infinities.  Beyond `±infval` there is nothing:
  a finite `|x| > infval` raises.  An unbounded format has no `infval`.
- **Every ordinal format is an unbounded `(p, n)` system cut by bounds**
  (MPS/MPB float `(p, n)`, MP/MPB fixed `(None, n)`, exponential `(1,
  emin − 1)`, EFloat its MPB format's) -- the system every context's
  `_round_at` rounds raw in (`x.round(p, n, rm)`) before its overflow rule.
- **Neighbors live with the system, in the value layer.**
  `RealFloat.next_*(p, n)` step on the system, and off it -- where they
  raise today -- they are the directed roundings: `next_up` RTP,
  `next_down` RTN, `next_above` RAZ, `next_below` RTZ.  The
  format adds only its cut: `to_ordinal` accepts exactly its values and
  `±infval`, so a step beyond raises.  No rounding mode appears in
  `format.py`.
- **The format names its system** (`unbounded_params()`, its `(p, n)`):
  a context's `round_params` is not it -- it adds the stochastic bits and is
  `(None, None)` without them.  Preparing an input (`_round_prepare`: MPFR
  round-to-odd for a non-dyadic `x`, re-roundable) needs only `(p, n)`, so
  it becomes a function contexts and formats share.

### Ordinals and distance

- **Ordinals span `[−infval, infval]`:** `to_ordinal(±infval) =
  ±(ord(max) + 1)`, and `from_ordinal` inverts it.  The `infval` flag on
  both goes.
- **`fo` (`to_fractional_ordinal`)** is linear between neighbors,
  `fo(x) = ord(y1) + (x − y1)/(y2 − y1)` -- so strictly increasing; the
  contract no longer leaves the interpolation "up to the format".  Zeros
  are 0.
- **`dist(x, y) = fo(x) − fo(y)`**, on `OrdinalFormat`, which
  `OrdinalContext` delegates to as it does `fo`: the signed count of steps
  from `y` to `x` in units of ulp -- positive if `x > y`, negative if
  `x < y`, zero if equal (`dist(+0, −0) = 0`).
- **`metrics.ordinal_error`** is `|dist(x, y)|`.

### Neighbors

- **The format's `next_*` are `x.next_*(p, n)` and the cut**, on its
  values and off them alike: `next_up(max) = infval`, `next_down(infval) =
  max`, and a step outward from `±infval` raises.  IEEE 754's
  `nextUp(max) = +∞` is overflow, which is the context's.  Off the format,
  `next_up(x) = y2`, `next_down(x) = y1`, and the zero pair alike.
- **`next_towards(x, x) = x`**, representable or not, as C's `nextafter`.
- **Zero:** a zero result takes `x`'s sign where the format has that zero,
  `+0` otherwise (`enable_neg_zero=False`, FNUZ):
  `next_up(−min) = −0`, `next_above(±0) = ±min` -- the value layer's
  answers, then the format's rule.  `next_below(±0) = ±0`, where
  `RealFloat` raises.
- **`allow_inf` goes**: no step reaches an infinity.

### Ulps

The gaps between neighbors, each defined exactly where its neighbor is:

    ulp_up(x)   = next_up(x)   − round_down(x)
    ulp_down(x) = round_up(x)  − next_down(x)

with `ulp_above` (away from zero) and `ulp_below` (toward zero) the pair by
`x`'s sign.  Off the format all four are `y2 − y1`, the spacing around `x`
(Harrison's ulp); past `max`, `infval − max`, `max`'s binade spacing.  On
`OrdinalFormat`, which `Context` and `Float` delegate to, as for `next_*`.

| operation | defined for finite `x` |
|---|---|
| `next_up`, `ulp_up` | `−infval ≤ x < infval` |
| `next_down`, `ulp_down` | `−infval < x ≤ infval` |
| `next_above`, `ulp_above` | `\|x\| < infval` |
| `next_below`, `ulp_below` | `\|x\| ≤ infval`; `ulp_below(±0)` raises |

### Identities

What the tests check, across phases:

- `ctx.round(x)` is `x` if representable, else the mode's choice of
  `next_down(x)` and `next_up(x)` -- rounding's truncate-and-increment
  against the ordinal steps.
- `dist(next_up(x), round_down(x)) = 1`.
- Off the format, `dist(x, y1) · (y2 − y1) = x − y1`.

## Phases

### Phase 1 - Ordinals reach `±infval`

`to_ordinal`/`from_ordinal` span `[−infval, infval]` in the bounded
formats (`mpb_float.py`, `mpb_fixed.py`, `exponential.py`; `efloat.py`
passes through), and the `infval` flag goes from every format's signature
(the unbounded `mp_fixed.py` and `mps_float.py` too), `OrdinalContext`, and
`format.py`'s `_next_towards`.  `allow_inf` only forwarded the flag,
so it goes too, from `Context` and `Float`; `next_up(max) = infval` falls
out.  `mpb_fixed.py:537` drops its `infval=False`.
`tests/infra/fpcore/diff_test.py` `_rand_edge` takes the value past `b` as
`ctx.round(ctx.from_ordinal(ctx.to_ordinal(b) + 1))`, which overflows to
`+∞` where the flag gave it.

Test: `test_format.py`'s two tests of the flag become one -- `±infval`
round-trips through the ordinals, `±(ord(max) + 1)` with and without
infinities, and one past it raises.

    .venv/bin/python -m pytest -q tests/unit/number

**Done.**  A bounded format takes `±infval` from its unbounded format's
ordinals (`_mps_fmt`/`_mp_fmt`), so it equals `infval()` by construction;
`ExpFormat` has only `+infval`, having no negatives.  `EFloatFormat`
delegates, rejecting only what it excludes from its bounded format.  Each
format keeps its error type for infinities and NaN.  The `next_*`
docstrings say "the next value", past `±MAX_VAL` `±infval`; they still
reject `±infval` as an input until Phase 3.  `diff_test.py` rounds the
value past `±MAX_VAL`, giving `±∞` as before.

### Phase 2 - The format's own rounding

`OrdinalFormat.unbounded_params()` in each ordinal format;
`_round_prepare`'s body as a shared function of `(x, p, n)` in `format.py`,
which `Context._round_prepare` calls with its `round_params`; and
`OrdinalFormat._neighbors(x)`: prepare `x`, round it raw with RTN and RTP,
a zero as `+0`, and check both with `to_ordinal` -- non-finite or beyond
`±infval` raises.  Nothing calls it yet.

Test: one property test -- for any context and finite `x`, `_neighbors`
raises exactly when `|x| > infval`; otherwise `y1 ≤ x ≤ y2`, `y1 == y2`
exactly when `x` is a value, and their ordinals differ by at most one.

    .venv/bin/python -m pytest -q tests/unit/number

**Done.**  `round_prepare(x, p, n)` lives in `gmputils`, beside
`mpfr_value` -- the value layer both formats and contexts depend on -- and
`Context._round_prepare` calls it with `round_params()`.  `_neighbors`
calls `RealFloat.round` directly, never a context, so `Format` depends on
nothing above it.  The neighbors come back without the rounding's flags.
Where a format has no `±infval` the test takes its range's end instead:
the exponential format has no lower neighbor below its least value, and
an unsigned fixed format's `−infval` is one quantum below zero.  The test
fails if the bound check is dropped or RTN becomes RTZ.  `_neighbors` is
superseded by Phase 4.

### Phase 3 - Fractional ordinals and distance

`to_fractional_ordinal` through `_neighbors` -- linear,
`±infval` its ends, beyond and non-finite raising, `round`'s inputs;
`dist` on `OrdinalFormat` and `OrdinalContext`; `metrics.ordinal_error`
through `dist`.

Test: one property test -- `dist`'s sign matches the comparison, and off
the format `dist(x, y1) · (y2 − y1) = x − y1`.

    .venv/bin/python -m pytest -q tests/unit/number tests/unit/libraries

**Done.**  `to_fractional_ordinal` and `dist` are defined once, on
`OrdinalFormat`; the six per-format interpolations went, and with them
`MPBFloatFormat`'s counting past `infval`.  The interpolation takes `x`
exactly (`_exact`), not its re-roundable stand-in, so a non-dyadic `x`
gives an exact fractional ordinal.  `ordinal_error` still converts its
inputs to `Float` first, so its result stays dyadic.
`test_to_fractional_ordinal_common`, which expected an answer for every
finite `x`, went: beyond `±infval` there is none, and `test_dist` covers
the rest.  `test_dist` fails if the interpolation is replaced by a
constant.

### Phase 4 - Neighbors in the value layer

`RealFloat.next_*(p, n)` (`reals.py`) off the system: RTP, RTN, RAZ, RTZ,
without flags; on the system, and with no `(p, n)`, unchanged.
`ExpFormat.unbounded_params()` becomes `(1, emin − 1)`: with `n = None`,
`RealFloat.next_*` fall back to the value's own representation, which steps
`2^e` toward zero to 0.  `OrdinalFormat._neighbours` goes;
`to_fractional_ordinal` takes `x`'s ordinal where it has one, else
interpolates between `x.next_down(p, n)` and `x.next_up(p, n)`, each
checked by `to_ordinal` (see Open items).

Test: `test_neighbours` becomes a test of the extension -- off the system,
`x.next_down(p, n) < x < x.next_up(p, n)`, adjacent on it -- and
`test_dist` takes the pair from `next_*`.

    .venv/bin/python -m pytest -q tests/unit/number

**Done.**  No check-then-round: `normalize`'s body became `_normalize(p,
n) -> (RealFloat, exact)`, which truncates the digits it cannot keep, and
`normalize` raises where it was inexact, as before.  The steps normalize
through it: away from zero is one step from the truncated value (RAZ where
inexact), toward zero is the truncated value itself where inexact (RTZ),
else one step.  Representable inputs take the same path as before.  An
existing bug went with it: a zero stepped by an amount that depended on
how it was written (`next_up(0; p=1, n=0)` was 4 for `exp=3`); it now
steps by `2^(n+1)`, and with no `(p, n)` still by `2^exp`.  Each format's
`to_ordinal` became `_ordinal(x) -> int | None` under one shared
`to_ordinal`, so "has no ordinal" is always a `ValueError`.  The test of
the extension is `TestRealFloatNext` in `test_real_float.py`; the domain
check moved from the deleted `test_neighbours` into `test_dist`.  Each
fails if `next_towards_zero` steps where inexact, or RAZ becomes RTZ.

### Phase 5 - The format's `next_*`

The five operations become `x.next_*(p, n)` and the cut, plus the zero
rule, `next_towards(x, x) = x` and `next_towards_zero(±0) = ±0`; they
accept any finite `x` that `round` accepts, and non-finite inputs raise
(which turns the `−∞` crash into a stated error).  Ordinal stepping
(`_next_towards`) goes.  `Context` and `Float` widen their signatures.

Test: one table on FP32 (`max`, `±infval`, `±0`, `±min`, `±∞` and NaN
raising, `next_towards(x, x)`), plus two context variants -- no `−0`, and
no infinities (`next_up(max)` still `infval`) -- and one property test,
parametrized over rounding modes: the rounding identity, and
`dist(next_up(x), round_down(x)) = 1`.

    .venv/bin/python -m pytest -q tests/unit/number/test_context.py

**Done.**  Each operation is `_value(_prepare(x).next_*(p, n))`:
`_prepare` converts `x` (`round_prepare`) and rejects non-finite input,
`_value` applies the zero rule and the cut.  `next_towards` takes `y` as an
exact rational, or an infinity for a direction; `y == x` returns `x` as
`_prepare` gives it -- exactly, for a dyadic `x`.  `_next_towards` went.
The property test checks the rounding identity on directed modes exactly
and on the rest by membership, and `dist(next_up(y1), y1) = 1`.  It fails
if the zero rule is dropped, or if `next_up` steps from the value below.
It also caught a Phase 4 bug: `to_fractional_ordinal` gave every zero
ordinal 0, but the exponential format has no zero; a zero now asks the
format like any other value, and `_step_ordinal` went with it.

### Phase 6 - Ulps

`ulp_up`, `ulp_down`, `ulp_above`, `ulp_below` on `OrdinalFormat`, which
`Context` and `Float` delegate to.

Test: one property test -- each ulp is the gap its identity names, and
raises exactly where its neighbor does -- and the edges (`max`,
`±infval`, `±0`, `±∞`, NaN).

    .venv/bin/python -m pytest -q tests/unit/number/test_context.py

**Done.**  `ulp_up(x) = next_up(x) − _rounded(x, next_down)`, where
`_rounded` is `x` itself if it has an ordinal and otherwise its step;
`ulp_down` mirrors it; `ulp_above`/`ulp_below` pick by `x`'s sign (a zero's
gap toward zero raises; away from it, the least value).  `Float`
subtraction is exact, so the gap needs no helper.  The edges: `ulp_up(1) =
2^-23`, `ulp_down(1) = 2^-24`, `ulp_up(max) = ulp_down(infval) = 2^104` on
FP32.

### Phase 7 - One vocabulary for directions

`next_away_zero`/`next_towards_zero` become `next_above`/`next_below`, so
`next_*` and `ulp_*` name the four directions alike: `up` toward +∞, `down`
toward −∞, `above` away from zero, `below` toward zero (magnitude, not
value).  `next_towards(y)` keeps its name, as C's `nextafter`.  On
`OrdinalFormat`, `Context`, `Float` and `RealFloat` -- one vocabulary at
both layers -- without aliases; `RealFloat`'s internal callers follow
(`infval()` in three formats, `EFloatFormat`'s `maxval`, `AbstractFormat`,
`SplitRound`'s probes).

**Done.**  A whole-word rename across the code and tests, `RealFloat`'s
private `_next_away`/`_next_towards` with it (`_next_above`/
`_next_below`); `next_towards(y)` and every other `towards` untouched.  Each
renamed docstring already names its direction -- "away from zero",
"towards zero" -- so the magnitude meaning needs no note.

### After the last phase

- `HISTORY.md` at the next release: `allow_inf` and the ordinal `infval`
  flag removed; `next_up(max)` is `infval`; the operations accept
  unrepresentable `x` and raise on non-finite ones; the zero and
  `next_towards` edges change; `dist` and the ulps added.
- `docs/source/libraries/metrics.rst`: `ordinal_error` through `dist`.
- `docs/todos/unfold-rto.md`: record that a neighbor is a strict directed
  rounding (it differs from RTP/RTN only on representable values).
- Full suites and lint, once:

      .venv/bin/python -m pytest -n 4 tests/unit
      .venv/bin/python -m tests.infra
      make lint

## Open items

### How does `to_fractional_ordinal` tell a value from an `x` off the system?

It takes `x`'s ordinal if `x` has one (a value, or `±infval`), and
otherwise interpolates between `x`'s two steps.  `to_ordinal` already
decides which `x` have an ordinal, by raising for the rest.

- **(a)** Each format's `to_ordinal` becomes `_ordinal(x) -> int | None`,
  and one shared `to_ordinal` raises on `None`.  Explicit; touches six
  formats.
- **(b)** `try: to_ordinal(x)` / `except ValueError`.  No other change, but
  an exception stands for "not a value".
- **(c)** `representable_in(x) or x == ±infval`.  Not every format has both
  `±infval`, so special cases.

Provisional: (a).
