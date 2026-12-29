# Digit-bound inference

Relational bounds on the precision of a value rounded at a run-time position
(`fpy2/analysis/digit_bound/`), by bounded symbolic execution: one abstract run
of the function builds one constraint system, and each bound is a search over
solver checks.  Format inference reads the bounds after its first pass
(section 7).  This document is the contract: each rule states its
**obligation**, what must hold of every execution for what it states to be
valid.  A rule the code applies with no obligation here is a bug in this
document.

## 1. Problem

A rounding under a context whose position is computed at run time,
`with MPFixedContext(n): y = round(x)` with `n = max(es) - F - 1`, has a format
no non-relational domain can bound: `n` ranges over hundreds of values and so
does `x`'s exponent, but they move *together*.  The analysis bounds the
**precision** of such a value -- the digits between its leading digit and its
last -- by tracking linear relations between integer exponents.

## 2. Concrete semantics

**Numbers.**  For a real `v`: `E(v) = floor(log2 |v|)` (`logb`) for finite
non-zero `v`, `E(0) = -inf`, `E(v) = +inf` for an infinity or NaN; `G(v)`, its
last digit, the largest `g` with `v` a multiple of `2^g`, for finite non-zero
`v`, else `+inf`; `P(v) = E(v) - G(v) + 1`.

**Rounding.**  Every operation rounds under the context active where it runs:
`y = rnd_C(op(args))`, integer arithmetic and `logb` included.  `sum(xs)` is a
left fold: `n - 1` roundings for `n` elements, none for one.  A context may
overflow (to an infinity, wrapping, saturating, raising), underflow, round
stochastically, or take parameters known only at run time.

**Executions.**  A definition nested in binders -- `for` and `while` loops,
comprehension clauses -- takes one value per iteration vector that ran.  An
instance **exists** only where its statement ran.

**Lists are references.**  A list value is a reference to a heap object.
`ys = xs` copies the reference; `ys[k] = v` changes the object, and so what
every reference to it reads; a callee receives the caller's objects; `for x in
xs` reads the live object.  `alias.py` computes **regions**, which references
may share an object (over-approximate).

## 3. The abstract state

**Numbers.**  A number is its kinds -- `fin`, `nan`, `z` (zero), and where
known `neg` -- formulas over the run, and, where it has digits (finite and
not zero), the positions `msb`, exactly `E(v)`, and `lsb`, exactly `G(v)`.  An
integer the program computes with (an index, a length, a `logb`) is followed
exactly: `val`, with flags `lim` for "not `-inf`" and "not `+inf`".  What is
known outright stays a Python value (`int`, `bool`, `Fraction`); only what
depends on the run reaches the solver.

**The guard.**  The conditions under which evaluation runs.  `state(c)` holds
outright, `hold(c)` where the guard does, `assume(c)`: the program goes on
only where `c`.  `truth(c)` is decided syntactically (in force, or settled),
never by the solver.

**Lists.**  A list *object* is what names, elements and arguments refer to;
`heap[obj]` is its *contents*, a function from an index term to an element,
with a length (an `int` or a term).  A store replaces the contents, so every
name for the object reads it.  An element is made when first read, at
whatever index term, and named by uninterpreted functions of the index
(`reify`): two index terms equal at run time name equal values.  A parameter
that is a list of lists of unknown length makes a row for each index term it
is read at; two terms may name one row, so a row is read-only (`frozen`), and
`Lists.rows` records, for each list-of-lists parameter, the lists it may hold.

**Concretization.**  A run is in the system's concretization iff some model of
the system agrees with it on every expression it evaluated: each evaluation's
kinds and positions are the run's value's, at every run of it the evaluation
stands for.

## 4. Rules

### Exact operations

Each rule states a relation between operands and result that is **total** --
whatever the operands, some result satisfies it -- and states it outright.
Positions are constrained, and read, only where their number has digits.  The
same operation on the same operands is one value (`once`).

| construct | where both have digits |
|---|---|
| `a * b` | `lsb = lsb(a) + lsb(b)`; `msb(a) + msb(b) <= msb <= msb(a) + msb(b) + 1`, `+ 0` where one operand is a single digit |
| `a + b`, `a - b` | `msb <= max(msb(a), msb(b)) + 1`; `lsb >= min(lsb(a), lsb(b))`, equal where they differ; the wider operand keeps its top digit unless the other comes within one |
| `logb(x)` | `val = msb(x)` |
| `2 ** n` | `msb = lsb = val(n)` |
| `max`, `min` of integers | `val` at least (at most) each operand's, and one of them where every one is finite |

A zero addend leaves the other's digits; kinds follow IEEE.  Obligation: each
row is a theorem of the exact operation.

### Rounding

One rule, read off the context.  The context's *format* is what it keeps: a
precision, a least position, the largest values.  An operand is of exactly one
case -- NaN, an infinity, zero, a sign the format lacks, below the smallest,
past the largest, or none -- and what the context does in each is **asked of
the context**: it rounds one such operand, and the answer is taken as what it
does with all of them.  No context class is named.  Where the result has
digits, rounding keeps the operand's: `lsb(y) >= lsb(x)`, `msb(y) >= msb(x)`,
`msb(y) <= msb(x) + 1` (`+ 0` where the mode never carries) or the smallest
value, `lsb(y) >= least`, `lsb(y) >= msb(y) - p + 1`, `msb(y)` at most the
top, and `y = x` where `x` is in the format.  A rounding format inference
proves exact is skipped.  Obligation: the probe's answer holds for every
operand of its case, and the kept facts are theorems of rounding.

### Format inference's facts

A parameter is some value of its format: an integer-only format makes a
followed integer bounded by its range, any other a number whose kinds and
positions the format allows.  A value made from nothing (`ANY`: a forgotten
name or list) becomes a fresh number where it is read, and what format
inference has at that read -- range, `logb` range, grid, precision,
finiteness -- is stated of it (`resolve`, `known`).  Obligation: format
inference's formats contain every value.

### Aggregates

`max(xs)`, `min(xs)` and `any`, `all` relate the result to every element; a
fact about every element is kept as such (`Elements.every`) and stated at the
index terms where it can matter (`saturate`): those at which the system reads
an element it is built from, up to `GENERATIONS` generations of terms -- the
instantiation set of the array property fragment.  An exact `sum`, or one
rounded onto a grid with no top, is bounded by its widest element plus the
carries, `ceil(log2 n)`, on a witness, and has digits no finer than its finest
element; any other `sum` is followed partial sum by partial sum up to
`SUM_UNROLL` elements, else unknown.  Obligation: the witness is some element,
and an instantiated fact holds at its index.

### Lists

A store `xs[k] = v` makes the contents "element `j` is `v` where `j = k` and the
tests around the store hold, else the old one"; a read where the patch is
decided reads the arm directly.  A store into a row of a list of lists of
unknown length, into a list that may be any list, or into a host list is
refused (the statement is abandoned).  A merge of branches is `a if c else b`
-- a list, `Either(c, a, b)` -- and a number merging more than `ARMS` arms is
joined to `ANY`.  Obligation: an element is what the last store to its index
left, or what the list was made with.

### Control

- **Branches** evaluate both arms, each under its test, and join the names; a
  store needs no joining.  `return` clears the frame's "not yet returned"
  condition, and what follows runs where it still holds.
- **A `for` loop**, in the first way that applies:
  - a **map loop**, once at a generic index `g`, where no iteration sees what
    another left: no name read before the iteration binds it (checked by
    poisoning them), each list that changes stored into at `a*g + c` (`a =
    +-1`, `c` older than `g`) and read only there, and each list the body
    forgot never read -- for a list of rows, none of its rows read -- which
    is forgotten after the loop.  Another iteration is evaluated only where
    something reads it; what the body leaves in a name is the last
    iteration's, worked out where read.
  - **unrolled**, iteration by iteration, up to `UNROLL` iterations while the
    loop states at most `BUDGET` formulas;
  - the **loop rule**: what the body can change forgotten, the body once from
    that state at some element, then forgotten again.
- **A `while` loop** is unrolled while its test is known to hold, then the
  loop rule, after which its test fails or it returned.
- **An abandoned statement** -- something in it has no rule -- forgets what it
  binds and what it can store into, and nothing is said of its expressions.
- **What a statement can store into** (`stored`): the lists its names hold on
  entry, for each name it stores through that is live on entry (another holds
  a list it made); for a store through a row of a list of lists of unknown
  length, or through a name it binds to `out[k]` of a list-of-lists parameter
  nothing else was stored into, only that list's rows -- it keeps which rows
  it holds; anything else, every list.

Obligation: a forget covers every list the statement can change; a map loop's
generic iteration stands for every iteration.

### Calls

A call is evaluated in the caller's system, its callee's body under the
call's guard, or, where the callee states more than `WORK` formulas on its own
(measured once per list lengths it is passed, apart), **apart**: the callee analysed on its own, the result
unknown, and what it writes forgotten.
`Specialize` keys a specialization by the call's runs (`DigitBoundParams`), and
the specialization's analysis resumes the caller's system with each run's
arguments, so it holds under the relations of the calls reaching it.

## 5. Queries and soundness

A bound of an expression is the maximum, over every evaluation that stands
for runs of it, of the position asked about, under that evaluation's guard
and where it has digits: `mag`, the greatest `msb`; `-exp`, the greatest
`-lsb`; `prec`, the greatest `msb - lsb + 1`, each capped by format
inference's.  An expression that is an integer on every run, or in an
abandoned statement, gets none.  Facts about every element are saturated
before each query.

**Search.**  A maximum is found by refutation, "can the term reach `k`?",
monotone in `k`: first the last model's value, where z3 still holds a model in
which the query's literals are true (past the cap, the cap is the answer);
then the cap (reached, that is the answer); then a new model's value past the
floor and the last model's; then, with no cap, a nearer top in doubling steps
up to `BIG`; then halving.  Only refutations are relied on: an undecided check reads
as reachable.

**Theorem.**  For any run on inputs in their declared formats, if format
inference's formats contain every value, the run is in the concretization of
the system; so every rounding's value with digits has `P(y) <= prec(y)`.

## 6. The encoding

Terms are affine over integer atoms -- variables, applications of
uninterpreted functions, if-then-else terms -- and formulas are comparisons
(`term <= 0`, `term = 0`) under `and`, `or`, `not`, implication, equivalence and
choice, over literals.  A `TermManager` builds each node once and folds
constants.  The `Solver` protocol: `assume(formula)`, `satisfiable(assuming)`,
`reaches`, `find`, `maximize(objective, assuming, floor, ceil)`.

The backend keeps **components**: formulas sharing an atom or a literal are
one, each its own incremental z3 solver, and a query asks its objective's
component alone.  Interval bounds propagated from comparisons stated outright
refute a query past them without a check.  Each check has a time limit; one
that runs out degrades its query.

## 7. The product with format inference

Format inference's first pass gives the view: types, contexts, formats by
expression, definition and call, integer and `logb` ranges, finiteness, which
roundings are exact.  The interpreter runs once over the function in that
view, and format inference's second pass meets each rounding's format with
the bounds.  Nothing is restated: one run, one system.

Obligation: the first pass's formats contain every value, so every fact read
from them is true.

## Design decisions

- **No bound on an integer-valued expression**: format inference has its
  range.  Answering the 319 such sites on the MMA-Sim designs gave the same
  C++ and 20% more time.
- **No value-class facts**: stated as facts they changed no final format.
- **One run, no rounds**: the analysis reads format inference's first pass
  and is not restated as format inference tightens.
- **An undecided search answers format inference's cap**, not `inf`.
- **A store into a host list is refused**: foreign values are immutable,
  contents included.
- **`ARMS` counts arms additively** (a merge, its arms' together; a rule's
  result, its largest operand's).  The product of the operands' counts joined
  independent flushes summed in `amd.cdna2.bf16_1k` and loosened its formats.
- **`WORK` counts the callee's own formulas**: counting the whole system made
  a call's precision depend on what came before it (`fdpa`'s cheap
  `fused_sum` went apart after a large `fdpa_special_vals`); keyed on call
  depth, the same programs ran 12x slower or lost cross-call bounds.  Its
  value, 300, sends `fdpa_special_vals` (whose result has no digits) apart;
  function summaries would make it unnecessary.  It is measured on the
  lengths of the lists passed, since a loop unrolls once per element: from
  declared types, `fdpa_special_vals` before `Specialize` gives its list a
  length measures 24 (326 at its 16 elements), so it ran in `fdpa_nested`'s
  system, tripling it and timing out z3.
- **A specialization keeps its caller's analysis** alive through
  `Specialize`, to resume its system (peak memory on the designs: 150 MB).
- **z3, by bisection**, is the only backend in the library; `Optimize`
  (z3-opt) and cvc5 live in `evaluation/sensitivity` for comparison.
- **Terms are built through z3's C interface**: their operands are
  well-sorted by construction, so the Python layer's conversion and checks of
  each are skipped (solver time 0.74 on the designs).
- **A search reads the last model only where z3 still holds it**: taking
  every satisfiable model cost more than it saved.

## Open questions

- **A join past `ARMS`** keeps only format inference's facts (`scan` loses its
  19 digits past the bound); a relational join -- the greatest `msb(v) - x`
  and `x - lsb(v)` for each integer `x` in scope -- would keep a carried
  value's grid, but needs the solver during the run.
- **The loop rule** forgets what the body changes, so a value carried across
  iterations keeps only format inference's facts: a running maximum past
  `UNROLL` iterations gets its format's 24 digits.
- **The knobs** (`UNROLL`, `BUDGET`, `WORK`, `GENERATIONS`, `SUM_UNROLL`, `ARMS`):
  each is keyed on the construct it limits, but its value is chosen, not
  derived.
- **Function summaries** for a call analyzed apart, which today loses
  relations both ways: its result is unknown, and its specialization is
  analyzed without its caller's.  The callee analyzed once, apart, gives
  difference bounds on its result against its parameters -- the greatest
  `msb(ret) - x` and least `lsb(ret) - x` for each integer parameter `x`, and
  against a list parameter's widest element on a witness index (a `sum`'s
  `msb(ret) <= msb(xs[w]) + c`) -- stated at each call with the arguments
  substituted.  `fdpa` (blocks of rounded products summed on a grid
  `max_e - P`, 32 products a block) needs both: past `WORK`, `fused_sum`'s
  spec needs 527 bits and the caller's `partial` 410.
- **Operations with no rule**: `round_at`, `dim`, `size` and a
  multi-dimensional `empty` abandon their statement.
- **A store into a row of a list of unknown length** abandons its statement:
  two index terms may name one row.  On the designs only Triton's output
  stores hit it, and letting them through changes no generated code.

## Speed

z3's checks are most of the queries' time; a satisfiable answer costs about
four times a refutation.  Measured on the designs and not worth it:

- Smaller components: a query's slice, even with guard variables left free,
  is nearly its whole component.
- Taking back a failed map loop: those loops state nothing.
- Deciding from its text that a loop is not a map loop, or liveness from the
  function's own analysis: under 0.1 s each, in all.
- Keeping more models than the last, or other search orders: z3's work does
  not fall.

## Status

Checked by `tests/unit/analysis/digit_bound_oracle.py`, which runs each program
on adversarial inputs and holds every value against the bounds and the system,
and by its generators; and on the MMA-Sim designs, against `main`'s analysis,
through both backends (`evaluation/compilation/compile_times.py --dump`).
