# Array-size analysis: symbolic sizes

`array_size` tracks sizes as `int | NamedId | None` (`ArraySize`): a size
variable is a `NamedId` standing for a run-time length, and two lists proven
the same length share one.  Equalities come from arguments and free variables
(one variable per outer dimension), strict `zip` (any concrete input pins the
others), and an `assert len(xs) == len(ys)` not nested in an `if` or loop.
Calls adopt only *concrete* callee sizes.

Consumers: `size_eq` (value classes, `HoistScale`) compares two sizes, known
or symbolic; the C++ backend and `Specialize` read concrete sizes only (a
symbolic size is a per-run gensym, so it can name neither a
`std::array<T, N>` nor a specialization).

## Design decisions not to re-propose

- **No optimistic loop-phi merge.** Merging the pre-loop and post-body
  variables assumes the body preserves length, which `ys = ys[1:]` violates.
  The ordinary join is sound: a size-preserving body re-propagates the same
  variable, and a size-changing one joins to `None`.
- **Convergence needs the union-find in the check.** A merge does not change
  the `NamedId` stored in `by_def`, so bound stability alone can end the
  fixpoint an iteration early; `_uf_changes` must be stable too.

## Remaining work

- **`format_infer` `Sum`:** fall back to a run-time-bounded loop when the
  size is a size variable rather than an `int`.

## Caveats for consumers

- **Size variables are per `analyze` call.** Two runs mint unrelated
  variables, so a consumer holding results from two runs must not compare
  them.
- **`Empty(m, n)` mints one variable per dimension**, keyed by position, so
  one `Expr` used as two dimensions is fine.

## Out of scope

- Arbitrary integer expressions (`len(xs) + 1`, `2 * len(xs)`): linear
  arithmetic, not equivalence.
- Interprocedural symbolic sizes.
