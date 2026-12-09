# Roadmap: algebraic rewrites

`hoist_invariant` (`fpy2/transform/hoist_invariant.py`) and `hoist_scale`
(`fpy2/transform/hoist_scale.py`, over `sum`, `max` and `min`) are done. One
item is left.

## REAL-gated power identities in `ConstFold`

```
2**a * 2**b        ->  2**(a+b)
2**k * (2**-k * x) ->  x
```

`ConstFold` is partial evaluation, so a symbolic `2 ** k` is inert today. Not
needed by any current schedule: after `hoist_scale` no `2**k * 2**-k` adjacency
survives in `fused_sum`. A gated rule set inside `ConstFold`, not a new pass,
since it is pure expression-level folding.

**Side conditions.**

- **Exact scope** (`RoundingScopes.is_exact` in `fpy2/transform/utils.py`,
  false on a symbolic scope). Under a rounding context each operation rounds
  separately and the exponent range differs.
- **`k` finite.** Even under `REAL`, at `k = inf` the second rule computes
  `inf * (0 * x) = inf * 0 = NaN`, not `x`; `k = -inf` fails the same way.

### Why not a `@pattern` rule

`fpy2.rewrite` is context-blind: a pattern binds expressions, not scopes, so it
cannot state either condition and fires silently. The same failure for
`hoist_scale`'s rewrite, `sum([c * e for x in xs]) -> c * sum([e for x in xs])`,
under `fp.FP32`:

| `xs` | `c` | before | after |
|---|---|---|---|
| `[1e20, 1.0, -1e20]` | `3` | `0` | `6.01226e12` |
| `[1.0, 1.0, 1.0]` | `1e30` | `3.000000196258126e30` | `2.999999894026671e30` |

So each rule is a transform that can **decline**.
