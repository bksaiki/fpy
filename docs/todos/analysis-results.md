# Analysis results: one result object per analysis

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

## Context

Most analyses return one result object with named fields, named for the
analysis: `TypeInfer` returns a `TypeAnalysis`, `Alias` an `AliasAnalysis`.
A few return a bare value, and a few results break the naming.

| entry point | returns today | after |
|---|---|---|
| `LiveVars.analyze` | `set[NamedId]`, live on entry | `LiveVarsAnalysis(live, live_at_join)` |
| `LiveVars.analyze_joins` | `dict[Stmt, frozenset[NamedId]]` | removed: `live_at_join` of the above |
| `DefAnalysis.analyze` | `dict[StmtBlock, set[NamedId]]` | entry `Defs`, result `DefsAnalysis(blocks)` |
| `Purity.analyze`, `analyze_expr` | `bool` | `PurityAnalysis(pure)` |
| `SyntaxCheck.check` | `set[NamedId]`, the closure names the body uses | `SyntaxCheckAnalysis(free_vars)` |
| `PartialEval.apply` | `PartialEvalInfo` | `PartialEvalAnalysis` |
| `Escape.analyze` | `EscapeSummary` | `EscapeAnalysis` |

`SyntaxCheck`'s walk checks definite assignment -- every name read is bound
on every path -- and collects, as it goes, which of the given free variables
the body references, callees included.  Only the decorator reads that set
(2 of 33 calls); the rest call `check` as an assertion.  `LiveVars` would
give a different set -- it skips a call's function name -- so the
collection stays where it is, named by a result object.

## Design

- **A result object with named fields**, even with one field.  It need not
  be a dataclass: `ReachingDefsAnalysis`, `DefineUseAnalysis` and
  `ContextUseAnalysis` are plain classes and stay so.
- **Naming:** an entry point is `X`, or `XInfer` for an inference; its result
  is `XAnalysis`.  Entry-point method names (`analyze`, `check`, `infer`,
  `apply`) are out of scope.
- **`LiveVars` and `SyntaxCheck` keep their semantics.**  Only what they
  return changes.

## Phases

### Phase 1 - A regression net for `LiveVars`

`LiveVars` has no unit tests; its callers test it only indirectly.  Add
`tests/unit/analysis/test_live_vars.py` pinning today's behavior: live-in of
a function (arguments removed), a block, an expression; assignment and
indexed assignment; `if` with and without `else`; `for`, `while`, and
comprehensions; `live_at_join` after an `if` and at a loop head (through
`analyze_joins`); an attribute base counted; a callee not counted.

Separate so Phase 2 shows it changes nothing.

    .venv/bin/python -m pytest -q tests/unit/analysis/test_live_vars.py

**Done.**  22 tests, one class per kind of construct (`TestFunction`,
`TestExpression`, `TestStatements`, `TestJoins`); each passed against the
code as it is.  Two pin behavior worth knowing: a dead store still reads its
operand (`y = x; y = 1` leaves `x` live), and only `if` and loop statements
appear in `live_at_join`.

### Phase 2 - `LiveVarsAnalysis`

`fpy2/analysis/live_vars.py`: `LiveVarsAnalysis` with `live: set[NamedId]`
and `live_at_join: dict[Stmt, frozenset[NamedId]]` (empty for an expression),
returned by `LiveVars.analyze`; `analyze_joins` removed.  Export it from
`fpy2/analysis/__init__.py`.  Callers read `.live`:

- `transform/hoist_invariant.py` (3), `transform/hoist_scale.py` (2),
  `transform/comp_to_loop.py` (3), `rewrite/pattern.py` (2),
  `backend/triton/emitter.py` (1)
- `analysis/reaching_defs.py`: `live_at_join` from the result
- tests: `test_hoist_invariant.py`, `test_hoist_scale.py`, Phase 1's file

No behavior change.

    .venv/bin/python -m pytest -n 4 -q tests/unit/analysis tests/unit/transform tests/unit/rewrite tests/unit/backend/triton

**Done.**  `LiveVarsAnalysis` is a dataclass; `ReachingDefs` still reads
`live_at_join` only for a function.  One test added: an expression's
`live_at_join` is empty, which `analyze_joins` could not express.

### Phase 3 - `SyntaxCheckAnalysis`

`analysis/syntax_check.py`: `check` returns `SyntaxCheckAnalysis(free_vars)`,
exported from `fpy2/analysis/__init__.py`.  `decorator.py` reads
`.free_vars`; the other 31 callers discard the result and are unchanged.

    .venv/bin/python -m pytest -n 4 -q tests/unit/analysis/test_syntax_check.py tests/unit/test_free_vars.py tests/unit/test_fpc_import.py tests/unit/rewrite tests/unit/transform

**Done.**  `SyntaxCheckAnalysis` is a dataclass beside `_Ctx`.
`TestFreeVars` in `test_syntax_check.py` pins the result (callee and
attribute base counted, an unreferenced name dropped), which no test read
directly before.  The planned command named a `tests/unit/frontend` that
does not exist; the decorator's free variables are tested in
`tests/unit/test_free_vars.py`.

### Phase 4 - `Defs` and `Purity`

- `analysis/defs.py`: entry `DefAnalysis` renamed `Defs`; result
  `DefsAnalysis(blocks)`.  Callers: `reaching_defs.py`,
  `transform/unnest_context.py`, `tests/infra/analysis/defs.py`.
- `analysis/purity.py`: `PurityAnalysis(pure: bool)` from `analyze` and
  `analyze_expr`.  Callers: `purity.py` itself, `const_fold.py`,
  `dead_code.py`, `hoist_invariant.py`, `hoist_scale.py`, `simplify_if.py`,
  `unnest_context.py`, `tests/infra/analysis/purity.py`,
  `test_recursion_guard.py`, `test_dead_code.py`.

Mechanical; together because neither changes behavior.

    .venv/bin/python -m pytest -n 4 -q tests/unit/analysis tests/unit/transform

**Done.**  Both are dataclasses.  `Purity`'s recursive call reads `.pure`;
`simplify_if.py` only names `Purity` in a docstring.
`test_recursion_guard.py`'s cycle test calls `Purity.analyze` for its error
alone; its comment about returning a `bool` went.  `tests/infra/analysis`'s
`defs.py` and `purity.py` run clean.

### Phase 5 - Renames

`PartialEvalInfo` to `PartialEvalAnalysis` (`partial_eval.py`, `array_size.py`,
`context_use.py`, `format_infer/analysis.py`, `const_fold.py`,
`lift_context.py`, `specialize.py`); `EscapeSummary` to `EscapeAnalysis`
(`escape.py`, `alias.py`, `specialize.py`, `backend/cpp/compiler.py`,
`backend/cpp/unbox.py`).  Both exported from `fpy2/analysis/__init__.py`.

    .venv/bin/python -m pytest -n 4 -q tests/unit/analysis tests/unit/transform tests/unit/backend

**Done.**  A whole-word rename across the 12 files.  Prose about escape
*summaries* and `Alias.analyze`'s `summaries=` parameter keep the word: it
names their role.

### After the last phase

- `docs/source/dev/ast.rst`: the `autoclass` entries for the new result
  classes and `Defs`; `fpy2/ast/accessors.py:141` and
  `tests/unit/ast/test_visitor.py:5` if their mention of `LiveVars` changes.
- `HISTORY.md` at the next release: every changed return type and rename
  is breaking.
- Full suites and lint, once:

      .venv/bin/python -m pytest -n 4 tests/unit
      .venv/bin/python -m tests.infra
      .venv/bin/python -m tests.infra.backend.cpp
      make lint

## Open items

None: callees stay out of `LiveVars` (`SyntaxCheck` keeps collecting free
variables), and `EscapeSummary` is renamed.
