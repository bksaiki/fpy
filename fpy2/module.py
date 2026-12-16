"""
A module: a collection of functions registered for compilation.
"""

from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from typing import Any

from .analysis import CallGraph, CallGraphAnalysis
from .ast import Call, FuncDef
from .ast.visitor import DefaultTransformVisitor
from .function import Function
from .number import Context
from .transform.cursor import EditLog
from .types import Type


class _RebindCalls(DefaultTransformVisitor):
    """Rewrites a function body's ``Call.fn`` references according to an
    ``old Function -> new Function`` map.  Used by :meth:`Module.map` to point
    callers at their transformed callees; non-``Function`` call targets
    (primitives, builtins, ...) are left unchanged.  Returns its input when no
    target changes."""

    _mapping: dict[Function, Function]
    _changed: bool

    def __init__(self, mapping: dict[Function, Function]) -> None:
        self._mapping = mapping
        self._changed = False

    def _visit_call(self, e: Call, ctx: Any) -> Call:
        args = [self._visit_expr(arg, ctx) for arg in e.args]
        kwargs = [(k, self._visit_expr(v, ctx)) for k, v in e.kwargs]
        fn = e.fn
        if isinstance(fn, Function) and self._mapping.get(fn, fn) is not fn:
            fn = self._mapping[fn]
            self._changed = True
        return Call(e.func, fn, args, kwargs, e.loc)

    def apply(self, func: FuncDef) -> FuncDef:
        out = self._visit_function(func, None)
        return out if self._changed else func


def _same(a: FuncDef, b: FuncDef) -> bool:
    """Whether two programs are structurally equal, metadata included."""
    return a.is_equiv(b) and a.meta == b.meta


def _wrappers(root: Function, cg: CallGraphAnalysis) -> dict[FuncDef, Function]:
    """Each ``FuncDef`` in *cg*, the call graph of *root*, to its ``Function``:
    a callee's is the ``Call.fn`` at its call sites."""
    out = {root.ast: root}
    for calls in cg.call_sites.values():
        for call in calls:
            # CallGraph only records call sites with `Function` targets
            assert isinstance(call.fn, Function)
            out[call.fn.ast] = call.fn
    return out


@dataclass
class _Derived:
    """Memoized derivation of structural views (callees, callers, order)
    from the publics' ASTs.  Membership (`public` / `private` lists) is
    stored directly on :class:`Module` and not duplicated here."""
    order: list[Function]
    """all reached functions in global leaves-first order"""
    callees: dict[Function, list[Function]]
    """direct callees per function, source-order, deduped"""
    callers: dict[Function, list[Function]]
    """direct callers per function, discovery-order, deduped"""


@dataclass
class ModuleCallGraph:
    """A whole-module call graph.

    Like :class:`~fpy2.analysis.CallGraphAnalysis` but **multi-rooted** (the
    module's public entries) and keyed on :class:`~fpy2.function.Function` (so
    a module's actual wrappers are first-class).  Public-vs-private is baked
    in so callers can ask both "what does this function call?" and "is this
    function exported?" against the same object.
    """

    publics: list[Function]
    """the registered functions (deduped by identity)"""
    privates: list[Function]
    """internal callees reached only through the public entries"""
    callees: dict[Function, list[Function]]
    """direct callees per function"""
    callers: dict[Function, list[Function]]
    """direct callers per function"""
    order: list[Function]
    """all functions, leaves-first (callees before callers)"""

    _publics: set[Function] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # cached for ``is_public`` — Function is identity-hashable
        self._publics = set(self.publics)

    # --- queries ---

    def is_public(self, func: Function) -> bool:
        return func in self._publics

    def functions(self) -> list[Function]:
        """All functions in the graph (public + private)."""
        return self.publics + self.privates

    def callees_of(self, func: Function) -> list[Function]:
        return self.callees[func]

    def callers_of(self, func: Function) -> list[Function]:
        return self.callers[func]

    def __iter__(self) -> Iterator[Function]:
        """Iterate functions leaves-first (callees before callers)."""
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)

    def __contains__(self, func: object) -> bool:
        return func in self.callees

    # --- rendering ---

    def format(self) -> str:
        """An indented-tree rendering, one tree per public entry.  Shared
        callees are expanded once; later occurrences are marked ``(*)``."""
        lines: list[str] = []
        seen: set[Function] = set()
        for i, pub in enumerate(self.publics):
            if i > 0:
                lines.append('')
            self._format_node(pub, '', True, True, lines, seen)
        return '\n'.join(lines)

    def _format_node(
        self,
        func: Function,
        prefix: str,
        is_last: bool,
        is_root: bool,
        lines: list[str],
        seen: set[Function],
    ) -> None:
        revisit = func in seen
        marker = ' (*)' if revisit else ''
        connector = '' if is_root else '└─ ' if is_last else '├─ '
        lines.append(f'{prefix}{connector}{func.name}{marker}')
        if revisit:
            return
        seen.add(func)
        callees = self.callees[func]
        child_prefix = '' if is_root else prefix + (
            '   ' if is_last else '│  '
        )
        for i, callee in enumerate(callees):
            self._format_node(
                callee, child_prefix, i == len(callees) - 1, False, lines, seen,
            )

    def dot(self) -> str:
        """A Graphviz ``digraph`` rendering of the whole module.  Public
        entries are styled bold to distinguish them from private callees."""
        ids = {func: f'n{i}' for i, func in enumerate(self.order)}
        lines = ['digraph module_call_graph {']
        for func in self.order:
            attrs = f'label="{func.name}"'
            if func in self._publics:
                attrs += ', style=bold'
            lines.append(f'  {ids[func]} [{attrs}];')
        for func in self.order:
            for callee in self.callees[func]:
                lines.append(f'  {ids[func]} -> {ids[callee]};')
        lines.append('}')
        return '\n'.join(lines)


@dataclass
class ModuleEntry:
    """A public function registered with a :class:`Module`.

    *ctx* and *arg_types* are an optional monomorphization spec, consumed by
    the compiler when the module is compiled (they do not eagerly transform
    the function)."""

    func: Function
    name: str
    ctx: Context | None = None
    arg_types: tuple[Type | None, ...] | None = None


class Module:
    """A collection of functions for compilation.

    The stored state is:

    - ``_entries``: the ordered list of public *registrations* (one per
      ``add`` call; the same :class:`Function` may appear under multiple
      names).
    - ``_publics`` / ``_privates``: the deduplicated public and private
      function membership.  Both are populated eagerly by ``add``: each
      call walks the new public's call graph and appends every reachable
      private :class:`Function`.
    - ``_prev`` / ``_repair``: the module :meth:`map` or :meth:`update` built
      this one from, and each of its functions' version here, so a handle
      from an earlier module resolves to its function (:meth:`_resolve`).

    A module never changes a function it holds.  ``map`` and ``update`` keep
    every function they leave unchanged as the same object, so its memoized
    analyses carry over.

    Structural views (callees, callers, leaves-first order) are still
    derived from the publics' ASTs on demand (:meth:`_derive`, memoized
    and invalidated whenever ``add`` mutates the module)."""

    name: str | None
    _entries: list[ModuleEntry]
    _by_name: dict[str, ModuleEntry]
    _publics: list[Function]
    _publics_set: set[Function]
    _privates: list[Function]
    _privates_set: set[Function]
    _derived: _Derived | None  # memoized structural view; invalidated on `add`
    _prev: 'Module | None'
    """the module ``map`` or ``update`` built this one from"""
    _repair: dict[Function, Function]
    """each function of ``_prev`` still here to its version here"""

    def __init__(self, name: str | None = None) -> None:
        self.name = name
        self._entries = []
        self._by_name = {}
        self._publics = []
        self._publics_set = set()
        self._privates = []
        self._privates_set = set()
        self._derived = None
        self._prev = None
        self._repair = {}

    # ------------------------------------------------------------------
    # Registration

    def add(
        self,
        func: Function,
        *,
        name: str | None = None,
        ctx: Context | None = None,
        arg_types: Collection[Type | None] | None = None,
    ) -> None:
        """Register *func* as a public function of the module.

        Args:
            func: the function to register.
            name: export name; defaults to ``func.name``.  Must be unique.
            ctx: optional rounding context to monomorphize against.
            arg_types: optional per-argument types to monomorphize against;
                if given, its length must match the function's arity.
        """
        if not isinstance(func, Function):
            raise TypeError(f'expected a \'Function\', got {func!r}')
        if name is None:
            name = func.name
        if name in self._by_name:
            raise ValueError(f'module already has a function named {name!r}')
        if ctx is not None and not isinstance(ctx, Context):
            raise TypeError(f'expected a \'Context\' for ctx, got {ctx!r}')
        if arg_types is not None:
            if not isinstance(arg_types, Collection):
                raise TypeError(f'expected a collection for arg_types, got {arg_types!r}')
            arg_types = tuple(arg_types)
            if len(arg_types) != len(func.args):
                raise ValueError(
                    f'arg_types length mismatch for {name!r}: expected '
                    f'{len(func.args)}, got {len(arg_types)}'
                )

        entry = ModuleEntry(func=func, name=name, ctx=ctx, arg_types=arg_types)
        self._entries.append(entry)
        self._by_name[name] = entry

        # first registration: record as public, promoting a private
        if func not in self._publics_set:
            self._publics.append(func)
            self._publics_set.add(func)
            if func in self._privates_set:
                self._privates_set.discard(func)
                self._privates = [f for f in self._privates if f is not func]
            self._discover_privates(func)

        self._derived = None

    def _discover_privates(self, func: Function) -> None:
        """Walk *func*'s call graph and append every newly-reachable
        :class:`Function` to ``_privates``, in leaves-first order.
        Skips functions already registered as publics or privates."""
        cg = CallGraph.analyze(func.ast)
        fdef_to_func = _wrappers(func, cg)
        # ``cg.order`` is leaves-first; walking it preserves that order
        # in ``_privates``.  Skip the root (``func`` itself).
        for fdef in cg.order:
            if fdef is func.ast:
                continue
            callee_fn = fdef_to_func[fdef]
            if (callee_fn in self._publics_set
                    or callee_fn in self._privates_set):
                continue
            self._privates.append(callee_fn)
            self._privates_set.add(callee_fn)

    # ------------------------------------------------------------------
    # Lookup / iteration over the public entries

    def __iter__(self) -> Iterator[ModuleEntry]:
        """Iterate the public entries in registration order."""
        return iter(self._entries)

    def __len__(self) -> int:
        """The number of public entries."""
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def get(self, name: str) -> ModuleEntry:
        """The public entry registered under *name*."""
        return self._by_name[name]

    # ------------------------------------------------------------------
    # Membership and structural views

    def public(self) -> list[Function]:
        """The registered functions, deduplicated by identity, in
        registration order."""
        return self._publics[:]

    def private(self) -> list[Function]:
        """The internal functions, discovered through the call chains of
        the public entries at registration time.  Order is registration
        / discovery order — not necessarily leaves-first.  For a
        leaves-first walk, use :meth:`call_graph`."""
        return self._privates[:]

    def functions(self) -> list[Function]:
        """All functions in the module: public entries followed by the
        discovered private functions."""
        return self._publics + self._privates

    def specialized(self) -> 'Module':
        """Expand this module into a fully-monomorphized form: one entry per
        ``(FuncDef, calling-context)`` instantiation reached from a public
        entry, with cross-function calls rewired to the appropriate spec.

        Thin shorthand for :class:`fpy2.transform.Specialize`."""
        from .transform.specialize import Specialize
        return Specialize.apply(self)

    def call_graph(self) -> ModuleCallGraph:
        """The whole-module call graph: every public entry plus its
        transitively-called private functions, with edges keyed on
        :class:`Function`.  Raises :class:`CallGraphError` if any reachable
        sub-graph contains a cycle."""
        d = self._derive()
        return ModuleCallGraph(
            publics=self._publics[:],
            privates=self._privates[:],
            callees=d.callees,
            callers=d.callers,
            order=d.order,
        )

    def _derive(self) -> _Derived:
        if self._derived is None:
            self._derived = self._compute_derived()
        return self._derived

    def _compute_derived(self) -> _Derived:
        fdef_to_func: dict[FuncDef, Function] = {}
        order: list[Function] = []
        seen: set[FuncDef] = set()
        callees: dict[Function, list[Function]] = {}
        callers: dict[Function, list[Function]] = {}

        for f in self._publics:
            cg = CallGraph.analyze(f.ast)
            fdef_to_func.update(_wrappers(f, cg))

            # Translate this root's edges into Function-keyed module edges.
            # A given FuncDef's callees list is the same regardless of which
            # root's CallGraph produced it, so we skip if already merged.
            for caller_fd, callee_fds in cg.callees.items():
                caller_fn = fdef_to_func[caller_fd]
                if caller_fn in callees:
                    continue
                cees = [fdef_to_func[ce] for ce in callee_fds]
                callees[caller_fn] = cees
                callers.setdefault(caller_fn, [])
                for cee in cees:
                    callers.setdefault(cee, [])
                    if caller_fn not in callers[cee]:
                        callers[cee].append(caller_fn)

            # leaves-first within each root; merging across roots with a shared
            # `seen` keeps the union globally leaves-first (callee before caller)
            # and analyzes a shared callee once.
            for fdef in cg.order:
                if fdef in seen:
                    continue
                seen.add(fdef)
                order.append(fdef_to_func[fdef])

        return _Derived(
            order=order,
            callees=callees,
            callers=callers,
        )

    # ------------------------------------------------------------------
    # Per-function passes

    def map(self, fn: Callable[[Function], Function]) -> 'Module':
        """Apply *fn* to every function in the module, returning a **new**
        module.

        Functions are transformed in leaves-first order, and each caller's
        ``Call.fn`` references are rebound to the already-transformed callees
        before *fn* sees it -- so cross-function calls keep resolving (and a
        transform like ``FuncInline`` inlines the transformed callee bodies).
        The new module re-registers the public entries under their names and
        monomorphization specs; the privates are re-discovered by each ``add``.

        A ``FuncDef`` transform lifts as ``lambda f: f.with_ast(T.apply(f.ast))``.
        A function *fn* leaves structurally unchanged is kept as the same
        object, so its analyses stay valid.
        """
        return self._rebuild(fn, None)

    def update(self, func: Function, fn: Callable[[Function], Function]) -> 'Module':
        """Apply *fn* to *func* alone, returning a **new** module.

        *func* may be a version of a function from before earlier ``map`` and
        ``update`` calls; it resolves through them.  Callers are rebuilt to call
        the new version, keeping their cursors; every other function keeps its
        identity.  A callee *fn* inlines away drops out of the privates.

        Raises ``ValueError`` if *func* resolves to no function of the module.
        """
        return self._rebuild(fn, self._resolve(func))

    def _has(self, func: Function) -> bool:
        return func in self._publics_set or func in self._privates_set

    def _resolve(self, func: Function) -> Function:
        """*func*'s version in this module, through each recorded repair."""
        chain: list[Module] = []
        m: Module | None = self
        while m is not None and not m._has(func):
            chain.append(m)
            m = m._prev
        if m is None:
            raise ValueError(f'{func.name!r} is not a function of this module')
        for later in reversed(chain):
            if func not in later._repair:
                raise ValueError(f'{func.name!r} was removed from this module')
            func = later._repair[func]
        return func

    def _rebuild(self, fn: Callable[[Function], Function], only: Function | None) -> 'Module':
        """Apply *fn* to *only*, or to every function if ``None``."""
        old_to_new: dict[Function, Function] = {}
        for old in self._derive().order:  # leaves-first: callees before callers
            ast = _RebindCalls(old_to_new).apply(old.ast)
            if ast is old.ast:
                arg = old
            else:
                # rebinding `Call.fn` moves nothing, so cursors forward
                arg = old.with_edits(EditLog(old.ast, ast, exprs_preserved=True))
            if only is not None and old is not only:
                old_to_new[old] = arg
                continue
            new = fn(arg)
            if not isinstance(new, Function):
                raise TypeError(f'expected a \'Function\' from fn, got {new!r}')
            keep = _same(new.ast, arg.ast) and new.runtime is arg.runtime
            old_to_new[old] = arg if keep else new

        result = Module(self.name)
        for entry in self._entries:
            result.add(
                old_to_new[entry.func],
                name=entry.name,
                ctx=entry.ctx,
                arg_types=entry.arg_types,
            )
        result._prev = self
        result._repair = {o: n for o, n in old_to_new.items() if result._has(n)}
        return result
