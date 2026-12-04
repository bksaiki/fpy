"""
cpp backend: variable materialization.

:mod:`fpy2.analysis.storage_infer` says which definitions share one runtime
object and what format holds it.  This module answers what follows for a target
with *variables*: what each class is called, where it is declared, and whether a
name binds a reference to storage that already exists.

None of it is storage.  It is keyed by the same classes, but a target without
declarations or block scope has no use for any of it.
"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import reduce

from ...analysis import Definition
from ...analysis.define_use import DefineUseAnalysis
from ...analysis.reaching_defs import AssignDef, PhiDef
from ...ast.fpyast import (
    Argument,
    Assign,
    Ast,
    Expr,
    ForStmt,
    FuncDef,
    ListComp,
    ListRef,
    NamedId,
    Stmt,
    StmtBlock,
    Var,
)
from ...ast.visitor import DefaultVisitor
from .storage import CppStorage


@dataclass
class VariableAnalysis:
    """Where each storage class lives in the emitted source.

    A class declares at the nearest common dominator of its definitions: at
    the writer there, which declares and assigns (``declare_at_assign``), or,
    where no writer is (writers in both branches of an ``if``), just before
    that statement (``hoists_before``), every writer then reassigning.
    External classes -- an argument or free variable -- appear in neither; the
    signature or enclosing scope already declares them.

    Attributes:
        def_to_name:        the identifier each def reads/writes through.
        hoists_before:      anchor statement -> classes to declare before it.
        declare_at_assign:  AssignDefs that declare and assign in one go.
    """

    def_to_name: dict[Definition, str]
    hoists_before: dict[Stmt, list[Definition]]
    declare_at_assign: set[AssignDef]


class VariableAlloc:
    """Names and declaration sites for the classes :class:`StorageInfer` found.

    Naming per class: function-argument and free-variable defs anchor a class to
    the bare source name (the signature already declares it under that name).
    Other classes for the same source name pick up numeric suffixes (``x_1``,
    ``x_2``, ...).
    """

    @staticmethod
    def assign(
        func: FuncDef, def_use: DefineUseAnalysis, storage: CppStorage,
    ) -> VariableAnalysis:
        """Name and place every class of *storage*."""
        def_class = storage.def_class
        class_members = storage.class_members
        all_source_names = {str(d.name) for d in def_class}
        class_to_name: dict[Definition, str] = {}
        claimed: set[str] = set()
        external_classes: set[Definition] = set()

        # External classes claim the bare source name.  Args and free
        # variables introduce one def each per name, so at most one external
        # class exists per source name.
        for c, members in class_members.items():
            if _is_external(members):
                src = str(members[0].name)
                class_to_name[c] = src
                claimed.add(src)
                external_classes.add(c)

        # The rest, in min-def-index order so names are stable across runs.
        remaining = [c for c in class_members if c not in class_to_name]
        remaining.sort(
            key=lambda c: min(def_use.def_to_idx[d] for d in class_members[c])
        )
        for c in remaining:
            src = str(class_members[c][0].name)
            if src not in claimed:
                class_to_name[c] = src
                claimed.add(src)
                continue
            # First `src_N` neither claimed nor an existing source name.
            i = 1
            while True:
                cand = f'{src}_{i}'
                if cand not in claimed and cand not in all_source_names:
                    break
                i += 1
            class_to_name[c] = cand
            claimed.add(cand)

        def_to_name = {d: class_to_name[c] for d, c in def_class.items()}

        dom = _Dominators.analyze(func)
        hoists_before: dict[Stmt, list[Definition]] = defaultdict(list)
        declare_at_assign: set[AssignDef] = set()
        for c, members in class_members.items():
            if c in external_classes:
                continue
            point = reduce(dom.meet, (dom.stmt_of[d.site] for d in members))
            writer = next((d for d in members
                           if isinstance(d, AssignDef) and dom.stmt_of[d.site] is point), None)
            if writer is None:
                hoists_before[point].append(c)
            else:
                declare_at_assign.add(writer)
        # Stable order per anchor for deterministic output.
        for cs in hoists_before.values():
            cs.sort(key=lambda c: class_to_name[c])
        return VariableAnalysis(
            def_to_name=def_to_name,
            hoists_before=dict(hoists_before),
            declare_at_assign=declare_at_assign,
        )


class _Dominators(DefaultVisitor):
    """The dominator tree of a function's statements: a statement's immediate
    dominator is the one before it in its block, or, first in its block, the
    statement holding the block."""

    idom: dict[Stmt, Stmt | None]
    stmt_of: dict[Ast, Stmt]
    """each def site's statement: a comprehension's is the one holding it"""
    _stmt: Stmt | None

    def __init__(self) -> None:
        self.idom = {}
        self.stmt_of = {}
        self._stmt = None

    @staticmethod
    def analyze(func: FuncDef) -> '_Dominators':
        dom = _Dominators()
        dom._visit_function(func, None)
        return dom

    def _visit_block(self, block: StmtBlock, ctx: None) -> None:
        holder = idom = self._stmt
        for stmt in block.stmts:
            self.idom[stmt] = idom
            self.stmt_of[stmt] = stmt
            self._stmt = idom = stmt
            self._visit_statement(stmt, ctx)
        self._stmt = holder

    def _visit_list_comp(self, e: ListComp, ctx: None) -> None:
        assert self._stmt is not None
        self.stmt_of[e] = self._stmt
        super()._visit_list_comp(e, ctx)

    def _chain(self, s: Stmt | None) -> Iterator[Stmt]:
        """*s* and its dominators, nearest first."""
        while s is not None:
            yield s
            s = self.idom[s]

    def meet(self, a: Stmt, b: Stmt) -> Stmt:
        """The nearest common dominator of *a* and *b*."""
        above_a = set(self._chain(a))
        return next(s for s in self._chain(b) if s in above_a)


def _is_external(members: list[Definition]) -> bool:
    for d in members:
        if isinstance(d, AssignDef) and (
            isinstance(d.site, Argument) or d.is_free
        ):
            return True
    return False


def binds_by_reference(
    storage: CppStorage,
    variables: VariableAnalysis,
    def_use: DefineUseAnalysis,
    d: Definition,
    *,
    allow_projection: bool = False,
) -> bool:
    """Whether the emitter binds *d*'s name as a reference to storage that already
    exists, rather than giving it a place of its own.

    One definition for a question two modules ask -- the emitter, choosing
    reference or copy, and :mod:`.unbox`, deciding whether a name is a second
    *place*.  They must agree: discounting a name the emitter then copies is a
    miscompilation.

    *allow_projection* enables ``row = xss[i]``, valid only where nothing
    replaces that slot -- the caller supplies that fact from the alias analysis.

    A binding to another *definition* additionally requires the two storages to
    agree.  A reference and a shared storage class are the same claim: if they
    disagree the name has the type C++ deduced from the initializer rather than
    the one chosen for it, and every consumer of ``storage_of`` has to remember
    to compensate.  Requiring agreement makes the divergence impossible instead.
    """
    if not storage.is_aggregate(storage.storage_of(d)):
        return False
    if storage.analysis.is_rebound(d):
        return False
    if not _binds_the_whole_value(d):
        return False
    match d.site:
        case Argument() | ForStmt() | ListComp():
            return True
        case Assign(expr=Var() as src):
            src_def = def_use.find_def_from_use(src)
            return (
                d in variables.declare_at_assign
                and not storage.analysis.is_rebound(src_def)
                and storage.storage_of(d) == storage.storage_of(src_def)
            )
        case Assign(expr=ListRef() as ref) if allow_projection:
            root = _root_var(ref)
            if root is None or d not in variables.declare_at_assign:
                return False
            return not storage.analysis.is_rebound(
                def_use.find_def_from_use(root)
            )
        case _:
            return False


def _binds_the_whole_value(d: Definition) -> bool:
    """Whether *d*'s binding hands it the whole value.

    A name destructured out of a tuple does not qualify however the tuple
    arrived: the emitter reads it with ``std::get``, which copies.  Harmless
    while the component is a handle -- the copy still shares -- but a copy of a
    value is a second place, and treating it as a reference would lose writes.
    """
    match d.site:
        case Assign(target=target) | ForStmt(target=target):
            return isinstance(target, NamedId)
        case ListComp(targets=targets):
            return any(t is d.name for t in targets)
        case _:
            return True


def _root_var(e: Expr) -> Var | None:
    """The variable a chain of subscripts is rooted at.

    A slice is not one: it materializes a new list, so a reference into it
    would outlive nothing.
    """
    while isinstance(e, ListRef):
        e = e.value
    return e if isinstance(e, Var) else None
