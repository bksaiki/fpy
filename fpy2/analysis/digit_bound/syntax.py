"""
What a statement can do, as its text says: what it binds, returns and
stores into.
"""

from ...ast.accessors import subblocks, subexprs
from ...ast.fpyast import *
from ...function import Function
from ..escape import Escape
from ..live_vars import LiveVars

__all__ = ['assigned', 'carries', 'effects', 'returns', 'stores_into', 'writes']


def returns(stmts: list[Stmt]) -> bool:
    """Does some statement among *stmts* return?"""
    return any(isinstance(st, ReturnStmt) or any(returns(b.stmts) for _, b in subblocks(st)) for st in stmts)


def assigned(stmts: list[Stmt]) -> set[NamedId]:
    """Every name some statement among *stmts* binds."""
    out: set[NamedId] = set()
    for st in stmts:
        if isinstance(st, (Assign, ForStmt)):
            out |= st.target.names()
        for _, b in subblocks(st):
            out |= assigned(b.stmts)
    return out


def writes(fn: Function) -> bool:
    """May a call to *fn* store into a list its caller has?"""
    return bool(Escape.analyze(fn.ast).written)


def effects(x: Stmt | Expr) -> bool:
    """Can *x* change a list its caller has: store into one, or call
    something that does?"""
    if isinstance(x, IndexedAssign):
        return True
    todo: list[Expr] = [x] if isinstance(x, Expr) else [e for _, _, e in subexprs(x)]
    while todo:
        e = todo.pop()
        if isinstance(e, Call) and isinstance(e.fn, Function) and writes(e.fn):
            return True
        todo.extend(y for _, _, y in subexprs(e))
    return isinstance(x, Stmt) and any(effects(y) for _, b in subblocks(x) for y in b.stmts)


def stores_into(st: Stmt) -> bool | frozenset[NamedId]:
    """What *st* can store into: `False` (nothing), the names of the lists it
    stores into where that is all it can do -- no call stores, and each name
    it stores through is bound in *st* only to lists made there -- else `True`
    (any list)."""
    if not effects(st):
        return False
    inside = assigned([st])
    made: set[NamedId] = set()
    into: set[NamedId] = set()
    other = False

    def walk(x: Stmt) -> None:
        nonlocal other
        if isinstance(x, IndexedAssign):
            into.add(x.var)
            if len(x.indices) > 1:
                # through a row: some other list
                other = True
        if isinstance(x, Assign) and isinstance(x.target, NamedId) and isinstance(x.expr, (Empty, ListExpr, ListComp)):
            made.add(x.target)
        todo = [e for _, _, e in subexprs(x)]
        while todo:
            e = todo.pop()
            if isinstance(e, Call) and isinstance(e.fn, Function) and writes(e.fn):
                other = True
            todo.extend(y for _, _, y in subexprs(e))
        for _, b in subblocks(x):
            for y in b.stmts:
                walk(y)

    walk(st)
    rebound = {x for x in inside if x in into and x not in made}
    if other or rebound or any(_rebinds(st, x) for x in made & into):
        return True
    return frozenset(into)


def _rebinds(st: Stmt, name: NamedId) -> bool:
    """Is *name* bound in *st* to anything but a list made there?"""
    if isinstance(st, Assign) and name in st.target.names():
        return not (isinstance(st.target, NamedId) and isinstance(st.expr, (Empty, ListExpr, ListComp)))
    if isinstance(st, ForStmt) and name in st.target.names():
        return True
    return any(_rebinds(y, name) for _, b in subblocks(st) for y in b.stmts)


def carries(loop: ForStmt) -> bool:
    """Does *loop* carry a value from one iteration to the next: is a name its
    body binds live where the body starts?"""
    live = LiveVars.analyze(loop.body).live - loop.target.names()
    return bool(live & assigned(loop.body.stmts))
