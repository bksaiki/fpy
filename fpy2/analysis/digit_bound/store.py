"""
A relational store over integer exponents.

Linear constraints over integer variables, and one query: the precision two
of them bracket.  Everything stays in *exponent* space, which keeps ``2**x``
out of the constraints and the store decidable.  What the variables mean is
:mod:`infer`'s business, and how a question is answered is :mod:`solver`'s.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager

from .backends import default_solver
from .solver import Constraint, Rel, Solver, Term, _Var
from .spaces import IndexSpaces, Key

__all__ = ['DigitBoundStore']


class DigitBoundStore:
    """A conjunction of linear constraints over exponent variables.

    Constraints only ever narrow, so omitting one is always sound: an empty
    store answers ``inf``.
    """

    _solver: Solver
    _constraints: list[Constraint]

    _answers: dict[tuple[Term, frozenset[int]], tuple[int | float, int]]
    """Each term's maximum under each assumption set, as asked (before
    closure), with the epoch it was answered in."""

    _decisions: dict[tuple, tuple[bool, int]]
    """Each :meth:`reaches` question's answer and epoch, kept apart from
    :attr:`_answers`: a decision is not a maximum."""

    _epoch: int
    """Advanced at the first query after anything is stated.  An answer from
    the current epoch is exact; an earlier one is stale but, since statements
    only narrow, still an upper bound, and a stale refutation still one."""

    _dirty: bool
    """Whether anything was stated since the current epoch began."""

    _n_lits: int
    """How many guard literals exist."""

    _own: dict[tuple[int, bool], int]
    """Each variable's literal "this is not `+inf`" (`True`, :meth:`high`) or
    "not `-inf`" (`False`, :meth:`not_neg_inf`), for those that have one."""

    _owner: dict[int, tuple[int, bool]]
    """Each of those literals' variable, and whether it is the `high` one: a
    copy renaming the variable renames the literal with it."""

    _lit_keys: dict[int, frozenset[Key]]
    """Every other literal's binders, which a copy renames it over."""

    _implications: list[tuple[frozenset[int], int]]
    """Each implication's premises and conclusion, at one point; see
    :meth:`imply`."""

    _rules: set[tuple[frozenset[int], int]]
    """The implications stated, so one is stated once."""

    _premised: dict[int, list[int]]
    """Each literal's implications, by position: those it is a premise of."""

    _imp_naming: dict[int, list[int]]
    """Each variable's implications, by position: those naming a literal of
    its own."""

    _holding: set[int]
    """The literals that hold everywhere: those :meth:`establish` made hold,
    and everything they imply.  A constraint stated after one holds drops it
    from its guard."""

    _vars: list[_Var]
    """Every variable, by index."""

    _naming: dict[int, list[int]]
    """Each variable's constraints, by position; a variable with none is free,
    and a term naming one is unbounded by inspection."""

    spaces: IndexSpaces
    """Which index spaces each variable varies over, kept with the variables so
    every walk sharing them shares it."""

    _walking: int
    """How many walks are in progress (:meth:`stating`)."""

    _replayed: set[int]
    """The constraints a replay added (:meth:`instance`)."""

    _replayed_rules: set[int]
    """The implications a replay added."""

    _replaying: bool

    def __init__(self, solver: Solver | None = None) -> None:
        self._solver = solver if solver is not None else default_solver()
        self._constraints = []
        self._answers = {}
        self._decisions = {}
        self._epoch = 0
        self._dirty = False
        self._n_lits = 0
        self._own = {}
        self._owner = {}
        self._lit_keys = {}
        self._implications = []
        self._rules = set()
        self._premised = {}
        self._imp_naming = {}
        self._holding = set()
        self._vars = []
        self._naming = {}
        self.spaces = IndexSpaces()
        self._walking = 0
        self._replayed = set()
        self._replayed_rules = set()
        self._replaying = False

    def _add(self, c: Constraint) -> None:
        guard = tuple(g for g in c.guard if g not in self._holding)
        if guard != c.guard:
            c = Constraint(c.op, c.lhs, c.rhs, guard)
        self._constraints.append(c)
        if self._replaying:
            self._replayed.add(len(self._constraints) - 1)
        for t in (c.lhs, *c.rhs):
            for v, _ in t.coeffs:
                self._naming.setdefault(v.index, []).append(len(self._constraints) - 1)
        self._solver.assume(c)
        self._dirty = True

    def var(self, name: str) -> Term:
        """A fresh variable, as a term."""
        v = _Var(len(self._vars), name)
        self._vars.append(v)
        return Term(((v, 1),), 0)

    def instance(
        self,
        moved: set[Key],
        subst: dict[int, Term],
        literals: dict[int, int],
        done: set[int],
        through_literal: set[int],
        tag: str,
    ) -> None:
        """Replay every constraint and implication reachable from *subst*'s
        variables through those varying with a class in *moved*, renaming those
        by *subst* (grown with a fresh copy for each one met) and sharing the
        rest.

        Every constraint holds at every index of the lists it names -- an
        aggregate's upper bound is stated only on a copy of its own -- so it
        holds at an index drawn from any subset.  One naming this instance's
        own copies is skipped: it already holds pointwise, and replaying it
        would copy the copy.  So is one a replay added: it is a constraint
        already stated, at another index, and replaying it again would make
        each replay grow with every one before it -- exponentially in the
        copies a list written in a nested loop draws.  A literal is renamed with its variable -- copied
        where its literal is met first -- or, where it varies with a class in
        *moved*, to a fresh one kept in *literals*.  Skipping only weakens.

        A variable met only through a literal is copied, and its implications
        replayed, but not its constraints: a literal is a free Boolean, which
        nothing about the variable's value bears on.  *through_literal* holds
        those, until a constraint names one.

        *done* holds what was replayed and grows; another call with the same
        *subst* and *through_literal* reaches what was stated since.
        """
        frontier = [v for v in subst if v not in through_literal]
        implied_only = list(through_literal)
        own = {v.index for t in subst.values() for v, _ in t.coeffs}
        seen: dict[int, bool] = {}

        def moves(v: int) -> bool:
            # classes do not merge during a replay
            if v not in seen:
                seen[v] = bool(self.spaces.signature(v) & moved)
            return seen[v]

        def copy(v: _Var, by_literal: bool = False) -> None:
            if v.index not in subst:
                subst[v.index] = self.var(v.name + tag)
                own.update(x.index for x, _ in subst[v.index].coeffs)
                if by_literal:
                    through_literal.add(v.index)
                    implied_only.append(v.index)
                else:
                    frontier.append(v.index)
            elif not by_literal and v.index in through_literal:
                through_literal.remove(v.index)
                frontier.append(v.index)

        def rename(literal: int) -> int:
            owner = self._owner.get(literal)
            if owner is not None:
                v, high = owner
                if not moves(v):
                    return literal
                # the variable moves, so the copy reaches it through its literal
                copy(self._vars[v], by_literal=True)
                (new, _), = subst[v].coeffs
                return self._own_literal(new.index, high)
            keys = self._lit_keys.get(literal, frozenset())
            if not any(self.spaces.find(k) in moved for k in keys):
                return literal
            if literal not in literals:
                literals[literal] = self.literal(k for k in keys if self.spaces.find(k) not in moved)
            return literals[literal]

        saved, self._replaying = self._replaying, True
        try:
            self._replay(frontier, implied_only, own, done, through_literal, subst, moves, copy, rename)
        finally:
            self._replaying = saved

    def _replay(
        self, frontier: list[int], implied_only: list[int], own: set[int], done: set[int],
        through_literal: set[int], subst: dict[int, Term],
        moves: Callable[[int], bool], copy: Callable[..., None], rename: Callable[[int], int],
    ) -> None:
        """:meth:`instance`'s worklist."""
        while frontier or implied_only:
            v0 = frontier.pop() if frontier else implied_only.pop()
            for i in tuple(self._naming.get(v0, ()) if v0 not in through_literal else ()):
                if i in done or i in self._replayed:
                    continue
                done.add(i)
                c = self._constraints[i]
                if any(v.index in own for t in (c.lhs, *c.rhs) for v, _ in t.coeffs):
                    continue
                for t in (c.lhs, *c.rhs):
                    for v, _ in t.coeffs:
                        if moves(v.index):
                            copy(v)
                self._add(Constraint(
                    c.op, c.lhs.rename(subst),
                    tuple(t.rename(subst) for t in c.rhs), tuple(map(rename, c.guard)),
                ))
            for k in tuple(self._imp_naming.get(v0, ())):
                if -1 - k in done or k in self._replayed_rules:
                    continue
                done.add(-1 - k)
                premises, b = self._implications[k]
                if any(self._owner.get(a, (None,))[0] in own for a in (*premises, b)):
                    continue
                self.imply(map(rename, premises), rename(b))

    def literal(self, keys: Iterable[Key] = ()) -> int:
        """A fresh guard literal, for a constraint that holds only where it
        does (see :meth:`maximum`), varying with the binders *keys*: a copy
        over one of them renames it, as it does a variable.  "Every element of
        `xs` is finite" varies with what `xs` does, but not with its
        elements."""
        self._n_lits += 1
        self._lit_keys[self._n_lits] = frozenset(keys)
        return self._n_lits

    def _own_literal(self, v: int, high: bool) -> int:
        """Variable *v*'s `high` literal, or its "not `-inf`" one."""
        literal = self._own.get((v, high))
        if literal is None:
            self._n_lits += 1
            literal = self._own[v, high] = self._n_lits
            self._owner[literal] = (v, high)
        return literal

    def not_neg_inf(self, t: Term) -> tuple[int, ...]:
        """The literals saying *t* is not `-inf`, one per variable: its "not
        `-inf`" where the coefficient is positive, its `high` where negative.

        A variable may stand for `-inf` -- a zero's `logb` -- which an integer
        store represents as arbitrarily low.  So a lower bound on one holds
        only under its literal, and whatever needs *t* finite assumes these.
        """
        return tuple(self._own_literal(v.index, c < 0) for v, c in t.coeffs)

    def high(self, t: Term) -> tuple[int, ...]:
        """The literals saying *t* is not `+inf`, one per variable: its `high`
        where the coefficient is positive, its "not `-inf`" where negative.  An
        infinity or NaN has `logb` `+inf` (digit-bound.md), so an upper bound on one
        that may be holds only under these."""
        return tuple(self._own_literal(v.index, c > 0) for v, c in t.coeffs)

    def imply(self, premises: int | Iterable[int], b: int) -> None:
        """Wherever every literal in *premises* holds, *b* does, at the same
        point -- as "a sum is finite" implies "every summand is", and finite
        summands a finite sum.  An assumption set is closed under these
        (:meth:`maximum`)."""
        ps = frozenset((premises,) if isinstance(premises, int) else premises)
        if b in ps:
            return
        rule = (ps, b)
        if rule in self._rules:
            return
        self._rules.add(rule)
        k = len(self._implications)
        self._implications.append(rule)
        if self._replaying:
            self._replayed_rules.add(k)
        for a in ps:
            self._premised.setdefault(a, []).append(k)
        for literal in (*ps, b):
            owner = self._owner.get(literal)
            if owner is not None:
                self._imp_naming.setdefault(owner[0], []).append(k)
        if ps <= self._holding:
            self._hold(b)
        self._dirty = True

    def establish(self, literal: int) -> bool:
        """Make *literal* hold everywhere: a fact proved outside this store,
        such as format inference's that a value is finite.  Whether it is
        new."""
        if literal in self._holding:
            return False
        self._hold(literal)
        self._dirty = True
        return True

    @contextmanager
    def stating(self) -> Iterator[None]:
        """A walk: it states constraints and asks nothing."""
        self._walking += 1
        try:
            yield
        finally:
            self._walking -= 1

    def holds(self, literal: int) -> bool:
        """Does *literal* hold everywhere?"""
        return literal in self._holding

    def _hold(self, literal: int) -> None:
        """Add *literal* to :attr:`_holding`, with everything it implies."""
        todo = [literal]
        while todo:
            a = todo.pop()
            if a in self._holding:
                continue
            self._holding.add(a)
            self._solver.establish(a)
            for k in self._premised.get(a, ()):
                premises, b = self._implications[k]
                if b not in self._holding and premises <= self._holding:
                    todo.append(b)

    def closed(self, assuming: frozenset[int]) -> frozenset[int]:
        """*assuming*, every literal that holds everywhere, and everything they
        imply."""
        out = set(self._holding)
        todo = [literal for literal in assuming if literal not in out]
        out.update(todo)
        while todo:
            for k in self._premised.get(todo.pop(), ()):
                premises, b = self._implications[k]
                if b not in out and premises <= out:
                    out.add(b)
                    todo.append(b)
        return frozenset(out)

    def le(self, lhs: Term, rhs: Term | int, *, guard: tuple[int, ...] = ()) -> None:
        """``lhs <= rhs``, only where every literal in *guard* holds."""
        self._add(Constraint(Rel.LE, lhs, (_as_term(rhs),), guard))

    def ge(self, lhs: Term, rhs: Term | int, *, guard: tuple[int, ...] = ()) -> None:
        """``lhs >= rhs``."""
        self.le(_as_term(rhs), lhs, guard=guard)

    def eq(self, lhs: Term, rhs: Term | int) -> None:
        """``lhs == rhs``.  The walk states one-directional bounds and never
        reaches for this; it is here for a constraint set built by hand."""
        self._add(Constraint(Rel.EQ, lhs, (_as_term(rhs),)))

    def le_max(
        self, lhs: Term, rhs: Iterable[Term | int], *, guard: tuple[int, ...] = (),
    ) -> None:
        """``lhs <= max(rhs)``.

        Every upper bound that goes through a `max` takes this shape, and none
        of them are affine -- the backend has to take a disjunction.  An empty
        *rhs* states nothing.
        """
        terms = tuple(_as_term(r) for r in rhs)
        if len(terms) == 1:
            self.le(lhs, terms[0], guard=guard)
        elif terms:
            self._add(Constraint(Rel.LE_MAX, lhs, terms, guard))

    def ge_min(
        self, lhs: Term, rhs: Iterable[Term | int], *, guard: tuple[int, ...] = (),
    ) -> None:
        """``lhs >= min(rhs)`` -- :meth:`le_max` with every sign flipped."""
        self.le_max(-lhs, [-_as_term(r) for r in rhs], guard=guard)

    def maximum(
        self, term: Term, assuming: frozenset[int] = frozenset(),
    ) -> int | float:
        """The greatest value *term* can take where the literals *assuming*
        hold; ``inf`` when unbounded.

        Memoized: the same term is asked many times over an unchanged store.
        """
        return self.maximums([term], assuming)[0]

    def maximums(
        self, terms: Sequence[Term], assuming: frozenset[int] = frozenset(),
    ) -> list[int | float]:
        """Each of *terms*' :meth:`maximum`, those not already settled asked
        of the solver as one query, so a backend that optimizes several
        objectives in one search can.  Each is still the term's own maximum:
        they need not be attained together.

        A free term is unbounded above, which a set lookup settles where the
        solver would have to search.
        """
        epoch = self._query_epoch()
        asked: list[Term] = []
        above: list[int | None] = []
        for t in terms:
            hit = self._answers.get((t, assuming))
            if (hit is not None and hit[1] == epoch) or t in asked:
                continue
            if self._free(t):
                self._answers[t, assuming] = (math.inf, epoch)
            else:
                asked.append(t)
                above.append(hit[0] if hit is not None and isinstance(hit[0], int) else None)
        if asked:
            answers = self._solver.maximize(asked, self.closed(assuming), above)
            for t, answer in zip(asked, answers):
                self._answers[t, assuming] = (answer, epoch)
        return [self._answers[t, assuming][0] for t in terms]

    def reaches(
        self, bounds: Sequence[tuple[Term, int]],
        assuming: frozenset[int] = frozenset(),
    ) -> bool:
        """Can any ``term >= k`` hold?

        A decision, where :meth:`maximum` is an optimisation -- the question
        to ask where the answer is only ever compared against a threshold.
        Each term is one satisfiability check rather than a search for a
        maximum nothing will read, and the first `True` ends the question --
        so a caller puts the term most likely to reach first.  An empty list
        reaches nothing.
        """
        if not bounds:
            return False
        epoch = self._query_epoch()
        key = (tuple(bounds), assuming)
        hit = self._decisions.get(key)
        if hit is not None and (hit[1] == epoch or not hit[0]):
            return hit[0]
        closed = self.closed(assuming)
        answer = any(self._at_least(t, k, closed) for t, k in bounds)
        self._decisions[key] = (answer, epoch)
        return answer

    def _query_epoch(self) -> int:
        """The epoch a query is answered in: a new one where anything was
        stated since the last query."""
        assert not self._walking, 'a query during a walk'
        if self._dirty:
            self._epoch += 1
            self._dirty = False
        return self._epoch

    def _free(self, term: Term) -> bool:
        """Whether *term* names a variable no constraint mentions, which runs
        to both infinities and so leaves *term* unbounded either way."""
        return any(v.index not in self._naming for v, _ in term.coeffs)

    def _at_least(self, term: Term, k: int, assuming: frozenset[int]) -> bool:
        """Can *term* reach *k*?  A free variable reaches anything."""
        if self._free(term):
            return True
        return self._solver.reaches(term, k, assuming)

    # -- the query -------------------------------------------------------

    def prec(
        self, value: Term, grid: Term | int,
        assuming: frozenset[int] = frozenset(),
    ) -> int | float:
        """Precision of a value whose most significant digit is bounded by
        *value* and whose least significant digit sits at *grid* -- the count
        of significant digits, ``msb - lsb + 1``.

        Floors at zero: ``msb - lsb + 1`` goes negative where the grid is
        coarser than the value's whole reach, and how far below is not a
        precision.

        Zero means *no* significant digits, i.e. only zero is representable.
        That is below what a :class:`Format` admits, so a caller
        materializing one has to handle it.
        """
        return max(self.maximum(value - _as_term(grid) + 1, assuming), 0)

    def digit_bounds(
        self, msb: Term, lsb: Term, assuming: frozenset[int] = frozenset(),
    ) -> tuple[int | float, int | float, int | float]:
        """The :meth:`prec` of a value bounded by *msb* on the grid *lsb*, the
        finest digit position *lsb* reaches, and *msb*'s greatest value.

        Asked as one query: a backend that optimizes answers all
        three in one search; the default bisects each in turn.
        """
        # the finest digit position is the least `lsb`: minus the greatest `-lsb`
        digits, neg_exp, mag = self.maximums([msb - lsb + 1, -lsb, msb], assuming)
        return max(digits, 0), -neg_exp, mag


def _as_term(x: Term | int) -> Term:
    return x if isinstance(x, Term) else Term((), x)
