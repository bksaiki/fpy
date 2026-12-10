"""
The CP-SAT backend for the digit-bound store: each maximum from one OR-Tools
CP-SAT optimization rather than by bisection.
"""

import math
from dataclasses import dataclass, field

from ortools.sat.python import cp_model
from ortools.util.python.sorted_interval_list import Domain

from .solver import Constraint, Rel, Status, Term, _ComponentSolver, _Var

__all__ = ['CpSatSolver']

_LIMIT = 2**30
"""The largest constant or maximum CP-SAT is given or asked for.  A
constraint past it is left out, which only loosens; a maximum past it is
``inf``."""

_SCALE = 2**10
"""The largest coefficient CP-SAT is given, so no linear expression
overflows its 64-bit bounds."""

_RANGE = _LIMIT * 2**10
"""Every variable's domain is ``[-_RANGE, _RANGE]``: CP-SAT needs a finite
one.  A maximum it cuts off comes back near the edge, past :data:`_LIMIT`."""

_TRUE, _BOOL, _ANY = Domain(1, 1), Domain(0, 1), Domain(-_RANGE, _RANGE)


def _fits(term: Term) -> bool:
    return abs(term.const) <= _LIMIT and all(abs(c) <= _SCALE for _, c in term.coeffs)


def _varying(term: Term) -> Term:
    return Term(term.coeffs, 0)


@dataclass
class _Model:
    """One component's CP-SAT model."""

    model: cp_model.CpModel = field(default_factory=cp_model.CpModel)
    variables: dict[int, cp_model.IntVar] = field(default_factory=dict)
    literals: dict[int, cp_model.IntVar] = field(default_factory=dict)
    exprs: dict[Term, cp_model.LinearExprT] = field(default_factory=dict)
    values: dict[Term, cp_model.IntVar] = field(default_factory=dict)
    """A variable equal to each term a check has bounded: bounding its domain
    for one solve adds no constraint."""
    last: cp_model.CpSolver | None = None
    """The last solve, which :meth:`CpSatSolver._value` reads."""

    def _variable(self, v: _Var) -> cp_model.IntVar:
        x = self.variables.get(v.index)
        if x is None:
            x = self.variables[v.index] = self.model.new_int_var(
                -_RANGE, _RANGE, f'{v.name}#{v.index}')
        return x

    def literal(self, i: int) -> cp_model.IntVar:
        b = self.literals.get(i)
        if b is None:
            b = self.literals[i] = self.model.new_bool_var(f'g#{i}')
        return b

    def expr(self, term: Term) -> cp_model.LinearExprT:
        e = self.exprs.get(term)
        if e is None:
            e = self.exprs[term] = cp_model.LinearExpr.weighted_sum(
                [self._variable(v) for v, _ in term.coeffs],
                [c for _, c in term.coeffs],
            ) + term.const
        return e

    def value(self, term: Term) -> cp_model.IntVar:
        x = self.values.get(term)
        if x is None:
            x = self.values[term] = self.model.new_int_var(-_RANGE, _RANGE, '')
            self.model.add(x == self.expr(term))
        return x

    def encode(self, constraint: Constraint) -> bool:
        """State *constraint*, unless it does not :func:`_fits`; whether it
        was."""
        if not all(_fits(t) for t in (constraint.lhs, *constraint.rhs)):
            return False
        # an empty guard enforces unconditionally
        guard = [self.literal(g) for g in constraint.guard]
        lhs = self.expr(constraint.lhs)
        rhs = [self.expr(r) for r in constraint.rhs]
        match constraint.op:
            case Rel.EQ:
                self.model.add(lhs == rhs[0]).only_enforce_if(guard)
            case Rel.LE:
                self.model.add(lhs <= rhs[0]).only_enforce_if(guard)
            case Rel.LE_MAX:
                # one indicator per side; the guard requires one of them
                picks = [self.model.new_bool_var('') for _ in rhs]
                self.model.add_bool_or(picks).only_enforce_if(guard)
                for b, r in zip(picks, rhs, strict=True):
                    self.model.add(lhs <= r).only_enforce_if(b)
            case _:
                raise RuntimeError(f'unreachable: {constraint.op}')
        return True


class CpSatSolver(_ComponentSolver[_Model]):
    """:class:`~fpy2.analysis.digit_bound.Solver` backed by OR-Tools CP-SAT,
    one model per component.

    A maximum is one optimization; with *confirm*, a feasibility check first
    asks whether the proven bound it starts from is reached.  Literals are
    fixed by domain, never assumed: CP-SAT searches under assumptions on one
    thread, with weak presolve, and can stall.  *timeout_ms* bounds each
    solve; *workers* is CP-SAT's thread count.
    """

    confirm: bool

    workers: int

    def __init__(
        self, timeout_ms: int = 10_000, keep_trace: bool = False, *,
        confirm: bool = True, workers: int = 1,
    ) -> None:
        super().__init__(timeout_ms, keep_trace)
        self.confirm = confirm
        self.workers = workers

    def _new(self) -> _Model:
        return _Model()

    def _encode(self, into: _Model, constraint: Constraint) -> None:
        self.stats.relaxed += not into.encode(constraint)

    def _encode_literal(self, into: _Model, literal: int) -> None:
        into.literal(literal).with_domain(_TRUE)

    def _solve(
        self, into: _Model, literals: tuple[int, ...],
        bound: tuple[cp_model.IntVar, Domain] | None = None,
        objective: cp_model.LinearExprT | None = None,
    ) -> cp_model.CpSolverStatus:
        """Solve *into* where *literals* hold and *bound* restricts a
        variable, maximizing *objective* if given."""
        into.model.clear_objective()
        if objective is not None:
            into.model.maximize(objective)
        solver = into.last = cp_model.CpSolver()
        solver.parameters.num_workers = self.workers
        solver.parameters.max_time_in_seconds = self.timeout_ms / 1000
        fixed = [into.literal(g) for g in literals]
        for b in fixed:
            b.with_domain(_TRUE)
        if bound is not None:
            bound[0].with_domain(bound[1])
        try:
            status = solver.solve(into.model)
        finally:
            for b in fixed:
                b.with_domain(_BOOL)
            if bound is not None:
                bound[0].with_domain(_ANY)
        self.stats.invalid += status == cp_model.MODEL_INVALID
        return status

    def _check(
        self, into: _Model, literals: tuple[int, ...], bound: tuple[Term, int] | None = None,
    ) -> Status:
        limit = None
        if bound is not None:
            t, k = bound
            # past the limit is undecided: CP-SAT's domains stop there
            if not _fits(_varying(t)) or k - t.const > _LIMIT:
                return Status.UNKNOWN
            limit = (into.value(_varying(t)), Domain(k - t.const, _RANGE))
        match self._solve(into, literals, limit):
            case cp_model.OPTIMAL | cp_model.FEASIBLE:
                return Status.SAT
            case cp_model.INFEASIBLE:
                return Status.UNSAT
        return Status.UNKNOWN

    def _value(self, into: _Model, objective: Term) -> int | None:
        named = all(v.index in into.variables for v, _ in objective.coeffs)
        if into.last is None or not named or not _fits(_varying(objective)):
            return None
        return into.last.value(into.expr(_varying(objective))) + objective.const

    def _maximum(
        self, objective: Term, named: set[int], literals: tuple[int, ...], start: int | None,
    ) -> int | float:
        if not objective.coeffs:
            return objective.const
        into = self._solver_for_vars(named)
        if self.confirm and start is not None and self._reaches(into, objective, start, literals):
            self.stats.confirmed += 1
            return start
        varying = _varying(objective)
        if not _fits(varying):
            return math.inf
        expr = into.expr(varying)
        match self._solve(into, literals, objective=expr):
            case cp_model.OPTIMAL:
                self._record(Status.SAT)
                value = into.last.value(expr)   # type: ignore[union-attr]
                return math.inf if value > _LIMIT else value + objective.const
            case cp_model.INFEASIBLE:
                self._record(Status.UNSAT)
                return -math.inf
        # stopped early: its best is below the maximum, not above
        self._record(Status.UNKNOWN)
        return math.inf if start is None else start
