"""
The ``z3-opt`` backend: z3 finding each maximum with ``Optimize``, in one
search, rather than by bisection.
"""

import math

import z3

from fpy2.analysis.digit_bound import Z3Solver
from fpy2.analysis.digit_bound.solver import BIG, Status, Term

__all__ = ['Z3OptSolver']


class Z3OptSolver(Z3Solver):
    """:class:`~fpy2.analysis.digit_bound.Z3Solver` answering each maximum
    with one ``Optimize`` check.  A decision needs no optimizer, so the other
    questions still ask the component's plain solver."""

    _opt: dict[int, tuple[z3.Optimize, int]]
    """Each component's optimizer, by root, and how many of the component's
    formulas it holds.  A component's formulas are only appended to, so the
    rest are stated just before its next check."""

    def __init__(self, timeout_ms: int = 10_000, keep_trace: bool = False) -> None:
        super().__init__(timeout_ms, keep_trace)
        self._opt = {}

    def maximize(
        self, objective: Term, assuming: frozenset[int] = frozenset(),
        floor: float = -math.inf, ceil: float = math.inf,
    ) -> int | float:
        if floor >= ceil:
            return floor
        keys = self._term_keys(objective, stated=False)
        if self._inconsistent:
            return floor
        with self._query(keys):
            return self._optimum(self._optimizer(keys), objective, self._assumed(keys, assuming), floor, ceil)

    def _optimizer(self, keys: set[int]) -> z3.Optimize:
        root = self._root(keys)
        held = self._opt.get(root)
        if held is None:
            opt = z3.Optimize()
            opt.set('timeout', self.timeout_ms)
            held = (opt, 0)
        opt, n = held
        group = self._group.get(root, [])
        for f in group[n:]:
            opt.add(self._formula(f))
        self._opt[root] = (opt, len(group))
        return opt

    def _optimum(
        self, opt: z3.Optimize, objective: Term, literals: tuple[int, ...], floor: float, ceil: float,
    ) -> int | float:
        """As :meth:`_search` answers: *floor* where nothing is greater, *ceil*
        once the maximum reaches it, or :data:`BIG` with no *ceil*."""
        top = int(ceil) if not math.isinf(ceil) else BIG
        opt.push()
        try:
            handle = opt.maximize(self._int(objective))
            self.stats.checks += 1
            status = self._status_of(opt.check(*[self._literal(g) for g in literals]))
            if status is Status.UNSAT:
                return floor
            if status is not Status.SAT:
                self._degraded = True
                return ceil
            upper = opt.upper(handle)
            # an unbounded objective comes back as the symbolic `oo`
            if not z3.is_int_value(upper) or upper.as_long() >= top:
                return ceil
            return max(floor, upper.as_long())
        finally:
            opt.pop()
