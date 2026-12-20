"""
The z3 backend for digit-bound inference, and its default.

One incremental z3 solver per component.  A maximum is found by bisection
over satisfiability checks.
"""

import z3

from .solver import (
    And,
    App,
    Cmp,
    Fn,
    Formula,
    Iff,
    Implies,
    IntVar,
    Ite,
    Node,
    Not,
    Or,
    Pred,
    Rel,
    Select,
    Status,
    Term,
    _ComponentSolver,
)

__all__ = ['Z3Solver']


class Z3Solver(_ComponentSolver[z3.Solver, z3.ExprRef]):
    """:class:`~fpy2.analysis.digit_bound.solver.Solver` backed by z3.

    Linear integer arithmetic with uninterpreted functions; *timeout_ms*
    guards against a pathological system rather than an expected path.
    """

    _fns: dict[Fn, z3.FuncDeclRef]

    def __init__(self, timeout_ms: int = 10_000, keep_trace: bool = False) -> None:
        super().__init__(timeout_ms, keep_trace)
        self._fns = {}

    def _var(self, v: IntVar) -> z3.ExprRef:
        return z3.Int(f'{v.name}#{v.index}')

    def _new_literal(self, literal: int) -> z3.ExprRef:
        return z3.Bool(f'g#{literal}')

    def _truth(self, value: bool) -> z3.ExprRef:
        return z3.BoolVal(value)

    def _sum(self, coeffs: list[tuple[z3.ExprRef, int]], const: int) -> z3.ExprRef:
        """As z3 would be written by hand: no unit coefficients, no zero."""
        parts: list[z3.ArithRef] = []
        for x, c in coeffs:
            assert isinstance(x, z3.ArithRef)
            parts.append(x if c == 1 else -x if c == -1 else c * x)
        if const or not parts:
            parts.append(z3.IntVal(const))
        return parts[0] if len(parts) == 1 else z3.Sum(parts)

    def _int(self, t: Term) -> z3.ArithRef:
        out = self._term(t)
        assert isinstance(out, z3.ArithRef)
        return out

    def _bool(self, f: Formula) -> z3.BoolRef:
        out = self._formula(f)
        assert isinstance(out, z3.BoolRef)
        return out

    def _build(self, x: Node) -> z3.ExprRef:
        match x:
            case Ite():
                return z3.If(self._bool(x.cond), self._int(x.then), self._int(x.other))
            case App() | Pred():
                fn = self._fns.get(x.fn)
                if fn is None:
                    result = z3.BoolSort() if x.fn.boolean else z3.IntSort()
                    sorts = [z3.IntSort()] * x.fn.arity
                    fn = self._fns[x.fn] = z3.Function(f'{x.fn.name}#{x.fn.index}', *sorts, result)
                return fn(*map(self._int, x.args))
            case Cmp():
                # `t <= 0` as `lhs <= rhs`, each side's terms where they are positive
                t = x.term
                lhs = self._sum([(self._atom(v), c) for v, c in t.coeffs if c > 0], max(t.const, 0))
                rhs = self._sum([(self._atom(v), -c) for v, c in t.coeffs if c < 0], max(-t.const, 0))
                assert isinstance(lhs, z3.ArithRef) and isinstance(rhs, z3.ArithRef)
                return lhs <= rhs if x.op is Rel.LE else lhs == rhs
            case And():
                return z3.And(*map(self._bool, x.args))
            case Or():
                return z3.Or(*map(self._bool, x.args))
            case Not():
                return z3.Not(self._bool(x.arg))
            case Implies():
                return z3.Implies(self._bool(x.a), self._bool(x.b))
            case Iff():
                return self._bool(x.a) == self._bool(x.b)
            case Select():
                return z3.If(self._bool(x.cond), self._bool(x.then), self._bool(x.other))
            case _:
                raise RuntimeError(f'unreachable: {x}')

    def _new(self) -> z3.Solver:
        s = z3.Solver()
        s.set('timeout', self.timeout_ms)
        # a model is read for a few values, and compacting it first costs more
        # than it saves; per solver, so no other z3 user's models change
        s.set('model.compact', False)
        return s

    def _add(self, into: z3.Solver, formula: z3.ExprRef) -> None:
        into.add(formula)

    @staticmethod
    def _status_of(result: z3.CheckSatResult) -> Status:
        if result == z3.sat:
            return Status.SAT
        if result == z3.unsat:
            return Status.UNSAT
        return Status.UNKNOWN

    def _check(self, into: z3.Solver, literals: tuple[int, ...], bound: tuple[Term, int] | None = None) -> Status:
        assumptions = [self._literal(g) for g in literals]
        if bound is not None:
            t, k = bound
            assumptions.insert(0, self._int(t) >= k)
        return self._status_of(into.check(*assumptions))

    def _value(self, into: z3.Solver, objective: Term) -> int | None:
        found = into.model().eval(self._int(objective), model_completion=True)
        return found.as_long() if z3.is_int_value(found) else None
