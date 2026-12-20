"""
The z3 backend for digit-bound inference, and its default.

One incremental z3 solver per component.  A maximum is found by bisection
over satisfiability checks.  Terms are built through z3's C interface: their
operands are well-sorted by construction, so the Python layer's conversion
and checks of each operand are skipped.
"""

from collections.abc import Callable, Sequence
from weakref import WeakSet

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

_CTX = z3.main_ctx()
_INT = z3.IntSort()


def _apply(mk: Callable[..., z3.Ast], *args: z3.ExprRef) -> z3.Ast:
    """`mk` of a fixed number of operands."""
    return mk(_CTX.ref(), *(a.as_ast() for a in args))


def _asts(args: Sequence[z3.ExprRef]) -> z3.Array:
    out = (z3.Ast * len(args))()
    for i, a in enumerate(args):
        out[i] = a.as_ast()
    return out


def _apply_n(mk: Callable[..., z3.Ast], args: Sequence[z3.ExprRef]) -> z3.Ast:
    """`mk` of an array of operands."""
    return mk(_CTX.ref(), len(args), _asts(args))


def _bool_of(ast: z3.Ast) -> z3.BoolRef:
    return z3.BoolRef(ast, _CTX)


def _int_of(ast: z3.Ast) -> z3.ArithRef:
    return z3.ArithRef(ast, _CTX)


def _numeral(n: int) -> z3.ArithRef:
    return _int_of(z3.Z3_mk_numeral(_CTX.ref(), str(n), _INT.ast))


class Z3Solver(_ComponentSolver[z3.Solver, z3.ExprRef]):
    """:class:`~fpy2.analysis.digit_bound.solver.Solver` backed by z3.

    Linear integer arithmetic with uninterpreted functions; *timeout_ms*
    guards against a pathological system rather than an expected path.
    """

    _fns: dict[Fn, z3.FuncDeclRef]
    _modeled_by: WeakSet[z3.Solver]
    """The solvers whose last check was satisfiable and which have not been
    given a formula since: z3 still holds that check's model."""

    def __init__(self, timeout_ms: int = 10_000, keep_trace: bool = False) -> None:
        super().__init__(timeout_ms, keep_trace)
        self._fns = {}
        self._modeled_by = WeakSet()

    def _var(self, v: IntVar) -> z3.ExprRef:
        return z3.Int(f'{v.name}#{v.index}')

    def _new_literal(self, literal: int) -> z3.ExprRef:
        return z3.Bool(f'g#{literal}')

    def _truth(self, value: bool) -> z3.ExprRef:
        return z3.BoolVal(value)

    def _sum(self, coeffs: list[tuple[z3.ExprRef, int]], const: int) -> z3.ExprRef:
        """As z3 would be written by hand: no unit coefficients, no zero."""
        parts: list[z3.ExprRef] = []
        for x, c in coeffs:
            if c == 1:
                parts.append(x)
            elif c == -1:
                parts.append(_int_of(_apply(z3.Z3_mk_unary_minus, x)))
            else:
                parts.append(_int_of(_apply_n(z3.Z3_mk_mul, [_numeral(c), x])))
        if const or not parts:
            parts.append(_numeral(const))
        return parts[0] if len(parts) == 1 else _int_of(_apply_n(z3.Z3_mk_add, parts))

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
                return _int_of(_apply(z3.Z3_mk_ite, self._bool(x.cond), self._int(x.then), self._int(x.other)))
            case App() | Pred():
                fn = self._fns.get(x.fn)
                if fn is None:
                    result = z3.BoolSort() if x.fn.boolean else _INT
                    fn = self._fns[x.fn] = z3.Function(f'{x.fn.name}#{x.fn.index}', *[_INT] * x.fn.arity, result)
                app = z3.Z3_mk_app(_CTX.ref(), fn.ast, x.fn.arity, _asts([self._int(a) for a in x.args]))
                return _bool_of(app) if x.fn.boolean else _int_of(app)
            case Cmp():
                # `t <= 0` as `lhs <= rhs`, each side's terms where they are positive
                t = x.term
                lhs = self._sum([(self._atom(v), c) for v, c in t.coeffs if c > 0], max(t.const, 0))
                rhs = self._sum([(self._atom(v), -c) for v, c in t.coeffs if c < 0], max(-t.const, 0))
                return _bool_of(_apply(z3.Z3_mk_le if x.op is Rel.LE else z3.Z3_mk_eq, lhs, rhs))
            case And():
                return _bool_of(_apply_n(z3.Z3_mk_and, [self._bool(a) for a in x.args]))
            case Or():
                return _bool_of(_apply_n(z3.Z3_mk_or, [self._bool(a) for a in x.args]))
            case Not():
                return _bool_of(_apply(z3.Z3_mk_not, self._bool(x.arg)))
            case Implies():
                return _bool_of(_apply(z3.Z3_mk_implies, self._bool(x.a), self._bool(x.b)))
            case Iff():
                return _bool_of(_apply(z3.Z3_mk_eq, self._bool(x.a), self._bool(x.b)))
            case Select():
                return _bool_of(_apply(z3.Z3_mk_ite, self._bool(x.cond), self._bool(x.then), self._bool(x.other)))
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
        z3.Z3_solver_assert(_CTX.ref(), into.solver, formula.as_ast())
        self._modeled_by.discard(into)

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
        status = self._status_of(into.check(*assumptions))
        if status is Status.SAT:
            self._modeled_by.add(into)
        else:
            self._modeled_by.discard(into)
        return status

    def _value(self, into: z3.Solver, objective: Term) -> int | None:
        return self._eval(into.model(), objective)

    def _modeled(self, into: z3.Solver, objective: Term, literals: tuple[int, ...]) -> int | None:
        if into not in self._modeled_by:
            return None
        model = into.model()
        if not all(z3.is_true(model.eval(self._literal(g), model_completion=True)) for g in literals):
            return None
        return self._eval(model, objective)

    def _eval(self, model: z3.ModelRef, objective: Term) -> int | None:
        found = model.eval(self._int(objective), model_completion=True)
        return found.as_long() if z3.is_int_value(found) else None
