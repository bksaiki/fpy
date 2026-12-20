"""
A cvc5 backend for digit-bound inference, for comparison with z3.

The same encoding as :class:`~fpy2.analysis.digit_bound.Z3Solver`, through
cvc5's base API.  cvc5 does not optimize, so every maximum is found by
bisection, as :class:`~fpy2.analysis.digit_bound.Z3Solver` does.
"""

import cvc5
from cvc5 import Kind

from fpy2.analysis.digit_bound.solver import (
    And,
    App,
    Cmp,
    Fn,
    Formula,
    Iff,
    Implies,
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
    IntVar,
)

__all__ = ['Cvc5Solver']


class Cvc5Solver(_ComponentSolver[cvc5.Solver, cvc5.Term]):
    """:class:`~fpy2.analysis.digit_bound.Solver` backed by cvc5.

    One incremental cvc5 solver per component, in ``QF_UFLIA``, over one term
    manager.  *timeout_ms* bounds each check (``tlimit-per``).
    """

    _tm: cvc5.TermManager

    _fns: dict[Fn, cvc5.Term]

    def __init__(self, timeout_ms: int = 10_000, keep_trace: bool = False) -> None:
        super().__init__(timeout_ms, keep_trace)
        self._tm = cvc5.TermManager()
        self._fns = {}

    def _int(self, k: int) -> cvc5.Term:
        # `mkInteger` takes a C int; its string form takes any integer
        return self._tm.mkInteger(str(k))

    def _app(self, kind: Kind, args: list[cvc5.Term]) -> cvc5.Term:
        """*kind* over *args*, or the one argument alone: cvc5's n-ary kinds
        take at least two."""
        return args[0] if len(args) == 1 else self._tm.mkTerm(kind, *args)

    def _var(self, v: IntVar) -> cvc5.Term:
        return self._tm.mkConst(self._tm.getIntegerSort(), f'{v.name}#{v.index}')

    def _new_literal(self, literal: int) -> cvc5.Term:
        return self._tm.mkConst(self._tm.getBooleanSort(), f'g#{literal}')

    def _truth(self, value: bool) -> cvc5.Term:
        return self._tm.mkBoolean(value)

    def _sum(self, coeffs: list[tuple[cvc5.Term, int]], const: int) -> cvc5.Term:
        parts = [x if c == 1 else self._tm.mkTerm(Kind.MULT, self._int(c), x) for x, c in coeffs]
        if const or not parts:
            parts.append(self._int(const))
        return self._app(Kind.ADD, parts)

    def _fn(self, fn: Fn) -> cvc5.Term:
        out = self._fns.get(fn)
        if out is None:
            result = self._tm.getBooleanSort() if fn.boolean else self._tm.getIntegerSort()
            sort = self._tm.mkFunctionSort([self._tm.getIntegerSort()] * fn.arity, result)
            out = self._fns[fn] = self._tm.mkConst(sort, f'{fn.name}#{fn.index}')
        return out

    def _bools(self, fs: tuple[Formula, ...]) -> list[cvc5.Term]:
        return [self._formula(f) for f in fs]

    def _build(self, x: Node) -> cvc5.Term:
        tm = self._tm
        match x:
            case Ite():
                return tm.mkTerm(Kind.ITE, self._formula(x.cond), self._term(x.then), self._term(x.other))
            case App() | Pred():
                return tm.mkTerm(Kind.APPLY_UF, self._fn(x.fn), *map(self._term, x.args))
            case Cmp():
                return tm.mkTerm(Kind.LEQ if x.op is Rel.LE else Kind.EQUAL, self._term(x.term), self._int(0))
            case And():
                return self._app(Kind.AND, self._bools(x.args))
            case Or():
                return self._app(Kind.OR, self._bools(x.args))
            case Not():
                return tm.mkTerm(Kind.NOT, self._formula(x.arg))
            case Implies():
                return tm.mkTerm(Kind.IMPLIES, self._formula(x.a), self._formula(x.b))
            case Iff():
                return tm.mkTerm(Kind.EQUAL, self._formula(x.a), self._formula(x.b))
            case Select():
                return tm.mkTerm(Kind.ITE, self._formula(x.cond), self._formula(x.then), self._formula(x.other))
            case _:
                raise RuntimeError(f'unreachable: {x}')

    def _new(self) -> cvc5.Solver:
        s = cvc5.Solver(self._tm)
        s.setOption('incremental', 'true')
        s.setOption('produce-models', 'true')
        s.setOption('tlimit-per', str(self.timeout_ms))
        s.setLogic('QF_UFLIA')
        return s

    def _add(self, into: cvc5.Solver, formula: cvc5.Term) -> None:
        into.assertFormula(formula)

    def _check(self, into: cvc5.Solver, literals: tuple[int, ...], bound: tuple[Term, int] | None = None) -> Status:
        assumptions = [self._literal(g) for g in literals]
        if bound is not None:
            t, k = bound
            assumptions.insert(0, self._tm.mkTerm(Kind.GEQ, self._term(t), self._int(k)))
        result = into.checkSatAssuming(*assumptions)
        if result.isSat():
            return Status.SAT
        if result.isUnsat():
            return Status.UNSAT
        return Status.UNKNOWN

    def _value(self, into: cvc5.Solver, objective: Term) -> int | None:
        found = into.getValue(self._term(objective))
        return found.getIntegerValue() if found.isIntegerValue() else None
