"""
The z3 backend for the digit-bound store, and its default.

One incremental z3 solver per component.  A maximum is found by bisection
over satisfiability checks.
"""

from collections.abc import Iterable

import z3

from .solver import (
    And,
    App,
    Atom,
    Cmp,
    Constraint,
    Fact,
    Fn,
    Formula,
    Iff,
    Implies,
    Ite,
    Lit,
    Node,
    Not,
    Or,
    Pred,
    Rel,
    Select,
    Status,
    Term,
    _ComponentSolver,
    _parts,
    _Var,
)

__all__ = ['Z3Solver']


class Z3Solver(_ComponentSolver[z3.Solver]):
    """:class:`~fpy2.analysis.digit_bound.solver.Solver` backed by z3.

    Linear integer arithmetic with uninterpreted functions; *timeout_ms*
    guards against a pathological system rather than an expected path.
    """

    _env: dict[_Var, z3.ArithRef]

    _nodes: dict[Node, z3.ExprRef]
    """Each node's z3 form, built once."""

    _fns: dict[Fn, z3.FuncDeclRef]

    _encoded: dict[Term, z3.ArithRef]
    """Each term's z3 form, built once: the same terms recur across one
    store's constraints."""

    _literals: dict[int, z3.BoolRef]
    """Each guard literal's z3 form."""

    def __init__(self, timeout_ms: int = 10_000, keep_trace: bool = False) -> None:
        super().__init__(timeout_ms, keep_trace)
        self._env = {}
        self._nodes = {}
        self._fns = {}
        self._encoded = {}
        self._literals = {}

    def _to_z3(self, term: Term) -> z3.ArithRef:
        cached = self._encoded.get(term)
        if cached is None:
            cached = self._encoded[term] = self._sum(term.coeffs, term.const)
        return cached

    def _sum(self, coeffs: Iterable[tuple[Atom, int]], const: int) -> z3.ArithRef:
        """`sum(c * atom) + const`, as z3 would be written it by hand: no unit
        coefficients, no zero."""
        parts: list[z3.ArithRef] = []
        for v, c in coeffs:
            z = self._atom(v)
            parts.append(z if c == 1 else -z if c == -1 else c * z)
        if const or not parts:
            parts.append(z3.IntVal(const))
        return parts[0] if len(parts) == 1 else z3.Sum(parts)

    def _atom(self, v: Atom) -> z3.ArithRef:
        if isinstance(v, _Var):
            z = self._env.get(v)
            if z is None:
                z = self._env[v] = z3.Int(f'{v.name}#{v.index}')
            return z
        out = self._node(v)
        assert isinstance(out, z3.ArithRef)
        return out

    def _formula(self, f: Formula) -> z3.BoolRef:
        return z3.BoolVal(f) if isinstance(f, bool) else self._node(f)

    def _node(self, node: Node) -> z3.ExprRef:
        """*node*'s z3 form, each node it is built from first, without
        recursing: a chain of `Ite` can be deeper than Python's stack."""
        todo = [node]
        while todo:
            x = todo[-1]
            if x in self._nodes:
                todo.pop()
                continue
            missing = [n for n in _nodes_in(x) if n not in self._nodes]
            if missing:
                todo.extend(missing)
                continue
            todo.pop()
            self._nodes[x] = self._build(x)
        return self._nodes[node]

    def _build(self, x: Node) -> z3.ExprRef:
        """*x*'s z3 form, every node it is built from already encoded."""
        match x:
            case Ite():
                return z3.If(self._formula(x.cond), self._to_z3(x.then), self._to_z3(x.other))
            case App() | Pred():
                fn = self._fns.get(x.fn)
                if fn is None:
                    result = z3.BoolSort() if x.fn.boolean else z3.IntSort()
                    sorts = [z3.IntSort()] * x.fn.arity
                    fn = self._fns[x.fn] = z3.Function(f'{x.fn.name}#{x.fn.index}', *sorts, result)
                return fn(*map(self._to_z3, x.args))
            case Lit():
                return self._literal(x.literal)
            case Cmp():
                # `t <= 0` as `lhs <= rhs`, each side's terms where they are positive
                t = x.term
                lhs = self._sum([(v, c) for v, c in t.coeffs if c > 0], max(t.const, 0))
                rhs = self._sum([(v, -c) for v, c in t.coeffs if c < 0], max(-t.const, 0))
                return lhs <= rhs if x.op is Rel.LE else lhs == rhs
            case And():
                return z3.And(*map(self._formula, x.args))
            case Or():
                return z3.Or(*map(self._formula, x.args))
            case Not():
                return z3.Not(self._formula(x.arg))
            case Implies():
                return z3.Implies(self._formula(x.a), self._formula(x.b))
            case Iff():
                return self._formula(x.a) == self._formula(x.b)
            case Select():
                return z3.If(self._formula(x.cond), self._formula(x.then), self._formula(x.other))
            case _:
                raise RuntimeError(f'unreachable: {x}')

    def _literal(self, i: int) -> z3.BoolRef:
        literal = self._literals.get(i)
        if literal is None:
            literal = self._literals[i] = z3.Bool(f'g#{i}')
        return literal

    def _new(self) -> z3.Solver:
        s = z3.Solver()
        s.set('timeout', self.timeout_ms)
        # a model is read for a few values, and compacting it first costs more
        # than it saves; per solver, so no other z3 user's models change
        s.set('model.compact', False)
        return s

    def _encode(self, into: z3.Solver, constraint: Constraint | Fact) -> None:
        if isinstance(constraint, Fact):
            rel = self._formula(constraint.formula)
        else:
            lhs = self._to_z3(constraint.lhs)
            rhs = [self._to_z3(r) for r in constraint.rhs]
            match constraint.op:
                case Rel.EQ:
                    rel = lhs == rhs[0]
                case Rel.LE:
                    rel = lhs <= rhs[0]
                case Rel.LE_MAX:
                    rel = z3.Or([lhs <= r for r in rhs])
                case _:
                    raise RuntimeError(f'unreachable: {constraint.op}')
        if constraint.guard:
            rel = z3.Implies(z3.And([self._literal(g) for g in constraint.guard]), rel)
        into.add(rel)

    def _encode_literal(self, into: z3.Solver, literal: int) -> None:
        into.add(self._literal(literal))

    @staticmethod
    def _status_of(result: z3.CheckSatResult) -> Status:
        if result == z3.sat:
            return Status.SAT
        if result == z3.unsat:
            return Status.UNSAT
        return Status.UNKNOWN

    def _check(
        self, into: z3.Solver, literals: tuple[int, ...],
        bound: tuple[Term, int] | None = None,
    ) -> Status:
        assumptions = [self._literal(g) for g in literals]
        if bound is not None:
            t, k = bound
            assumptions.insert(0, self._to_z3(t) >= k)
        return self._status_of(into.check(*assumptions))

    def _value(self, into: z3.Solver, objective: Term) -> int | None:
        found = into.model().eval(self._to_z3(objective), model_completion=True)
        return found.as_long() if z3.is_int_value(found) else None


def _nodes_in(x: Node) -> list[Node]:
    """The nodes *x* is built from directly, through its terms' atoms too."""
    out: list[Node] = []
    for p in _parts(x):
        match p:
            case Term():
                out.extend(a for a, _ in p.coeffs if not isinstance(a, _Var))
            case bool() | int() | Fn():
                pass
            case _:
                out.append(p)
    return out
