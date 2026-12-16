"""
Escape summaries: which of a function's list parameters outlive the call.

A parameter is retained when its alias region is returned, is reachable from
another parameter, or is marked *shared outward*.  Writing a list during the call
does not retain it.
"""

from dataclasses import dataclass

from ..ast import Argument, FuncDef
from .alias import Alias, AliasAnalysis, Region
from .define_use import DefineUse, DefineUseAnalysis
from .memo import memoized


@dataclass(frozen=True)
class EscapeAnalysis:
    """Which of a function's parameters outlive a call to it, and which it may
    store into, by index."""

    retained: frozenset[int]
    """the parameters that outlive a call"""
    written: frozenset[int]
    """the parameters it may store into"""
    func: FuncDef
    """the function summarized"""
    summaries: dict[FuncDef, 'EscapeAnalysis']
    """the callees' summaries it read, a memo it filled"""
    def_use: DefineUseAnalysis
    """the def-use analysis it was computed from"""
    alias: AliasAnalysis
    """the alias analysis it was computed from"""

    def retains(self, index: int) -> bool:
        return index in self.retained

    def writes(self, index: int) -> bool:
        return index in self.written


class Escape:
    """Escape summaries for FPy programs."""

    @staticmethod
    def analyze(
        func: FuncDef,
        summaries: dict[FuncDef, EscapeAnalysis] | None = None,
        def_use: DefineUseAnalysis | None = None,
        alias: AliasAnalysis | None = None,
    ) -> EscapeAnalysis:
        """*func*'s :class:`EscapeAnalysis`.

        Args:
            func: the function to summarize.
            summaries: summaries of its callees, a memo; see
                :meth:`Alias.analyze`.
            def_use: reuse an existing def-use analysis.
            alias: reuse an existing alias analysis.
        """
        if not isinstance(func, FuncDef):
            raise TypeError(f"expected a 'FuncDef', got {func}")
        def compute() -> EscapeAnalysis:
            du = DefineUse.analyze(func) if def_use is None else def_use
            memo = {} if summaries is None else summaries
            aa = Alias.analyze(func, def_use=du, summaries=memo) if alias is None else alias
            params = aa.param_regions()
            return EscapeAnalysis(
                frozenset(
                    i for i, region in params.items()
                    if any(_retains(aa, r, func.args[i]) for r in aa.within(region))
                ),
                frozenset(i for i, region in params.items() if aa.may_write(region)),
                func, memo, du, aa,
            )

        linked = frozenset() if alias is None else alias.linked
        return memoized(func, EscapeAnalysis, linked, compute)


def _retains(alias: AliasAnalysis, region: Region, arg: Argument) -> bool:
    """Whether *region* outlives a call, given *arg* is the parameter asked
    about."""
    if alias.returned_at(region) or alias.escapes_at(region):
        return True
    # reachable from a *different* parameter: the caller can find it through
    # something it already holds
    return any(
        s.kind == 'param' and s.node is not arg
        for s in alias.sites_at(region)
    )
