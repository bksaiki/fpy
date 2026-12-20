"""Digit-bound inference: how many binades separate a value from the position
it is rounded at, which is the precision of the resulting fixed-point value.

Bounded symbolic execution over a solver: :mod:`symbolic` is what format
inference reads, :mod:`interpret` the interpreter (:mod:`syntax` what a
statement's text says), :mod:`system` the constraint system it builds and
:mod:`lists` its lists, with :mod:`elements` facts about every element and
:mod:`reductions` the rules for a list as a whole; :mod:`solver` is the
constraint language and the interface to a solver, :mod:`z3_solver` the
backend, and :mod:`backends` which one a system gets.
"""

from .backends import default_solver, solver_factory
from .solver import MeasuredSolver, QueryRecord, Solver, SolverStats, Term
from .symbolic import (
    Bounds,
    DigitBoundAnalysis,
    DigitBoundInfer,
    DigitBoundParams,
    DigitBounds,
)
from .z3_solver import Z3Solver

__all__ = [
    'Bounds',
    'DigitBoundAnalysis',
    'DigitBoundInfer',
    'DigitBoundParams',
    'DigitBounds',
    'MeasuredSolver',
    'QueryRecord',
    'Solver',
    'SolverStats',
    'Term',
    'Z3Solver',
    'default_solver',
    'solver_factory',
]
