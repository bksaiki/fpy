"""Program analyses for FPy programs"""

from .alias import Alias, AliasAnalysis, AllocSite, Region, region_sizes
from .array_size import (
    ArraySize,
    ArraySizeAnalysis,
    ArraySizeBound,
    ArraySizeInfer,
    ListSize,
    TupleSize,
    concrete_size,
    static_trip_count,
)
from .call_graph import CallGraph, CallGraphAnalysis, CallGraphError
from .context_use import (
    ContextScope,
    ContextScopeSite,
    ContextUse,
    ContextUseAnalysis,
    ContextUseSite,
    PartialContext,
    ScopeContext,
)
from .define_use import DefCtx, DefineUse, DefineUseAnalysis, UseSite
from .defs import Defs, DefsAnalysis
from .escape import Escape, EscapeAnalysis
from .format_infer import FormatAnalysis, FormatInfer
from .hoistability import Hoistability, HoistabilityAnalysis
from .live_vars import LiveVars, LiveVarsAnalysis
from .partial_eval import PartialEval, PartialEvalAnalysis, base_env
from .purity import Purity, PurityAnalysis
from .reachability import Reachability
from .reaching_defs import (
    AssignDef,
    Definition,
    DefSite,
    PhiDef,
    PhiSite,
    ReachingDefs,
    ReachingDefsAnalysis,
)
from .storage_infer import (
    StorageAnalysis,
    StorageDomain,
    StorageInfer,
    StorageSelectionError,
    of_bound,
)
from .syntax_check import FPySyntaxError, SyntaxCheck, SyntaxCheckAnalysis
from .type_infer import TypeAnalysis, TypeInfer, TypeInferError
from .value_class import (
    ValueClass,
    ValueClassAnalysis,
    ValueClassInfer,
    class_of,
    representable_classes,
)
