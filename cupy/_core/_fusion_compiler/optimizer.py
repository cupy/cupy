"""Fixed target-independent cleanup pipeline for Core IR."""

from __future__ import annotations

from dataclasses import dataclass

from .ir import Graph
from .ir.storage import simplify_storage
from .ir.passes import CSEPass, DCEPass


@dataclass(frozen=True)
class OptimizationReport:
    operations_before: int
    operations_after: int
    common_subexpressions_eliminated: int
    dead_operations_eliminated: int


def optimize_core(
    graph: Graph, **storage_options,
) -> tuple[Graph, OptimizationReport]:
    """Apply shared storage, CSE, and DCE cleanup to a cloned graph."""
    # Resolve storage identities before CSE can merge equal array producers.
    simplified = simplify_storage(graph, **storage_options)
    # simplify_storage hands back its own argument when there is no storage to
    # resolve. Only then does the graph still belong to the caller, and only
    # then do the passes below need a copy to mutate.
    optimized = simplified.clone() if simplified is graph else simplified
    before = len(optimized.operations)
    cse = CSEPass().run(optimized)
    dce = DCEPass().run(optimized)
    optimized.validate()
    return optimized, OptimizationReport(
        operations_before=before,
        operations_after=len(optimized.operations),
        common_subexpressions_eliminated=cse.eliminated,
        dead_operations_eliminated=dce.eliminated,
    )
