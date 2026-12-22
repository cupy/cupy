"""Common-subexpression and dead-code elimination for SSA graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .traits import OpTrait
from .core import Graph
from .ssa import Region, Value
from .types import attribute_key


@dataclass(frozen=True)
class CSEReport:
    eliminated: int


class CSEPass:
    def run(self, graph: Graph) -> CSEReport:
        eliminated = 0

        def process(region: Region) -> None:
            nonlocal eliminated
            expressions: dict[Any, tuple[Value, ...]] = {}
            for operation in tuple(region.operations):
                for nested in operation.regions:
                    process(nested)
                if not operation.is_effect_free():
                    expressions.clear()
                    continue
                if operation.has_trait(OpTrait.NO_CSE):
                    continue
                key = (
                    operation.op,
                    attribute_key(operation.annotations),
                    attribute_key(operation.arguments),
                    tuple(id(value) for value in operation.inputs),
                    tuple(
                        value.type.canonical() for value in operation.outputs
                    ),
                    tuple(region.canonical() for region in operation.regions),
                )
                previous = expressions.get(key)
                if previous is None:
                    expressions[key] = operation.outputs
                    continue
                for result, replacement in zip(operation.outputs, previous):
                    result.replace_all_uses_with(replacement)
                operation.erase()
                eliminated += 1

        process(graph.body)
        return CSEReport(eliminated)


@dataclass(frozen=True)
class DCEReport:
    eliminated: int


class DCEPass:
    def run(self, graph: Graph) -> DCEReport:
        eliminated = 0

        def process(region: Region) -> None:
            nonlocal eliminated
            for operation in tuple(region.operations):
                for nested in operation.regions:
                    process(nested)
            live = {value.id for value in region.outputs}
            for operation in reversed(tuple(region.operations)):
                needed = any(value.id in live for value in operation.outputs)
                removable = operation.is_removable()
                if not needed and removable:
                    operation.erase(safe=False)
                    eliminated += 1
                    continue
                live.update(value.id for value in operation.external_inputs)

        process(graph.body)
        return DCEReport(eliminated)
