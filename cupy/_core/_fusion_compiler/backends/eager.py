"""Reference execution selected by leaving the semantic graph unchanged."""

from __future__ import annotations

from .base import GraphBackend


class EagerBackend(GraphBackend):
    name = 'eager'

    def transform(self, graph, runtime_inputs):
        return graph
