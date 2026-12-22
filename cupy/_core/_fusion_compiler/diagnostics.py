"""User-facing compilation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pprint import pformat
import sys
from typing import Any, TextIO, TYPE_CHECKING
from collections.abc import Mapping

if TYPE_CHECKING:
    from .ir import Graph


class GraphBreakError(RuntimeError):
    pass


@dataclass(frozen=True)
class GraphBreak:
    offset: int | None
    line: int | None
    reason: str


@dataclass
class CompiledRegion:
    graph: Graph
    source: str
    kernel_count: int
    cache_hit: bool = False
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_executable(cls, executable, cache_hit):
        """One region's report, out of the executable that ran it.

        The hit is told rather than read, because an executable is
        shared between the runs that reach it and its own flag says
        whether any of them found it in the cache, not whether this one
        did.
        """
        return cls(
            executable.graph, executable.source,
            executable.kernel_count, cache_hit, executable.metadata)


@dataclass
class Explanation:
    function_name: str
    result: Any = None
    regions: list[CompiledRegion] = field(default_factory=list)
    graph_breaks: list[GraphBreak] = field(default_factory=list)

    @property
    def kernel_count(self) -> int:
        return sum(region.kernel_count for region in self.regions)

    @property
    def graphs(self) -> tuple[Graph, ...]:
        return tuple(region.graph for region in self.regions)

    def __str__(self) -> str:
        lines = [
            f"CuPy fusion explanation for {self.function_name}",
            f"  regions: {len(self.regions)}",
            f"  kernels: {self.kernel_count}",
            f"  graph breaks: {len(self.graph_breaks)}",
        ]
        for index, region in enumerate(self.regions):
            lines.append(
                f"  region {index}: {region.graph.structural_hash[:12]} "
                f"({region.kernel_count} kernel(s), cache_hit={region.cache_hit})"  # noqa: E501 (verbatim generated source/message)
            )
        for graph_break in self.graph_breaks:
            where = (
                f"line {graph_break.line}"
                if graph_break.line
                else f"offset {graph_break.offset}"
            )
            lines.append(f"  break at {where}: {graph_break.reason}")
        return "\n".join(lines)

    def format_readable(
        self,
        *,
        include_source: bool = False,
        include_metadata: bool = True,
    ) -> str:
        """Return a complete, human-readable compilation report."""
        lines = [str(self)]
        for index, region in enumerate(self.regions):
            lines.extend(
                (
                    "",
                    f"region {index} IR:",
                    region.graph.format(),
                )
            )
            if include_metadata and region.backend_metadata:
                lines.extend(
                    (
                        "",
                        f"region {index} backend metadata:",
                        pformat(
                            dict(region.backend_metadata), sort_dicts=True
                        ),
                    )
                )
            if include_source:
                lines.extend(
                    ("", f"region {index} generated source:", region.source)
                )
        return "\n".join(lines)

    def print_readable(
        self,
        *,
        include_source: bool = False,
        include_metadata: bool = True,
        file: TextIO | None = None,
    ) -> str:
        """Print and return :meth:`format_readable`."""
        text = self.format_readable(
            include_source=include_source,
            include_metadata=include_metadata,
        )
        print(text, file=sys.stdout if file is None else file)
        return text
