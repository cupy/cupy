"""Core IR graph ownership, structural fingerprints, and public inspection."""

from __future__ import annotations

from hashlib import sha256
import json
import sys
from typing import Any, TextIO
from collections.abc import Iterator

from .printing import format_graph, format_tabular, to_dot
from .ssa import (
    Instruction, Region, Value, clone_region_parts, verify_graph,
)


IR_FORMAT = "cupy.fusion.core"
IR_VERSION = 2


class Graph:
    """An independently owned Core IR body and its runtime bindings."""

    def __init__(
        self,
        name: str,
        inputs: tuple[Value, ...],
        operations: tuple[Instruction, ...],
        outputs: tuple[Value, ...],
        *,
        runtime_bindings: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.runtime_bindings = dict(runtime_bindings or {})
        self.revision = 0
        self._fingerprint_revision = -1
        self._fingerprint: str | None = None
        self._body = clone_region_parts(inputs, operations, outputs)
        self._body.parent_graph = self

    @property
    def body(self) -> Region:
        return self._body

    @property
    def ir_format(self) -> str:
        return IR_FORMAT

    @property
    def version(self) -> int:
        return IR_VERSION

    @property
    def inputs(self) -> tuple[Value, ...]:
        return self.body.arguments

    @property
    def operations(self) -> tuple[Instruction, ...]:
        return self.body.operations

    @property
    def outputs(self) -> tuple[Value, ...]:
        return self.body.outputs

    def walk_operations(
        self, *, recursive: bool = True
    ) -> Iterator[Instruction]:
        def walk_region(region: Region) -> Iterator[Instruction]:
            for operation in region.operations:
                yield operation
                if recursive:
                    for nested in operation.regions:
                        yield from walk_region(nested)

        yield from walk_region(self.body)

    def is_output(self, value: Value) -> bool:
        return value in self.body.outputs or any(
            value in region.outputs
            for operation in self.walk_operations()
            for region in operation.regions
        )

    def validate(self) -> None:
        verify_graph(self)

    verify = validate

    def canonical(self) -> Any:
        return (self.ir_format, self.version, *self.body.canonical())

    @property
    def structural_hash(self) -> str:
        if self._fingerprint_revision != self.revision:
            payload = json.dumps(
                self.canonical(), sort_keys=True, default=repr
            ).encode()
            self._fingerprint = sha256(payload).hexdigest()
            self._fingerprint_revision = self.revision
        assert self._fingerprint is not None
        return self._fingerprint

    def format(self) -> str:
        return format_graph(self)

    def print_readable(self, *, file: TextIO | None = None) -> str:
        text = self.format()
        print(text, file=sys.stdout if file is None else file)
        return text

    def format_tabular(self) -> str:
        return format_tabular(self)

    def print_tabular(self, *, file: TextIO | None = None) -> str:
        text = self.format_tabular()
        print(text, file=sys.stdout if file is None else file)
        return text

    def to_dot(self) -> str:
        return to_dot(self)

    def clone(self) -> Graph:
        return Graph(
            self.name, self.inputs, self.operations, self.outputs,
            runtime_bindings=self.runtime_bindings,
        )

    def _touch(self) -> None:
        self.revision += 1
