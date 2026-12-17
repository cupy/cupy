"""Readable, tabular, and Graphviz printers for Core IR graphs."""

from __future__ import annotations

from typing import Any
from collections.abc import Sequence

from .ssa import Instruction, Region
from .types import (
    HostScalarType,
    ScalarType,
    TensorType,
)


def format_type(value_type: Any) -> str:
    if isinstance(value_type, HostScalarType):
        return f"host<{value_type.python_type.__name__}>"
    if isinstance(value_type, ScalarType):
        return f"scalar<{value_type.numpy_dtype.name}>"
    if isinstance(value_type, TensorType):
        dims = "x".join(str(extent) for extent in value_type.shape)
        if dims:
            dims += "x"
        return f"tensor<{dims}{value_type.numpy_dtype.name}>"
    formatter = getattr(value_type, "format", None)
    return formatter() if callable(formatter) else repr(value_type)


def _format_configuration(operation):
    parts = []
    if operation.attrs:
        parts.append(repr(dict(operation.attrs)))
    if operation.annotations:
        parts.append(f'annotations={dict(operation.annotations)!r}')
    if operation.arguments:
        parts.append(f'arguments={operation.arguments!r}')
    return ' '.join(parts)


def _format_operations(
    operations: Sequence[Instruction], lines: list[str], indent: str
) -> None:
    for operation in operations:
        outputs = ", ".join(f"%{value.id}" for value in operation.outputs)
        inputs = ", ".join(f"%{value.id}" for value in operation.inputs)
        configuration = _format_configuration(operation)
        attrs = f' {configuration}' if configuration else ''
        out_types = ", ".join(
            format_type(value.type) for value in operation.outputs
        )
        assignment = f"{outputs} = " if outputs else ""
        lines.append(
            f"{indent}{assignment}{operation.opcode}({inputs}){attrs} : {out_types}"  # noqa: E501 (verbatim generated source/message)
        )
        for index, region in enumerate(operation.regions):
            arguments = ", ".join(
                f"%{value.id}: {format_type(value.type)}"
                for value in region.arguments
            )
            lines.append(f"{indent}  region {index}({arguments}) {{")
            _format_operations(region.operations, lines, indent + "    ")
            yielded = ", ".join(f"%{value.id}" for value in region.outputs)
            lines.append(f"{indent}    yield {yielded}")
            lines.append(f"{indent}  }}")


def format_graph(graph: Any) -> str:
    lines = [
        f"graph @{graph.name} [format={graph.ir_format} v{graph.version}]("
    ]
    for value in graph.inputs:
        lines.append(f"  %{value.id}: {format_type(value.type)}")
    lines.append(") {")
    _format_operations(graph.operations, lines, "  ")
    lines.append(
        "  return " + ", ".join(f"%{value.id}" for value in graph.outputs)
    )
    lines.append("}")
    return "\n".join(lines)


def format_tabular(graph: Any) -> str:
    rows: list[tuple[str, str, str, str, str, str]] = []
    for value in graph.inputs:
        rows.append(
            (
                "input",
                f"%{value.id}",
                "placeholder",
                "",
                format_type(value.type),
                "",
            )
        )
    for operation in graph.operations:
        rows.append(
            (
                "node",
                ", ".join(f"%{value.id}" for value in operation.outputs),
                operation.opcode,
                ", ".join(f"%{value.id}" for value in operation.inputs),
                ", ".join(
                    format_type(value.type) for value in operation.outputs
                ),
                _format_configuration(operation),
            )
        )
    rows.append(
        (
            "output",
            "",
            "return",
            ", ".join(f"%{v.id}" for v in graph.outputs),
            "",
            "",
        )
    )
    headers = ("kind", "outputs", "operation", "inputs", "type", "attributes")
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    def render(row: Sequence[str]) -> str:
        return " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(row)
        ).rstrip()

    return "\n".join(
        (
            render(headers),
            "-+-".join("-" * width for width in widths),
            *(render(row) for row in rows),
        )
    )


def _dot_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def to_dot(graph: Any) -> str:
    lines = [f'digraph "{_dot_escape(graph.name)}" {{', "  rankdir=LR;"]
    emitted_values: set[int] = set()
    for value in graph.inputs:
        label = _dot_escape(f"%{value.id}\n{format_type(value.type)}")
        lines.append(f'  v{value.id} [label="{label}", shape=ellipse];')
        emitted_values.add(value.id)
    operation_index = 0

    def emit_region(region: Region) -> None:
        nonlocal operation_index
        for operation in region.operations:
            index = operation_index
            operation_index += 1
            configuration = _format_configuration(operation)
            attrs = f'\n{configuration}' if configuration else ''
            label = _dot_escape(f"{operation.opcode}{attrs}")
            lines.append(f'  op{index} [label="{label}", shape=box];')
            for value in operation.inputs:
                lines.append(f"  v{value.id} -> op{index};")
            for value in operation.outputs:
                if value.id not in emitted_values:
                    value_label = _dot_escape(
                        f"%{value.id}\n{format_type(value.type)}"
                    )
                    lines.append(
                        f'  v{value.id} [label="{value_label}", shape=ellipse];'  # noqa: E501 (verbatim generated source/message)
                    )
                    emitted_values.add(value.id)
                lines.append(f"  op{index} -> v{value.id};")
            for nested in operation.regions:
                emit_region(nested)

    emit_region(graph.body)
    for index, value in enumerate(graph.outputs):
        lines.append(
            f'  result{index} [label="return {index}", shape=plaintext];'
        )
        lines.append(f"  v{value.id} -> result{index};")
    lines.append("}")
    return "\n".join(lines)
