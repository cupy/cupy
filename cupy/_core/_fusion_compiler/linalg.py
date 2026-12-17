"""Shape inference and contraction normalization for Core linalg operations."""

from __future__ import annotations

from .diagnostics import GraphBreakError

import operator
from collections import Counter
from typing import Any, SupportsIndex, cast
from collections.abc import Sequence

import numpy as np


def _broadcast_batch(
    shapes: Sequence[Sequence[int]]
) -> tuple[int, ...]:
    """A matmul's batch axes, which drop a singleton rather than keeping it.

    Separate from the general broadcast because this one is written over
    operands that were padded to a common rank, so an extent of one is
    an operand saying nothing about the axis rather than an axis the
    operand does not have.
    """
    rank = max((len(shape) for shape in shapes), default=0)
    result: list[int] = []
    for offset in range(rank):
        choices = [
            shape[len(shape) - rank + offset]
            for shape in shapes
            if len(shape) >= rank - offset
        ]
        sized = [extent for extent in choices if extent != 1]
        if not sized:
            result.append(1)
        elif all(extent == sized[0] for extent in sized[1:]):
            result.append(sized[0])
        else:
            raise ValueError(
                "operands could not be broadcast together: "
                "{}".format(choices))
    return tuple(result)


def matmul_shape(
    lhs: Sequence[int], rhs: Sequence[int]
) -> tuple[int, ...]:
    """What a matmul leaves.

    A one-axis operand is padded to two, the axes in front of the last
    two broadcast, and the padded axis comes off again.
    """
    if not lhs or not rhs:
        raise ValueError(
            "matmul: Input operand does not have enough dimensions"
        )
    lhs_shape = (1, *lhs) if len(lhs) == 1 else tuple(lhs)
    rhs_shape = (*rhs, 1) if len(rhs) == 1 else tuple(rhs)
    batch = _broadcast_batch((lhs_shape[:-2], rhs_shape[:-2]))
    output = (*batch, lhs_shape[-2], rhs_shape[-1])
    if len(lhs) == 1:
        output = output[:-2] + output[-1:]
    if len(rhs) == 1:
        output = output[:-1]
    return output


def normalize_tensordot_axes(
    axes: Any, lhs_rank: int, rhs_rank: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if np.isscalar(axes):
        count = operator.index(cast(SupportsIndex, axes))
        if count < 0 or count > min(lhs_rank, rhs_rank):
            raise ValueError("shape-mismatch for sum")
        return tuple(range(lhs_rank - count, lhs_rank)), tuple(range(count))
    if len(axes) != 2:
        raise ValueError("axes must consist of two sequences")
    left, right = axes
    left = (left,) if np.isscalar(left) else tuple(left)
    right = (right,) if np.isscalar(right) else tuple(right)
    if len(left) != len(right):
        raise ValueError("shape-mismatch for sum")

    def normalize(items: Sequence[int], rank: int) -> tuple[int, ...]:
        result = tuple(int(axis) % rank for axis in items)
        if len(set(result)) != len(result):
            raise ValueError("repeated axis in contraction")
        for axis in items:
            if int(axis) < -rank or int(axis) >= rank:
                raise np.exceptions.AxisError(int(axis), ndim=rank)
        return result

    return normalize(left, lhs_rank), normalize(right, rhs_rank)


def contraction_shape(
    lhs: Sequence[int],
    rhs: Sequence[int],
    lhs_axes: Sequence[int],
    rhs_axes: Sequence[int],
) -> tuple[int, ...]:
    """Both operands' axes but the contracted ones, which have to agree."""
    for left, right in zip(lhs_axes, rhs_axes):
        if lhs[left] != rhs[right]:
            raise ValueError("shape-mismatch for sum")
    left_axes = set(lhs_axes)
    right_axes = set(rhs_axes)
    return (
        *(
            extent
            for axis, extent in enumerate(lhs)
            if axis not in left_axes
        ),
        *(
            extent
            for axis, extent in enumerate(rhs)
            if axis not in right_axes
        ),
    )


def einsum_labels(
    subscripts: str, ranks: tuple[int, int]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Expand a two-input einsum equation into explicit, unique labels."""

    equation = subscripts.replace(" ", "")
    inputs, arrow, explicit_output = equation.partition("->")
    terms = inputs.split(",")
    if len(terms) != 2:
        raise GraphBreakError(
            "only two-input einsum contractions are supported"
        )
    ellipsis_ranks = []
    for term, rank in zip(terms, ranks):
        if term.count("...") > 1:
            raise ValueError("each einsum term may contain one ellipsis")
        named = len(term.replace("...", ""))
        ellipsis_rank = rank - named
        if ellipsis_rank < 0 or ("..." not in term and ellipsis_rank):
            raise ValueError(
                "einstein sum subscripts string contains too many subscripts"
            )
        ellipsis_ranks.append(ellipsis_rank)
    ellipsis = tuple(f"@ellipsis{axis}" for axis in range(max(ellipsis_ranks)))

    def expand(term: str, ellipsis_rank: int) -> tuple[str, ...]:
        labels = tuple(term.replace("...", ""))
        if len(set(labels)) != len(labels):
            raise GraphBreakError("repeated labels within an einsum input")
        if "..." not in term:
            return labels
        before, after = term.split("...")
        return (*tuple(before), *ellipsis[-ellipsis_rank:], *tuple(after))

    lhs = expand(terms[0], ellipsis_ranks[0])
    rhs = expand(terms[1], ellipsis_ranks[1])
    counts = Counter((*lhs, *rhs))
    if arrow:
        if explicit_output.count("...") > 1:
            raise ValueError("output may contain one ellipsis")
        output = tuple(explicit_output.replace("...", ""))
        if "..." in explicit_output:
            before, after = explicit_output.split("...")
            output = (*tuple(before), *ellipsis, *tuple(after))
    else:
        output = (
            *ellipsis,
            *sorted(
                label
                for label, count in counts.items()
                if count == 1 and not label.startswith("@")
            ),
        )
    if len(set(output)) != len(output) or any(
        label not in counts for label in output
    ):
        raise ValueError("invalid einsum output subscripts")
    if any(count > 2 for count in counts.values()):
        raise GraphBreakError("einsum labels occurring more than twice")
    return lhs, rhs, output


def einsum_shape(
    lhs: Sequence[int],
    rhs: Sequence[int],
    labels: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
) -> tuple[int, ...]:
    """One extent per output label, taken from whichever operand names it.

    A label an operand carries with extent one is a label it broadcasts
    over, so the other operand's extent is the answer.
    """
    extents: dict[str, int] = {}
    for operand, shape in zip(labels[:2], (lhs, rhs)):
        for label, extent in zip(operand, shape):
            if (
                label in extents
                and extents[label] not in {1, extent}
                and extent != 1
            ):
                raise ValueError(f"Size of label {label!r} does not match")
            if label not in extents or extents[label] == 1:
                extents[label] = extent
    return tuple(extents[label] for label in labels[2])
