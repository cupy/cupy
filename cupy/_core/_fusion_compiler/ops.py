"""CuPy argument binding and type/shape inference."""

from __future__ import annotations

from functools import lru_cache
from typing import Any
from collections.abc import Callable, Sequence

import numpy as np

import operator

from .host_functions import singleton_type


@singleton_type
class _NoValue:
    __slots__ = ()

    def __new__(cls):
        return _NO_VALUE

    def __repr__(self) -> str:
        return "<no value>"


_NO_VALUE = object.__new__(_NoValue)


# Imported after the sentinel: ir reaches back into this module while it
# is loading, and a reduction's signature spells _NO_VALUE as a default,
# which is read when the class is defined rather than when it is called.
from . import ir  # noqa: E402


BINARY_OPERATOR_NAMES = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "true_divide",
    "//": "floor_divide",
    "%": "remainder",
    "**": "power",
    "&": "bitwise_and",
    "|": "bitwise_or",
    "^": "bitwise_xor",
    "@": "matmul",
}

COMPARE_NAMES = {
    "==": "equal",
    "!=": "not_equal",
    "<": "less",
    "<=": "less_equal",
    ">": "greater",
    ">=": "greater_equal",
}

UNARY_NAMES = {
    "UNARY_POSITIVE": "positive",
    "UNARY_NEGATIVE": "negative",
    "UNARY_INVERT": "invert",
    "UNARY_NOT": "logical_not",
}


def normalize_axis(axis: Any, ndim: int) -> int:
    value = int(axis)
    if value < 0:
        value += ndim
    if value < 0 or value >= ndim:
        raise np.exceptions.AxisError(axis, ndim=ndim)
    return value


def take_shape(
    input_shape: Sequence[int],
    index_shape: Sequence[int],
    axis: Any,
) -> tuple[int, ...]:
    """Where ``take``'s index goes among the axes the operand keeps.

    The index stands in for the axis it gathers along, so its own axes
    are spliced in where that one was; without an axis the operand is
    flattened first and the index's shape is the whole answer.
    """
    if axis is None:
        return tuple(index_shape)
    normalized = normalize_axis(axis, len(input_shape))
    return (
        *input_shape[:normalized],
        *index_shape,
        *input_shape[normalized + 1:],
    )


def take_along_axis_shape(
    input_shape: Sequence[int],
    index_shape: Sequence[int],
    axis: Any,
) -> tuple[int, ...]:
    """A gather that takes axis for axis, so the ranks have to agree.

    The gathered axis takes the index's extent and every other axis is
    the two broadcast together.
    """
    if axis is None:
        if len(index_shape) != 1:
            raise ValueError(
                "`indices` and flattened `a` must have one dimension"
            )
        return tuple(index_shape)
    normalized = normalize_axis(axis, len(input_shape))
    if len(input_shape) != len(index_shape):
        raise ValueError(
            "`indices` and `a` must have the same number of dimensions"
        )
    return tuple(
        index_dim
        if current_axis == normalized
        else ir.broadcast_extents(((input_dim,), (index_dim,)))[0]
        for current_axis, (input_dim, index_dim) in enumerate(
            zip(input_shape, index_shape)
        )
    )


@lru_cache(maxsize=128)
def resolve_scan_dtype(
    name: str, input_dtype: np.dtype, dtype: Any | None
) -> np.dtype:
    """What a scan accumulates in, which only the dtypes decide."""
    if dtype is not None:
        return np.dtype(dtype)
    dummy = np.zeros((1,), dtype=input_dtype)
    return np.asarray(getattr(np, name)(dummy)).dtype


def normalize_axes(axis: Any, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, tuple):
        axes = axis
    else:
        axes = (axis,)
    normalized: list[int] = []
    for item in axes:
        value = int(item)
        if value < 0:
            value += ndim
        if value < 0 or value >= ndim:
            raise np.exceptions.AxisError(item, ndim=ndim)
        if value in normalized:
            raise ValueError("duplicate value in 'axis'")
        normalized.append(value)
    return tuple(sorted(normalized))


def resolve_reduction_type(
    name: str,
    input_type: ir.TensorType,
    axes: Sequence[int],
    *,
    dtype: Any | None,
    keepdims: bool,
) -> ir.TensorType:
    if dtype is not None:
        output_dtype = np.dtype(dtype)
    elif name in {"all", "any"}:
        output_dtype = np.dtype(np.bool_)
    else:
        dummy = np.zeros((1,), dtype=input_type.numpy_dtype)
        numpy_function = getattr(np, name)
        kwargs: dict[str, Any] = {}
        if name in {"sum", "prod", "mean"}:
            kwargs["dtype"] = None
        output_dtype = np.asarray(numpy_function(dummy, **kwargs)).dtype
    axes_set = set(axes)
    if keepdims:
        shape = tuple(
            input_type.shape[axis] if axis not in axes_set else 1
            for axis in range(input_type.ndim)
        )
    else:
        shape = tuple(
            dim
            for axis, dim in enumerate(input_type.shape)
            if axis not in axes_set
        )
    return ir.TensorType(output_dtype, shape)


# The Python implementation behind each operator spelling, which the
# decoder puts on the row so that a host operand is applied rather than
# dispatched on a second time.
BINARY_FUNCTIONS: dict[str, Callable[[Any, Any], Any]] = {
    '+': operator.add,
    '-': operator.sub,
    '*': operator.mul,
    '/': operator.truediv,
    '//': operator.floordiv,
    '%': operator.mod,
    '**': operator.pow,
    '&': operator.and_,
    '|': operator.or_,
    '^': operator.xor,
    '<<': operator.lshift,
    '>>': operator.rshift,
    '@': operator.matmul,
    '+=': operator.iadd,
    '-=': operator.isub,
    '*=': operator.imul,
    '/=': operator.itruediv,
    '//=': operator.ifloordiv,
    '%=': operator.imod,
    '**=': operator.ipow,
    '&=': operator.iand,
    '|=': operator.ior,
    '^=': operator.ixor,
    '<<=': operator.ilshift,
    '>>=': operator.irshift,
    '@=': operator.imatmul,
}
UNARY_FUNCTIONS: dict[str, Callable[[Any], Any]] = {
    'UNARY_POSITIVE': operator.pos,
    'UNARY_NEGATIVE': operator.neg,
    'UNARY_INVERT': operator.invert,
    'UNARY_NOT': operator.not_,
}
COMPARE_FUNCTIONS: dict[str, Callable[[Any, Any], Any]] = {
    '==': operator.eq,
    '!=': operator.ne,
    '<': operator.lt,
    '<=': operator.le,
    '>': operator.gt,
    '>=': operator.ge,
}
