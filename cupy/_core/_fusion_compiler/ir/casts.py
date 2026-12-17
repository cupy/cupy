"""Semantic contract for explicit tensor dtype conversions."""

from __future__ import annotations

import numpy as np

from .types import ScalarType, TensorType


def verify_cast(operation):
    source, target = operation.inputs[0].type, operation.outputs[0].type
    if not isinstance(source, (ScalarType, TensorType)) or type(
        source
    ) is not type(target):
        raise TypeError(
            "cast requires matching scalar or tensor input and output"
        )
    if isinstance(source, TensorType) and source.shape != target.shape:
        raise ValueError("cast must preserve its input shape")
    if np.dtype(operation.attrs["dtype"]) != target.numpy_dtype:
        raise ValueError("cast dtype must match its result type")
    if operation.function_name != "cast":
        raise ValueError("cast name must be 'cast'")
    if operation.attrs["order"] not in {"C", "F", "A", "K"}:
        raise ValueError("cast order must be normalized")
    if operation.attrs["layout"] not in {"C", "library"}:
        raise ValueError("cast layout must be C or library")
    if not isinstance(operation.attrs["copy"], bool):
        raise TypeError("cast copy must be boolean")
