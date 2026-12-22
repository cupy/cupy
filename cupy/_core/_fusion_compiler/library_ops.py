"""CuPy calls shared by CoreIR execution backends.

These adapt captured signatures to existing CuPy operations; they do not
implement fusion scheduling or CUDA kernels.
"""

# TODO(seberg): Should this file be integrated into the Op classes directly?

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cupy as cp
import numpy as np

from .ir.ssa import Instruction


def elementwise_call(op, arguments, target=None):
    args = list(arguments)
    mask = args.pop() if op.attrs.get("has_where") else None
    dtype = op.outputs[0].type.numpy_dtype
    if op.opcode == "elementwise.cast":
        result = args[0].astype(
            dtype, order=op.attrs["order"], copy=op.attrs["copy"]
        )
    elif op.function_name == "identity":
        result = cp.asarray(args[0], dtype=dtype)
    else:
        kwargs = {}
        if op.attrs.get("dtype") is not None:
            kwargs["dtype"] = np.dtype(op.attrs["dtype"])
        result = cp.asarray(
            getattr(cp, op.function_name)(*args, **kwargs), dtype=dtype
        )
    if mask is not None:
        masked = cp.empty_like(result) if target is None else target
        cp.copyto(
            masked,
            result,
            where=cp.asarray(mask, dtype=cp.bool_),
            casting="unsafe",
        )
        result = masked
    return result


def linalg_call(op, arguments, target=None):
    """Delegate one contraction with its captured precision/layout contract."""
    name = op.function_name
    if name == "matmul":
        return cp.matmul(
            *arguments,
            out=target,
            dtype=np.dtype(op.attrs["dtype"]),
            casting=op.attrs["casting"],
            order=op.attrs["order"],
        )
    if name == "dot":
        return cp.dot(*arguments, out=target)
    if name == "tensordot":
        # The normalized pair rather than the ``axes`` the caller wrote,
        # which is one of the two forms CuPy takes and the only one the
        # operation keeps.
        result = cp.tensordot(
            *arguments,
            axes=(op.attrs["lhs_axes"], op.attrs["rhs_axes"]))
    else:
        kwargs = {"optimize": op.attrs["optimize"]}
        inferred = np.result_type(*(argument.dtype for argument in arguments))
        requested = np.dtype(op.attrs["dtype"])
        if requested != inferred:
            kwargs["dtype"] = requested
        result = cp.einsum(op.attrs["subscripts"], *arguments, **kwargs)
    if target is not None:
        cp.copyto(target, result, casting="unsafe")
        return target
    return result


def fft_call(op, arguments, target=None):
    result = getattr(cp.fft, op.function_name)(
        arguments[0],
        n=op.attrs["n"],
        axis=op.attrs["axis"],
        norm=op.attrs["norm"],
    )
    if target is not None:
        cp.copyto(target, result, casting="no")
        return target
    return result


def reduction_call(op, arguments):
    name = op.function_name
    array = arguments[0]
    axes = tuple(op.attrs["axes"])
    keep = op.attrs["keepdims"]
    dtype = np.dtype(op.attrs["result_dtype"])
    requested = op.attrs.get("dtype")
    kwargs = {"axis": axes, "keepdims": keep}
    if requested is not None:
        kwargs["dtype"] = np.dtype(requested)
    if name in {"var", "std"}:
        kwargs["ddof"] = op.attrs.get("ddof", 0)
    if name in {"argmin", "argmax"}:
        kwargs["axis"] = op.attrs["axis"]
    if name == "count_nonzero":
        # Some supported CuPy versions have no keepdims keyword here.
        kwargs.pop("keepdims")
    if not op.attrs.get("has_where") and not op.attrs.get("has_initial"):
        result = getattr(cp, name)(array, **kwargs)
        if name == "count_nonzero" and keep:
            result = result.reshape(
                tuple(1 if i in axes else n for i, n in enumerate(array.shape))
            )
        return result

    mask = (
        cp.broadcast_to(cp.asarray(arguments[1], dtype=cp.bool_), array.shape)
        if op.attrs.get("has_where")
        else cp.ones(array.shape, dtype=cp.bool_)
    )
    if name.startswith("nan"):
        mask = mask & ~cp.isnan(array)
    base = name.removeprefix("nan")
    if base == "mean":
        accumulator = (
            np.dtype(cp.float32) if dtype == np.dtype(cp.float16) else dtype
        )
        values = array.astype(accumulator)
        counts = cp.sum(mask, axis=axes, keepdims=True)
        result = (
            cp.sum(cp.where(mask, values, 0), axis=axes, keepdims=True)
            / counts
        )
        result = result.astype(dtype, copy=False)
        return result if keep else cp.squeeze(result, axis=axes)
    identities = {"sum": 0, "prod": 1, "all": True, "any": False}
    if base in {"min", "max"}:
        if array.dtype.kind in "fc":
            identity = np.inf if base == "min" else -np.inf
        elif array.dtype.kind == "b":
            identity = base == "min"
        else:
            info = np.iinfo(array.dtype)
            identity = info.max if base == "min" else info.min
    else:
        identity = identities[base]
    selected = cp.where(mask, array, cp.asarray(identity, dtype=array.dtype))
    if base in {"sum", "prod"} and dtype == np.dtype(cp.float16):
        kwargs["dtype"] = cp.float32
    # Initial makes an empty min/max well defined without a device scalar read.
    if base in {"min", "max"} and math.prod(array.shape[i] for i in axes) == 0:
        shape = (
            tuple(1 if i in axes else n for i, n in enumerate(array.shape))
            if keep
            else tuple(n for i, n in enumerate(array.shape) if i not in axes)
        )
        result = cp.full(shape, identity, dtype=dtype)
    else:
        result = getattr(cp, base)(selected, **kwargs)
    if name in {"nanmin", "nanmax"}:
        result = cp.where(
            cp.any(mask, axis=axes, keepdims=keep), result, cp.nan
        )
    if op.attrs.get("has_initial"):
        # The initial value is the operand after the mask, when there is one.
        initial = cp.asarray(
            arguments[1 + bool(op.attrs.get("has_where"))], dtype=dtype)
        combine = {
            "sum": cp.add,
            "prod": cp.multiply,
            "min": cp.minimum,
            "max": cp.maximum,
        }[base]
        if name in {"nanmin", "nanmax"}:
            combine = cp.fmin if base == "min" else cp.fmax
        result = combine(result, initial)
    return result.astype(dtype, copy=False)


def _creation_call(
    operation: Instruction,
    arguments: Sequence[Any],
    shape: tuple[int, ...],
) -> Any:
    """Run one creation, whose operands are in the order it builds them.

    A creation takes its operands positionally because that is all it
    needs: the extents are in the output's shape and everything else the
    call wants is an attribute, so there is no structure here to rebuild
    and no name to look one up by.
    """
    name = operation.function_name
    dtype = np.dtype(operation.attrs["dtype"])
    if name == "arange":
        start, stop, step = arguments
        return cp.arange(start, stop, step, dtype=dtype)
    if name == "linspace":
        start, stop, num = arguments
        return cp.linspace(
            start,
            stop,
            num,
            endpoint=operation.attrs["endpoint"],
            dtype=dtype,
            axis=operation.attrs["axis"],
        )
    if name in {"zeros", "ones"}:
        return getattr(cp, name)(
            shape, dtype=dtype, order=operation.attrs["order"]
        )
    if name == "full":
        fill_value, = arguments
        return cp.full(
            shape, fill_value, dtype=dtype, order=operation.attrs["order"]
        )
    if name == "eye":
        offset, = arguments
        return cp.eye(
            shape[0],
            shape[1],
            k=offset,
            dtype=dtype,
            order=operation.attrs["order"],
        )
    if name == "identity":
        return cp.identity(shape[0], dtype=dtype)
    kwargs = {
        "dtype": dtype,
        "order": operation.attrs["order"],
        "subok": operation.attrs.get("subok"),
        "shape": shape,
    }
    if name == "full_like":
        source, fill_value = arguments
        return cp.full_like(source, fill_value, **kwargs)
    source, = arguments
    return getattr(cp, name)(source, **kwargs)
