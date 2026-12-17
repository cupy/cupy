"""Host-only geometry and metadata views for one-axis CuPy windows."""

from __future__ import annotations

from .diagnostics import GraphBreakError

import operator

import cupy as cp


def window_geometry(
    shape, window_shape, axis=None, *, subok=False, writeable=False
):
    if writeable:
        raise GraphBreakError("Writeable views are not supported.")
    if subok:
        raise GraphBreakError("window subclasses use CuPy fallback")
    widths = (
        tuple(window_shape)
        if isinstance(window_shape, (tuple, list))
        else (window_shape,)
    )
    widths = tuple(operator.index(width) for width in widths)
    if any(width < 0 for width in widths):
        raise ValueError("`window_shape` cannot contain negative values")
    axes = (
        tuple(range(len(shape)))
        if axis is None
        else (tuple(axis) if isinstance(axis, (tuple, list)) else (axis,))
    )
    axes = tuple(operator.index(a) for a in axes)
    if any(a < -len(shape) or a >= len(shape) for a in axes):
        raise ValueError("axis is out of bounds for array")
    axes = tuple(a % len(shape) for a in axes)
    if len(widths) != len(axes):
        raise ValueError("Must provide matching length window_shape and axis")
    trimmed = list(shape)
    for a, width in zip(axes, widths):
        if width > trimmed[a]:
            raise ValueError(
                "window shape cannot be larger than input array shape"
            )
        trimmed[a] -= width - 1
    if len(axes) != 1:
        raise GraphBreakError("native windows require one windowed axis")
    return axes[0], widths[0], (*trimmed, *widths)


def window_view(x, window_shape, axis=None, *, subok=False, writeable=False):
    a, _, shape = window_geometry(
        x.shape, window_shape, axis, subok=subok, writeable=writeable
    )
    return cp.lib.stride_tricks.as_strided(
        x, shape=shape, strides=(*x.strides, x.strides[a])
    )
