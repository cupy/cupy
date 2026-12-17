"""CuPy FFT type/shape contracts shared by capture and IR verification."""

from __future__ import annotations

import numpy as np

from .ir.types import TensorType

FFT_NAMES = frozenset({"fft", "ifft", "rfft", "irfft"})


def fft_dtype(source_dtype, name):
    """What a transform produces, which only the input dtype decides."""
    single = source_dtype in {
        np.dtype("float16"),
        np.dtype("float32"),
        np.dtype("complex64"),
    }
    if name == "irfft":
        return np.dtype(np.result_type(
            np.empty((), dtype=source_dtype).real.dtype, 1.0))
    return np.dtype(np.complex64 if single else np.complex128)


def fft_extent(extent, name, n):
    """How many points a transform produces along the axis it runs over.

    A length it was given replaces the extent outright, halved and
    rounded up where a real transform packs its output; without one, an
    inverse real transform doubles what it was given and a forward real
    transform packs it.
    """
    if n is not None:
        return n // 2 + 1 if name == "rfft" else n
    if name == "irfft":
        return extent * 2 - 2
    if name == "rfft":
        return extent // 2 + 1
    return extent


def fft_shape(shape, name, n, axis):
    """A transform resizes the axis it runs over and leaves the rest."""
    resized = list(shape)
    resized[axis] = fft_extent(resized[axis], name, n)
    return tuple(resized)


def fft_type(source, name, n, axis):
    if not isinstance(source, TensorType) or source.ndim == 0:
        raise ValueError("FFT requires an array with at least one axis")
    return TensorType(
        fft_dtype(source.numpy_dtype, name),
        fft_shape(source.shape, name, n, axis))


def verify_fft(operation):
    name = operation.function_name
    source = operation.inputs[0].type
    axis, n = operation.attrs["axis"], operation.attrs["n"]
    if name not in FFT_NAMES or not isinstance(source, TensorType):
        raise ValueError("invalid FFT operation")
    if name == "rfft" and source.numpy_dtype.kind == "c":
        raise TypeError("rfft requires real input")
    if not 0 <= axis < source.ndim or (
        n is not None and (not isinstance(n, int) or n <= 0)
    ):
        raise ValueError("invalid FFT axis or length")
    if operation.attrs["norm"] not in {"backward", "forward", "ortho"}:
        raise ValueError("invalid FFT normalization")
    expected = fft_type(source, name, n, axis)
    if operation.outputs[0].type != expected:
        raise TypeError(
            "FFT result type does not match its shape/dtype contract"
        )
