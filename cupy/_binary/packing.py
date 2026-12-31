from __future__ import annotations

import operator

import cupy
from cupy import _core


_packbits_kernel = _core.ElementwiseKernel(
    'raw T a, int64 width, int64 row_bytes, bool little', 'uint8 packed',
    """
    // Each row is padded independently at the end of the selected axis.
    const long long row = i < row_bytes ? 0 : i / row_bytes;
    const long long col = (i - row * row_bytes) * 8;
    unsigned char value = 0;
    for (int j = 0; j < 8; ++j) {
        if (col + j < width && a[row * width + col + j] != 0) {
            value |= 1 << (little ? j : 7 - j);
        }
    }
    packed = value;
    """,
    'cupy_packbits'
)


def packbits(a, axis=None, bitorder='big'):
    """Packs the elements of a binary-valued array into bits in a uint8 array.

    Args:
        a (cupy.ndarray): Input array.
        axis (int, optional): Axis along which to pack the bits. By default
            the input is flattened.
        bitorder (str, optional): bit order to use when packing the array,
            allowed values are `'little'` and `'big'`. Defaults to `'big'`.

    Returns:
        cupy.ndarray: The packed array.

    .. seealso:: :func:`numpy.packbits`
    """
    if a.dtype.kind not in 'biu':
        raise TypeError(
            'Expected an input array of integer or boolean data type')

    if bitorder not in ('big', 'little'):
        raise ValueError("bitorder must be either 'big' or 'little'")

    if axis is None:
        a = a.ravel()
    else:
        if isinstance(axis, bool):
            raise TypeError('an integer is required for the axis')
        a = cupy.atleast_1d(a)
        axis = _core.internal._normalize_axis_index(
            operator.index(axis), a.ndim)
        a = cupy.moveaxis(a, axis, -1)

    width = a.shape[-1]
    row_bytes = (width + 7) // 8
    packed = cupy.empty(a.shape[:-1] + (row_bytes,), dtype=cupy.uint8)
    _packbits_kernel(a, width, row_bytes, bitorder == 'little', packed)
    if axis is None:
        return packed
    return cupy.moveaxis(packed, -1, axis)


_unpackbits_kernel = {
    'big': _core.ElementwiseKernel(
        'raw uint8 a', 'T unpacked',
        'unpacked = (a[i / 8] >> (7 - i % 8)) & 1;',
        'cupy_unpackbits_big'
    ),
    'little': _core.ElementwiseKernel(
        'raw uint8 a', 'T unpacked',
        'unpacked = (a[i / 8] >> (i % 8)) & 1;',
        'cupy_unpackbits_little'
    )
}


def unpackbits(a, axis=None, bitorder='big'):
    """Unpacks elements of a uint8 array into a binary-valued output array.

    This function currently does not support ``axis`` option.

    Args:
        a (cupy.ndarray): Input array.
        bitorder (str, optional): bit order to use when unpacking the array,
            allowed values are `'little'` and `'big'`. Defaults to `'big'`.

    Returns:
        cupy.ndarray: The unpacked array.

    .. seealso:: :func:`numpy.unpackbits`
    """
    if a.dtype != cupy.uint8:
        raise TypeError('Expected an input array of unsigned byte data type')

    if axis is not None:
        raise NotImplementedError('axis option is not supported yet')

    if bitorder not in ('big', 'little'):
        raise ValueError("bitorder must be either 'big' or 'little'")

    unpacked = cupy.ndarray((a.size * 8), dtype=cupy.uint8)
    return _unpackbits_kernel[bitorder](a, unpacked)
