from __future__ import annotations

import itertools

import numpy

from cupy import _core
from cupy._core import _fusion_interface
from cupy._core import fusion
from cupy._sorting import search
from cupy.cuda import stream
from cupy_backends.cuda.api import runtime


def copyto(dst, src, casting='same_kind', where=None):
    """Copies values from one array to another with broadcasting.

    This function can be called for arrays on different devices. In this case,
    casting, ``where``, and broadcasting is not supported, and an exception is
    raised if these are used.

    Args:
        dst (cupy.ndarray): Target array.
        src (cupy.ndarray): Source array.
        casting (str): Casting rule. See :func:`numpy.can_cast` for detail.
        where (cupy.ndarray of bool): If specified, this array acts as a mask,
            and an element is copied only if the corresponding element of
            ``where`` is True.

    .. seealso:: :func:`numpy.copyto`

    """
    src_is_scalar = False
    src_type = type(src)

    if src_type in (bool, int, float, complex):
        dst_arr = numpy.empty((), dtype=dst.dtype)
        # NumPy 1.x and 2.0 make implementing copyto cast safety hard, so
        # test whether NumPy copy allows the copy operation:
        numpy.copyto(dst_arr, src, casting=casting)
        can_cast = True
        src_is_scalar = True
    elif src_type in (fusion._FusionVarScalar, _fusion_interface._ScalarProxy):
        src_dtype = src.dtype
        can_cast = numpy.can_cast(src_dtype, dst.dtype, casting)
        src_is_scalar = True
    elif isinstance(src, numpy.ndarray):
        if src.size != 1:
            raise ValueError(
                'non-scalar numpy.ndarray cannot be used for copyto')
        src_dtype = src.dtype
        can_cast = numpy.can_cast(src, dst.dtype, casting)
        src = src.squeeze()[()]  # work with the scalar value
        src_is_scalar = True
    elif numpy.isscalar(src):
        src_dtype = src  # just report as the scalar value itself.
        can_cast = numpy.can_cast(src, dst.dtype, casting)
        src_is_scalar = True
    else:
        src_dtype = src.dtype
        can_cast = numpy.can_cast(src_dtype, dst.dtype, casting)

    if not can_cast:
        raise TypeError('Cannot cast %s to %s in %s casting mode' %
                        (src_dtype, dst.dtype, casting))

    if fusion._is_fusing():
        # TODO(kataoka): NumPy allows stripping leading unit dimensions.
        # But fusion array proxy does not currently support
        # `shape` and `squeeze`.

        if where is None:
            _core.elementwise_copy(src, dst)
        else:
            fusion._call_ufunc(search._where_ufunc, where, src, dst, dst)
        return

    if not src_is_scalar:
        # Check broadcast condition
        # - for fast-paths and
        # - for a better error message (than ufunc's).
        # NumPy allows stripping leading unit dimensions.
        if not all([
            s in (d, 1)
            for s, d in itertools.zip_longest(
                reversed(src.shape), reversed(dst.shape), fillvalue=1)
        ]):
            raise ValueError(
                "could not broadcast input array "
                f"from shape {src.shape} into shape {dst.shape}")
        squeeze_ndim = src.ndim - dst.ndim
        if squeeze_ndim > 0:
            # always succeeds because broadcast conition is checked.
            src = src.squeeze(tuple(range(squeeze_ndim)))

    if where is not None:
        _core.elementwise_copy(src, dst, _where=where)
        return

    if dst.size == 0:
        return

    if src_is_scalar:
        _core.elementwise_copy(src, dst)
        return

    if _can_memcpy(dst, src):
        dst_data, src_data = dst.data, src.data
        nbytes = src.nbytes
        distance = dst_data.ptr - src_data.ptr
        if -nbytes < distance < nbytes and dst.device == src.device:
            if distance == 0:
                return
            with dst.device:
                _copy_overlapping(dst_data, src_data, nbytes)
            return
        if runtime.is_hip and src.device != dst.device:
            # From hip_runtime_api.h (hipMemcpyAsync): "For multi-gpu
            # or peer-to-peer configurations, it is recommended to
            # use a stream which is attached to the device where the
            # src data is physically located."
            # Issue the copy from the source device context, then
            # make the destination device's stream wait for the copy
            # to complete.
            with src.device:
                dst_data.copy_from_async(src_data, nbytes)
                copy_event = stream.get_current_stream().record()
            with dst.device:
                stream.get_current_stream().wait_event(copy_event)
        else:
            dst_data.copy_from_async(src_data, nbytes)
        return

    device = dst.device
    prev_device = runtime.getDevice()
    try:
        runtime.setDevice(device.id)
        if src.device != device:
            src = src.copy()
        _core.elementwise_copy(src, dst)
    finally:
        runtime.setDevice(prev_device)


def _can_memcpy(dst, src):
    c_contiguous = dst.flags.c_contiguous and src.flags.c_contiguous
    f_contiguous = dst.flags.f_contiguous and src.flags.f_contiguous
    return (c_contiguous or f_contiguous) and dst.dtype == src.dtype and \
        dst.size == src.size


# A reflection pairs addresses in the overlap. One thread owns both ends
# of each pair; the remaining threads read only from outside the destination.
_mirror_copy = _core.ElementwiseKernel(
    'raw T src, int64 n, int64 offset', 'raw T dst',
    '''
    const ptrdiff_t j = n - 1 - i;
    const ptrdiff_t peer = j + offset;
    if (peer < 0 || peer >= n) {
        dst[i] = src[j];
    } else if (i < peer) {
        const T value = dst[i];
        dst[i] = dst[peer];
        dst[peer] = value;
    }
    ''', 'cupy_mirror_copy')


def _copy_overlapping(dst, src, nbytes):
    # Two reflections restore the original order without a temporary whose
    # storage would have to stay alive across captured graph replays.
    alignment = dst.ptr | src.ptr | nbytes
    itemsize = min(8, alignment & -alignment)
    n = nbytes // itemsize
    dtype = numpy.dtype(f'u{itemsize}')
    src_words = _core.ndarray((n,), dtype, memptr=src)
    dst_words = _core.ndarray((n,), dtype, memptr=dst)
    _mirror_copy(src_words, n, (src.ptr - dst.ptr) // itemsize,
                 dst_words, size=n)
    _mirror_copy(dst_words, n, 0, dst_words, size=n)
