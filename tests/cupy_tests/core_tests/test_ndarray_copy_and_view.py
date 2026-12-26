from __future__ import annotations

import threading

import numpy
import pytest

import cupy
import cupyx
from cupy.exceptions import ComplexWarning
from cupy import testing
from cupy import _util
from cupy.testing._protocol_helpers import (
    DummyObjectWithCuPyGetNDArray, DummyObjectWithCudaArrayInterface)


def astype_without_warning(x, dtype, *args, **kwargs):
    dtype = numpy.dtype(dtype)
    if x.dtype.kind == 'c' and dtype.kind not in ['b', 'c']:
        with testing.assert_warns(ComplexWarning):
            return x.astype(dtype, *args, **kwargs)
    else:
        return x.astype(dtype, *args, **kwargs)


class TestView:

    @testing.numpy_cupy_array_equal()
    def test_view(self, xp):
        a = testing.shaped_arange((4,), xp, dtype=numpy.float32)
        b = a.view(dtype=numpy.int32)
        b[:] = 0
        return a

    @testing.for_dtypes([numpy.int16, numpy.int64])
    @testing.numpy_cupy_array_equal()
    def test_view_itemsize(self, xp, dtype):
        a = testing.shaped_arange((4,), xp, dtype=numpy.int32)
        b = a.view(dtype=dtype)
        return b

    @testing.numpy_cupy_array_equal()
    def test_view_0d(self, xp):
        a = xp.array(1.5, dtype=numpy.float32)
        return a.view(dtype=numpy.int32)

    @testing.for_dtypes([numpy.int16, numpy.int64])
    def test_view_0d_raise(self, dtype):
        for xp in (numpy, cupy):
            a = xp.array(3, dtype=numpy.int32)
            with pytest.raises(ValueError):
                a.view(dtype=dtype)

    @testing.for_dtypes([numpy.int16, numpy.int64])
    def test_view_non_contiguous_raise(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((2, 2, 2), xp, dtype=numpy.int32)
            a = a.transpose(0, 2, 1)
            with pytest.raises(ValueError):
                a.view(dtype=dtype)

    @testing.for_dtypes([numpy.int16, numpy.int64])
    @testing.with_requires('numpy>=1.23')
    def test_view_f_contiguous(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((2, 2, 2), xp, dtype=numpy.float32)
            a = a.T
            with pytest.raises(ValueError):
                a.view(dtype=dtype)

    def test_view_assert_divisible(self):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((3,), xp, dtype=numpy.int32)
            with pytest.raises(ValueError):
                a.view(dtype=numpy.int64)

    @testing.for_dtypes([numpy.float32, numpy.float64])
    @testing.numpy_cupy_array_equal(strides_check=True)
    def test_view_relaxed_contiguous(self, xp, dtype):
        a = testing.shaped_arange((1, 3, 5), xp, dtype=dtype)
        a = xp.moveaxis(a, 0, 2)  # (3, 5, 1)
        b = a.view(dtype=numpy.int32)
        return b

    @pytest.mark.parametrize(('order', 'shape'), [
        ('C', (3,)),
        ('C', (3, 5)),
        ('C', (0,)),
        ('C', (1, 3)),
        ('C', (3, 1)),
    ], ids=str)
    @testing.numpy_cupy_equal()
    def test_view_flags_smaller(self, xp, order, shape):
        a = xp.zeros(shape, numpy.int32, order)
        b = a.view(numpy.int16)
        return b.flags.c_contiguous, b.flags.f_contiguous, b.flags.owndata

    @pytest.mark.parametrize(('order', 'shape'), [
        ('F', (3, 5)),
    ], ids=str)
    @testing.with_requires('numpy>=1.23')
    def test_view_flags_smaller_invalid(self, order, shape):
        for xp in (numpy, cupy):
            a = xp.zeros(shape, numpy.int32, order)
            with pytest.raises(ValueError):
                a.view(numpy.int16)

    @pytest.mark.parametrize(('order', 'shape'), [
        ('C', (6,)),
        ('C', (3, 10)),
        ('C', (0,)),
        ('C', (1, 6)),
        ('C', (3, 2)),
    ], ids=str)
    @testing.numpy_cupy_equal()
    def test_view_flags_larger(self, xp, order, shape):
        a = xp.zeros(shape, numpy.int16, order)
        b = a.view(numpy.int32)
        return b.flags.c_contiguous, b.flags.f_contiguous, b.flags.owndata

    @pytest.mark.parametrize(('order', 'shape'), [
        ('F', (6, 5)),
        ('F', (2, 3)),
    ], ids=str)
    @testing.with_requires('numpy>=1.23')
    def test_view_flags_larger_invalid(self, order, shape):
        for xp in (numpy, cupy):
            a = xp.zeros(shape, numpy.int16, order)
            with pytest.raises(ValueError):
                a.view(numpy.int32)

    @testing.with_requires('numpy>=1.23')
    @testing.numpy_cupy_array_equal()
    def test_view_smaller_dtype_multiple(self, xp):
        # x is non-contiguous
        x = xp.arange(10, dtype=xp.int32)[::2]
        with pytest.raises(ValueError):
            x.view(xp.int16)
        return x[:, xp.newaxis].view(xp.int16)

    @testing.with_requires('numpy>=1.23')
    @testing.numpy_cupy_array_equal()
    def test_view_smaller_dtype_multiple2(self, xp):
        # x is non-contiguous, and stride[-1] != 0
        x = xp.ones((3, 4), xp.int32)[:, :1:2]
        return x.view(xp.int16)

    @testing.with_requires('numpy>=1.23')
    @testing.numpy_cupy_array_equal()
    def test_view_larger_dtype_multiple(self, xp):
        # x is non-contiguous in the first dimension, contiguous in the last
        x = xp.arange(20, dtype=xp.int16).reshape(10, 2)[::2, :]
        return x.view(xp.int32)

    @testing.with_requires('numpy>=1.23')
    @testing.numpy_cupy_array_equal()
    def test_view_non_c_contiguous(self, xp):
        # x is contiguous in axis=-1, but not C-contiguous in other axes
        x = xp.arange(2 * 3 * 4, dtype=xp.int8).reshape(
            2, 3, 4).transpose(1, 0, 2)
        return x.view(xp.int16)

    @testing.numpy_cupy_array_equal()
    def test_view_larger_dtype_zero_sized(self, xp):
        x = xp.ones((3, 20), xp.int16)[:0, ::2]
        return x.view(xp.int32)


class TestArrayCopy:

    @pytest.mark.skipif(
        not _util.ENABLE_SLICE_COPY, reason='Special copy disabled')
    @testing.for_orders('CF')
    @testing.for_dtypes([numpy.int16, numpy.int64,
                         numpy.float16, numpy.float64])
    @testing.numpy_cupy_array_equal()
    def test_isinstance_numpy_copy(self, xp, dtype, order):
        a = numpy.arange(100, dtype=dtype).reshape(10, 10, order=order)
        b = xp.empty(a.shape, dtype=dtype, order=order)
        b[:] = a
        return b

    @pytest.mark.skipif(
        not _util.ENABLE_SLICE_COPY, reason='Special copy disabled')
    def test_isinstance_numpy_copy_wrong_dtype(self):
        a = numpy.arange(100, dtype=numpy.float64).reshape(10, 10)
        b = cupy.empty(a.shape, dtype=numpy.int32)
        with pytest.raises(ValueError):
            b[:] = a

    @pytest.mark.skipif(
        not _util.ENABLE_SLICE_COPY, reason='Special copy disabled')
    def test_isinstance_numpy_copy_wrong_shape(self):
        for xp in (numpy, cupy):
            a = numpy.arange(100, dtype=numpy.float64).reshape(10, 10)
            b = cupy.empty(100, dtype=a.dtype)
            with pytest.raises(ValueError):
                b[:] = a

    @pytest.mark.skipif(
        not _util.ENABLE_SLICE_COPY, reason='Special copy disabled')
    @testing.numpy_cupy_array_equal()
    def test_isinstance_numpy_copy_not_slice(self, xp):
        a = xp.arange(5, dtype=numpy.float64)
        a[a < 3] = 0
        return a

    @pytest.mark.skipif(
        not _util.ENABLE_SLICE_COPY, reason='Special copy disabled')
    def test_copy_host_to_device_view(self):
        dev = cupy.empty((10, 10), dtype=numpy.float32)[2:5, 1:8]
        host = numpy.arange(3 * 7, dtype=numpy.float32).reshape(3, 7)
        with pytest.raises(ValueError):
            dev[:] = host


class TestArrayFlatten:

    @testing.numpy_cupy_array_equal()
    def test_flatten(self, xp):
        a = testing.shaped_arange((2, 3, 4), xp)
        return a.flatten()

    @testing.numpy_cupy_array_equal()
    def test_flatten_copied(self, xp):
        a = testing.shaped_arange((4,), xp)
        b = a.flatten()
        a[:] = 1
        return b

    @testing.numpy_cupy_array_equal()
    def test_flatten_transposed(self, xp):
        a = testing.shaped_arange((2, 3, 4), xp).transpose(2, 0, 1)
        return a.flatten()

    @testing.for_orders('CFAK')
    @testing.numpy_cupy_array_equal()
    def test_flatten_order(self, xp, order):
        a = testing.shaped_arange((2, 3, 4), xp)
        return a.flatten(order)

    @testing.for_orders('CFAK')
    @testing.numpy_cupy_array_equal()
    def test_flatten_order_copied(self, xp, order):
        a = testing.shaped_arange((4,), xp)
        b = a.flatten(order=order)
        a[:] = 1
        return b

    @testing.for_orders('CFAK')
    @testing.numpy_cupy_array_equal()
    def test_flatten_order_transposed(self, xp, order):
        a = testing.shaped_arange((2, 3, 4), xp).transpose(2, 0, 1)
        return a.flatten(order=order)


class TestArrayFill:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_fill(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        a.fill(1)
        return a

    @testing.with_requires('numpy>=1.24.0')
    @testing.for_all_dtypes_combination(('dtype1', 'dtype2'))
    @testing.numpy_cupy_array_equal(accept_error=ComplexWarning)
    def test_fill_with_numpy_scalar_ndarray(self, xp, dtype1, dtype2):
        a = testing.shaped_arange((2, 3, 4), xp, dtype1)
        a.fill(numpy.ones((), dtype=dtype2))
        return a

    @testing.with_requires('numpy>=1.24.0')
    @testing.for_all_dtypes_combination(('dtype1', 'dtype2'))
    @testing.numpy_cupy_array_equal(accept_error=ComplexWarning)
    def test_fill_with_cupy_scalar_ndarray(self, xp, dtype1, dtype2):
        a = testing.shaped_arange((2, 3, 4), xp, dtype1)
        b = xp.ones((), dtype=dtype2)
        a.fill(b)
        return a

    @testing.for_all_dtypes()
    def test_fill_with_nonscalar_ndarray(self, dtype):
        a = testing.shaped_arange((2, 3, 4), cupy, dtype)
        for xp in (numpy, cupy):
            with pytest.raises(ValueError):
                a.fill(xp.ones((1,), dtype=dtype))

    @pytest.mark.parametrize('value', [
        (42, 3.14),
        numpy.asarray((42, 3.14), dtype='i4,f4'),
    ])
    @testing.numpy_cupy_array_equal()
    def test_fill_structured_scalar_like(self, xp, value):
        a = xp.zeros(3, dtype='i4,f4')
        a.fill(value)
        return a

    @pytest.mark.parametrize('cupy_like', [
        DummyObjectWithCuPyGetNDArray,
        DummyObjectWithCudaArrayInterface,
    ])
    def test_fill_with_cupy_like_scalar_ndarray(self, cupy_like):
        a = cupy.zeros(3)
        b = cupy.ones(())
        a.fill(cupy_like(b))
        testing.assert_array_equal(a, cupy.ones(3))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_transposed_fill(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        b = a.transpose(2, 0, 1)
        b.fill(1)
        return b

    @pytest.mark.parametrize(
        "val",
        [float("-0"), complex("0-0j"), complex("-0+0j"), complex("-0-0j")]
    )
    @testing.numpy_cupy_array_equal()
    def test_fill_python_scalar_signed_zero(self, xp, val):
        dtype = xp.complex128 if xp.iscomplexobj(val) else xp.float64
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        a.fill(val)
        return xp.stack((xp.signbit(a.real), xp.signbit(a.imag)))

    @pytest.mark.parametrize('dtype', [
        numpy.float16, numpy.float32, numpy.float64,
    ])
    @pytest.mark.parametrize('val', [0.0, -0.0])
    @testing.numpy_cupy_array_equal()
    def test_fill_signed_zero_float_dtypes(self, xp, dtype, val):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        a.fill(val)
        return xp.signbit(a)

    @pytest.mark.parametrize('dtype', [numpy.complex64, numpy.complex128])
    @pytest.mark.parametrize('val', [
        complex('0+0j'), complex('-0+0j'), complex('0-0j'), complex('-0-0j'),
    ])
    @testing.numpy_cupy_array_equal()
    def test_fill_signed_zero_complex_dtypes(self, xp, dtype, val):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        a.fill(val)
        return xp.stack((xp.signbit(a.real), xp.signbit(a.imag)))

    @testing.for_all_dtypes()
    @pytest.mark.parametrize('val', [0, 1, -1, 7, 3.25])
    @testing.numpy_cupy_array_equal()
    def test_fill_values(self, xp, dtype, val):
        if (dtype == numpy.bool_
                or (numpy.issubdtype(dtype, numpy.unsignedinteger)
                    and val < 0)):
            val = abs(int(val))
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        a.fill(val)
        return a

    @pytest.mark.parametrize('dtype', [
        numpy.int16, numpy.float16, numpy.int32, numpy.float32,
        numpy.complex64, numpy.float64,
    ])
    @pytest.mark.parametrize('val', [0, 1, -0.0, 3.25])
    @pytest.mark.parametrize('offset', [1, 3])
    @testing.numpy_cupy_array_equal()
    def test_fill_offset_view(self, xp, dtype, val, offset):
        item = numpy.dtype(dtype).itemsize
        raw = xp.full((offset + 16 + 2) * item, 0xAB, dtype=xp.uint8)
        view = raw[offset * item:(offset + 16) * item].view(dtype)
        view.fill(val)
        return raw

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_fill_noncontiguous_slice(self, xp, dtype):
        a = xp.full((6, 4), 9, dtype=dtype)
        a[::2, 1::2].fill(1)
        return a

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_fill_empty(self, xp, dtype):
        a = xp.empty((2, 0, 3), dtype=dtype)
        a.fill(1)
        return a

    @pytest.mark.parametrize('dtype,value', [
        ('i4,i4', (1, 1)),
        ('i4,i4', (1, 2)),
        ('i4,f4', (0, -0.0)),
        ('q,q,q,q,i,i', (1, 2, 3, 4, 5, 6)),
        ('q,q,q,q,i,i', (-1, -1, -1, -1, -1, -1)),
        ('V4', b'\x01\x02\x01\x02'),
        ('V5', b'\x01\x02\x03\x04\x05'),
    ])
    @testing.numpy_cupy_array_equal()
    def test_fill_structured_and_void(self, xp, dtype, value):
        a = xp.zeros(5, dtype=dtype)
        a.fill(value)
        return a

    def test_fill_non_default_stream(self):
        with cupy.cuda.Stream():
            a = cupy.zeros(1000, dtype=cupy.float32)
            a.fill(2.5)
        testing.assert_array_equal(
            a, numpy.full(1000, 2.5, dtype=numpy.float32))

    def test_fill_new_thread(self):
        shared = cupy.zeros(1000, dtype=cupy.float32)
        result = []

        def worker():
            try:
                shared.fill(4.5)
                b = cupy.empty(10, dtype=cupy.int16)
                b.fill(-3)
                result.append((shared.get(), b.get()))
            except Exception as e:
                result.append(e)

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert not isinstance(result[0], Exception), result[0]
        testing.assert_array_equal(
            result[0][0], numpy.full(1000, 4.5, dtype=numpy.float32))
        testing.assert_array_equal(
            result[0][1], numpy.full(10, -3, dtype=numpy.int16))

    @pytest.mark.parametrize('val', [
        numpy.int64(2**31 - 1),
        2**31 - 1,
    ])
    def test_fill_overflow_error(self, val):
        a = cupy.zeros(3, dtype=cupy.int8)
        with pytest.raises(OverflowError):
            a.fill(val)

    @testing.for_dtypes([numpy.float32, numpy.float64, numpy.int32])
    @pytest.mark.parametrize('val', [0.0, -0.0, 1.0])
    @testing.numpy_cupy_array_equal()
    def test_fill_0d_cupy_signed_zero(self, xp, dtype, val):
        a = xp.ones((2, 3), dtype=dtype)
        a.fill(xp.asarray(val))
        if numpy.issubdtype(dtype, numpy.floating):
            return xp.signbit(a)
        return a

    def test_fill_0d_cupy_no_sync(self):
        a = cupy.empty((2, 3), dtype=cupy.float32)
        b = cupy.array(1.5, dtype=cupy.float32)
        with cupyx.allow_synchronize(False):
            a.fill(b)
        testing.assert_array_equal(
            a, numpy.full((2, 3), 1.5, dtype=numpy.float32))


class TestArrayAsType:

    @testing.for_orders(['C', 'F', 'A', 'K', None])
    @testing.for_all_dtypes_combination(('src_dtype', 'dst_dtype'))
    @testing.numpy_cupy_array_equal()
    def test_astype(self, xp, src_dtype, dst_dtype, order):
        a = testing.shaped_arange((2, 3, 4), xp, src_dtype)
        return astype_without_warning(a, dst_dtype, order=order)

    @testing.for_orders(['C', 'F', 'A', 'K', None])
    @testing.for_all_dtypes_combination(('src_dtype', 'dst_dtype'))
    @testing.numpy_cupy_array_equal()
    def test_astype_empty(self, xp, src_dtype, dst_dtype, order):
        a = testing.shaped_arange((2, 0, 4), xp, src_dtype)
        return astype_without_warning(a, dst_dtype, order=order)

    @testing.for_orders('CFAK')
    @testing.for_all_dtypes_combination(('src_dtype', 'dst_dtype'))
    def test_astype_type(self, src_dtype, dst_dtype, order):
        a = testing.shaped_arange((2, 3, 4), cupy, src_dtype)
        b = astype_without_warning(a, dst_dtype, order=order)
        a_cpu = testing.shaped_arange((2, 3, 4), numpy, src_dtype)
        b_cpu = astype_without_warning(a_cpu, dst_dtype, order=order)
        assert b.dtype.type == b_cpu.dtype.type

    @testing.for_orders('CAK')
    @testing.for_all_dtypes()
    def test_astype_type_c_contiguous_no_copy(self, dtype, order):
        a = testing.shaped_arange((2, 3, 4), cupy, dtype)
        b = a.astype(dtype, order=order, copy=False)
        assert b is a

    @testing.for_orders('FAK')
    @testing.for_all_dtypes()
    def test_astype_type_f_contiguous_no_copy(self, dtype, order):
        a = testing.shaped_arange((2, 3, 4), cupy, dtype)
        a = cupy.asfortranarray(a)
        b = a.astype(dtype, order=order, copy=False)
        assert b is a

    @testing.for_all_dtypes_combination(('src_dtype', 'dst_dtype'))
    @testing.numpy_cupy_equal()
    def test_astype_strides(self, xp, src_dtype, dst_dtype):
        src = testing.shaped_arange((1, 2, 3), xp, dtype=src_dtype)
        return astype_without_warning(src, dst_dtype, order='K').strides

    @testing.for_all_dtypes_combination(('src_dtype', 'dst_dtype'))
    @testing.numpy_cupy_equal()
    def test_astype_strides_negative(self, xp, src_dtype, dst_dtype):
        src = testing.shaped_arange((2, 3), xp, dtype=src_dtype)
        src = src[::-1, :]
        return astype_without_warning(src, dst_dtype, order='K').strides

    @testing.for_all_dtypes_combination(('src_dtype', 'dst_dtype'))
    @testing.numpy_cupy_equal()
    def test_astype_strides_swapped(self, xp, src_dtype, dst_dtype):
        src = testing.shaped_arange((2, 3, 4), xp, dtype=src_dtype)
        src = xp.swapaxes(src, 1, 0)
        return astype_without_warning(src, dst_dtype, order='K').strides

    @testing.for_all_dtypes_combination(('src_dtype', 'dst_dtype'))
    @testing.numpy_cupy_equal()
    def test_astype_strides_broadcast(self, xp, src_dtype, dst_dtype):
        src1 = testing.shaped_arange((2, 3, 2), xp, dtype=src_dtype)
        src2 = testing.shaped_arange((2,), xp, dtype=src_dtype)
        src, _ = xp.broadcast_arrays(src1, src2)
        return astype_without_warning(src, dst_dtype, order='K').strides

    @testing.numpy_cupy_array_equal()
    def test_astype_boolean_view(self, xp):
        # See #4354
        a = xp.array([0, 1, 2], dtype=numpy.int8).view(dtype=numpy.bool_)
        return a.astype(numpy.int8)


class TestArrayDiagonal:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_diagonal1(self, xp, dtype):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        return a.diagonal(1, 2, 0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_diagonal2(self, xp, dtype):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        return a.diagonal(-1, 2, 0)


@testing.parameterize(
    {'src_order': 'C'},
    {'src_order': 'F'},
)
class TestNumPyArrayCopyView:
    @pytest.mark.skipif(
        not _util.ENABLE_SLICE_COPY, reason='Special copy disabled')
    @testing.for_orders('CF')
    @testing.for_dtypes([numpy.int16, numpy.int64,
                         numpy.float16, numpy.float64])
    @testing.numpy_cupy_array_equal()
    def test_isinstance_numpy_view_copy_f(self, xp, dtype, order):
        a = numpy.arange(100, dtype=dtype).reshape(
            10, 10, order=self.src_order)
        a = a[2:5, 1:8]
        b = xp.empty(a.shape, dtype=dtype, order=order)
        b[:] = a
        return b


class C_cp(cupy.ndarray):

    def __new__(cls, *args, info=None, **kwargs):
        obj = super().__new__(cls, *args, **kwargs)
        obj.info = info
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.info = getattr(obj, 'info', None)


class C_np(numpy.ndarray):

    def __new__(cls, *args, info=None, **kwargs):
        obj = super().__new__(cls, *args, **kwargs)
        obj.info = info
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.info = getattr(obj, 'info', None)


class TestSubclassArrayView:

    def test_view_override_and_private_impl_shadowing(self):
        calls = []

        class Array(cupy.ndarray):
            def view(self, dtype=None, type=None):
                calls.append(self)
                return super().view(dtype=dtype, type=type)

            def _view_impl(self, *args, **kwargs):
                raise AssertionError('Python override must not be called')

        a = cupy.empty((2, 3)).view(Array)
        v = a.T
        assert len(calls) == 1 and calls[0] is a
        assert type(v) is Array
        assert v.shape == (3, 2)

    def test_view_casting(self):
        for xp, C in [(numpy, C_np), (cupy, C_cp)]:
            a = xp.arange(5, dtype='i').view('f')
            assert type(a) is xp.ndarray
            assert a.dtype == xp.float32

            a = xp.arange(5, dtype='i').view(dtype='f')
            assert type(a) is xp.ndarray
            assert a.dtype == xp.float32

            with pytest.raises(TypeError):
                xp.arange(5, dtype='i').view('f', dtype='f')

            a = xp.arange(5, dtype='i').view(C)
            assert type(a) is C
            assert a.dtype == xp.int32
            assert a.info is None

            a = xp.arange(5, dtype='i').view(type=C)
            assert type(a) is C
            assert a.dtype == xp.int32
            assert a.info is None

            # When an instance of ndarray's subclass is supplied to `dtype`,
            # view() interprets it as if it is supplied to `type`
            a = xp.arange(5, dtype='i').view(dtype=C)
            assert type(a) is C
            assert a.dtype == xp.int32
            assert a.info is None

            with pytest.raises(TypeError):
                xp.arange(5).view('f', C, type=C)

        with pytest.raises(ValueError):
            cupy.arange(5).view(type=numpy.ndarray)
