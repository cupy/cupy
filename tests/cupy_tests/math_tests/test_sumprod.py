from __future__ import annotations

import math

from itertools import product as iproduct

import numpy
import pytest

import cupy
import cupy._core._accelerator as _acc
from cupy._core import _cub_reduction
from cupy import testing
from cupy.exceptions import AxisError

try:
    from cupy_backends.cuda.libs import _cutensor  # noqa: F401
    _cutensor_available = True
except ImportError:
    _cutensor_available = False


class TestSumprod:
    @pytest.fixture(autouse=True)
    def tearDown(self):
        yield
        # Free huge memory for slow test
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_all(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return a.sum()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_all_keepdims(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return a.sum(keepdims=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_external_sum_all(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return xp.sum(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_sum_all2(self, xp, dtype):
        a = testing.shaped_arange((20, 30, 40), xp, dtype)
        return a.sum()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_all_transposed(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype).transpose(2, 0, 1)
        return a.sum()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_sum_all_transposed2(self, xp, dtype):
        a = testing.shaped_arange((20, 30, 40), xp, dtype).transpose(2, 0, 1)
        return a.sum()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_axis(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return a.sum(axis=1)

    @testing.slow
    @testing.numpy_cupy_allclose()
    @pytest.mark.thread_unsafe(reason="too large allocations")
    def test_sum_axis_huge(self, xp):
        a = testing.shaped_random((2048, 1, 1024), xp, 'b')
        a = xp.broadcast_to(a, (2048, 1024, 1024))
        return a.sum(axis=2)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_external_sum_axis(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return xp.sum(a, axis=1)

    # float16 is omitted, since NumPy's sum on float16 arrays has more error
    # than CuPy's.
    @testing.for_all_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose()
    def test_sum_axis2(self, xp, dtype):
        a = testing.shaped_arange((20, 30, 40), xp, dtype)
        return a.sum(axis=1)

    def test_sum_axis2_float16(self):
        # Note that the above test example overflows in float16. We use a
        # smaller array instead.
        a = testing.shaped_arange((2, 30, 4), dtype='e')
        sa = a.sum(axis=1)
        b = testing.shaped_arange((2, 30, 4), numpy, dtype='f')
        sb = b.sum(axis=1)
        testing.assert_allclose(sa, sb.astype('e'))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_sum_axis_transposed(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype).transpose(2, 0, 1)
        return a.sum(axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_sum_axis_transposed2(self, xp, dtype):
        a = testing.shaped_arange((20, 30, 40), xp, dtype).transpose(2, 0, 1)
        return a.sum(axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_axes(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4, 5), xp, dtype)
        return a.sum(axis=(1, 3))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-4)
    def test_sum_axes2(self, xp, dtype):
        a = testing.shaped_arange((20, 30, 40, 50), xp, dtype)
        return a.sum(axis=(1, 3))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_sum_axes3(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4, 5), xp, dtype)
        return a.sum(axis=(0, 2, 3))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_sum_axes4(self, xp, dtype):
        a = testing.shaped_arange((20, 30, 40, 50), xp, dtype)
        return a.sum(axis=(0, 2, 3))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_empty_axis(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4, 5), xp, dtype)
        return a.sum(axis=())

    @testing.for_all_dtypes_combination(names=['src_dtype', 'dst_dtype'])
    @testing.numpy_cupy_allclose()
    def test_sum_dtype(self, xp, src_dtype, dst_dtype):
        if not xp.can_cast(src_dtype, dst_dtype):
            pytest.skip()
        a = testing.shaped_arange((2, 3, 4), xp, src_dtype)
        return a.sum(dtype=dst_dtype)

    @testing.for_all_dtypes_combination(names=['src_dtype', 'dst_dtype'])
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-2, 'default': 1e-7})
    def test_sum_keepdims_and_dtype(self, xp, src_dtype, dst_dtype):
        if not xp.can_cast(src_dtype, dst_dtype):
            pytest.skip()
        a = testing.shaped_arange((2, 3, 4), xp, src_dtype)
        return a.sum(axis=2, dtype=dst_dtype, keepdims=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_keepdims_multiple_axes(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return a.sum(axis=(1, 2), keepdims=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_sum_out(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        b = xp.empty((2, 4), dtype=dtype)
        a.sum(axis=1, out=b)
        return b

    def test_sum_out_wrong_shape(self):
        a = testing.shaped_arange((2, 3, 4))
        b = cupy.empty((2, 3))
        with pytest.raises(ValueError):
            a.sum(axis=1, out=b)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_prod_all(self, xp, dtype):
        a = testing.shaped_arange((2, 3), xp, dtype)
        return a.prod()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_external_prod_all(self, xp, dtype):
        a = testing.shaped_arange((2, 3), xp, dtype)
        return xp.prod(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_prod_axis(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return a.prod(axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_external_prod_axis(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return xp.prod(a, axis=1)

    @testing.for_all_dtypes_combination(names=['src_dtype', 'dst_dtype'])
    @testing.numpy_cupy_allclose()
    def test_prod_dtype(self, xp, src_dtype, dst_dtype):
        if not xp.can_cast(src_dtype, dst_dtype):
            pytest.skip()
        a = testing.shaped_arange((2, 3), xp, src_dtype)
        return a.prod(dtype=dst_dtype)


# This class compares CUB results against NumPy's.
# Use _min_cub to make sure that the CUB path is used on these files
_MIN_CUB = _cub_reduction._CUB_REDUCE_SIZE_THRESHOLD


@pytest.mark.parametrize(
    "shape", [
        (_MIN_CUB,), (_MIN_CUB, _MIN_CUB), (_MIN_CUB, 2, _MIN_CUB),
        (_MIN_CUB, 2, 2, _MIN_CUB)]
)
@pytest.mark.parametrize(
    "order", ['C', 'F'],
)
@pytest.mark.parametrize(
    "backend", ['device', 'block'],
)
@pytest.mark.skipif(
    not cupy.cuda.cub.available, reason='The CUB routine is not enabled')
class TestCubReduction:

    @pytest.fixture(autouse=True)
    def setUp(self, backend):
        old_routine_accelerators = _acc.get_routine_accelerators()
        old_reduction_accelerators = _acc.get_reduction_accelerators()
        if backend == 'device':
            _acc.set_routine_accelerators(['cub'])
            _acc.set_reduction_accelerators([])
        elif backend == 'block':
            _acc.set_routine_accelerators([])
            _acc.set_reduction_accelerators(['cub'])
        yield
        _acc.set_routine_accelerators(old_routine_accelerators)
        _acc.set_reduction_accelerators(old_reduction_accelerators)

    @testing.for_contiguous_axes()
    # sum supports less dtypes; don't test float16 as it's not as accurate?
    @testing.for_dtypes('qQfdFD')
    @testing.numpy_cupy_allclose(rtol=1E-5)
    @pytest.mark.thread_unsafe(reason="unsafe AssertFunctionIsCalled.")
    def test_cub_sum(self, xp, dtype, axis, shape, order, backend):
        a = testing.shaped_random(shape, xp, dtype)
        if order in ('c', 'C'):
            a = xp.ascontiguousarray(a)
        elif order in ('f', 'F'):
            a = xp.asfortranarray(a)

        if xp is numpy:
            return a.sum(axis=axis)

        # xp is cupy, first ensure we really use CUB
        ret = cupy.empty(())  # Cython checks return type, need to fool it
        if backend == 'device':
            func_name = 'cupy._core._routines_math.cub.'
            if len(axis) == len(shape):
                func_name += 'device_reduce'
            else:
                func_name += 'device_segmented_reduce'
            with testing.AssertFunctionIsCalled(func_name, return_value=ret):
                a.sum(axis=axis)
        elif backend == 'block':
            # this is the only function we can mock; the rest is cdef'd
            func_name = 'cupy._core._cub_reduction.'
            func_name += '_SimpleCubReductionKernel_get_cached_function'
            func = _cub_reduction._SimpleCubReductionKernel_get_cached_function
            if len(axis) == len(shape):
                times_called = 2  # two passes
            else:
                times_called = 1  # one pass
            with testing.AssertFunctionIsCalled(
                    func_name, wraps=func, times_called=times_called):
                a.sum(axis=axis)
        # ...then perform the actual computation
        return a.sum(axis=axis)

    # sum supports less dtypes; don't test float16 as it's not as accurate?
    @testing.for_dtypes('qQfdFD')
    @testing.numpy_cupy_allclose(rtol=1E-5, contiguous_check=False)
    def test_cub_sum_empty_axis(self, xp, dtype, shape, order, backend):
        a = testing.shaped_random(shape, xp, dtype)
        if order in ('c', 'C'):
            a = xp.ascontiguousarray(a)
        elif order in ('f', 'F'):
            a = xp.asfortranarray(a)
        return a.sum(axis=())

    @pytest.mark.thread_unsafe(reason="unsafe AssertFunctionIsCalled.")
    @testing.for_contiguous_axes()
    # prod supports less dtypes; don't test float16 as it's not as accurate?
    @testing.for_dtypes('qQfdFD')
    @testing.numpy_cupy_allclose(rtol=1E-5)
    def test_cub_prod(self, xp, dtype, axis, shape, order, backend):
        a = testing.shaped_random(shape, xp, dtype)
        if order in ('c', 'C'):
            a = xp.ascontiguousarray(a)
        elif order in ('f', 'F'):
            a = xp.asfortranarray(a)

        if xp is numpy:
            return a.prod(axis=axis)

        # xp is cupy, first ensure we really use CUB
        ret = cupy.empty(())  # Cython checks return type, need to fool it
        if backend == 'device':
            func_name = 'cupy._core._routines_math.cub.'
            if len(axis) == len(shape):
                func_name += 'device_reduce'
            else:
                func_name += 'device_segmented_reduce'
            with testing.AssertFunctionIsCalled(func_name, return_value=ret):
                a.prod(axis=axis)
        elif backend == 'block':
            # this is the only function we can mock; the rest is cdef'd
            func_name = 'cupy._core._cub_reduction.'
            func_name += '_SimpleCubReductionKernel_get_cached_function'
            func = _cub_reduction._SimpleCubReductionKernel_get_cached_function
            if len(axis) == len(shape):
                times_called = 2  # two passes
            else:
                times_called = 1  # one pass
            with testing.AssertFunctionIsCalled(
                    func_name, wraps=func, times_called=times_called):
                a.prod(axis=axis)
        # ...then perform the actual computation
        return a.prod(axis=axis)

    # TODO(leofang): test axis after support is added
    # don't test float16 as it's not as accurate?
    @pytest.mark.thread_unsafe(reason="unsafe AssertFunctionIsCalled.")
    @testing.for_dtypes('bhilBHILfdFD')
    @testing.numpy_cupy_allclose(rtol=1E-4)
    def test_cub_cumsum(self, xp, dtype, shape, order, backend):
        if backend == 'block':
            pytest.skip('does not support')

        a = testing.shaped_random(shape, xp, dtype)
        if order in ('c', 'C'):
            a = xp.ascontiguousarray(a)
        elif order in ('f', 'F'):
            a = xp.asfortranarray(a)

        if xp is numpy:
            return a.cumsum()

        # xp is cupy, first ensure we really use CUB
        ret = cupy.empty(())  # Cython checks return type, need to fool it
        func = 'cupy._core._routines_math.cub.device_scan'
        with testing.AssertFunctionIsCalled(func, return_value=ret):
            a.cumsum()
        # ...then perform the actual computation
        return a.cumsum()

    # TODO(leofang): test axis after support is added
    # don't test float16 as it's not as accurate?
    @pytest.mark.thread_unsafe(reason="unsafe AssertFunctionIsCalled.")
    @testing.for_dtypes('bhilBHILfdFD')
    @testing.numpy_cupy_allclose(rtol=1E-4)
    def test_cub_cumprod(self, xp, dtype, shape, order, backend):
        if backend == 'block':
            pytest.skip('does not support')

        a = testing.shaped_random(shape, xp, dtype)
        if order in ('c', 'C'):
            a = xp.ascontiguousarray(a)
        elif order in ('f', 'F'):
            a = xp.asfortranarray(a)

        if xp is numpy:
            result = a.cumprod()
            return self._mitigate_cumprod(xp, dtype, result)

        # xp is cupy, first ensure we really use CUB
        ret = cupy.empty(())  # Cython checks return type, need to fool it
        func = 'cupy._core._routines_math.cub.device_scan'
        with testing.AssertFunctionIsCalled(func, return_value=ret):
            a.cumprod()
        # ...then perform the actual computation
        result = a.cumprod()
        return self._mitigate_cumprod(xp, dtype, result)

    def _mitigate_cumprod(self, xp, dtype, result):
        # for testing cumprod against complex arrays, the gotcha is CuPy may
        # produce only Inf at the position where NumPy starts to give NaN. So,
        # an error would be raised during assert_allclose where the positions
        # of NaNs are examined. Since this is both algorithm and architecture
        # dependent, we have no control over this behavior and can only
        # circumvent the issue by manually converting Inf to NaN
        if dtype in (numpy.complex64, numpy.complex128):
            pos = xp.where(xp.isinf(result))
            result[pos] = xp.nan + 1j * xp.nan
        return result


INT32_MAX = numpy.iinfo(numpy.int32).max


@pytest.mark.skipif(
    not cupy.cuda.cub.available, reason='The CUB routine is not enabled')
@testing.slow
class TestReductionSizeOverInt32Max:

    @pytest.fixture(autouse=True)
    def _cub_device_and_memory(self):
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
        old_routine = _acc.get_routine_accelerators()
        old_red = _acc.get_reduction_accelerators()
        _acc.set_routine_accelerators(['cub'])
        _acc.set_reduction_accelerators([])
        yield
        _acc.set_routine_accelerators(old_routine)
        _acc.set_reduction_accelerators(old_red)
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()

    @pytest.mark.parametrize('shape,axis,dtype,part', [
        ((INT32_MAX + 1024,), None, "int8", "first_part"),
        ((4, 2**30 + 512), 1, "float32", "second_part"),
        ((INT32_MAX + 1024, 2), 0, "int8", "first_part"),
        ((INT32_MAX + 1024, 2), 1, "int32", "second_part"),
    ])
    def test_reduce(self, shape, axis, dtype, part):
        try:
            a = cupy.ones(shape, dtype=dtype)
            # Make first and last element along each slice interesting
            if axis is None:
                a[[0, -1]] = [3, -1]
            elif axis == 0:
                a[[0, -1], :] = [[3], [-1]]
            else:
                a[:, [0, -1]] = [[3, -1]]

            # Test only half of the reductions per test for better speed
            # (it is still very slow.)
            if part == "first_part":
                if axis is None:
                    # Full reduction: one segment, one 2 and (size-1) ones
                    assert a.sum() == a.size
                    assert a.max() == 3
                    assert a.argmin() == a.size - 1
                else:
                    s = a.sum(axis=axis)
                    expected_sum = shape[axis]
                    testing.assert_array_equal(s, cupy.full(
                        s.shape, expected_sum, dtype=s.dtype))
                    testing.assert_array_equal(
                        a.max(axis=axis), cupy.full(s.shape, 3, dtype=dtype))
                    testing.assert_array_equal(
                        a.argmin(axis), cupy.full(s.shape, a.shape[axis] - 1))
            else:
                if axis is None:
                    # Full reduction: one segment, one 2 and (size-1) ones
                    assert a.prod() == -3
                    assert a.min() == -1
                    assert a.argmax() == 0
                else:
                    p = a.prod(axis=axis)
                    testing.assert_array_equal(p, cupy.full(
                        p.shape, -3, dtype=p.dtype))
                    testing.assert_array_equal(
                        a.min(axis=axis), cupy.full(p.shape, -1, dtype=dtype))
                    testing.assert_array_equal(
                        a.argmax(axis), cupy.full(p.shape, 0))
        except MemoryError:
            pytest.skip("out of memory in test.")

    @pytest.mark.parametrize('dtype', [numpy.int8, numpy.int32, numpy.float32])
    def test_cumsum_size_over_int32_max(self, dtype):
        """CUB device_scan with size > INT32_MAX."""
        try:
            n = INT32_MAX + 1024
            a = cupy.ones(n, dtype=dtype)
            a[0] = 3
            a[-1] = -1
            out = a.cumsum()
            expected = n
            if dtype in (numpy.float32, numpy.float64):
                testing.assert_allclose(float(out[-1]), expected, rtol=2e-4)
            else:
                assert int(out[-1]) == expected
        except MemoryError:
            pytest.skip("out of memory in test.")

    @pytest.mark.parametrize('dtype', [numpy.int8, numpy.int32, numpy.float32])
    def test_cumprod_size_over_int32_max(self, dtype):
        """CUB device_scan (cumprod) with size > INT32_MAX."""
        try:
            n = INT32_MAX + 1024
            a = cupy.ones(n, dtype=dtype)
            a[0] = 2
            a[-1] = 3
            out = a.cumprod()
            assert out[-1] == 6  # product of array
        except MemoryError:
            pytest.skip("out of memory in test.")


# This class compares cuTENSOR results against NumPy's
@pytest.mark.parametrize(
    "shape", [(10,), (10, 20), (10, 20, 30), (10, 20, 30, 40)],
)
@pytest.mark.parametrize(
    "order", ['C', 'F'],
)
@pytest.mark.skipif(
    not _cutensor_available,
    reason='The cuTENSOR routine is not enabled')
class TestCuTensorReduction:

    @pytest.fixture(autouse=True, scope='class')
    @classmethod
    def setup(cls):
        old_accelerators = cupy._core.get_routine_accelerators()
        cupy._core.set_routine_accelerators(['cutensor'])
        yield
        cupy._core.set_routine_accelerators(old_accelerators)

    @pytest.mark.thread_unsafe(reason="unsafe AssertFunctionIsCalled.")
    @testing.for_contiguous_axes()
    # sum supports less dtypes; don't test float16 as it's not as accurate?
    @testing.for_dtypes('qQfdFD')
    @testing.numpy_cupy_allclose(rtol=1E-5, contiguous_check=False)
    def test_cutensor_sum(self, xp, dtype, axis, shape, order):
        a = testing.shaped_random(shape, xp, dtype)
        if order in ('c', 'C'):
            a = xp.ascontiguousarray(a)
        elif order in ('f', 'F'):
            a = xp.asfortranarray(a)

        if xp is numpy:
            return a.sum(axis=axis)

        # xp is cupy, first ensure we really use cuTENSOR
        ret = cupy.empty(())  # Cython checks return type, need to fool it
        func = 'cupyx.cutensor._try_reduction_routine'
        with testing.AssertFunctionIsCalled(func, return_value=ret):
            a.sum(axis=axis)
        # ...then perform the actual computation
        return a.sum(axis=axis)

    # sum supports less dtypes; don't test float16 as it's not as accurate?
    @testing.for_dtypes('qQfdFD')
    @testing.numpy_cupy_allclose(rtol=1E-5, contiguous_check=False)
    def test_cutensor_sum_empty_axis(self, xp, dtype, shape, order):
        a = testing.shaped_random(shape, xp, dtype)
        if order in ('c', 'C'):
            a = xp.ascontiguousarray(a)
        elif order in ('f', 'F'):
            a = xp.asfortranarray(a)
        return a.sum(axis=())


@pytest.mark.parametrize("shape", [(2, 3, 4), (20, 30, 40)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("transpose_axes", [True, False])
@pytest.mark.parametrize("keepdims", [True, False])
@pytest.mark.parametrize("func", ['nansum', 'nanprod'])
class TestNansumNanprodLong:

    def _do_transposed_axis_test(self, transpose_axes, axis):
        return not transpose_axes and axis != 1

    def _numpy_nanprod_implemented(self, func):
        return (func == 'nanprod' and
                numpy.__version__ >= numpy.lib.NumpyVersion('1.10.0'))

    def _test(self, xp, dtype, shape, axis, transpose_axes, keepdims, func):
        a = testing.shaped_arange(shape, xp, dtype)
        if transpose_axes:
            a = a.transpose(2, 0, 1)
        if not issubclass(dtype, xp.integer):
            a[:, 1] = xp.nan
        func = getattr(xp, func)
        return func(a, axis=axis, keepdims=keepdims)

    @testing.for_all_dtypes(no_bool=True, no_float16=True)
    @testing.numpy_cupy_allclose()
    def test_nansum_all(
        self, xp, dtype, shape, axis, transpose_axes, keepdims, func
    ):
        if (not self._numpy_nanprod_implemented(func) or
                not self._do_transposed_axis_test(transpose_axes, axis)):
            return xp.array(())
        return self._test(
            xp, dtype, shape, axis, transpose_axes, keepdims, func
        )

    @testing.for_all_dtypes(no_bool=True, no_float16=True)
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_nansum_axis_transposed(
        self, xp, dtype, shape, axis, transpose_axes, keepdims, func
    ):
        if (not self._numpy_nanprod_implemented(func) or
                not self._do_transposed_axis_test(transpose_axes, axis)):
            return xp.array(())
        return self._test(
            xp, dtype, shape, axis, transpose_axes, keepdims, func
        )


@pytest.mark.parametrize("shape", [(2, 3, 4), (20, 30, 40)])
class TestNansumNanprodExtra:

    def test_nansum_axis_float16(self, shape):
        # Note that the above test example overflows in float16. We use a
        # smaller array instead, just return if array is too large.
        if (numpy.prod(shape) > 24):
            return
        a = testing.shaped_arange(shape, dtype='e')
        a[:, 1] = cupy.nan
        sa = cupy.nansum(a, axis=1)
        b = testing.shaped_arange(shape, numpy, dtype='f')
        b[:, 1] = numpy.nan
        sb = numpy.nansum(b, axis=1)
        testing.assert_allclose(sa, sb.astype('e'))

    @testing.for_all_dtypes(no_bool=True, no_float16=True)
    @testing.numpy_cupy_allclose()
    def test_nansum_out(self, xp, dtype, shape):
        a = testing.shaped_arange(shape, xp, dtype)
        if not issubclass(dtype, xp.integer):
            a[:, 1] = xp.nan
        b = xp.empty((shape[0], shape[2]), dtype=dtype)
        xp.nansum(a, axis=1, out=b)
        return b

    def test_nansum_out_wrong_shape(self, shape):
        a = testing.shaped_arange(shape)
        a[:, 1] = cupy.nan
        b = cupy.empty((2, 3))
        with pytest.raises(ValueError):
            cupy.nansum(a, axis=1, out=b)


@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (20, 30, 40, 50)])
@pytest.mark.parametrize("axis", [(1, 3), (0, 2, 3)])
class TestNansumNanprodAxes:
    @testing.for_all_dtypes(no_bool=True, no_float16=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_nansum_axes(self, xp, dtype, shape, axis):
        a = testing.shaped_arange(shape, xp, dtype)
        if not issubclass(dtype, xp.integer):
            a[:, 1] = xp.nan
        return xp.nansum(a, axis=axis)


class TestNansumNanprodHuge:
    def _test(self, xp, nan_slice):
        a = testing.shaped_random((2048, 1, 1024), xp, 'f')
        a[nan_slice] = xp.nan
        a = xp.broadcast_to(a, (2048, 1024, 1024))
        return xp.nansum(a, axis=2)

    @testing.slow
    @testing.numpy_cupy_allclose(atol=1e-1)
    def test_nansum_axis_huge(self, xp):
        return self._test(
            xp, (slice(None, None), slice(None, None), slice(1, 2)))

    @testing.slow
    @testing.numpy_cupy_allclose(atol=1e-2)
    def test_nansum_axis_huge_halfnan(self, xp):
        return self._test(
            xp, (slice(None, None), slice(None, None), slice(0, 512)))


axes = [0, 1, 2]

# Our scan (cumsum/cumprod) has two branches, for axes longer or shorter
# than 512.  Vary the length around that (and its multiples) and the axis.
_BATCH_SCAN_AXIS_CASES = [
    ((4, 1), 1),           # 1-wide: many rows per 512-thread block
    ((3, 7), 1),           # non-power-of-two padding
    ((17, 256), 1),        # power-of-two, leftover rows in last block
    ((2, 511), 1),
    ((2, 512), 1),
    ((7, 5), 0),           # scan axis 0 (rolled to last)
    ((2, 8, 3), 1),        # 3d, middle axis
    ((1, 513), 1),         # remaining = 1
    ((3, 513), 1),
    ((2, 1000), 1),        # remaining = 488
    ((1, 1024), 1),        # exact two blocks
    ((1024, 2), 0),
    ((2, 513, 2), 1),
]

_EMPTY_BATCH_SCAN_CASES = [
    ((0, 0), 0),
    ((0, 0), 1),
    ((0, 512), 1),
    ((0, 513), 1),
    ((0, 1025), 1),
    ((513, 0), 0),
    ((513, 0), 1),
    ((2, 0, 513), 0),
    ((2, 0, 513), 1),
    ((2, 0, 513), 2),
    ((0, 513), None),
]


class TestCumsum:

    def _cumsum(self, xp, a, *args, **kwargs):
        b = a.copy()
        res = xp.cumsum(a, *args, **kwargs)
        testing.assert_array_equal(a, b)  # Check if input array is overwritten
        return res

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumsum(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return self._cumsum(xp, a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumsum_out(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        out = xp.zeros((5,), dtype=dtype)
        self._cumsum(xp, a, out=out)
        return out

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumsum_out_noncontiguous(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        out = xp.zeros((10,), dtype=dtype)[::2]  # Non contiguous view
        self._cumsum(xp, a, out=out)
        return out

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumsum_2dim(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return self._cumsum(xp, a)

    @pytest.mark.parametrize("axis", axes)
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_cumsum_axis(self, xp, dtype, axis):
        n = len(axes)
        a = testing.shaped_arange(tuple(range(4, 4 + n)), xp, dtype)
        return self._cumsum(xp, a, axis=axis)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    @pytest.mark.parametrize(
        "order", ['C', 'F'],
    )
    def test_cumsum_no_axis(self, xp, dtype, order):
        a = testing.shaped_arange((4, 3), xp, dtype)
        out = xp.empty((12,), dtype=dtype)

        if order in ('c', 'C'):
            out = xp.ascontiguousarray(out)
        elif order in ('f', 'F'):
            out = xp.asfortranarray(out)

        b = a.copy()
        xp.cumsum(a, out=out, dtype=dtype)
        testing.assert_array_equal(a, b)  # Check if input array is overwritten
        return out

    @pytest.mark.parametrize("axis", axes)
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumsum_axis_out(self, xp, dtype, axis):
        n = len(axes)
        shape = tuple(range(4, 4 + n))
        a = testing.shaped_arange(shape, xp, dtype)
        out = xp.zeros(shape, dtype=dtype)
        self._cumsum(xp, a, axis=axis, out=out)
        return out

    @pytest.mark.parametrize("axis", axes)
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumsum_axis_out_noncontiguous(self, xp, dtype, axis):
        n = len(axes)
        shape = tuple(range(4, 4 + n))
        a = testing.shaped_arange(shape, xp, dtype)
        out = xp.zeros((8,)+shape[1:], dtype=dtype)[::2]  # Non contiguous view
        self._cumsum(xp, a, axis=axis, out=out)
        return out

    @pytest.mark.parametrize("axis", axes)
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_ndarray_cumsum_axis(self, xp, dtype, axis):
        n = len(axes)
        a = testing.shaped_arange(tuple(range(4, 4 + n)), xp, dtype)
        return a.cumsum(axis=axis)

    @pytest.mark.parametrize("axis", axes)
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumsum_axis_empty(self, xp, dtype, axis):
        n = len(axes)
        a = testing.shaped_arange(tuple(range(0, n)), xp, dtype)
        return self._cumsum(xp, a, axis=axis)

    @testing.for_all_dtypes()
    def test_invalid_axis_lower1(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((4, 5), xp, dtype)
            with pytest.raises(AxisError):
                xp.cumsum(a, axis=-a.ndim - 1)

    @testing.for_all_dtypes()
    def test_invalid_axis_lower2(self, dtype):
        a = testing.shaped_arange((4, 5), cupy, dtype)
        with pytest.raises(AxisError):
            return cupy.cumsum(a, axis=-a.ndim - 1)

    @testing.for_all_dtypes()
    def test_invalid_axis_upper1(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((4, 5), xp, dtype)
            with pytest.raises(AxisError):
                xp.cumsum(a, axis=a.ndim + 1)

    @testing.for_all_dtypes()
    def test_invalid_axis_upper2(self, dtype):
        a = testing.shaped_arange((4, 5), cupy, dtype)
        with pytest.raises(AxisError):
            return cupy.cumsum(a, axis=a.ndim + 1)

    def test_cumsum_arraylike(self):
        with pytest.raises(TypeError):
            return cupy.cumsum((1, 2, 3))

    @testing.for_float_dtypes()
    def test_cumsum_numpy_array(self, dtype):
        a_numpy = numpy.arange(8, dtype=dtype)
        with pytest.raises(TypeError):
            return cupy.cumsum(a_numpy)

    @pytest.mark.parametrize('shape, axis', _BATCH_SCAN_AXIS_CASES)
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_cumsum_axis_batch_kernels(self, xp, shape, axis):
        a = testing.shaped_arange(shape, xp, numpy.float64)
        return self._cumsum(xp, a, axis=axis)

    @pytest.mark.parametrize('shape, axis', _EMPTY_BATCH_SCAN_CASES)
    @testing.numpy_cupy_array_equal()
    def test_cumsum_empty_batch_axis(self, xp, shape, axis):
        a = xp.empty(shape, dtype=numpy.float64)
        return self._cumsum(xp, a, axis=axis)

    def test_cumsum_empty_batch_out(self):
        a = cupy.empty((0, 513), dtype=numpy.float64)
        out = cupy.empty((0, 513), dtype=numpy.float64)
        res = cupy.cumsum(a, axis=1, out=out)
        assert res is out
        assert res.shape == (0, 513)
        assert res.dtype == out.dtype
        out_nc = cupy.empty((0, 1026), dtype=numpy.float64)[:, ::2]
        res_nc = cupy.cumsum(a, axis=1, out=out_nc)
        assert res_nc is out_nc
        assert res_nc.shape == (0, 513)
        cupy.cuda.runtime.deviceSynchronize()


class TestCumprod:

    def _cumprod(self, xp, a, *args, **kwargs):
        b = a.copy()
        res = xp.cumprod(a, *args, **kwargs)
        testing.assert_array_equal(a, b)  # Check if input array is overwritten
        return res

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumprod_1dim(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return self._cumprod(xp, a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumprod_out(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        out = xp.zeros((5,), dtype=dtype)
        self._cumprod(xp, a, out=out)
        return out

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumprod_out_noncontiguous(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        out = xp.zeros((10,), dtype=dtype)[::2]  # Non contiguous view
        self._cumprod(xp, a, out=out)
        return out

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_cumprod_2dim_without_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return self._cumprod(xp, a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_cumprod_2dim_with_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return self._cumprod(xp, a, axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_ndarray_cumprod_2dim_with_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return a.cumprod(axis=1)

    @testing.slow
    def test_cumprod_huge_array(self):
        size = 2 ** 32
        # Free huge memory for slow test
        cupy.get_default_memory_pool().free_all_blocks()
        a = cupy.ones(size, 'b')
        result = cupy.cumprod(a, dtype='b')
        del a
        assert (result == 1).all()
        # Free huge memory for slow test
        del result
        cupy.get_default_memory_pool().free_all_blocks()

    @testing.for_all_dtypes()
    def test_invalid_axis_lower1(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((4, 5), xp, dtype)
            with pytest.raises(AxisError):
                xp.cumprod(a, axis=-a.ndim - 1)

    @testing.for_all_dtypes()
    def test_invalid_axis_lower2(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((4, 5), xp, dtype)
            with pytest.raises(AxisError):
                xp.cumprod(a, axis=-a.ndim - 1)

    @testing.for_all_dtypes()
    def test_invalid_axis_upper1(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((4, 5), xp, dtype)
            with pytest.raises(AxisError):
                return xp.cumprod(a, axis=a.ndim)

    @testing.for_all_dtypes()
    def test_invalid_axis_upper2(self, dtype):
        a = testing.shaped_arange((4, 5), cupy, dtype)
        with pytest.raises(AxisError):
            return cupy.cumprod(a, axis=a.ndim)

    def test_cumprod_arraylike(self):
        with pytest.raises(TypeError):
            return cupy.cumprod((1, 2, 3))

    @testing.for_float_dtypes()
    def test_cumprod_numpy_array(self, dtype):
        a_numpy = numpy.arange(1, 6, dtype=dtype)
        with pytest.raises(TypeError):
            return cupy.cumprod(a_numpy)

    @pytest.mark.parametrize('shape, axis', _BATCH_SCAN_AXIS_CASES)
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_cumprod_axis_batch_kernels(self, xp, shape, axis):
        a = testing.shaped_arange(shape, xp, numpy.float64)
        a *= 2 / a.size  # scale to (0, 2] to avoid overflow
        return self._cumprod(xp, a, axis=axis)

    @pytest.mark.parametrize('shape, axis', _EMPTY_BATCH_SCAN_CASES)
    @testing.numpy_cupy_array_equal()
    def test_cumprod_empty_batch_axis(self, xp, shape, axis):
        a = xp.empty(shape, dtype=numpy.float64)
        return self._cumprod(xp, a, axis=axis)

    def test_cumprod_empty_batch_out(self):
        a = cupy.empty((0, 513), dtype=numpy.float64)
        out = cupy.empty((0, 513), dtype=numpy.float64)
        res = cupy.cumprod(a, axis=1, out=out)
        assert res is out
        assert res.shape == (0, 513)
        assert res.dtype == out.dtype
        out_nc = cupy.empty((0, 1026), dtype=numpy.float64)[:, ::2]
        res_nc = cupy.cumprod(a, axis=1, out=out_nc)
        assert res_nc is out_nc
        assert res_nc.shape == (0, 513)
        cupy.cuda.runtime.deviceSynchronize()


@testing.slow
@pytest.mark.thread_unsafe(reason="too large allocations")
class TestBatchScanSizeOverInt32Max:
    # Test both branches of _batch_scan_op for very large arrays.
    # (1, n): large-batch kernel, axis longer than INT32_MAX
    # (n, 2): small-batch kernel, more rows than INT32_MAX (its padded size
    #         also exceeds UINT32_MAX)
    # (2**23 + 1, 512): small-batch kernel with a single row per padded block
    shapes = [
        (1, INT32_MAX + 1024),
        (INT32_MAX + 1024, 2),
        ((1 << 23) + 1, 512),
    ]

    @pytest.fixture(autouse=True)
    def _free_memory(self):
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
        yield
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()

    def _spot_check(self, a, expected):
        # Spot check result (to avoid the full cost).
        n_rows, n_cols = a.shape
        # col 512 lands in the second block, i.e. checks the add kernel
        for row in [r for r in (0, INT32_MAX, n_rows - 1) if r < n_rows]:
            for col in [c for c in (0, 255, 512, INT32_MAX, n_cols - 1)
                        if c < n_cols]:
                assert int(a[row, col]) == expected(col)

    @pytest.mark.parametrize('shape', shapes)
    def test_cumsum_axis(self, shape):
        try:
            a = cupy.zeros(shape, dtype=numpy.uint8)
            a[:, 0] = 1
            a[:, -1] = 1
            cupy.cumsum(a, axis=1, out=a)
        except MemoryError:
            pytest.skip("out of memory in test.")
        # leading 1 plus trailing 1: 1 everywhere, last column is 2
        n_cols = a.shape[1]
        self._spot_check(a, lambda col: 2 if col == n_cols - 1 else 1)

    @pytest.mark.parametrize('shape', shapes)
    def test_cumprod_axis(self, shape):
        try:
            a = cupy.ones(shape, dtype=numpy.uint8)
            a[:, 0] = 2
            cupy.cumprod(a, axis=1, out=a)
        except MemoryError:
            pytest.skip("out of memory in test.")
        # a leading 2 followed by ones gives 2 everywhere
        self._spot_check(a, lambda col: 2)


@pytest.mark.parametrize("shape", [(20,), (7, 6), (3, 4, 5)])
@pytest.mark.parametrize("axis", [None, 0, 1, 2])
@pytest.mark.parametrize("func", ['nancumsum', 'nancumprod'])
class TestNanCumSumProd:

    zero_density = 0.25

    def _make_array(self, dtype, shape):
        dtype = numpy.dtype(dtype)
        if dtype.char in 'efdFD':
            r_dtype = dtype.char.lower()
            a = testing.shaped_random(shape, numpy, dtype=r_dtype,
                                      scale=1)
            if dtype.char in 'FD':
                ai = a
                aj = testing.shaped_random(shape, numpy, dtype=r_dtype,
                                           scale=1)
                ai[ai < math.sqrt(self.zero_density)] = 0
                aj[aj < math.sqrt(self.zero_density)] = 0
                a = ai + 1j * aj
            else:
                a[a < self.zero_density] = 0
            a = a / a
        else:
            a = testing.shaped_random(shape, numpy, dtype=dtype)
        return a

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nancumsumprod(self, xp, dtype, shape, axis, func):
        if axis is not None and axis >= len(shape):
            pytest.skip()
        a = xp.array(self._make_array(dtype, shape))
        out = getattr(xp, func)(a, axis=axis)
        return xp.ascontiguousarray(out)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nancumsumprod_out(self, xp, dtype, shape, axis, func):
        dtype = numpy.dtype(dtype)
        if axis is not None and axis >= len(shape):
            pytest.skip()
        if len(shape) > 1 and axis is None:
            # Skip the cases where np.nancum{sum|prod} raise AssertionError.
            pytest.skip()
        a = xp.array(self._make_array(dtype, shape))
        out = xp.empty(shape, dtype=dtype)
        getattr(xp, func)(a, axis=axis, out=out)
        return xp.ascontiguousarray(out)


class TestDiff:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_1dim(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.diff(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_1dim_with_n(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.diff(a, n=3)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_2dim_without_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.diff(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_2dim_with_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.diff(a, axis=-2)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_2dim_with_n_and_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.diff(a, 2, 1)

    @testing.with_requires('numpy>=1.16')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_2dim_with_prepend(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        b = testing.shaped_arange((4, 1), xp, dtype)
        return xp.diff(a, axis=-1, prepend=b)

    @testing.with_requires('numpy>=1.16')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_2dim_with_append(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        b = testing.shaped_arange((1, 5), xp, dtype)
        return xp.diff(a, axis=0, append=b, n=2)

    @testing.with_requires('numpy>=1.16')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_diff_2dim_with_scalar_append(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.diff(a, prepend=1, append=0)

    @testing.with_requires('numpy>=1.16')
    def test_diff_invalid_axis(self):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((2, 3, 4), xp)
            with pytest.raises(AxisError):
                xp.diff(a, axis=3)
            with pytest.raises(AxisError):
                xp.diff(a, axis=-4)


# This class compares CUB results against NumPy's\
@pytest.mark.parametrize(
    "shape,axis,spacing",
    list(iproduct(
        [()],
        [None, ()],
        [(), (1.2,)]
    ))
    + list(iproduct(
        [(33,)],
        [None, 0, -1, (0,)],
        [(), (1.2,), 'sequence of int', 'arrays']
    ))
    + list(iproduct(
        [(10, 20), (10, 20, 30)],
        [None, 0, -1, (0, -1), (1, 0)],
        [(), (1.2,), 'sequence of int', 'arrays', 'mixed']
    ))
)
@pytest.mark.parametrize(
    "edge_order",
    [
        pytest.param(1, id='edge_order'),
        pytest.param(2, id='edge_order'),
    ]
)
class TestGradient:

    def _gradient(self, xp, dtype, shape, spacing, axis, edge_order):
        x = testing.shaped_random(shape, xp, dtype=dtype)
        if axis is None:
            normalized_axes = tuple(range(x.ndim))
        else:
            normalized_axes = axis
            if not isinstance(normalized_axes, tuple):
                normalized_axes = normalized_axes,
            normalized_axes = tuple(ax % x.ndim for ax in normalized_axes)
        if spacing == 'sequence of int':
            # one scalar per axis
            spacing = tuple((ax + 1) / x.ndim for ax in normalized_axes)
        elif spacing == 'arrays':
            # one array per axis
            spacing = tuple(
                xp.arange(x.shape[ax]) * (ax + 0.5) for ax in normalized_axes
            )
            # make at one of the arrays have non-constant spacing
            spacing[-1][5:] *= 2.0
        elif spacing == 'mixed':
            # mixture of arrays and scalars
            spacing = [xp.arange(x.shape[normalized_axes[0]])]
            spacing = spacing + [0.5] * (len(normalized_axes) - 1)
        return xp.gradient(x, *spacing, axis=axis, edge_order=edge_order)

    @testing.for_dtypes('fFdD')
    @testing.numpy_cupy_allclose(atol=1e-6, rtol=1e-5)
    def test_gradient_floating(
        self, xp, dtype, shape, axis, spacing, edge_order
    ):
        return self._gradient(xp, dtype, shape, spacing, axis, edge_order)

    # unsigned int behavior fixed in 1.18.1
    # https://github.com/numpy/numpy/issues/15207
    @testing.with_requires('numpy>=1.18.1')
    @testing.for_int_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose(atol=1e-6, rtol=1e-5)
    def test_gradient_int(self, xp, dtype, shape, axis, spacing, edge_order):
        return self._gradient(xp, dtype, shape, spacing, axis, edge_order)

    @testing.numpy_cupy_allclose(atol=2e-2, rtol=1e-3)
    def test_gradient_float16(self, xp, shape, axis, spacing, edge_order):
        return self._gradient(
            xp, numpy.float16, shape, spacing, axis, edge_order
        )


class TestGradientErrors:

    def test_gradient_invalid_spacings1(self):
        # more spacings than axes
        spacing = (1.0, 2.0, 3.0)
        for xp in [numpy, cupy]:
            x = testing.shaped_random((32, 16), xp)
            with pytest.raises(TypeError):
                xp.gradient(x, *spacing)

    def test_gradient_invalid_spacings2(self):
        # wrong length array in spacing
        shape = (32, 16)
        spacing = (15, cupy.arange(shape[1] + 1))
        for xp in [numpy, cupy]:
            x = testing.shaped_random(shape, xp)
            with pytest.raises(ValueError):
                xp.gradient(x, *spacing)

    def test_gradient_invalid_spacings3(self):
        # spacing array with ndim != 1
        shape = (32, 16)
        spacing = (15, cupy.arange(shape[0]).reshape(4, -1))
        for xp in [numpy, cupy]:
            x = testing.shaped_random(shape, xp)
            with pytest.raises(ValueError):
                xp.gradient(x, *spacing)

    def test_gradient_invalid_edge_order1(self):
        # unsupported edge order
        shape = (32, 16)
        for xp in [numpy, cupy]:
            x = testing.shaped_random(shape, xp)
            with pytest.raises(ValueError):
                xp.gradient(x, edge_order=3)

    def test_gradient_invalid_edge_order2(self):
        # shape cannot be < edge_order
        shape = (1, 16)
        for xp in [numpy, cupy]:
            x = testing.shaped_random(shape, xp)
            with pytest.raises(ValueError):
                xp.gradient(x, axis=0, edge_order=2)

    @testing.with_requires('numpy>=1.16')
    def test_gradient_invalid_axis(self):
        # axis out of range
        shape = (4, 16)
        for xp in [numpy, cupy]:
            x = testing.shaped_random(shape, xp)
            for axis in [-3, 2]:
                with pytest.raises(AxisError):
                    xp.gradient(x, axis=axis)

    def test_gradient_bool_input(self):
        # axis out of range
        shape = (4, 16)
        for xp in [numpy, cupy]:
            x = testing.shaped_random(shape, xp, dtype=numpy.bool_)
            with pytest.raises(TypeError):
                xp.gradient(x)


class TestEdiff1d:

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_1dim(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.ediff1d(a)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_2dim(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.ediff1d(a)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_3dim(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4), xp, dtype)
        return xp.ediff1d(a)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_to_begin1(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.ediff1d(a, to_begin=xp.array([0], dtype=dtype))

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_to_begin2(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.ediff1d(a, to_begin=xp.array([4, 4], dtype=dtype))

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_to_begin3(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.ediff1d(a, to_begin=xp.array([1, 1], dtype=dtype))

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_to_end1(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.ediff1d(a, to_end=xp.array([0], dtype=dtype))

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_to_end2(self, xp, dtype):
        a = testing.shaped_arange((4, 1), xp, dtype)
        return xp.ediff1d(a, to_end=xp.array([1, 2], dtype=dtype))

    @testing.for_dtypes('bhilqefdFD')
    @testing.numpy_cupy_allclose()
    def test_ediff1d_ed1(self, xp, dtype):
        a = testing.shaped_arange((2, 3, 4, 5), xp, dtype)
        return xp.ediff1d(a, to_begin=xp.array([-1], dtype=dtype),
                          to_end=xp.array([0], dtype=dtype))

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ediff1d_ed2(self, xp, dtype):
        a = testing.shaped_arange((2, 3), xp, dtype)
        return xp.ediff1d(a, to_begin=xp.array([0, 4], dtype=dtype),
                          to_end=xp.array([1, 1], dtype=dtype))


@testing.with_requires('numpy>=2.0')
class TestTrapezoid:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_1dim(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.trapezoid(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_1dim_with_x(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        x = testing.shaped_arange((5,), xp, dtype)
        return xp.trapezoid(a, x=x)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_1dim_with_dx(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        return xp.trapezoid(a, dx=0.1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_2dim_without_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.trapezoid(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_2dim_with_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.trapezoid(a, axis=-2)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_2dim_with_x_and_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        x = testing.shaped_arange((5,), xp, dtype)
        return xp.trapezoid(a, x=x, axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_2dim_with_dx_and_axis(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return xp.trapezoid(a, dx=0.1, axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol={numpy.float16: 1e-1, 'default': 1e-7})
    def test_trapz_1dim_with_x_and_dx(self, xp, dtype):
        a = testing.shaped_arange((5,), xp, dtype)
        x = testing.shaped_arange((5,), xp, dtype)
        return xp.trapezoid(a, x=x, dx=0.1)


@testing.with_requires('numpy>=2.1')
@pytest.mark.parametrize('func', ['cumulative_sum', 'cumulative_prod'])
class TestCumulativeSumProd:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_1d(self, xp, dtype, func):
        a = testing.shaped_arange((5,), xp, dtype)
        return getattr(xp, func)(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6, contiguous_check=False)
    def test_axis(self, xp, dtype, func):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        return getattr(xp, func)(a, axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_negative_axis(self, xp, dtype, func):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        return getattr(xp, func)(a, axis=-1)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_dtype(self, xp, dtype, func):
        a = testing.shaped_arange((5,), xp, numpy.int16)
        return getattr(xp, func)(a, dtype=dtype)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_1d_include_initial(self, xp, dtype, func):
        a = testing.shaped_arange((5,), xp, dtype)
        return getattr(xp, func)(a, include_initial=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6, contiguous_check=False)
    def test_axis_include_initial(self, xp, dtype, func):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        return getattr(xp, func)(a, axis=1, include_initial=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_negative_axis_include_initial(self, xp, dtype, func):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        return getattr(xp, func)(a, axis=-1, include_initial=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_out(self, xp, dtype, func):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        out = xp.zeros((3, 4, 5), dtype=dtype)
        getattr(xp, func)(a, axis=1, out=out)
        return out

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_out_include_initial(self, xp, dtype, func):
        a = testing.shaped_arange((3, 4, 5), xp, dtype)
        out = xp.zeros((3, 5, 5), dtype=dtype)
        getattr(xp, func)(a, axis=1, out=out, include_initial=True)
        return out

    @testing.for_all_dtypes()
    def test_axis_none_requires_1d(self, dtype, func):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((3, 4), xp, dtype)
            with pytest.raises(ValueError):
                getattr(xp, func)(a)

    @testing.for_all_dtypes()
    def test_invalid_axis(self, dtype, func):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((3, 4), xp, dtype)
            with pytest.raises(AxisError):
                getattr(xp, func)(a, axis=3)

    def test_out_shape_mismatch(self, func):
        a = testing.shaped_arange((3, 4), cupy, numpy.float32)
        out = cupy.zeros((3, 5), dtype=numpy.float32)
        with pytest.raises(ValueError):
            getattr(cupy, func)(a, axis=1, out=out)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_0d(self, xp, dtype, func):
        # numpy accepts 0-D input; cupy matches via atleast_1d.
        a = xp.asarray(3, dtype=dtype)
        return getattr(xp, func)(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_0d_include_initial(self, xp, dtype, func):
        a = xp.asarray(3, dtype=dtype)
        return getattr(xp, func)(a, include_initial=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_empty_axis(self, xp, dtype, func):
        a = xp.empty((3, 0, 4), dtype=dtype)
        return getattr(xp, func)(a, axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_empty_axis_include_initial(self, xp, dtype, func):
        a = xp.empty((3, 0, 4), dtype=dtype)
        return getattr(xp, func)(a, axis=1, include_initial=True)

    @pytest.mark.parametrize('in_dtype', [numpy.int8, numpy.uint16])
    @testing.numpy_cupy_array_equal()
    def test_narrow_int_promotion_include_initial(
            self, xp, in_dtype, func):
        # Narrow integer inputs must promote to int64 / uint64 (matches
        # numpy's default-platform-integer rule) even when include_initial
        # takes the internal-allocation path.
        a = testing.shaped_arange((5,), xp, in_dtype)
        return getattr(xp, func)(a, include_initial=True)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_out_dtype_cast(self, xp, dtype, func):
        # out has a different dtype than x -- result must be cast.
        a = testing.shaped_arange((3, 4, 5), xp, numpy.int16)
        out = xp.zeros((3, 4, 5), dtype=dtype)
        getattr(xp, func)(a, axis=1, out=out)
        return out
