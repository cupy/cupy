from __future__ import annotations

import unittest

import numpy
import pytest

import cupy
from cupy import testing
from cupy._core import _accelerator
from cupy.exceptions import AxisError


class TestSort(unittest.TestCase):

    def _sort(self, xp, a, use_method, axis=-1, descending=None):
        kwargs = {} if descending is None else {'descending': descending}
        if use_method:
            a.sort(axis=axis, **kwargs)
            return a
        else:
            return xp.sort(a, axis=axis, **kwargs)

    # Test ranks

    def test_sort_zero_dim(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((), xp)
            with pytest.raises(AxisError):
                a.sort()

    def test_external_sort_zero_dim(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((), xp)
            with pytest.raises(AxisError):
                xp.sort(a)

    @testing.numpy_cupy_array_equal()
    def test_sort_zero_length_axis(self, xp):
        """Sorting along a zero-length axis is a no-op (#9816)."""
        return xp.sort(xp.empty((2, 0)), axis=-1)

    @testing.numpy_cupy_array_equal()
    def test_sort_two_or_more_dim(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        a.sort()
        return a

    @testing.numpy_cupy_array_equal()
    def test_external_sort_two_or_more_dim(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        return xp.sort(a)

    # Test dtypes

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_sort_dtype(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        return self._sort(xp, a, use_method=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_external_sort_dtype(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        return self._sort(xp, a, use_method=False)

    # Test contiguous arrays

    @testing.numpy_cupy_array_equal()
    def test_sort_contiguous(self, xp):
        a = testing.shaped_random((10,), xp)  # C contiguous view
        a.sort()
        return a

    def test_sort_non_contiguous(self):
        a = testing.shaped_random((10,), cupy)[::2]  # Non contiguous view
        with self.assertRaises(NotImplementedError):
            a.sort()

    @testing.numpy_cupy_array_equal()
    def test_external_sort_contiguous(self, xp):
        a = testing.shaped_random((10,), xp)  # C contiguous view
        return xp.sort(a)

    @testing.numpy_cupy_array_equal()
    def test_external_sort_non_contiguous(self, xp):
        a = testing.shaped_random((10,), xp)[::2]  # Non contiguous view
        return xp.sort(a)

    # Test axis

    @testing.numpy_cupy_array_equal()
    def test_sort_axis1(self, xp):
        a = testing.shaped_random((2, 3, 4), xp)
        a.sort(axis=0)
        return a

    @testing.numpy_cupy_array_equal()
    def test_sort_axis2(self, xp):
        a = testing.shaped_random((2, 3, 4), xp)
        return self._sort(xp, a, use_method=True, axis=1)

    @testing.numpy_cupy_array_equal()
    def test_sort_axis3(self, xp):
        a = testing.shaped_random((2, 3, 4), xp)
        a.sort(axis=2)
        return a

    @testing.numpy_cupy_array_equal()
    def test_external_sort_axis(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        return self._sort(xp, a, use_method=False, axis=0)

    @testing.numpy_cupy_array_equal()
    def test_sort_negative_axis(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        a.sort(axis=-2)
        return a

    @testing.numpy_cupy_array_equal()
    def test_external_sort_negative_axis(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        return xp.sort(a, axis=-2)

    @testing.numpy_cupy_array_equal()
    def test_external_sort_none_axis(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        return xp.sort(a, axis=None)

    def test_sort_invalid_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 3, 3), xp)
            with pytest.raises(AxisError):
                a.sort(axis=3)

    def test_sort_invalid_axis2(self):
        a = testing.shaped_random((2, 3, 3), cupy)
        with self.assertRaises(AxisError):
            a.sort(axis=3)

    def test_external_sort_invalid_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 3, 3), xp)
            with pytest.raises(AxisError):
                xp.sort(a, axis=3)

    def test_external_sort_invalid_axis2(self):
        a = testing.shaped_random((2, 3, 3), cupy)
        with self.assertRaises(AxisError):
            cupy.sort(a, axis=3)

    def test_sort_invalid_negative_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 3, 3), xp)
            with pytest.raises(AxisError):
                a.sort(axis=-4)

    def test_sort_invalid_negative_axis2(self):
        a = testing.shaped_random((2, 3, 3), cupy)
        with self.assertRaises(AxisError):
            a.sort(axis=-4)

    def test_external_sort_invalid_negative_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 3, 3), xp)
            with pytest.raises(AxisError):
                xp.sort(a, axis=-4)

    def test_external_sort_invalid_negative_axis2(self):
        a = testing.shaped_random((2, 3, 3), cupy)
        with self.assertRaises(AxisError):
            cupy.sort(a, axis=-4)

    # Test NaN ordering

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan1(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        a[2] = a[6] = xp.nan
        return self._sort(xp, a, use_method=False)

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan2(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        a[0, 2, 1] = a[1, 0, 3] = xp.nan
        out = xp.sort(a, axis=0)
        return out

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan3(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        a[0, 2, 1] = a[1, 0, 3] = xp.nan
        out = xp.sort(a, axis=1)
        return out

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan4(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        a[0, 2, 1] = a[1, 0, 3] = xp.nan
        out = xp.sort(a, axis=2)
        return out

    # Test descending order

    @testing.with_requires('numpy>=2.5')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_sort_descending_dtype(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        return self._sort(xp, a, use_method=True, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_external_sort_descending_dtype(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        return self._sort(xp, a, use_method=False, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_sort_descending_axis(self, xp, dtype):
        # Enough rows, and long enough rows, that a segmented sort emitting
        # them in the wrong order cannot coincidentally match -- including
        # for bool, where each sorted row collapses to a count of `True`s.
        a = testing.shaped_random((4, 5, 6), xp, dtype)
        return self._sort(xp, a, use_method=True, axis=1, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_external_sort_descending_axis(self, xp, dtype):
        a = testing.shaped_random((4, 5, 6), xp, dtype)
        return self._sort(xp, a, use_method=False, axis=1, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.numpy_cupy_array_equal()
    def test_sort_descending_false_matches_default(self, xp):
        a = testing.shaped_random((10,), xp)
        return self._sort(xp, a, use_method=False, descending=False)

    @testing.with_requires('numpy>=2.5')
    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_sort_descending_nan(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        a[2] = a[6] = xp.nan
        return self._sort(xp, a, use_method=False, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_sort_descending_nan_axis(self, xp, dtype):
        a = testing.shaped_random((4, 5, 6), xp, dtype)
        a[0, 2, 1] = a[1, 0, 3] = a[3, 4, 5] = xp.nan
        return self._sort(xp, a, use_method=False, axis=1, descending=True)

    def test_sort_descending_keyword_only(self):
        a = cupy.arange(3)
        with pytest.raises(TypeError):
            cupy.sort(a, -1, None, True)
        with pytest.raises(TypeError):
            a.sort(-1, None, True)

    # Large case

    @testing.slow
    @testing.numpy_cupy_array_equal()
    def test_large(self, xp):
        a = testing.shaped_random((17, 1023, 1023), xp)
        return xp.sort(a, axis=-1)


class TestLexsort(unittest.TestCase):

    # Test ranks

    # TODO(niboshi): Fix xfail
    @pytest.mark.xfail(reason='Explicit error types required')
    def test_lexsort_zero_dim(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((), xp)
            with pytest.raises(AxisError):
                return xp.lexsort(a)

    @testing.numpy_cupy_array_equal()
    def test_lexsort_one_dim(self, xp):
        a = testing.shaped_random((2,), xp)
        return xp.lexsort(a)

    @testing.numpy_cupy_array_equal()
    def test_lexsort_two_dim(self, xp):
        a = xp.array([[9, 4, 0, 4, 0, 2, 1],
                      [1, 5, 1, 4, 3, 4, 4]])  # from numpy.lexsort example
        return xp.lexsort(a)

    def test_lexsort_three_or_more_dim(self):
        a = testing.shaped_random((2, 10, 10), cupy)
        with self.assertRaises(NotImplementedError):
            return cupy.lexsort(a)

    # Test dtypes

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_lexsort_dtype(self, xp, dtype):
        a = testing.shaped_random((2, 10), xp, dtype)
        return xp.lexsort(a)

    # Test NaN ordering

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan1(self, xp, dtype):
        a = testing.shaped_random((2, 10), xp, dtype)
        a[0, 2] = a[0, 6] = xp.nan
        return xp.lexsort(a)

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan2(self, xp, dtype):
        a = testing.shaped_random((2, 10), xp, dtype)
        a[1, 2] = a[0, 6] = xp.nan
        return xp.lexsort(a)

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan3(self, xp, dtype):
        a = testing.shaped_random((2, 10), xp, dtype)
        a[1, 2] = a[1, 6] = xp.nan
        return xp.lexsort(a)

    # Test non C-contiguous input

    @testing.numpy_cupy_array_equal()
    def test_view(self, xp):
        # from #3232
        a = testing.shaped_random((4, 8), xp, dtype=xp.float64)
        a = a.T[::-1]
        return xp.lexsort(a)

    @testing.numpy_cupy_array_equal()
    def test_F_order(self, xp):
        a = testing.shaped_random((4, 8), xp, dtype=xp.float64)
        a = xp.asfortranarray(a)
        assert a.flags.f_contiguous
        assert not a.flags.c_contiguous
        return xp.lexsort(a)


@testing.parameterize(*testing.product({
    'external': [False, True],
}))
class TestArgsort(unittest.TestCase):

    def argsort(self, a, axis=-1, descending=None):
        xp = cupy.get_array_module(a)
        if descending is None:
            # Need to explicitly specify kind="stable"
            # numpy uses "quicksort" as default
            kwargs = {'kind': 'stable'}
        else:
            # numpy rejects `kind` combined with `descending`; `stable=True`
            # is its replacement for forcing determinism. cupy's argsort is
            # always stable regardless, and doesn't accept `stable`.
            kwargs = {'descending': descending}
            if xp is numpy:
                kwargs['stable'] = True
        if self.external:
            return xp.argsort(a, axis=axis, **kwargs)
        else:
            return a.argsort(axis=axis, **kwargs)

    # Test base cases

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_argsort_zero_dim(self, xp, dtype):
        a = testing.shaped_random((), xp, dtype)
        return self.argsort(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_argsort_one_dim(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        return self.argsort(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_argsort_multi_dim(self, xp, dtype):
        a = testing.shaped_random((2, 3, 3), xp, dtype)
        return self.argsort(a)

    @testing.numpy_cupy_array_equal()
    def test_argsort_non_contiguous(self, xp):
        a = xp.array([1, 0, 2, 3])[::2]
        return self.argsort(a)

    # Test axis

    @testing.numpy_cupy_array_equal()
    def test_argsort_axis(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        return self.argsort(a, axis=0)

    @testing.numpy_cupy_array_equal()
    def test_argsort_negative_axis(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        return self.argsort(a, axis=2)

    @testing.numpy_cupy_array_equal()
    def test_argsort_none_axis(self, xp):
        a = testing.shaped_random((2, 3, 3), xp)
        return self.argsort(a, axis=None)

    def test_argsort_invalid_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 3, 3), xp)
            with pytest.raises(AxisError):
                self.argsort(a, axis=3)

    def test_argsort_invalid_axis2(self):
        a = testing.shaped_random((2, 3, 3), cupy)
        with self.assertRaises(AxisError):
            return self.argsort(a, axis=3)

    @testing.numpy_cupy_array_equal()
    def test_argsort_zero_dim_axis(self, xp):
        a = testing.shaped_random((), xp)
        return self.argsort(a, axis=0)

    def test_argsort_zero_dim_invalid_axis(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((), xp)
            with pytest.raises(AxisError):
                self.argsort(a, axis=1)

    def test_argsort_invalid_negative_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 3, 3), xp)
            with pytest.raises(AxisError):
                self.argsort(a, axis=-4)

    def test_argsort_invalid_negative_axis2(self):
        a = testing.shaped_random((2, 3, 3), cupy)
        with self.assertRaises(AxisError):
            return self.argsort(a, axis=-4)

    # Misc tests

    def test_argsort_original_array_not_modified_one_dim(self):
        a = testing.shaped_random((10,), cupy)
        b = cupy.array(a)
        self.argsort(a)
        testing.assert_allclose(a, b)

    def test_argsort_original_array_not_modified_multi_dim(self):
        a = testing.shaped_random((2, 3, 3), cupy)
        b = cupy.array(a)
        self.argsort(a)
        testing.assert_allclose(a, b)

    # Test NaN ordering

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan1(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        a[2] = a[6] = xp.nan
        return self.argsort(a)

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_nan2(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        a[0, 2, 1] = a[1, 1, 3] = xp.nan
        return self.argsort(a)

    # Test descending order

    @testing.with_requires('numpy>=2.5')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_argsort_descending_dtype(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        return self.argsort(a, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_argsort_descending_axis(self, xp, dtype):
        a = testing.shaped_random((4, 5, 6), xp, dtype)
        return self.argsort(a, axis=0, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.numpy_cupy_array_equal()
    def test_argsort_descending_false_matches_default(self, xp):
        a = testing.shaped_random((10,), xp)
        return self.argsort(a, descending=False)

    @testing.with_requires('numpy>=2.5')
    @testing.numpy_cupy_array_equal()
    def test_argsort_descending_stable(self, xp):
        # Repeated values must keep their original relative (ascending
        # index) order, not just be the reverse of the ascending argsort.
        a = xp.array([3, 1, 3, 1, 2, 3, 1, 2])
        return self.argsort(a, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_argsort_descending_nan(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype)
        a[2] = a[6] = xp.nan
        return self.argsort(a, descending=True)

    @testing.with_requires('numpy>=2.5')
    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_argsort_descending_nan_axis(self, xp, dtype):
        a = testing.shaped_random((4, 5, 6), xp, dtype)
        a[0, 2, 1] = a[1, 0, 3] = a[3, 4, 5] = xp.nan
        return self.argsort(a, axis=1, descending=True)

    def test_argsort_descending_keyword_only(self):
        a = cupy.arange(3)
        with pytest.raises(TypeError):
            cupy.argsort(a, -1, None, True)
        with pytest.raises(TypeError):
            a.argsort(-1, None, True)


@pytest.mark.parametrize('dtype, uint_dtype', [
    (numpy.float16, numpy.uint16),
    (numpy.float32, numpy.uint32),
    (numpy.float64, numpy.uint64),
])
@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('size', [9, 3001, 200001])
@pytest.mark.xfail(cupy.cuda.runtime.is_hip,
                   reason='NaN-last radix sort is only implemented for CUDA')
def test_sort_signed_nans_bits(dtype, uint_dtype, descending, size):
    # NaNs of both signs with payloads, signed zeros, infinities and ties.
    # Order of finite values agree between CuPy and NumPy. Sort and argsort
    # are consistent. Check that Cupy implements [R, nan] extended order.
    # test allows for disagreement between cupy.argsort and numpy.argsort
    # regarding positions of NaN entries in the sorted array
    rng = numpy.random.default_rng(size)
    a = rng.choice(numpy.array(
        [numpy.nan, -numpy.nan, 0.0, -0.0, numpy.inf, -numpy.inf, 1, -1, 2],
        dtype=dtype), size)
    bits = a.view(uint_dtype)
    nan = numpy.isnan(a)
    bits[nan] |= rng.integers(0, 8, int(nan.sum()), dtype=uint_dtype)
    # Negating keeps NaNs last and ties in input order (NumPy >= 2.5).
    order = numpy.argsort(-a if descending else a, kind='stable')
    d = cupy.asarray(a)
    cupy_order = cupy.argsort(d, descending=descending)
    sd = cupy.sort(d, descending=descending)
    in_place = d.copy()
    in_place.sort(descending=descending)
    testing.assert_array_equal(in_place.view(uint_dtype), sd.view(uint_dtype))
    # test consistency between cupy.sort and cupy.argsort
    testing.assert_array_equal(sd.view(uint_dtype), bits[cupy_order.get()])
    testing.assert_array_equal(cupy.sort(cupy_order), cupy.arange(size))
    if (_accelerator.ACCELERATOR_CUDA_COMPUTE
            not in _accelerator.get_routine_accelerators()):
        # The default Thrust path also keeps NaNs in input order.
        testing.assert_array_equal(cupy_order, order)
    # require that all non-nan values's positions agree
    nan_mask = cupy.isnan(sd)
    finite_value_mask = cupy.logical_not(nan_mask)
    finite_cupy_order = cupy_order[finite_value_mask]
    testing.assert_array_equal(
        finite_cupy_order, order[finite_value_mask.get()])
    # all nans are placed after finite values, i.e., verify
    # extended order is [R, nan]
    n_finite = cupy.sum(finite_value_mask.astype(cupy.int32))
    assert cupy.all(cupy.isnan(sd[n_finite:]))


class TestSort_complex(unittest.TestCase):

    def test_sort_complex_zero_dim(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((), xp)
            with pytest.raises(AxisError):
                xp.sort_complex(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_sort_complex_1dim(self, xp, dtype):
        a = testing.shaped_random((100,), xp, dtype)
        return a, xp.sort_complex(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_sort_complex_ndim(self, xp, dtype):
        a = testing.shaped_random((2, 5, 3), xp, dtype)
        return a, xp.sort_complex(a)

    @testing.for_dtypes('efdFD')
    @testing.numpy_cupy_array_equal()
    def test_sort_complex_nan(self, xp, dtype):
        a = testing.shaped_random((2, 3, 5), xp, dtype)
        a[0, 2, 1] = a[1, 0, 3] = xp.nan
        return a, xp.sort_complex(a)


class TestThrustWorkspaceOOM:
    """Regression tests for cupy/cupy#9894.

    When thrust's workspace allocation fails, sort/argsort/lexsort must
    raise ``MemoryError`` instead of silently producing corrupt results.

    Each op may make several pre-thrust allocations (e.g. ``data.copy()``
    and ``idx_array``) before reaching thrust.  Failing the *first*
    allocation only exercises pre-existing OOM behavior, not this fix.
    To target thrust's workspace specifically, we count allocations during
    a successful run, then re-run with the *last* allocation forced to
    fail.  Since thrust is called last in each routine, the final
    allocation is always inside thrust's workspace request.
    """

    @staticmethod
    def _verify_workspace_oom_raises(op):
        pool = cupy.get_default_memory_pool()
        n = [0]

        def counting(size):
            n[0] += 1
            return pool.malloc(size)

        with cupy.cuda.using_allocator(counting):
            op()
        assert n[0] >= 1, "expected at least one allocation"
        total = n[0]

        seen = [0]

        def fail_on_last(size):
            seen[0] += 1
            if seen[0] >= total:
                raise cupy.cuda.memory.OutOfMemoryError(size, 0, 0)
            return pool.malloc(size)

        with cupy.cuda.using_allocator(fail_on_last):
            with pytest.raises(MemoryError):
                op()

    def test_sort_workspace_oom(self):
        self._verify_workspace_oom_raises(
            lambda: cupy.arange(100_000, dtype=cupy.float32).sort()
        )

    def test_argsort_workspace_oom(self):
        self._verify_workspace_oom_raises(
            lambda: cupy.arange(100_000, dtype=cupy.float32).argsort()
        )

    def test_lexsort_workspace_oom(self):
        self._verify_workspace_oom_raises(
            lambda: cupy.lexsort(
                cupy.arange(100_000, dtype=cupy.float32).reshape(2, 50_000)
            )
        )

    @pytest.mark.thread_unsafe(
        reason="contextlib.redirect_stderr replaces sys.stderr globally")
    def test_no_stderr_noise_on_workspace_oom(self):
        # The thrust allocator's `noexcept`-driven stderr trace was
        # confusing to users (cupy/cupy#9894).  After the fix, OOM produces a
        # clean MemoryError with no "Exception ignored" trace and no
        # OutOfMemoryError print on stderr.
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self._verify_workspace_oom_raises(
                lambda: cupy.arange(100_000, dtype=cupy.float32).sort()
            )
        stderr = buf.getvalue()
        assert "Exception ignored" not in stderr, stderr
        assert "OutOfMemoryError" not in stderr, stderr


@testing.parameterize(*testing.product({
    'external': [False, True],
    'length': [10, 20000],
}))
class TestPartition(unittest.TestCase):

    def partition(self, a, kth, axis=-1):
        if self.external:
            xp = cupy.get_array_module(a)
            return xp.partition(a, kth, axis=axis)
        else:
            a.partition(kth, axis=axis)
            return a

    # Test base cases

    def test_partition_zero_dim(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((), xp)
            kth = 2
            with pytest.raises(AxisError):
                self.partition(a, kth)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_equal()
    def test_partition_one_dim(self, xp, dtype):
        a = testing.shaped_random((self.length,), xp, dtype)
        kth = 2
        x = self.partition(a, kth)
        assert xp.all(x[0:kth] <= x[kth:kth + 1])
        assert xp.all(x[kth:kth + 1] <= x[kth + 1:])
        return x[kth]

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_partition_multi_dim(self, xp, dtype):
        a = testing.shaped_random((10, 10, self.length), xp, dtype)
        kth = 2
        x = self.partition(a, kth)
        assert xp.all(x[:, :, 0:kth] <= x[:, :, kth:kth + 1])
        assert xp.all(x[:, :, kth:kth + 1] <= x[:, :, kth + 1:])
        return x[:, :, kth:kth + 1]

    # Test non-contiguous array

    @testing.numpy_cupy_equal()
    def test_partition_non_contiguous(self, xp):
        a = testing.shaped_random((self.length,), xp)[::-1]
        kth = 2
        if not self.external:
            if xp is cupy:
                with self.assertRaises(NotImplementedError):
                    return self.partition(a, kth)
            return 0  # dummy
        else:
            x = self.partition(a, kth)
            assert xp.all(x[0:kth] <= x[kth:kth + 1])
            assert xp.all(x[kth:kth + 1] <= x[kth + 1:])
            return x[kth]

    # Test kth

    @testing.numpy_cupy_equal()
    def test_partition_sequence_kth(self, xp):
        a = testing.shaped_random((self.length,), xp)
        kth = (2, 4)
        x = self.partition(a, kth)
        return x[kth[0]], x[kth[1]]

    @testing.numpy_cupy_equal()
    def test_partition_negative_kth(self, xp):
        a = testing.shaped_random((self.length,), xp)
        kth = -3
        x = self.partition(a, kth)
        return x[kth]

    def test_partition_invalid_kth(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((self.length,), xp)
            kth = self.length
            with pytest.raises(ValueError):
                self.partition(a, kth)

    def test_partition_invalid_negative_kth(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((self.length,), xp)
            kth = -self.length - 1
            with pytest.raises(ValueError):
                self.partition(a, kth)

    # Test axis

    @testing.numpy_cupy_array_equal()
    def test_partition_axis(self, xp):
        a = testing.shaped_random((self.length, 10, 10), xp)
        kth = 2
        axis = 0
        x = self.partition(a, kth, axis=axis)
        return x[kth, :, :]

    @testing.numpy_cupy_array_equal()
    def test_partition_negative_axis(self, xp):
        a = testing.shaped_random((10, 10, self.length), xp)
        kth = 2
        axis = -1
        x = self.partition(a, kth, axis=axis)
        return x[:, :, kth]

    @testing.numpy_cupy_equal()
    def test_partition_none_axis(self, xp):
        if self.external:
            a = testing.shaped_random((2, self.length), xp)
            kth = 2
            axis = None
            x = self.partition(a, kth, axis=axis)
            return x[kth]
        else:
            return None

    def test_partition_invalid_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 2, self.length), xp)
            kth = 2
            axis = 3
            with pytest.raises(AxisError):
                self.partition(a, kth, axis=axis)

    def test_partition_invalid_axis2(self):
        a = testing.shaped_random((2, 2, self.length), cupy)
        with self.assertRaises(AxisError):
            kth = 2
            axis = 3
            return self.partition(a, kth, axis=axis)

    def test_partition_invalid_negative_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 2, self.length), xp)
            kth = 2
            axis = -4
            with pytest.raises(AxisError):
                self.partition(a, kth, axis=axis)

    def test_partition_invalid_negative_axis2(self):
        a = testing.shaped_random((2, 2, self.length), cupy)
        with self.assertRaises(AxisError):
            kth = 2
            axis = -4
            return self.partition(a, kth, axis=axis)


@testing.parameterize(*testing.product({
    'external': [False, True],
}))
class TestArgpartition(unittest.TestCase):

    def argpartition(self, a, kth, axis=-1):
        if self.external:
            xp = cupy.get_array_module(a)
            return xp.argpartition(a, kth, axis=axis)
        else:
            return a.argpartition(kth, axis=axis)

    # Test base cases

    def test_argpartition_zero_dim(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((), xp)
            kth = 2
            with pytest.raises(ValueError):
                self.argpartition(a, kth)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_equal()
    def test_argpartition_one_dim(self, xp, dtype):
        a = testing.shaped_random((10,), xp, dtype, 100)
        kth = 2
        idx = self.argpartition(a, kth)
        assert (a[idx[:kth]] <= a[idx[kth]]).all()
        assert (a[idx[kth]] <= a[idx[kth + 1:]]).all()
        return a[idx[kth]]

    # TODO(leofang): test all dtypes -- this workaround needs to be kept,
    # likely due to #3287? Need investigation.
    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_array_equal()
    def test_argpartition_multi_dim(self, xp, dtype):
        a = testing.shaped_random((3, 3, 10), xp, dtype, 100)
        kth = 2
        idx = self.argpartition(a, kth)
        rows = [[[0]], [[1]], [[2]]]
        cols = [[[0], [1], [2]]]
        assert (a[rows, cols, idx[:, :, :kth]] <
                a[rows, cols, idx[:, :, kth:kth + 1]]).all()
        assert (a[rows, cols, idx[:, :, kth:kth + 1]] <
                a[rows, cols, idx[:, :, kth + 1:]]).all()
        return idx[:, :, kth:kth + 1]

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_array_equal()
    def test_argpartition_multi_dim_kernel(self, xp, dtype):
        # Use a larger scale for shaped_random to avoid duplicated numbers,
        # which may make different indices at kth between NumPy and CuPy. Skip
        # if int8 and uint8 not to overflow.
        if dtype in (xp.int8, xp.uint8):
            pytest.skip()
        a = testing.shaped_random((3, 3, 256), xp, dtype, 10000)
        kth = 20
        idx = self.argpartition(a, kth, axis=-1)

        rows = [[[0]], [[1]], [[2]]]
        cols = [[[0], [1], [2]]]

        assert (a[rows, cols, idx[:, :, :kth]] <=
                a[rows, cols, idx[:, :, kth:kth + 1]]).all()
        assert (a[rows, cols, idx[:, :, kth:kth + 1]] <=
                a[rows, cols, idx[:, :, kth + 1:]]).all()
        return idx[:, :, kth:kth + 1]

    # Test non-contiguous array

    @testing.numpy_cupy_equal()
    def test_argpartition_non_contiguous(self, xp):
        a = testing.shaped_random((10,), xp, 'i', 100)[::2]
        kth = 2
        idx = self.argpartition(a, kth)
        assert (a[idx[:kth]] < a[idx[kth]]).all()
        assert (a[idx[kth]] < a[idx[kth + 1:]]).all()
        return idx[kth]

    # Test kth

    @testing.numpy_cupy_equal()
    def test_argpartition_sequence_kth(self, xp):
        a = testing.shaped_random((10,), xp, scale=100)
        kth = (2, 4)
        idx = self.argpartition(a, kth)
        for _kth in kth:
            assert (a[idx[:_kth]] < a[idx[_kth]]).all()
            assert (a[idx[_kth]] < a[idx[_kth + 1:]]).all()
        return (idx[2], idx[4])

    @testing.numpy_cupy_equal()
    def test_argpartition_negative_kth(self, xp):
        a = testing.shaped_random((10,), xp, scale=100)
        kth = -3
        idx = self.argpartition(a, kth)
        assert (a[idx[:kth]] < a[idx[kth]]).all()
        assert (a[idx[kth]] < a[idx[kth + 1:]]).all()
        return idx[kth]

    def test_argpartition_invalid_kth(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((10,), xp, scale=100)
            kth = 10
            with pytest.raises(ValueError):
                self.argpartition(a, kth)

    def test_argpartition_invalid_negative_kth(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((10,), xp, scale=100)
            kth = -11
            with pytest.raises(ValueError):
                self.argpartition(a, kth)

    # Test axis

    @testing.numpy_cupy_array_equal()
    def test_argpartition_axis(self, xp):
        a = testing.shaped_random((10, 3, 3), xp, scale=100)
        kth = 2
        axis = 0
        idx = self.argpartition(a, kth, axis=axis)
        rows = [[[0], [1], [2]]]
        cols = [[[0, 1, 2]]]
        assert (a[idx[:kth, :, :], rows, cols] <
                a[idx[kth:kth + 1, :, :], rows, cols]).all()
        assert (a[idx[kth:kth + 1, :, :], rows, cols] <
                a[idx[kth + 1:, :, :], rows, cols]).all()
        return idx[kth:kth + 1, :, :]

    @testing.numpy_cupy_array_equal()
    def test_argpartition_negative_axis(self, xp):
        a = testing.shaped_random((3, 3, 10), xp, scale=100)
        kth = 2
        axis = -1
        idx = self.argpartition(a, kth, axis=axis)
        rows = [[[0]], [[1]], [[2]]]
        cols = [[[0], [1], [2]]]
        assert (a[rows, cols, idx[:, :, :kth]] <
                a[rows, cols, idx[:, :, kth:kth + 1]]).all()
        assert (a[rows, cols, idx[:, :, kth:kth + 1]] <
                a[rows, cols, idx[:, :, kth + 1:]]).all()
        return idx[:, :, kth:kth + 1]

    @testing.numpy_cupy_equal()
    def test_argpartition_none_axis(self, xp):
        a = testing.shaped_random((2, 2), xp, scale=100)
        kth = 2
        axis = None
        idx = self.argpartition(a, kth, axis=axis)
        a1 = a.flatten()
        assert (a1[idx[:kth]] < a1[idx[kth]]).all()
        assert (a1[idx[kth]] < a1[idx[kth + 1:]]).all()
        return idx[kth]

    def test_argpartition_invalid_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 2, 2), xp, scale=100)
            kth = 1
            axis = 3
            with pytest.raises(AxisError):
                self.argpartition(a, kth, axis=axis)

    def test_argpartition_invalid_axis2(self):
        a = testing.shaped_random((2, 2, 2), cupy, scale=100)
        kth = 1
        axis = 3
        with self.assertRaises(AxisError):
            self.argpartition(a, kth, axis=axis)

    def test_argpartition_invalid_negative_axis1(self):
        for xp in (numpy, cupy):
            a = testing.shaped_random((2, 2, 2), xp, scale=100)
            kth = 1
            axis = -4
            with pytest.raises(AxisError):
                self.argpartition(a, kth, axis=axis)

    def test_argpartition_invalid_negative_axis2(self):
        a = testing.shaped_random((2, 2, 2), cupy, scale=100)
        kth = 1
        axis = -4
        with self.assertRaises(AxisError):
            self.argpartition(a, kth, axis=axis)
