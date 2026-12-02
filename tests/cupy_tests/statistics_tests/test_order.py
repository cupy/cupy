from __future__ import annotations

import warnings

import numpy
import pytest

import cupy
import cupy._core._accelerator as _acc
from cupy import cuda
from cupy import testing
from cupy._statistics import order as order_module


_all_methods = (
    'inverted_cdf',
    # 'averaged_inverted_cdf',      # TODO(takagi) Not implemented
    # 'closest_observation',        # TODO(takagi) Not implemented
    # 'interpolated_inverted_cdf',  # TODO(takagi) Not implemented
    'hazen',
    'weibull',
    'linear',
    'median_unbiased',
    'normal_unbiased',
    'lower',
    'higher',
    'midpoint',
    'nearest',
)


@pytest.fixture
def _fix_gamma(monkeypatch):
    if numpy.__version__ == "2.4.1":
        # NumPy 2.4.0 had a surprisingly large change, but I (seberg)
        # incorrectly undid the change, making things maybe worse...
        # this fixes that...
        # See also https://github.com/numpy/numpy/pull/30710
        def _get_gamma(virtual_indexes, previous_indexes, method):
            gamma = numpy.asanyarray(virtual_indexes - previous_indexes)
            gamma = method["fix_gamma"](gamma, virtual_indexes)
            return numpy.asanyarray(gamma, dtype=virtual_indexes.dtype)

        monkeypatch.setattr(
            numpy.lib._function_base_impl, "_get_gamma", _get_gamma)

    yield


def for_all_methods(name='method'):
    return pytest.mark.parametrize(name, _all_methods)


def test_percentile_kernel_accepts_large_dimensions():
    indices = cupy.array([0], dtype=cupy.float64)
    a = cupy.broadcast_to(
        cupy.array([1], dtype=cupy.float64), (2**31,))
    out = cupy.empty(1, dtype=cupy.float64)
    order_module._get_percentile_weightnening_kernel()(
        indices, a, a.shape[-1], 1, out)
    assert out[0] == 1


@testing.with_requires('numpy>=1.22.0rc1')
class TestQuantile:

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    def test_percentile_unexpected_method(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_random((4, 2, 3, 2), xp, dtype)
            q = testing.shaped_random((5,), xp, dtype=dtype, scale=100)
            with pytest.raises(ValueError):
                xp.percentile(a, q, axis=-1, method='deadbeef')

    # See gh-4453
    @testing.for_float_dtypes()
    @pytest.mark.thread_unsafe(reason="allocator setting not thread-safe")
    def test_percentile_memory_access(self, dtype):
        # Create an allocator that guarantees array allocated in
        # cupy.percentile call will be followed by a NaN
        original_allocator = cuda.get_allocator()

        def controlled_allocator(size):
            memptr = original_allocator(size)
            base_size = memptr.mem.size
            assert base_size % 512 == 0
            item_size = dtype().itemsize
            shape = (base_size // item_size,)
            x = cupy.ndarray(memptr=memptr, shape=shape, dtype=dtype)
            x.fill(cupy.nan)
            return memptr

        # Check that percentile still returns non-NaN results
        a = testing.shaped_random((5,), cupy, dtype)
        q = cupy.array((0, 100), dtype=dtype)

        cuda.set_allocator(controlled_allocator)
        try:
            percentiles = cupy.percentile(a, q, axis=None,
                                          method='linear')
        finally:
            cuda.set_allocator(original_allocator)

        assert not cupy.any(cupy.isnan(percentiles))

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    def test_quantile_unexpected_method(self, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_random((4, 2, 3, 2), xp, dtype)
            q = testing.shaped_random((5,), xp, dtype=dtype, scale=1)
            with pytest.raises(ValueError):
                xp.quantile(a, q, axis=-1, method='deadbeef')


@pytest.mark.usefixtures("_fix_gamma")
@testing.with_requires('numpy>=2.0')
@for_all_methods()
class TestQuantileMethods:

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_percentile_defaults(self, xp, dtype, method):
        a = testing.shaped_random((2, 3, 8), xp, dtype)
        q = testing.shaped_random((3,), xp, dtype=dtype, scale=100)
        return xp.percentile(a, q, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_percentile_q_list(self, xp, dtype, method):
        a = testing.shaped_arange((1001,), xp, dtype)
        q = [99, 99.9]
        return xp.percentile(a, q, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_percentile_no_axis(self, xp, dtype, method):
        a = testing.shaped_random((10, 2, 4, 8), xp, dtype)
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=100)
        return xp.percentile(a, q, axis=None, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_percentile_neg_axis(self, xp, dtype, method):
        a = testing.shaped_random((4, 3, 10, 2, 8), xp, dtype)
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=100)
        return xp.percentile(a, q, axis=-1, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_percentile_tuple_axis(self, xp, dtype, method):
        a = testing.shaped_random((1, 6, 3, 2), xp, dtype)
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=100)
        return xp.percentile(a, q, axis=(0, 1, 2), method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_percentile_scalar_q(self, xp, dtype, method):
        a = testing.shaped_random((2, 3, 8), xp, dtype)
        q = 13.37
        return xp.percentile(a, q, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-5)
    def test_percentile_keepdims(self, xp, dtype, method):
        a = testing.shaped_random((7, 2, 9, 2), xp, dtype)
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=100)
        return xp.percentile(
            a, q, axis=None, keepdims=True, method=method)

    @testing.for_float_dtypes(no_float16=True)  # NumPy raises error on int8
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_percentile_out(self, xp, dtype, method):
        a = testing.shaped_random((10, 2, 3, 2), xp, dtype)
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=100)
        out = testing.shaped_random((5, 10, 2, 3), xp, dtype)
        return xp.percentile(
            a, q, axis=-1, method=method, out=out)

    @testing.for_float_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_percentile_overwrite(self, xp, dtype, method):
        a = testing.shaped_random((10, 2, 3, 2), xp, dtype)
        ap = a.copy()
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=100)
        res = xp.percentile(ap, q, axis=-1, method=method,
                            overwrite_input=True)

        assert not xp.all(ap == a)
        return res

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    def test_percentile_bad_q(self, dtype, method):
        for xp in (numpy, cupy):
            a = testing.shaped_random((4, 2, 3, 2), xp, dtype)
            q = testing.shaped_random((1, 2, 3), xp, dtype=dtype, scale=100)
            with pytest.raises(ValueError):
                xp.percentile(a, q, axis=-1, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    def test_percentile_out_of_range_q(self, dtype, method):
        for xp in (numpy, cupy):
            a = testing.shaped_random((4, 2, 3, 2), xp, dtype)
            for q in [[-0.1], [100.1]]:
                with pytest.raises(ValueError):
                    xp.percentile(a, q, axis=-1, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_quantile_defaults(self, xp, dtype, method):
        a = testing.shaped_random((2, 3, 8), xp, dtype)
        q = testing.shaped_random((3,), xp, scale=1)
        return xp.quantile(a, q, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_quantile_q_list(self, xp, dtype, method):
        a = testing.shaped_arange((1001,), xp, dtype)
        q = [.99, .999]
        return xp.quantile(a, q, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-5)
    def test_quantile_no_axis(self, xp, dtype, method):
        a = testing.shaped_random((10, 2, 4, 8), xp, dtype)
        q = testing.shaped_random((5,), xp, scale=1)
        return xp.quantile(a, q, axis=None, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_quantile_neg_axis(self, xp, dtype, method):
        a = testing.shaped_random((4, 3, 10, 2, 8), xp, dtype)
        q = testing.shaped_random((5,), xp, scale=1)
        return xp.quantile(a, q, axis=-1, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_quantile_tuple_axis(self, xp, dtype, method):
        a = testing.shaped_random((1, 6, 3, 2), xp, dtype)
        q = testing.shaped_random((5,), xp, scale=1)
        return xp.quantile(a, q, axis=(0, 1, 2), method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_quantile_scalar_q(self, xp, dtype, method):
        a = testing.shaped_random((2, 3, 8), xp, dtype)
        q = .1337
        return xp.quantile(a, q, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-5)
    def test_quantile_keepdims(self, xp, dtype, method):
        a = testing.shaped_random((7, 2, 9, 2), xp, dtype)
        q = testing.shaped_random((5,), xp, scale=1)
        return xp.quantile(
            a, q, axis=None, keepdims=True, method=method)

    @pytest.mark.parametrize('order', ['C', 'F'])
    @testing.for_float_dtypes(no_float16=True)  # NumPy raises error on int8
    @testing.numpy_cupy_allclose(rtol=1e-6, contiguous_check=False)
    def test_quantile_out(self, xp, dtype, method, order):
        a = testing.shaped_random((10, 2, 3, 2), xp, dtype)
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=1)
        out = xp.empty((5, 10, 2, 3), dtype=dtype, order=order)
        result = xp.quantile(
            a, q, axis=-1, method=method, out=out)
        return result, out

    @testing.for_float_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_quantile_overwrite(self, xp, dtype, method):
        a = testing.shaped_random((10, 2, 3, 2), xp, dtype)
        ap = a.copy()
        q = testing.shaped_random((5,), xp, dtype=dtype, scale=1)

        res = xp.quantile(a, q, axis=-1, method=method, overwrite_input=True)

        assert not xp.all(ap == a)
        return res

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    def test_quantile_bad_q(self, dtype, method):
        for xp in (numpy, cupy):
            a = testing.shaped_random((4, 2, 3, 2), xp, dtype)
            q = testing.shaped_random((1, 2, 3), xp, dtype=dtype, scale=1)
            with pytest.raises(ValueError):
                xp.quantile(a, q, axis=-1, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    def test_quantile_out_of_range_q(self, dtype, method):
        for xp in (numpy, cupy):
            a = testing.shaped_random((4, 2, 3, 2), xp, dtype)
            for q in [[-0.1], [1.1]]:
                with pytest.raises(ValueError):
                    xp.quantile(a, q, axis=-1, method=method)

    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_quantile_axis_and_keepdims(self, xp, dtype, method):
        a = testing.shaped_random((1, 6, 3, 2), xp, dtype)
        q = testing.shaped_random((5,), xp, scale=1)
        return xp.quantile(a, q, axis=0, keepdims=True, method=method)

    @pytest.mark.parametrize('shape, axis', [
        ((1, 10), 1), ((10, 1), 0), ((1, 1, 10), -1), ((1, 10, 1), 1),
    ])
    @testing.for_all_dtypes(no_float16=True, no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_quantile_singleton_dimensions(
            self, xp, dtype, method, shape, axis):
        # See gh-9508
        # Every dimension that is not reduced has length 1
        a = testing.shaped_random(shape, xp, dtype)
        q = testing.shaped_random((5,), xp, scale=1)
        return xp.quantile(a, q, axis=axis, method=method)

    @testing.for_float_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose()
    def test_quantile_nan_in_next_slice(self, xp, dtype, method):
        a = xp.array([[1., 2.], [xp.nan, xp.nan]], dtype=dtype)
        return xp.quantile(a, 1., axis=1, method=method)

    @pytest.mark.parametrize("func,q",
                             [('percentile', 50), ('quantile', 0.5)])
    @pytest.mark.parametrize("shape,axis", [
        ((0, ), None),
        ((0, 1), 0),
        ((0, 1), -2),
        ((1, 0), 1),
        ((1, 0), -1),
        ((1, 1, 0), (1, 2)),
        ((1, 1, 0), (-1, -2)),
    ])
    def test_axes_empty_raises_error(self, func, q, shape, axis, method):
        a = cupy.empty(shape)
        fn = getattr(cupy, func)
        with pytest.raises(ValueError):
            fn(a, q, axis=axis, method=method)

    @pytest.mark.parametrize('func,q',
                             [('percentile', 50), ('quantile', 0.5)])
    @pytest.mark.parametrize("shape,axis", [
        ((0, 1), 1),
        ((1, 0), 0),
        ((1, 1, 0), (0, 1)),
    ])
    def test_cupy_axes_empty_raises_no_error(
            self, func, q, shape, axis, method):
        a = cupy.empty(shape)
        fn = getattr(cupy, func)
        assert fn(a, q, axis=axis, method=method).size == 0

    @pytest.mark.parametrize('func,q',
                             [('percentile', 50), ('quantile', 0.5)])
    def test_axes_none_empty_raises_error(self, func, q, method):
        a = cupy.empty((0,))
        fn = getattr(cupy, func)
        with pytest.raises(ValueError):
            fn(a, q, axis=None, method=method)


class TestOrder:

    @testing.for_all_dtypes(no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_nanmax_all(self, xp, dtype):
        a = testing.shaped_random((2, 3), xp, dtype)
        return xp.nanmax(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmax_axis_large(self, xp, dtype):
        a = testing.shaped_random((3, 1000), xp, dtype)
        return xp.nanmax(a, axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmax_axis0(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.nanmax(a, axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmax_axis1(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.nanmax(a, axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmax_axis2(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.nanmax(a, axis=2)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmax_nan(self, xp, dtype):
        a = xp.array([float('nan'), 1, -1], dtype)
        with warnings.catch_warnings():
            return xp.nanmax(a)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmax_all_nan(self, xp, dtype):
        a = xp.array([float('nan'), float('nan')], dtype)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            m = xp.nanmax(a)
        assert len(w) == 1
        assert w[0].category is RuntimeWarning
        return m

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmin_all(self, xp, dtype):
        a = testing.shaped_random((2, 3), xp, dtype)
        return xp.nanmin(a)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmin_axis_large(self, xp, dtype):
        a = testing.shaped_random((3, 1000), xp, dtype)
        return xp.nanmin(a, axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmin_axis0(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.nanmin(a, axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmin_axis1(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.nanmin(a, axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmin_axis2(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.nanmin(a, axis=2)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmin_nan(self, xp, dtype):
        a = xp.array([float('nan'), 1, -1], dtype)
        with warnings.catch_warnings():
            return xp.nanmin(a)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nanmin_all_nan(self, xp, dtype):
        a = xp.array([float('nan'), float('nan')], dtype)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            m = xp.nanmin(a)
        assert len(w) == 1
        assert w[0].category is RuntimeWarning
        return m

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ptp_all(self, xp, dtype):
        a = testing.shaped_random((2, 3), xp, dtype)
        return xp.ptp(a)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ptp_axis_large(self, xp, dtype):
        a = testing.shaped_random((3, 1000), xp, dtype)
        return xp.ptp(a, axis=0)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ptp_axis0(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.ptp(a, axis=0)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ptp_axis1(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.ptp(a, axis=1)

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ptp_axis2(self, xp, dtype):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return xp.ptp(a, axis=2)

    @pytest.mark.parametrize("has_out", [False, True])
    @pytest.mark.parametrize(
        "axis,out_shape",
        [(None, ()), (0, (3, 4)), (1, (2, 4)), (2, (2, 3)), ((1, 2), (2,))])
    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_ptp_out(self, xp, dtype, axis, out_shape, has_out):
        # See gh-9032
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        if not has_out:
            return xp.ptp(a, axis=axis)
        out = xp.zeros(out_shape, dtype=dtype)
        ret = xp.ptp(a, axis=axis, out=out)
        assert ret is out
        return out

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_ptp_nan(self, xp, dtype):
        if _acc.ACCELERATOR_CUTENSOR in _acc.get_routine_accelerators():
            pytest.skip()
        a = xp.array([float('nan'), 1, -1], dtype)
        return xp.ptp(a)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_ptp_all_nan(self, xp, dtype):
        if _acc.ACCELERATOR_CUTENSOR in _acc.get_routine_accelerators():
            pytest.skip()
        a = xp.array([float('nan'), float('nan')], dtype)
        return xp.ptp(a)

    @pytest.mark.parametrize('keepdims', [False, True])
    @pytest.mark.parametrize('axis', [None, 0, 1, 2, -1, (0, 2)])
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_minmax(self, xp, dtype, axis, keepdims):
        a = testing.shaped_random((2, 3, 4), xp, dtype)
        return _minmax(xp, a, axis=axis, keepdims=keepdims)

    @pytest.mark.parametrize('axis', [0, 1])
    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_minmax_axis_large(self, xp, dtype, axis):
        a = testing.shaped_random((300, 1000), xp, dtype)
        return _minmax(xp, a, axis=axis)

    @pytest.mark.parametrize('pos', [0, 7, 999])
    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_minmax_nan(self, xp, dtype, pos):
        a = testing.shaped_random((4, 1000), xp, dtype)
        a[::2, pos] = xp.nan
        return _minmax(xp, a, axis=1)

    @pytest.mark.parametrize('axis', [None, 1])
    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_minmax_out(self, xp, dtype, axis):
        a = testing.shaped_random((2, 3), xp, dtype)
        shape = () if axis is None else (2,)
        out = (xp.empty(shape, dtype), xp.empty(shape, dtype))
        ret = _minmax(xp, a, axis=axis, out=out)
        assert ret[0] is out[0] and ret[1] is out[1]
        return ret

    @pytest.mark.parametrize('n', [1, 3])
    def test_minmax_out_invalid(self, n):
        a = cupy.ones((2, 3))
        with pytest.raises(TypeError):
            cupy.minmax(a, axis=1, out=[cupy.empty(2)] * 2)
        with pytest.raises(TypeError):
            cupy.minmax(a, axis=1, out=(cupy.empty(2),) * n)

    @testing.numpy_cupy_allclose()
    def test_minmax_out_cast(self, xp):
        a = testing.shaped_random((2, 3), xp, 'f')
        out = (xp.empty(2, 'd'), xp.empty(2, 'd'))
        ret = _minmax(xp, a, axis=1, out=out)
        assert ret[0] is out[0] and ret[1] is out[1]
        return ret

    @pytest.mark.parametrize('pos', [0, 999])
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose()
    def test_minmax_nan_complex(self, xp, dtype, pos):
        a = testing.shaped_random((4, 1000), xp, dtype)
        a[0::2, pos] = complex(float('nan'), 0)
        a[1::2, pos] = complex(0, float('nan'))
        return _minmax(xp, a, axis=1)

    @pytest.mark.thread_unsafe(reason="Mutates the accelerators.")
    @pytest.mark.parametrize('shape, axis', [
        ((300, 1000), 1),
        ((300, 1000), (0, 1)),
    ])
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_minmax_cub(self, xp, dtype, shape, axis):
        a = testing.shaped_random(shape, xp, dtype)
        old = _acc.get_reduction_accelerators()
        _acc.set_reduction_accelerators(['cub'])
        try:
            return _minmax(xp, a, axis=axis)
        finally:
            _acc.set_reduction_accelerators(old)

    @testing.numpy_cupy_allclose()
    def test_minmax_zero_size_kept_axis(self, xp):
        return _minmax(xp, xp.empty((0, 3)), axis=1)

    def test_minmax_zero_size(self):
        for xp in (numpy, cupy):
            with pytest.raises(ValueError):
                _minmax(xp, xp.empty((3, 0)), axis=1)


def _minmax(xp, a, **kwargs):
    # numpy.minmax is too new for most supported NumPy versions.
    if xp is cupy:
        return cupy.minmax(a, **kwargs)
    out = kwargs.pop('out', (None, None))
    return (numpy.amin(a, out=out[0], **kwargs),
            numpy.amax(a, out=out[1], **kwargs))


# See gh-4607
# "Magic" values used in this test were empirically found to result in
# non-monotonicity for less accurate linear interpolation formulas
@testing.parameterize(*testing.product({
    'magic_value': (-29, -53, -207, -16373, -99999,)
}))
class TestPercentileMonotonic:

    @testing.with_requires('numpy>=1.22.0rc1')
    @testing.for_float_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose()
    def test_percentile_monotonic(self, dtype, xp):
        a = testing.shaped_random((5,), xp, dtype)

        a[0] = self.magic_value
        a[1] = self.magic_value
        q = xp.linspace(0, 100, 21)
        percentiles = xp.percentile(a, q, method='linear')

        # Assert that percentile output increases monotonically
        assert xp.all(xp.diff(percentiles) >= 0)

        return percentiles
