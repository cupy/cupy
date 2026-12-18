from __future__ import annotations

import sys
import unittest
import warnings

import numpy
import pytest

import cupy
from cupy import testing
from cupy._core import _accelerator
from cupy._statistics import histogram as histogram_module


# Note that numpy.bincount does not support uint64 on 64-bit environment
# as it casts an input array to intp.
# And it does not support uint32, int64 and uint64 on 32-bit environment.
_all_types = (
    numpy.float16, numpy.float32, numpy.float64,
    numpy.int8, numpy.int16, numpy.int32,
    numpy.uint8, numpy.uint16,
    numpy.bool_)
_signed_types = (
    numpy.int8, numpy.int16, numpy.int32,
    numpy.bool_)

if sys.maxsize > 2 ** 32:
    _all_types = _all_types + (numpy.int64, numpy.uint32)
    _signed_types = _signed_types + (numpy.int64,)


def for_all_dtypes_bincount(name='dtype'):
    return testing.for_dtypes(_all_types, name=name)


def for_signed_dtypes_bincount(name='dtype'):
    return testing.for_dtypes(_signed_types, name=name)


def for_all_dtypes_combination_bincount(names):
    return testing.for_dtypes_combination(_all_types, names=names)


class TestHistogram(unittest.TestCase):

    # Number of bins that makes the searched index exceed 2**31.
    _n_bins = 2**31 + 1

    def _large_bins_and_counters(self, dtype):
        # Equal bins send the binary search to the last one, `n_bins - 2`,
        # without needing the gigabytes a monotonic `bins` would take. `y`
        # only has to be indexable that far, and cycling it over three
        # counters keeps it free while still recording which bin was picked.
        bins = cupy.broadcast_to(
            cupy.array([0], dtype=cupy.float32), (self._n_bins,))
        counters = cupy.zeros(3, dtype=dtype)
        y = cupy.lib.stride_tricks.as_strided(
            counters, shape=(self._n_bins // counters.size + 1,
                             counters.size),
            strides=(0, counters.itemsize))
        return bins, counters, y

    def test_kernel_accepts_large_number_of_bins(self):
        x = cupy.zeros(1, dtype=cupy.float32)
        bins, counters, y = self._large_bins_and_counters(cupy.int64)
        histogram_module._histogram_kernel(x, bins, bins.size, y)
        # (2**31 - 1) % 3 == 1
        testing.assert_array_equal(counters, [0, 1, 0])

    def test_weighted_kernel_accepts_large_number_of_bins(self):
        x = cupy.zeros(1, dtype=cupy.float32)
        weights = cupy.full(1, 2, dtype=cupy.float32)
        bins, counters, y = self._large_bins_and_counters(cupy.float32)
        histogram_module._weighted_histogram_kernel(
            x, bins, bins.size, weights, y)
        testing.assert_array_equal(counters, [0, 2, 0])

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(atol=1e-7)
    def test_histogram(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        y, bin_edges = xp.histogram(x)
        return y, bin_edges

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(atol={numpy.float16: 1.5e-4, 'default': 1e-7})
    def test_histogram_same_value(self, xp, dtype):
        x = xp.zeros(10, dtype)
        y, bin_edges = xp.histogram(x, 3)
        return y, bin_edges

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(atol=2e-7)
    def test_histogram_density(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        y, bin_edges = xp.histogram(x, density=True)
        # check normalization
        area = xp.sum(y * xp.diff(bin_edges))
        testing.assert_allclose(area, 1)
        return y, bin_edges

    @testing.for_float_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_histogram_range_lower_outliers(self, xp, dtype):
        # Check that lower outliers are not tallied
        a = xp.arange(10, dtype=dtype) + .5
        h, b = xp.histogram(a, range=[0, 9])
        assert int(h.sum()) == 9
        return h, b

    @testing.for_float_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_histogram_range_upper_outliers(self, xp, dtype):
        # Check that upper outliers are not tallied
        a = xp.arange(10, dtype=dtype) + .5
        h, b = xp.histogram(a, range=[1, 10])
        assert int(h.sum()) == 9
        return h, b

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_histogram_range_with_density(self, xp, dtype):
        a = xp.arange(10, dtype=dtype) + .5
        h, b = xp.histogram(a, range=[1, 9], density=True)
        # check normalization
        testing.assert_allclose(float((h * xp.diff(b)).sum()), 1)
        return h

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_histogram_range_with_weights_and_density(self, xp, dtype):
        a = xp.arange(10, dtype=dtype) + .5
        w = xp.arange(10, dtype=dtype) + .5
        h, b = xp.histogram(a, range=[1, 9], weights=w, density=True)
        testing.assert_allclose(float((h * xp.diff(b)).sum()), 1)
        return h

    def test_histogram_invalid_range(self):
        for xp in (numpy, cupy):
            with pytest.raises(ValueError):
                # range must be None or have two elements
                xp.histogram(xp.arange(10), range=[1, 9, 15])

    def test_histogram_invalid_range2(self):
        for xp in (numpy, cupy):
            with pytest.raises(TypeError):
                xp.histogram(xp.arange(10), range=10)

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    def test_histogram_weights_mismatch(self, dtype):
        for xp in (numpy, cupy):
            a = xp.arange(10, dtype=dtype) + .5
            w = xp.arange(11, dtype=dtype) + .5
            with pytest.raises(ValueError):
                xp.histogram(a, range=[1, 9], weights=w, density=True)

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_histogram_int_weights_dtype(self, xp, dtype):
        # Check the type of the returned histogram
        a = xp.arange(10, dtype=dtype)
        h, b = xp.histogram(a, weights=xp.ones(10, int))
        assert xp.issubdtype(h.dtype, xp.integer)
        return h

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose()
    def test_histogram_float_weights_dtype(self, xp, dtype):
        # Check the type of the returned histogram
        a = xp.arange(10, dtype=dtype)
        h, b = xp.histogram(a, weights=xp.ones(10, float))
        assert xp.issubdtype(h.dtype, xp.floating)
        return h

    def test_histogram_weights_basic(self):
        v = cupy.random.rand(100)
        w = cupy.ones(100) * 5
        a, b = cupy.histogram(v)
        na, nb = cupy.histogram(v, density=True)
        wa, wb = cupy.histogram(v, weights=w)
        nwa, nwb = cupy.histogram(v, weights=w, density=True)
        testing.assert_array_almost_equal(a * 5, wa)
        testing.assert_array_almost_equal(na, nwa)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_histogram_float_weights(self, xp, dtype):
        # Check weights are properly applied.
        v = xp.linspace(0, 10, 10, dtype=dtype)
        w = xp.concatenate((xp.zeros(5, dtype=dtype), xp.ones(5, dtype=dtype)))
        wa, wb = xp.histogram(v, bins=xp.arange(11), weights=w)
        testing.assert_array_almost_equal(wa, w)
        return wb

    @testing.for_int_dtypes(no_bool=True)
    @testing.numpy_cupy_array_equal(type_check=False)
    def test_histogram_int_weights(self, xp, dtype):
        # Check with integer weights
        v = xp.asarray([1, 2, 2, 4], dtype=dtype)
        w = xp.asarray([4, 3, 2, 1], dtype=dtype)
        wa, wb = xp.histogram(v, bins=4, weights=w)
        testing.assert_array_equal(wa, [4, 5, 0, 1])
        return wa, wb

    @testing.for_int_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose()
    def test_histogram_int_weights_normalized(self, xp, dtype):
        v = xp.asarray([1, 2, 2, 4], dtype=dtype)
        w = xp.asarray([4, 3, 2, 1], dtype=dtype)
        wa, wb = xp.histogram(v, bins=4, weights=w, density=True)
        testing.assert_array_almost_equal(
            wa, xp.asarray([4, 5, 0, 1]) / 10. / 3. * 4)
        return wb

    @testing.for_int_dtypes(no_bool=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_int_weights_nonuniform_bins(self, xp, dtype):
        # Check weights with non-uniform bin widths
        a, b = xp.histogram(
            xp.arange(9, dtype=dtype),
            xp.asarray([0, 1, 3, 6, 10], dtype=dtype),
            weights=xp.asarray([2, 1, 1, 1, 1, 1, 1, 1, 1], dtype=dtype),
            density=True)
        testing.assert_array_almost_equal(a, [.2, .1, .1, .075])
        return a, b

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_array_equal(type_check=False)
    def test_histogram_complex_weights(self, xp, dtype):
        values = xp.asarray([1.3, 2.5, 2.3])
        weights = xp.asarray([1, -1, 2]) + 1j * xp.asarray([2, 1, 2])
        weights = weights.astype(dtype)
        a, b = xp.histogram(
            values, bins=2, weights=weights)
        return a, b

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_array_equal(type_check=False)
    def test_histogram_complex_weights_uneven_bins(self, xp, dtype):
        values = xp.asarray([1.3, 2.5, 2.3])
        weights = xp.asarray([1, -1, 2]) + 1j * xp.asarray([2, 1, 2])
        weights = weights.astype(dtype)
        a, b = xp.histogram(
            values, bins=xp.asarray([0, 2, 3]), weights=weights)
        return a, b

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_empty(self, xp, dtype):
        x = xp.array([], dtype)
        y, bin_edges = xp.histogram(x)
        return y, bin_edges

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_int_bins(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        y, bin_edges = xp.histogram(x, 4)
        return y, bin_edges

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_array_bins(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        bins = testing.shaped_arange((3,), xp, dtype)
        y, bin_edges = xp.histogram(x, bins)
        return y, bin_edges

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_numpy_bins(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        bins = testing.shaped_arange((3,), numpy, dtype)
        y, bin_edges = xp.histogram(x, bins)
        return y, bin_edges

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_list_bins(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        bins = list(testing.shaped_arange((3,), numpy, dtype))
        y, bin_edges = xp.histogram(x, bins)
        return y, bin_edges

    # numpy 1.13.1 does not check this error correctly with unsigned int.
    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    def test_histogram_bins_not_ordered(self, dtype):
        for xp in (numpy, cupy):
            x = testing.shaped_arange((10,), xp, dtype)
            bins = xp.array([1, 3, 2], dtype)
            with pytest.raises(ValueError):
                xp.histogram(x, bins)

    @for_all_dtypes_bincount()
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount(self, xp, dtype):
        x = testing.shaped_arange((3,), xp, dtype)
        return xp.bincount(x)

    @for_all_dtypes_bincount()
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount_duplicated_value(self, xp, dtype):
        x = xp.array([1, 2, 2, 1, 2, 4], dtype)
        return xp.bincount(x)

    @for_all_dtypes_combination_bincount(names=['x_type', 'w_type'])
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount_with_weight(self, xp, x_type, w_type):
        x = testing.shaped_arange((3,), xp, x_type)
        w = testing.shaped_arange((3,), xp, w_type)
        return xp.bincount(x, weights=w)

    @for_all_dtypes_bincount()
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount_with_minlength(self, xp, dtype):
        x = testing.shaped_arange((3,), xp, dtype)
        return xp.bincount(x, minlength=5)

    @for_all_dtypes_combination_bincount(names=['x_type', 'w_type'])
    def test_bincount_invalid_weight_length(self, x_type, w_type):
        for xp in (numpy, cupy):
            x = testing.shaped_arange((1,), xp, x_type)
            w = testing.shaped_arange((2,), xp, w_type)
            # TODO(imanishi): Split this test into a test for ValueError and
            # a test for TypeError.
            with pytest.raises((ValueError, TypeError)):
                xp.bincount(x, weights=w)

    @for_signed_dtypes_bincount()
    def test_bincount_negative(self, dtype):
        for xp in (numpy, cupy):
            x = testing.shaped_arange((3,), xp, dtype) - 2
            with pytest.raises(ValueError):
                xp.bincount(x)

    @for_all_dtypes_bincount()
    def test_bincount_too_deep(self, dtype):
        for xp in (numpy, cupy):
            x = xp.array([[1]], dtype)
            with pytest.raises(ValueError):
                xp.bincount(x)

    @for_all_dtypes_bincount()
    def test_bincount_too_small(self, dtype):
        for xp in (numpy, cupy):
            x = xp.zeros((), dtype)
            with pytest.raises(ValueError):
                xp.bincount(x)

    @for_all_dtypes_bincount()
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount_zero(self, xp, dtype):
        x = testing.shaped_arange((3,), xp, dtype)
        return xp.bincount(x, minlength=0)

    @for_all_dtypes_bincount()
    def test_bincount_too_small_minlength(self, dtype):
        for xp in (numpy, cupy):
            x = testing.shaped_arange((3,), xp, dtype)
            # TODO(imanishi): Split this test into a test for ValueError and
            # a test for TypeError.
            with pytest.raises((ValueError, TypeError)):
                xp.bincount(x, minlength=-1)

    @for_all_dtypes_bincount()
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount_empty(self, xp, dtype):
        x = xp.array([], dtype)
        return xp.bincount(x)

    @for_all_dtypes_bincount()
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount_empty_with_minlength(self, xp, dtype):
        x = xp.array([], dtype)
        return xp.bincount(x, minlength=2)

    @for_all_dtypes_combination_bincount(names=['x_type', 'w_type'])
    @testing.numpy_cupy_allclose(accept_error=TypeError)
    def test_bincount_empty_with_weight(self, xp, x_type, w_type):
        x = xp.array([], x_type)
        w = xp.array([], w_type)
        return xp.bincount(x, weights=w, minlength=2)


# Every estimator NumPy accepts for the ``bins`` string argument.
_bin_estimators = (
    'auto', 'doane', 'fd', 'rice', 'scott', 'sqrt', 'sturges', 'stone')


class TestHistogramBinEdges(unittest.TestCase):

    def _check(self, x, **kwargs):
        """Compare ``cupy.histogram_bin_edges`` against NumPy's."""
        edges = cupy.histogram_bin_edges(x, **kwargs)
        expected = numpy.histogram_bin_edges(cupy.asnumpy(x), **kwargs)
        assert isinstance(edges, cupy.ndarray)
        testing.assert_allclose(edges, expected, rtol=1e-7, atol=1e-12)
        return edges

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(atol=1e-7)
    def test_bin_edges_all_dtypes(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        return xp.histogram_bin_edges(x)

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(atol=1e-7)
    def test_bin_edges_int_bins_all_dtypes(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)
        return xp.histogram_bin_edges(x, bins=4)

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    def test_bin_edges_string_bins_all_dtypes(self, dtype):
        x = testing.shaped_arange((10,), cupy, dtype)
        for estimator in _bin_estimators:
            # 'stone' warns about a possibly suboptimal bin count, exactly as
            # NumPy does, so silence it on both sides.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                edges = cupy.histogram_bin_edges(x, estimator)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                expected = numpy.histogram_bin_edges(cupy.asnumpy(x),
                                                     estimator)
            testing.assert_allclose(edges, expected, rtol=1e-7, atol=1e-12)

    def test_bin_edges_float16(self):
        x = cupy.arange(10, dtype=cupy.float16)
        testing.assert_allclose(
            cupy.histogram_bin_edges(x, bins=4),
            numpy.histogram_bin_edges(cupy.asnumpy(x), bins=4),
            rtol=1e-3, atol=1e-3)

    def test_bin_edges_matches_histogram(self):
        x = cupy.asarray([0., 0., 0., 1., 2., 3., 3., 4., 5.])
        for bins in [10, 4, [1, 2], numpy.array([0.5, 2.5, 4.5])]:
            for rng in [None, (0, 1), (-0.5, 5)]:
                _, edges = cupy.histogram(x, bins=bins, range=rng)
                testing.assert_array_equal(
                    edges, cupy.histogram_bin_edges(x, bins=bins, range=rng))

    def test_bin_edges_int_bins(self):
        x = cupy.asarray([1., 2., 3., 4.])
        testing.assert_array_equal(
            cupy.histogram_bin_edges(x, bins=2), [1, 2.5, 4])

    def test_bin_edges_array_bins_passthrough(self):
        x = cupy.asarray([1., 2., 3., 4.])
        for bins in [[1, 2], (1.5, 3.5), numpy.array([1., 2.]),
                     cupy.array([1., 2.])]:
            # NumPy and CuPy must pass pre-computed bins through unmodified.
            # NumPy's ``__array_function__`` dispatch hands a CuPy ``bins``
            # array back to CuPy, so compare against plain Python bins.
            expected = numpy.histogram_bin_edges(
                cupy.asnumpy(x), numpy.asarray(cupy.asnumpy(bins)))
            testing.assert_array_equal(
                cupy.histogram_bin_edges(x, bins),
                numpy.asarray(expected))

    def test_bin_estimators(self):
        x = cupy.asarray([0., 0., 0., 1., 2., 3., 3., 4., 5.])
        for estimator in _bin_estimators:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                edges = cupy.histogram_bin_edges(x, estimator)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                expected = numpy.histogram_bin_edges(
                    cupy.asnumpy(x), estimator)
            testing.assert_allclose(edges, expected, rtol=1e-7, atol=1e-12)

    def test_bin_edges_range_wider_than_data(self):
        x = cupy.asarray([0., 0., 0., 1., 2., 3., 3., 4., 5.])
        self._check(x, bins=30, range=(-0.5, 5))

    def test_bin_edges_range_narrower_than_data(self):
        x = cupy.asarray([0., 0., 0., 1., 2., 3., 3., 4., 5.])
        for rng in [(0, 1), (1, 2), (0.5, 4.5)]:
            for bins in [4, 'auto', 'fd', 'sturges']:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    self._check(x, bins=bins, range=rng)

    def test_bin_edges_range_excludes_everything(self):
        x = cupy.asarray([0., 0., 0., 1., 2., 3., 3., 4., 5.])
        # every value falls outside ``range``; only the outer edges matter
        for bins in ['auto', 'fd', 'sturges', 'sqrt']:
            self._check(x, bins=bins, range=(100, 200))

    def test_bin_edges_empty(self):
        x = cupy.asarray([], dtype=cupy.float64)
        for bins in [10, 4, 'auto', 'fd', 'sturges', 'sqrt']:
            testing.assert_array_equal(
                cupy.histogram_bin_edges(x, bins),
                numpy.histogram_bin_edges(cupy.asnumpy(x), bins))

    def test_bin_edges_empty_with_range(self):
        x = cupy.asarray([], dtype=cupy.float64)
        self._check(x, bins='auto', range=(3, 7))
        self._check(x, bins=5, range=(3, 7))

    def test_bin_edges_single_element(self):
        x = cupy.asarray([2.5])
        for bins in [10, 4, 'auto', 'fd', 'sturges', 'sqrt']:
            self._check(x, bins=bins)

    def test_bin_edges_constant_input(self):
        # zero-range edge case: NumPy expands the range by +/- 0.5
        x = cupy.full(10, 3.0)
        for bins in [10, 4, 'auto', 'fd', 'sturges', 'sqrt']:
            self._check(x, bins=bins)

    def test_bin_edges_all_nan(self):
        x = cupy.full(10, numpy.nan)
        for xp in (numpy, cupy):
            with pytest.raises(ValueError, match='not finite'):
                xp.histogram_bin_edges(x)

    def test_bin_edges_integer_min_width(self):
        # bin width for integer data is at least 1 (upstream gh-10322 rule)
        x = cupy.tile(cupy.arange(9), 1000)
        for bins in _bin_estimators:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                edges = cupy.histogram_bin_edges(x, bins)
            testing.assert_array_equal(edges, numpy.arange(9))

    def test_bin_edges_integer_non_auto(self):
        # the bin-width >= 1 requirement only applies to automatic binning
        x = cupy.tile(cupy.arange(9), 1000)
        testing.assert_array_equal(
            cupy.histogram_bin_edges(x, 16), numpy.arange(17) / 2)
        testing.assert_array_equal(
            cupy.histogram_bin_edges(x, [0.1, 0.2]), [0.1, 0.2])

    def test_bin_edges_limited_variance(self):
        # IQR is 0 but the variance is not: check the estimators stay sane
        x = cupy.ones(1000)
        x[:3] = 0
        x[-4:] = 100

        edges_auto = cupy.histogram_bin_edges(x, 'auto')
        testing.assert_allclose(edges_auto[0], 0)
        testing.assert_allclose(edges_auto[-1], 100.)
        assert len(edges_auto) < 100

        testing.assert_array_equal(
            cupy.histogram_bin_edges(x, 'fd'), numpy.array([0, 100]))
        testing.assert_allclose(
            cupy.histogram_bin_edges(x, 'sturges'),
            numpy.linspace(0, 100, 12), rtol=1e-7, atol=1e-12)

    def test_bin_edges_negative_values(self):
        x = cupy.asarray([-5., -1., 0., 1., 7.])
        for bins in [10, 4, 'auto', 'fd', 'sturges', 'sqrt']:
            self._check(x, bins=bins)

    def test_bin_edges_values_outside_range(self):
        x = cupy.asarray([-100., 0., 1., 2., 100.])
        self._check(x, bins=8, range=(0, 2))
        for bins in ['auto', 'fd', 'sturges']:
            self._check(x, bins=bins, range=(0, 2))

    def test_bin_edges_signed_int_overflow(self):
        # the peak-to-peak value of int16 data must not overflow
        x = cupy.asarray([-30000, -1, 0, 1, 30000], dtype=cupy.int16)
        for bins in [4, 'auto', 'fd', 'sturges', 'sqrt']:
            self._check(x, bins=bins)

    def test_bin_edges_weights_unused(self):
        x = cupy.asarray([0., 1., 2., 3.])
        weights = cupy.asarray([0., 0., 0., 5.])
        testing.assert_array_equal(
            cupy.histogram_bin_edges(x, weights=weights),
            cupy.histogram_bin_edges(x))
        testing.assert_array_equal(
            cupy.histogram_bin_edges(x, bins=3, weights=weights),
            cupy.histogram_bin_edges(x, bins=3))

    def test_bin_edges_weights_shape_mismatch(self):
        x = cupy.asarray([0., 1., 2., 3.])
        weights = cupy.asarray([1., 1.])
        with pytest.raises(ValueError):
            cupy.histogram_bin_edges(x, weights=weights)

    def test_bin_edges_weighted_estimator_raises(self):
        x = cupy.asarray([0., 1., 2., 3.])
        weights = cupy.ones(4)
        for estimator in _bin_estimators:
            with pytest.raises(TypeError):
                cupy.histogram_bin_edges(x, estimator, weights=weights)

    def test_bin_edges_invalid_estimator(self):
        x = cupy.asarray([0., 1., 2., 3.])
        with pytest.raises(ValueError, match='not a valid estimator'):
            cupy.histogram_bin_edges(x, 'bogus')

    def test_bin_edges_non_monotonic_bins(self):
        x = cupy.asarray([0., 1., 2., 3.])
        with pytest.raises(ValueError, match='monotonically'):
            cupy.histogram_bin_edges(x, cupy.asarray([1., 3., 2.]))

    def test_bin_edges_too_many_bins(self):
        x = cupy.asarray([1, 1 + 2e-16] * 10)
        with pytest.raises(ValueError, match='Too many bins for data range'):
            cupy.histogram_bin_edges(x, bins=10)

    def test_bin_edges_complex_not_supported(self):
        x = cupy.asarray([1 + 2j, 3 + 4j])
        with pytest.raises(NotImplementedError):
            cupy.histogram_bin_edges(x)

    def test_bin_edges_negative_int_range_with_estimator(self):
        # regression: the shared unsigned-subtraction helper must handle
        # negative Python ints passed through ``range`` (upstream NEP 50 guard)
        x = cupy.arange(10.0)
        for bins in _bin_estimators:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                self._check(x, bins=bins, range=(-2, 4))
                y, edges = cupy.histogram(x, bins, range=(-2, 4))
            testing.assert_array_equal(edges, cupy.histogram_bin_edges(
                x, bins, range=(-2, 4)))
            testing.assert_array_equal(
                y, numpy.histogram(cupy.asnumpy(x), bins, range=(-2, 4))[0])

    def test_bin_edges_negative_int_range_signed_data(self):
        # same, with signed integer data so ``result_type`` is an int type
        x = cupy.arange(-5, 5)
        for bins in _bin_estimators:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                self._check(x, bins=bins, range=(-8, 8))

    def test_bin_edges_2d_bins_array_raises(self):
        # NumPy rejects multi-dimensional ``bins`` arrays
        xn = numpy.asarray([0., 1., 2., 3.])
        xc = cupy.asarray(xn)
        with pytest.raises(ValueError, match='must be 1d'):
            numpy.histogram_bin_edges(xn, numpy.asarray([[1., 2.], [3., 4.]]))
        with pytest.raises(ValueError, match='must be 1d'):
            cupy.histogram_bin_edges(xc, cupy.asarray([[1., 2.], [3., 4.]]))

    def test_histogram_2d_bins_array_raises(self):
        xn = numpy.asarray([0., 1., 2., 3.])
        xc = cupy.asarray(xn)
        with pytest.raises(ValueError, match='must be 1d'):
            numpy.histogram(xn, numpy.asarray([[1., 2.], [3., 4.]]))
        with pytest.raises(ValueError, match='must be 1d'):
            cupy.histogram(xc, cupy.asarray([[1., 2.], [3., 4.]]))

    def test_bin_edges_0d_bins_array(self):
        # a 0-d integer array is a scalar ``bins``, as in NumPy
        xn = numpy.asarray([0., 1., 2., 3.])
        expected = numpy.histogram_bin_edges(xn, 4)
        testing.assert_allclose(
            numpy.histogram_bin_edges(xn, numpy.asarray(4)), expected)
        testing.assert_allclose(
            cupy.histogram_bin_edges(cupy.asarray(xn), cupy.asarray(4)),
            expected)

    def test_bin_edges_array_like_input_raises(self):
        # conscious divergence: cupy requires a cupy.ndarray for ``x``
        with pytest.raises(ValueError, match='x must be a cupy.ndarray'):
            cupy.histogram_bin_edges([1, 2, 3])
        with pytest.raises(ValueError, match='x must be a cupy.ndarray'):
            cupy.histogram([1, 2, 3])

    def test_histogram_string_bins(self):
        # the shared helper means `histogram` gained the same estimators
        x = cupy.asarray([0., 0., 0., 1., 2., 3., 3., 4., 5.])
        for bins in _bin_estimators:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                y, edges = cupy.histogram(x, bins)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                expected_y, expected_e = numpy.histogram(cupy.asnumpy(x), bins)
            testing.assert_array_equal(y, expected_y)
            testing.assert_allclose(edges, expected_e, rtol=1e-7, atol=1e-12)


# This class compares CUB results against NumPy's
@unittest.skipUnless(cupy.cuda.cub.available, 'The CUB routine is not enabled')
class TestCubHistogram(unittest.TestCase):
    @pytest.fixture(autouse=True, scope='class')
    @classmethod
    def setup(cls):
        old_accelerators = _accelerator.get_routine_accelerators()
        _accelerator.set_routine_accelerators(['cub'])
        yield
        _accelerator.set_routine_accelerators(old_accelerators)

    @testing.with_requires('numpy>=2.1.2', 'ml_dtypes')
    def test_histogram_bfloat16_unsupported(self):
        from cupy.cuda import runtime
        import ml_dtypes

        if (
                not runtime.is_hip
                and cupy.cuda.get_local_runtime_version() < 12020
        ):
            pytest.skip('bfloat16 is missing some features')
        x = cupy.arange(10).astype(ml_dtypes.bfloat16)
        with pytest.raises(ValueError,
                           match=r'Unsupported dtype \(bfloat16\)'):
            cupy.histogram(x)

    @pytest.mark.thread_unsafe(reason="uses AssertFunctionIsCalled")
    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram(self, xp, dtype):
        x = testing.shaped_arange((10,), xp, dtype)

        if xp is numpy:
            return xp.histogram(x)

        # xp is cupy, first ensure we really use CUB
        cub_func = 'cupy._statistics.histogram.cub.device_histogram'
        with testing.AssertFunctionIsCalled(cub_func):
            xp.histogram(x)
        # ...then perform the actual computation
        return xp.histogram(x)

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_range_float(self, xp, dtype):
        a = testing.shaped_arange((10,), xp, dtype)
        h, b = xp.histogram(a, testing.shaped_arange((10,), xp, numpy.float64))
        assert int(h.sum()) == 10
        return h, b

    @pytest.mark.thread_unsafe(reason="uses AssertFunctionIsCalled")
    @testing.for_all_dtypes_combination(['dtype_a', 'dtype_b'],
                                        no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_with_bins(self, xp, dtype_a, dtype_b):
        x = testing.shaped_arange((10,), xp, dtype_a)
        bins = testing.shaped_arange((4,), xp, dtype_b)

        if xp is numpy:
            return xp.histogram(x, bins)[0]

        # xp is cupy, first ensure we really use CUB
        cub_func = 'cupy._statistics.histogram.cub.device_histogram'
        with testing.AssertFunctionIsCalled(cub_func):
            xp.histogram(x, bins)
        # ...then perform the actual computation
        return xp.histogram(x, bins)[0]

    @pytest.mark.thread_unsafe(reason="uses AssertFunctionIsCalled")
    @testing.for_all_dtypes_combination(['dtype_a', 'dtype_b'],
                                        no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_histogram_with_bins2(self, xp, dtype_a, dtype_b):
        x = testing.shaped_arange((10,), xp, dtype_a)
        bins = testing.shaped_arange((4,), xp, dtype_b)

        if xp is numpy:
            return xp.histogram(x, bins)[1]

        # xp is cupy, first ensure we really use CUB
        cub_func = 'cupy._statistics.histogram.cub.device_histogram'
        with testing.AssertFunctionIsCalled(cub_func):
            xp.histogram(x, bins)
        # ...then perform the actual computation
        return xp.histogram(x, bins)[1]

    @testing.slow
    @testing.numpy_cupy_array_equal()
    def test_no_oom(self, xp):
        # ensure the workaround for NVIDIA/cub#613 kicks in
        amax = 28854312
        A = xp.linspace(0, amax, num=amax // 100,
                        endpoint=True, retstep=False, dtype=xp.int32)
        out = xp.histogram(A, bins=amax, range=[0, amax])
        return out

    @pytest.mark.thread_unsafe(reason="uses AssertFunctionIsCalled")
    @testing.for_int_dtypes('dtype', no_bool=True)
    @testing.numpy_cupy_array_equal()
    def test_bincount_gh7698(self, xp, dtype):
        dtype = xp.dtype(dtype)
        max_val = xp.iinfo(dtype).max if dtype.itemsize < 4 else 65536
        if dtype == xp.uint64:
            pytest.skip("only numpy raises exception on uint64 input")

        # https://github.com/cupy/cupy/issues/7698
        x = xp.arange(max_val, dtype=dtype)

        if xp is numpy:
            return xp.bincount(x)

        # xp is cupy, first ensure we really use CUB
        cub_func = 'cupy._statistics.histogram.cub.device_histogram'
        with testing.AssertFunctionIsCalled(cub_func):
            xp.bincount(x)
        # ...then perform the actual computation
        return xp.bincount(x)


@testing.parameterize(*testing.product(
    {'bins': [
        # Test monotonically increasing with in-bounds values
        [1.5, 2.5, 4.0, 6.0],
        # Explicit out-of-bounds for x values
        [-1.0, 1.0, 2.5, 4.0, 20.0],
        # Repeated values should yield right-most or left-most indexes
        [0.0, 1.0, 1.0, 4.0, 4.0, 10.0],
    ],
        'increasing': [True, False],
        'right': [True, False],
        'shape': [(), (10,), (6, 3, 3)]})
)
class TestDigitize:

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_array_equal()
    def test_digitize(self, xp, dtype):
        x = testing.shaped_arange(self.shape, xp, dtype)
        bins = self.bins
        if not self.increasing:
            bins = bins[::-1]
        bins = xp.array(bins)
        y = xp.digitize(x, bins, right=self.right)
        return y,


@testing.parameterize(
    {'right': True},
    {'right': False})
class TestDigitizeNanInf(unittest.TestCase):

    @testing.numpy_cupy_array_equal()
    def test_digitize_nan(self, xp):
        x = testing.shaped_arange((14,), xp, xp.float32)
        x[5] = float('nan')
        bins = xp.array([1.0, 3.0, 5.0, 8.0, 12.0], xp.float32)
        y = xp.digitize(x, bins, right=self.right)
        return y,

    def test_digitize_nan_bins(self):
        # NumPy >= 2.6 rejects NaN bins during its monotonicity check.
        # CuPy skips that check to avoid synchronization, so test it directly.
        x = testing.shaped_arange((14,), cupy, cupy.float32)
        bins = cupy.array([1.0, 3.0, 5.0, 8.0, float('nan')], cupy.float32)
        y = cupy.digitize(x, bins, right=self.right)
        if self.right:
            expected = [0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4]
        else:
            expected = [1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4]
        testing.assert_array_equal(y, expected)

    def test_digitize_nan_bins_repeated(self):
        x = testing.shaped_arange((14,), cupy, cupy.float32)
        x[5] = float('nan')
        bins = [1.0, 3.0, 5.0, 8.0, float('nan'), float('nan')]
        bins = cupy.array(bins, cupy.float32)
        y = cupy.digitize(x, bins, right=self.right)
        if self.right:
            expected = [0, 1, 1, 2, 2, 4, 3, 3, 4, 4, 4, 4, 4, 4]
        else:
            expected = [1, 1, 2, 2, 3, 6, 3, 4, 4, 4, 4, 4, 4, 4]
        testing.assert_array_equal(y, expected)

    def test_digitize_nan_bins_decreasing(self):
        x = testing.shaped_arange((14,), cupy, cupy.float32)
        x[5] = float('nan')
        bins = [float('nan'), 8.0, 5.0, 3.0, 1.0]
        bins = cupy.array(bins, cupy.float32)
        y = cupy.digitize(x, bins, right=self.right)
        if self.right:
            expected = [5, 4, 4, 3, 3, 1, 2, 2, 1, 1, 1, 1, 1, 1]
        else:
            expected = [4, 4, 3, 3, 2, 0, 2, 1, 1, 1, 1, 1, 1, 1]
        testing.assert_array_equal(y, expected)

    def test_digitize_nan_bins_decreasing_repeated(self):
        x = testing.shaped_arange((14,), cupy, cupy.float32)
        x[5] = float('nan')
        bins = [float('nan'), float('nan'), float('nan'), 5.0, 3.0, 1.0]
        bins = cupy.array(bins, cupy.float32)
        y = cupy.digitize(x, bins, right=self.right)
        if self.right:
            expected = [6, 5, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3]
        else:
            expected = [5, 5, 4, 4, 3, 0, 3, 3, 3, 3, 3, 3, 3, 3]
        testing.assert_array_equal(y, expected)

    def test_digitize_all_nan_bins(self):
        x = testing.shaped_arange((14,), cupy, cupy.float32)
        x[5] = float('nan')
        bins = [float('nan'), float('nan'), float('nan'), float('nan')]
        bins = cupy.array(bins, cupy.float32)
        y = cupy.digitize(x, bins, right=self.right)
        expected = [4] * 14
        if not self.right:
            expected[5] = 0
        testing.assert_array_equal(y, expected)

    @testing.numpy_cupy_array_equal()
    def test_searchsorted_inf(self, xp):
        x = testing.shaped_arange((14,), xp, xp.float64)
        x[5] = float('inf')
        bins = xp.array([0, 1, 2, 4, 10])
        y = xp.digitize(x, bins, right=self.right)
        return y,

    @testing.numpy_cupy_array_equal()
    def test_searchsorted_minf(self, xp):
        x = testing.shaped_arange((14,), xp, xp.float64)
        x[5] = float('-inf')
        bins = xp.array([0, 1, 2, 4, 10])
        y = xp.digitize(x, bins, right=self.right)
        return y,


class TestDigitizeInvalid(unittest.TestCase):

    def test_digitize_complex(self):
        for xp in (numpy, cupy):
            x = testing.shaped_arange((14,), xp, complex)
            bins = xp.array([1.0, 3.0, 5.0, 8.0, 12.0], complex)
            with pytest.raises(TypeError):
                xp.digitize(x, bins)

    def test_digitize_nd_bins(self):
        for xp in (numpy, cupy):
            x = testing.shaped_arange((14,), xp, xp.float64)
            bins = xp.array([[1], [2]])
            with pytest.raises(ValueError):
                xp.digitize(x, bins)


@testing.parameterize(
    *testing.product(
        {'weights': [None, 1, 2],
         'weights_dtype': [numpy.int32, numpy.float64],
         'density': [True, False],
         'bins': [10, (8, 16, 12), (16, 8, 12), (16, 12, 8), (12, 8, 16),
                  'array_list'],
         'range': [None, ((20, 50), (10, 100), (0, 40))]}
    )
)
class TestHistogramdd:

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(atol=1e-7, rtol=1e-7)
    def test_histogramdd(self, xp, dtype):
        x = testing.shaped_random((100, 3), xp, dtype, scale=100)
        if self.bins == 'array_list':
            bins = [xp.arange(0, 100, 4),
                    xp.arange(0, 100, 10),
                    xp.arange(25)]
        else:
            bins = self.bins
        if self.weights is not None:
            weights = xp.ones((x.shape[0],), dtype=self.weights_dtype)
        else:
            weights = None
        y, bin_edges = xp.histogramdd(x, bins=bins, range=self.range,
                                      weights=weights, density=self.density)
        return [y, ] + [e for e in bin_edges]


class TestHistogramddErrors(unittest.TestCase):

    def test_histogramdd_invalid_bins(self):
        for xp in (numpy, cupy):
            x = testing.shaped_random((16, 2), xp, scale=100)
            bins = [xp.arange(0, 100, 10), ] * 3
            with pytest.raises(ValueError):
                y, bin_edges = xp.histogramdd(x, bins)

    def test_histogramdd_invalid_bins2(self):
        for xp in (numpy, cupy):
            x = testing.shaped_random((16, 2), xp, scale=100)
            with pytest.raises(ValueError):
                y, bin_edges = xp.histogramdd(x, bins=0)

    def test_histogramdd_invalid_bins3(self):
        for xp in (numpy, cupy):
            x = testing.shaped_random((16, 2), xp, scale=100)
            bins = xp.arange(100)
            bins[30] = 99  # non-ascending bins
            with pytest.raises(ValueError):
                y, bin_edges = xp.histogramdd(x, bins=bins)

    def test_histogramdd_invalid_bins4(self):
        for xp in (numpy, cupy):
            x = testing.shaped_random((16, 2), xp, scale=100)
            bins = xp.arange(64).reshape((8, 8))  # too many dimensions
            with pytest.raises(ValueError):
                y, bin_edges = xp.histogramdd(x, bins=bins)

    def test_histogramdd_invalid_range(self):
        for xp in (numpy, cupy):
            x = testing.shaped_random((16, 2), xp, scale=100)
            r = ((0, 100),) * 3
            with pytest.raises(ValueError):
                y, bin_edges = xp.histogramdd(x, range=r)

    def test_histogramdd_disallow_arraylike_bins(self):
        x = testing.shaped_random((16, 2), cupy, scale=100)
        bins = [[0, 10, 20, 50, 90]] * 2  # too many dimensions
        with pytest.raises(ValueError):
            y, bin_edges = cupy.histogramdd(x, bins=bins)


@testing.parameterize(
    *testing.product(
        {'weights': [None, 1, 2],
         'weights_dtype': [numpy.int32, numpy.float64],
         'density': [True, False],
         'bins': [10, (8, 16), (16, 8), 'array_list', 'array'],
         'range': [None, ((20, 50), (10, 100))]}
    )
)
class TestHistogram2d:

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @testing.numpy_cupy_allclose(atol=1e-2, rtol=1e-7)
    def test_histogram2d(self, xp, dtype):
        x = testing.shaped_random((100, ), xp, dtype, scale=100)
        y = testing.shaped_random((100, ), xp, dtype, scale=100)

        if self.bins == 'array_list':
            bins = [xp.arange(0, 100, 4), xp.arange(0, 100, 10)]
        elif self.bins == 'array':
            bins = xp.arange(0, 100, 4)
        else:
            bins = self.bins
        if self.weights is not None:
            weights = xp.ones((x.shape[0],), dtype=self.weights_dtype)
        else:
            weights = None
        y, edges0, edges1 = xp.histogram2d(x, y, bins=bins,
                                           range=self.range, weights=weights,
                                           density=self.density)
        return y, edges0, edges1


class TestHistogram2dErrors(unittest.TestCase):

    def test_histogram2d_disallow_arraylike_bins(self):
        x = testing.shaped_random((16, ), cupy, scale=100)
        y = testing.shaped_random((16, ), cupy, scale=100)
        bins = [0, 10, 20, 50, 90]
        with pytest.raises(ValueError):
            y, bin_edges = cupy.histogram2d(x, y, bins=bins)
