from __future__ import annotations

import math

import cupy
import numpy
import pytest

import cupyx.scipy.special
from cupy import testing
from cupy.testing import (
    assert_array_equal,
    assert_array_almost_equal,
)
from cupy.testing import numpy_cupy_allclose
from cupyx_tests.scipy_tests.special_tests import match_scipy_float32

rtol = {'default': 1e-5, cupy.float64: 1e-12, cupy.complex128: 1e-12}


@testing.with_requires("scipy")
class TestLegendreFunctions:

    def test_lpmv_basic(self):
        # specific values tested in the SciPy test suite
        scp = cupyx.scipy
        lp = scp.special.lpmv(0, 2, 0.5)
        assert_array_almost_equal(lp, -0.125, 7)
        lp = scp.special.lpmv(0, 40, 0.001)
        assert_array_almost_equal(lp, 0.1252678976534484, 7)

        # XXX: this is outside the domain of the current implementation,
        #      so ensure it returns a NaN rather than a wrong answer.
        olderr = numpy.seterr(all="ignore")
        try:
            lp = scp.special.lpmv(-1, -1, 0.001)
        finally:
            numpy.seterr(**olderr)
        assert lp != 0 or cupy.isnan(lp)

    @pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
    @pytest.mark.parametrize("degree", [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50])
    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", atol=1e-12)
    def test_lpmv(self, xp, scp, dtype, order, degree):
        vals = testing.shaped_linspace(-1, 1, 100, xp=xp, dtype=dtype)
        return scp.special.lpmv(order, degree, vals)


@testing.with_requires("scipy>=1.16")
class TestBasic:

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp")
    def test_gammasgn(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-4, 4, 10, xp=xp, dtype=dtype)
        out = scp.special.gammasgn(vals)
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes()
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-5)
    def test_log1p_linspace(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-100, 100, 1000, xp=xp, dtype=dtype)
        dtype = xp.dtype(dtype)
        if dtype.kind == 'c':
            # broadcast to mix large and small real vs. imaginary
            vals = vals[::10, xp.newaxis] + 1j * vals[xp.newaxis, ::10]
        out = xp.abs(scp.special.log1p(vals))
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes()
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-5)
    def test_log1p_logspace(self, xp, scp, dtype):
        dtype = xp.dtype(dtype)
        vals = testing.shaped_linspace(-10, 10, 1000, xp=xp, dtype=dtype)
        if dtype.kind == 'c':
            # broadcast to mix large and small real vs. imaginary
            vals = vals[::10, xp.newaxis] + 1j * vals[xp.newaxis, ::10]
        out = xp.abs(scp.special.log1p(vals))
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", rtol=rtol)
    def test_log1p_path2(self, xp, scp, dtype):
        # test values for code path corresponding to range [1/sqrt(2), sqrt(2)]
        vals = testing.shaped_linspace(
            1 / math.sqrt(2), math.sqrt(2), 1000, xp=xp, dtype=dtype)
        out = scp.special.log1p(vals)
        return match_scipy_float32(out, xp, dtype)

    def test_log1p_real(self):
        log1p = cupyx.scipy.special.log1p
        inf = cupy.inf
        nan = cupy.nan
        assert_array_equal(log1p(0), 0.0)
        assert_array_equal(log1p(-1), -inf)
        assert_array_equal(log1p(-2), nan)
        assert_array_equal(log1p(inf), inf)

    @pytest.mark.parametrize("function", ["xlogy", "xlog1py"])
    @testing.for_all_dtypes()
    @numpy_cupy_allclose(scipy_name="scp", rtol={'default': 1e-3,
                                                 cupy.float64: 1e-12})
    def test_xlogy(self, xp, scp, dtype, function):
        # only test with values > 0 to avoid NaNs
        x = testing.shaped_linspace(-100, 100, 1000, xp=xp, dtype=dtype)
        y = testing.shaped_linspace(0.001, 100, 1000, xp=xp, dtype=dtype)
        if x.dtype.kind == 'c':
            x -= 1j * x
            y += 1j * y
        out = getattr(scp.special, function)(x, y)
        return match_scipy_float32(out, xp, dtype)

    @pytest.mark.parametrize("function", ["xlogy", "xlog1py"])
    @testing.for_all_dtypes()
    @numpy_cupy_allclose(scipy_name="scp", rtol={'default': 1e-3,
                                                 cupy.float64: 1e-12})
    def test_xlogy_zeros(self, xp, scp, dtype, function):
        # only test with values > 0 to avoid NaNs
        x = xp.zeros((1, 100), dtype=dtype)
        y = testing.shaped_linspace(-10, 10, 100, xp=xp, dtype=dtype)
        if y.dtype.kind == 'c':
            y += 1j * y
        out = getattr(scp.special, function)(x, y)
        return match_scipy_float32(out, xp, dtype)

    @pytest.mark.parametrize("function", ["xlogy", "xlog1py"])
    @testing.for_all_dtypes()
    def test_xlogy_nonfinite(self, dtype, function):
        func = getattr(cupyx.scipy.special, function)
        y = cupy.array([0, 1], dtype=dtype)
        assert cupy.all(cupy.isnan(func(cupy.nan, y)))
        assert cupy.all(cupy.isnan(func(y, cupy.nan)))

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_exp2(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-100, 100, 200, xp=xp, dtype=dtype)
        out = scp.special.exp2(vals)
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_exp10(self, xp, scp, dtype):
        if xp.dtype(dtype).char == 'd':
            vals = testing.shaped_linspace(-100, 100, 200, xp=xp, dtype=dtype)
        else:
            # Note: comparisons start to fail outside this range
            #       np.finfo(np.float32).max is 3.4028235e+38
            vals = testing.shaped_linspace(-37, 37, 100, xp=xp, dtype=dtype)
        out = scp.special.exp10(vals)
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes()
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_expm1(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-50, 50, 200, xp=xp, dtype=dtype)
        if xp.dtype(dtype).kind == 'c':
            # broadcast to mix small and large real and imaginary parts
            vals = vals[:, xp.newaxis] + 1j * vals[xp.newaxis, :]
        out = scp.special.expm1(vals)
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_cosm1(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-50, 50, 200, xp=xp, dtype=dtype)
        out = scp.special.cosm1(vals)
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_cosm1_close_to_zero(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-1e-8, 1e-8, 200, xp=xp, dtype=dtype)
        out = scp.special.cosm1(vals)
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_radian(self, xp, scp, dtype):
        tmp = testing.shaped_linspace(-100, 100, 10, xp=xp, dtype=dtype)
        d = tmp[:, xp.newaxis, xp.newaxis]
        m = tmp[xp.newaxis, : xp.newaxis]
        s = tmp[xp.newaxis, xp.newaxis, :]
        out = scp.special.radian(d, m, s)
        return match_scipy_float32(out, xp, dtype)

    @pytest.mark.parametrize('function', ['cosdg', 'sindg', 'tandg', 'cotdg'])
    @testing.for_dtypes("efd")
    @numpy_cupy_allclose(scipy_name="scp",
                         atol={'default': 1e-6, cupy.float64: 1e-12},
                         rtol=1e-6)
    def test_trig_degrees(self, xp, scp, dtype, function):
        vals = testing.shaped_linspace(-100, 100, 200, xp=xp, dtype=dtype)
        # test at exact multiples of 45 degrees
        vals = xp.concatenate((vals, xp.arange(-360, 361, 45, dtype=dtype)))
        out = getattr(scp.special, function)(vals)
        return match_scipy_float32(out, xp, dtype)

    @testing.for_all_dtypes(no_complex=True)
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_cbrt(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-100, 100, 200, xp=xp, dtype=dtype)
        out = scp.special.cbrt(vals)
        return match_scipy_float32(out, xp, dtype)

    # TODO: omit "e" since SciPy will promote to "f", but CuPy does not
    @testing.for_dtypes("fd")
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6)
    def test_round(self, xp, scp, dtype):
        vals = xp.concatenate(
            (
                testing.shaped_linspace(-2, 2, 100, xp=xp, dtype=dtype),
                # test at half-integer locations
                xp.asarray([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=dtype),
            )
        )
        return scp.special.round(vals)

    @testing.with_requires("numpy>=2.0")
    # Exclude 'e' here because of deficiency in the NumPy/SciPy
    # implementation for float16 dtype. This was also noted in
    # cupy_tests/math_tests/test_special.py
    @testing.for_dtypes("fd")
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6, atol=1e-6)
    def test_sinc(self, xp, scp, dtype):
        vals = testing.shaped_linspace(-100, 100, 200, xp=xp, dtype=dtype)
        return scp.special.sinc(vals)

    @testing.with_requires("numpy>=2.0")
    # TODO: Should we make all int dtypes convert to float64 and test for that?
    #       currently int8->float16, int16->float32, etc... but for
    #       numpy.sinc/scipy.special.sinc any int type becomes float64.
    @testing.for_dtypes("fd")
    @numpy_cupy_allclose(scipy_name="scp", rtol=1e-6, atol=1e-6)
    def test_sinc_integer_valued(self, xp, scp, dtype):
        vals = xp.arange(0, 10, dtype=dtype)
        return scp.special.sinc(vals)
