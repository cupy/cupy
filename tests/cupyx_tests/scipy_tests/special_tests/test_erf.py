from __future__ import annotations

import unittest

import numpy

import cupy
from cupy import testing
import cupyx.scipy.special  # NOQA
from cupyx_tests.scipy_tests.special_tests import match_scipy_float32

# `check_unary` below is shared with `erfinv`/`erfcinv`, which already had a
# float32 loop before SciPy 1.18 and so still agree with CuPy on float16.
_SCIPY_FLOAT32_LOOP = frozenset({'erf', 'erfc', 'erfcx'})


def _boundary_inputs(boundary, rtol, atol):
    left = boundary * (1 - numpy.copysign(rtol, boundary)) - atol
    right = boundary * (1 + numpy.copysign(rtol, boundary)) + atol
    return [left, boundary, right]


@testing.with_requires('scipy')
class _TestBase:

    @testing.with_requires('scipy>=1.16.0')
    def test_erf(self):
        self.check_unary('erf')

    @testing.with_requires('scipy>=1.16.0')
    def test_erfc(self):
        self.check_unary('erfc')

    @testing.with_requires('scipy>=1.16.0')
    def test_erfcx(self):
        self.check_unary('erfcx')

    def test_erfcx_complex(self):
        self.check_unary_complex('erfcx')

    def test_erfinv(self):
        self.check_unary('erfinv')
        self.check_unary_random('erfinv', scale=2, offset=-1)
        self.check_unary_boundary('erfinv', boundary=-1)
        self.check_unary_boundary('erfinv', boundary=1)

    def test_erfcinv(self):
        self.check_unary('erfcinv')
        self.check_unary_random('erfcinv', scale=2, offset=0)
        self.check_unary_boundary('erfcinv', boundary=0)
        self.check_unary_boundary('erfcinv', boundary=2)


@testing.with_requires('scipy')
class TestSpecial(unittest.TestCase, _TestBase):

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-5, scipy_name='scp')
    def check_unary(self, name, xp, scp, dtype):
        import scipy.special  # NOQA

        a = testing.shaped_arange((2, 3), xp, dtype)
        out = getattr(scp.special, name)(a)
        if name in _SCIPY_FLOAT32_LOOP:
            out = match_scipy_float32(out, xp, dtype)
        return out

    @testing.for_dtypes(['f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-5, scipy_name='scp')
    def check_unary_random(self, name, xp, scp, dtype, scale, offset):
        import scipy.special  # NOQA

        a = testing.shaped_random((2, 3), xp, dtype, scale=scale) + offset
        return getattr(scp.special, name)(a)

    @testing.for_dtypes(['f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-5, scipy_name='scp')
    def check_unary_boundary(self, name, xp, scp, dtype, boundary):
        import scipy.special  # NOQA

        a = _boundary_inputs(boundary, 1.0 / 1024, 1.0 / 1024)
        a = xp.array(a, dtype=dtype)
        return getattr(scp.special, name)(a)

    @testing.for_dtypes(['f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-13, rtol=1e-10, scipy_name='scp')
    def check_unary_complex(self, name, xp, scp, dtype):
        import scipy.special  # NOQA

        x = xp.linspace(-5.0, 5.0, 21, dtype=dtype)
        y = xp.linspace(-5.0, 5.0, 21, dtype=dtype)
        x, y = xp.meshgrid(x, y)
        z = (x + 1j * y).ravel()
        return getattr(scp.special, name)(z)

    @testing.for_dtypes(['F', 'D'])
    @testing.numpy_cupy_allclose(atol=1e-13, rtol=1e-10, scipy_name='scp')
    def test_erfcx_complex_special_values(self, xp, scp, dtype):
        import scipy.special  # NOQA

        vals = [
            complex(0.0, 0.0),
            complex(-0.0, 0.0),
            1.0 + 2.0j,
            -0.5 + 0.25j,
            3.0 - 1.0j,
            100.0 + 100.0j,
            complex(numpy.inf, 0.0),
            complex(-numpy.inf, 0.0),
            complex(0.0, numpy.inf),
            complex(0.0, -numpy.inf),
            complex(numpy.nan, 0.0),
            complex(1.0, numpy.nan),
        ]
        z = xp.array(vals, dtype=dtype)
        return scp.special.erfcx(z)

    @testing.with_requires('scipy')
    @testing.for_dtypes(['f', 'd'])
    def test_erfinv_behavior(self, dtype):
        a = cupy.empty((1,), dtype=dtype)

        a[:] = 1.0 + 1E-6
        a = cupyx.scipy.special.erfinv(a)
        assert cupy.isnan(a)
        a[:] = -1.0 - 1E-6
        a = cupyx.scipy.special.erfinv(a)
        assert cupy.isnan(a)
        a[:] = 1.0
        a = cupyx.scipy.special.erfinv(a)
        assert numpy.isposinf(cupy.asnumpy(a))
        a[:] = -1.0
        a = cupyx.scipy.special.erfinv(a)
        assert numpy.isneginf(cupy.asnumpy(a))

    @testing.with_requires('scipy')
    @testing.for_dtypes(['f', 'd'])
    def test_erfcinv_behavior(self, dtype):
        a = cupy.empty((1,), dtype=dtype)

        a[:] = 2.0 + 1E-6
        a = cupyx.scipy.special.erfcinv(a)
        assert cupy.isnan(a)
        a[:] = 0.0 - 1E-6
        a = cupyx.scipy.special.erfcinv(a)
        assert cupy.isnan(a)
        a[:] = 0.0
        a = cupyx.scipy.special.erfcinv(a)
        assert numpy.isposinf(cupy.asnumpy(a))
        a[:] = 2.0
        a = cupyx.scipy.special.erfcinv(a)
        assert numpy.isneginf(cupy.asnumpy(a))


@testing.with_requires('scipy')
class TestFusionSpecial(unittest.TestCase, _TestBase):

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-5, scipy_name='scp')
    def check_unary(self, name, xp, scp, dtype):
        import scipy.special  # NOQA

        a = testing.shaped_arange((2, 3), xp, dtype)

        @cupy.fuse()
        def f(x):
            return getattr(scp.special, name)(x)

        out = f(a)
        if name in _SCIPY_FLOAT32_LOOP:
            out = match_scipy_float32(out, xp, dtype)
        return out

    @testing.for_dtypes(['f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-5, scipy_name='scp')
    def check_unary_random(self, name, xp, scp, dtype, scale, offset):
        import scipy.special  # NOQA

        a = testing.shaped_random((2, 3), xp, dtype, scale=scale) + offset

        @cupy.fuse()
        def f(x):
            return getattr(scp.special, name)(x)

        return f(a)

    @testing.for_dtypes(['f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-5, scipy_name='scp')
    def check_unary_boundary(self, name, xp, scp, dtype, boundary):
        import scipy.special  # NOQA

        a = _boundary_inputs(boundary, 1.0 / 1024, 1.0 / 1024)
        a = xp.array(a, dtype=dtype)

        @cupy.fuse()
        def f(x):
            return getattr(scp.special, name)(x)

        return f(a)

    @testing.for_dtypes(['f', 'd'])
    @testing.numpy_cupy_allclose(atol=1e-13, rtol=1e-10, scipy_name='scp')
    def check_unary_complex(self, name, xp, scp, dtype):
        import scipy.special  # NOQA

        x = xp.linspace(-5.0, 5.0, 21, dtype=dtype)
        y = xp.linspace(-5.0, 5.0, 21, dtype=dtype)
        x, y = xp.meshgrid(x, y)
        z = (x + 1j * y).ravel()

        @cupy.fuse()
        def f(a):
            return getattr(scp.special, name)(a)

        return f(z)
