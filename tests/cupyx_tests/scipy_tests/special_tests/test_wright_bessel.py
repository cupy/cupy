from __future__ import annotations

import pytest

from cupy import testing


@testing.with_requires('scipy')
class TestWrightBessel:
    @pytest.mark.parametrize('func', ['wright_bessel', 'log_wright_bessel'])
    @testing.for_dtypes('fd')
    @testing.numpy_cupy_allclose(atol=1e-13, rtol=1e-10, scipy_name='scp')
    def test_values(self, xp, scp, dtype, func):
        a = 2**xp.arange(-3, 4, dtype=dtype)
        b = 2**xp.arange(-3, 4, dtype=dtype)
        x = 2**xp.arange(-3, 4, dtype=dtype)
        a, b, x = xp.meshgrid(a, b, x)
        a, b, x = a.ravel(), b.ravel(), x.ravel()

        return getattr(scp.special, func)(a, b, x)

    @testing.for_dtypes('fd')
    @testing.numpy_cupy_allclose(rtol=1e-10, scipy_name='scp')
    def test_log_wright_bessel_large_x(self, xp, scp, dtype):
        # wright_bessel overflows for these inputs even in float64.
        x = xp.asarray([1e6, 1e8], dtype=dtype)
        return scp.special.log_wright_bessel(dtype(1), dtype(1), x)
