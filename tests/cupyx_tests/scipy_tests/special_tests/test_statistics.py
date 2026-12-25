from __future__ import annotations

import numpy
import pytest

import cupy
from cupy import testing
import cupyx.scipy.special
from cupyx_tests.scipy_tests.special_tests import match_scipy_float32

# The check helpers below are shared with `logit` and `ndtri`, which SciPy
# 1.18 left on the float64 loop (`ndtri` already had a float32 one), so those
# two still agree with CuPy on float16.
_SCIPY_FLOAT32_LOOP = frozenset({'ndtr', 'log_ndtr', 'expit', 'log_expit'})


class _TestBase:

    @testing.with_requires('scipy>=1.16')
    def test_ndtr(self):
        self.check_unary_linspace0_1('ndtr')

    @testing.with_requires('scipy>=1.16')
    def test_log_ndtr(self):
        self.check_unary_linspace0_1('log_ndtr')

    def test_ndtri(self):
        self.check_unary_linspace0_1('ndtri')

    @testing.with_requires("scipy")
    def test_logit(self):
        self.check_unary_lower_precision('logit')

    @testing.with_requires("scipy")
    def test_expit(self):
        self.check_unary_lower_precision('expit')

    @testing.with_requires("scipy")
    def test_log_expit(self):
        self.check_unary_lower_precision('log_expit')


atol = {'default': 1e-14, cupy.float64: 1e-14}
rtol = {'default': 1e-5, cupy.float64: 1e-14}

# not all functions pass at the stricter tolerances above
atol_low = {'default': 5e-4, cupy.float64: 1e-12}
rtol_low = {'default': 5e-4, cupy.float64: 1e-12}


@testing.with_requires('scipy')
class TestSpecial(_TestBase):

    def _check_unary(self, a, name, scp):
        import scipy.special  # NOQA

        return getattr(scp.special, name)(a)

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol, rtol=rtol, scipy_name='scp')
    def check_unary(self, name, xp, scp, dtype):
        a = xp.linspace(-10, 10, 100, dtype=dtype)
        return self._check_unary(a, name, scp)

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol_low, rtol=rtol_low,
                                 scipy_name='scp')
    def check_unary_lower_precision(self, name, xp, scp, dtype):
        a = xp.linspace(-10, 10, 100, dtype=dtype)
        out = self._check_unary(a, name, scp)
        if name in _SCIPY_FLOAT32_LOOP:
            out = match_scipy_float32(out, xp, dtype)
        return out

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol, rtol=rtol, scipy_name='scp')
    def check_unary_linspace0_1(self, name, xp, scp, dtype):
        p = xp.linspace(0, 1, 1000, dtype=dtype)
        out = self._check_unary(p, name, scp)
        if name in _SCIPY_FLOAT32_LOOP:
            out = match_scipy_float32(out, xp, dtype)
        return out

    def test_logit_nonfinite(self):
        logit = cupyx.scipy.special.logit
        assert float(logit(0)) == -numpy.inf
        assert float(logit(1)) == numpy.inf
        assert numpy.isnan(float(logit(1.1)))
        assert numpy.isnan(float(logit(-0.1)))

    @pytest.mark.parametrize('inverse', [False, True],
                             ids=['boxcox', 'inv_boxcox'])
    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol, rtol=rtol, scipy_name='scp')
    def test_boxcox(self, xp, scp, dtype, inverse):
        import scipy.special  # NOQA

        # outputs are only finite over range (0, 1)
        x = xp.linspace(0.001, 1000, 1000, dtype=dtype).reshape((1, 1000))
        lmbda = xp.asarray([-5, 0, 5], dtype=dtype).reshape((3, 1))
        result = scp.special.boxcox(x, lmbda)
        if inverse:
            result = scp.special.inv_boxcox(result, lmbda)
        return result

    def test_boxcox_nonfinite(self):
        boxcox = cupyx.scipy.special.boxcox
        assert float(boxcox(0, -5)) == -numpy.inf
        assert numpy.isnan(float(boxcox(-0.1, 5)))

    @pytest.mark.parametrize('inverse', [False, True],
                             ids=['boxcox', 'inv_boxcox'])
    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol, rtol=rtol, scipy_name='scp')
    def test_boxcox1p(self, xp, scp, dtype, inverse):
        import scipy.special  # NOQA

        x = xp.linspace(-0.99, 1000, 1000, dtype=dtype).reshape((1, 1000))
        lmbda = xp.asarray([-5, 0, 5], dtype=dtype).reshape((3, 1))
        result = scp.special.boxcox1p(x, lmbda)
        if inverse:
            result = scp.special.inv_boxcox1p(result, lmbda)
        return result

    def test_boxcox1p_nonfinite(self):
        boxcox1p = cupyx.scipy.special.boxcox1p
        assert float(boxcox1p(-1, -5)) == -numpy.inf
        assert numpy.isnan(float(boxcox1p(-1.1, 5)))


@testing.with_requires('scipy')
class TestFusionSpecial(_TestBase):

    def _check_unary(self, a, name, scp):
        import scipy.special  # NOQA

        @cupy.fuse()
        def f(x):
            return getattr(scp.special, name)(x)

        return f(a)

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol, rtol=rtol, scipy_name='scp')
    def check_unary(self, name, xp, scp, dtype):
        a = testing.shaped_arange((2, 3), xp, dtype)
        return self._check_unary(a, name, scp)

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol_low, rtol=rtol_low,
                                 scipy_name='scp')
    def check_unary_lower_precision(self, name, xp, scp, dtype):
        a = testing.shaped_arange((2, 3), xp, dtype)
        out = self._check_unary(a, name, scp)
        if name in _SCIPY_FLOAT32_LOOP:
            out = match_scipy_float32(out, xp, dtype)
        return out

    @testing.for_dtypes(['e', 'f', 'd'])
    @testing.numpy_cupy_allclose(atol=atol, rtol=rtol, scipy_name='scp')
    def check_unary_linspace0_1(self, name, xp, scp, dtype):
        a = xp.linspace(0, 1, 1000, dtype)
        out = self._check_unary(a, name, scp)
        if name in _SCIPY_FLOAT32_LOOP:
            out = match_scipy_float32(out, xp, a.dtype)
        return out


class _TestDistributionsBase:

    def _test_scalar(self, function, args, expected, rtol=1e-12, atol=1e-12):
        special = cupyx.scipy.special
        function = getattr(special, function)
        testing.assert_allclose(function(*args), expected, rtol=rtol,
                                atol=atol)


@testing.with_requires('scipy')
class TestTwoArgumentDistribution(_TestDistributionsBase):

    @testing.with_requires('scipy>=1.16')
    @pytest.mark.skipif(cupy.cuda.runtime.is_hip,
                        reason="avoid failures observed on HIP")
    @pytest.mark.parametrize('function', ['chdtr', 'chdtrc', 'chdtri',
                                          'pdtr', 'pdtrc', 'pdtri'])
    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(atol=1e-5, rtol=1e-5, scipy_name='scp')
    def test_linspace_broadcast(self, xp, scp, dtype, function):
        import scipy.special  # NOQA

        func = getattr(scp.special, function)
        # chdtr* comparisons fail at < 1 degree of freedom
        minval = 1 if function.startswith('chdtr') else -1
        v = xp.arange(minval, 10, dtype=dtype)[:, xp.newaxis]
        if function in ['chdtri', 'pdtri']:
            # concentrate values around probability range ([0, 1])
            x = xp.linspace(-.1, 1.3, 20, dtype=dtype)
        else:
            # concentrate mostly on valid, positive values
            x = xp.linspace(-1, 10, 20, dtype=dtype)
        return func(v, x[xp.newaxis, :])

    @testing.for_float_dtypes()
    @testing.for_int_dtypes(name='int_dtype', no_bool=True)
    @testing.numpy_cupy_allclose(atol=1e-5, rtol=1e-5, scipy_name='scp')
    def test_linspace_pdtri(self, xp, scp, int_dtype, dtype):
        import scipy.special  # NOQA

        func = getattr(scp.special, 'pdtri')
        k = xp.arange(1, 10, dtype=int_dtype)[:, xp.newaxis]
        y = xp.linspace(0, 1, 20, dtype=dtype)[xp.newaxis, :]
        return func(k, y)

    @pytest.mark.parametrize(
        'function, args, expected',
        [('chdtr', (1, 0), 0.0),
         ('chdtr', (0.7, cupy.inf), 1.0),
         ('chdtr', (0.6, 3), 0.957890536704110),
         ('chdtrc', (1, 0), 1.0),
         ('chdtrc', (0.6, 3), 1 - 0.957890536704110),
         ('chdtri', (1, 1), 0.0),
         ('chdtri', (0.6, 1 - 0.957890536704110), 3),
         ]
    )
    def test_scalar(self, function, args, expected):
        self._test_scalar(function, args, expected)


@testing.with_requires('scipy')
class TestThreeArgumentDistributions(_TestDistributionsBase):
    tol = {numpy.float32: 2.22e-5, "default": 1e-8}

    @pytest.mark.parametrize('function', ['fdtr', 'fdtrc',
                                          'fdtri', 'gdtr', 'gdtrc'])
    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(atol=tol, rtol=tol, scipy_name='scp')
    def test_linspace_broadcasted(self, xp, scp, dtype, function):
        """Linspace with three arguments.

        This method uses first two arguments with mostly non-negative values.
        In some cases, the last argument is constrained to range [0, 1]
        """

        import scipy.special  # NOQA

        func = getattr(scp.special, function)
        # a and b should be positive
        a = xp.linspace(-1, 21, 30, dtype=dtype)[:, xp.newaxis, xp.newaxis]
        b = xp.linspace(-1, 21, 30, dtype=dtype)[xp.newaxis, :, xp.newaxis]
        if function == 'fdtri':
            # x should be in [0, 1] so concentrate values around that
            x = xp.linspace(-0.1, 1.3, 20, dtype=dtype)
        else:
            # x should be non-negative, but test with at least 1 negative value
            x = xp.linspace(-1, 10, 20, dtype=dtype)
        x = x[xp.newaxis, xp.newaxis, :]
        return func(a, b, x)

    @pytest.mark.parametrize('function', ['gdtria', 'gdtrib', 'gdtrix'])
    @testing.for_dtypes('fd')
    @testing.numpy_cupy_allclose(atol=0, rtol=tol, scipy_name='scp')
    def test_gdtr_inverses(self, xp, scp, dtype, function):
        # The arguments are (p, b, x), (a, p, x) and (a, b, p).
        p_index = {'gdtria': 0, 'gdtrib': 1, 'gdtrix': 2}[function]
        args = [xp.asarray([0.1, 0.5, 1, 2.5, 10, 150], dtype=dtype)] * 3
        args[p_index] = xp.asarray(
            [0.001, 0.1, 0.25, 0.5, 0.9, xp.nan], dtype=dtype)
        return getattr(scp.special, function)(*xp.ix_(*args))

    @pytest.mark.parametrize('function', ['bdtr', 'bdtrc', 'bdtri'])
    @testing.for_float_dtypes()
    @testing.for_signed_dtypes(name='int_dtype')
    @testing.numpy_cupy_allclose(atol=1e-5, rtol=1e-5, scipy_name='scp')
    @testing.with_requires('scipy')
    @pytest.mark.skipif(cupy.cuda.runtime.is_hip,
                        reason="avoid failures observed on HIP")
    def test_binomdist_linspace(self, xp, scp, function, dtype, int_dtype):
        import scipy.special  # NOQA

        # Skip cases deprecated in SciPy 1.5+ via this Cython code:
        # https://github.com/scipy/scipy/blob/cdb9b034d46c7ba0cacf65a9b2848c5d49c286c4/scipy/special/_legacy.pxd#L39-L43  # NOQA
        # All type casts except `dld->d` should raise a DeprecationWawrning
        # However on the SciPy side, this shows up as a SystemError
        #    SystemError: <class 'DeprecationWarning'> returned a result with an exception set  # NOQA
        safe_cast = xp.result_type(int_dtype, 'l') == xp.dtype('l')
        safe_cast &= xp.result_type(int_dtype, dtype) == xp.float64
        if not safe_cast:
            return xp.zeros((1,))

        func = getattr(scp.special, function)
        n = xp.linspace(0, 80, 80, dtype=int_dtype)[xp.newaxis, :, xp.newaxis]

        # broadcast to create k <= n
        k = xp.linspace(0, 1, 10, dtype=dtype)
        k = k[:, xp.newaxis, xp.newaxis] * n
        p = xp.linspace(0, 1, 5, dtype=dtype)[xp.newaxis, xp.newaxis, :]
        return func(k, n, p)

    @pytest.mark.parametrize('function', ['nbdtr', 'nbdtrc', 'nbdtri'])
    @testing.for_float_dtypes()
    @testing.for_signed_dtypes(name='int_dtype')
    @testing.numpy_cupy_allclose(atol=1e-5, rtol=1e-5, scipy_name='scp')
    def test_negbinomdist_linspace(self, xp, scp, function, dtype, int_dtype):
        import scipy.special  # NOQA

        func = getattr(scp.special, function)
        n = xp.linspace(0, 20, 20, dtype=int_dtype)[xp.newaxis, :, xp.newaxis]
        k = xp.linspace(0, 20, 20, dtype=int_dtype)[:, xp.newaxis, xp.newaxis]
        p = xp.linspace(0, 1, 5, dtype=dtype)[xp.newaxis, xp.newaxis, :]
        return func(k, n, p)

    @pytest.mark.parametrize(
        'function, args, expected',
        [('betainc', (1, 1, 0), 0.0),
         # Computed using Wolfram Alpha: CDF[FRatioDistribution[1e-6, 5], 10]
         ('fdtr', (1e-6, 5, 10), 0.9999940790193488),
         ('fdtrc', (1, 1, 0), 1.0),
         # Computed using Wolfram Alpha:
         #   1 - CDF[FRatioDistribution[2, 1/10], 1e10]
         ('fdtrc', (2, 0.1, 1e10), 0.2722378462129351),
         # From Wolfram Alpha:
         #   CDF[FRatioDistribution[1/10, 1], 3] = 0.8756751669632106...
         ('fdtri', (0.1, 1, 0.8756751669632106), 3.0),
         ('gdtr', (1, 1, 0), 0.0),
         ('gdtr', (1, 1, cupy.inf), 1.0),
         ('gdtrc', (1, 1, 0), 1.0),
         # With b = 1, the CDF is 1 - exp(-a * x).
         ('gdtria', (0.5, 1, 2), 0.34657359027997264),
         ('gdtria', (0.5, 1, 0), cupy.nan),
         ('gdtrib', (0.34657359027997264, 0.5, 2), 1.0),
         ('gdtrib', (1, 0, 1), cupy.inf),
         ('gdtrib', (1, 0.5, 0), 0.0),
         ('gdtrix', (2, 1, 0.5), 0.34657359027997264),
         ('gdtrix', (2, 1, 0), 0.0),
         ('gdtrix', (0, 0, 0.5), cupy.nan),
         ('bdtr', (1, 1, 0.5), 1.0),
         ('bdtrc', (1, 3, 0.5), 0.5),
         ('bdtri', (1, 3, 0.5), 0.5),
         ('nbdtr', (1, 1, 1), 1.0),
         ('nbdtrc', (1, 1, 1), 0.0),
         ('nbdtri', (1, 1, 1), 1.0),
         ]
    )
    def test_scalar(self, function, args, expected):
        self._test_scalar(function, args, expected)
