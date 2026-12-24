from __future__ import annotations

import itertools
import threading
import unittest
import pytest

import numpy

import cupy
from cupy import random
from cupy import testing
from cupy.testing import _condition
from cupy.testing import _hypothesis

from cupy_tests.random_tests import common_distributions


@pytest.mark.skipif(cupy.cuda.runtime.is_hip
                    and (int(
                        str(cupy.cuda.runtime.runtimeGetVersion())[:3]) < 403),
                    reason='HIP<4.3 not supported ')
class GeneratorTestCase(common_distributions.BaseGeneratorTestCase):

    target_method = None

    def get_rng(self, xp, seed):
        if xp is cupy:
            return cupy.random.Generator(
                random._bit_generator.Philox4x3210(seed=seed))
        else:
            return numpy.random.Generator(numpy.random.MT19937(seed))

    def set_rng_seed(self, rng, seed):
        rng.bit_generator = random._bit_generator.Philox4x3210(seed=seed)


class InvalidOutsMixin:

    def invalid_dtype_out(self, **kwargs):
        out = cupy.zeros((3, 2), dtype=cupy.float32)
        with pytest.raises(TypeError):
            self.generate(size=(3, 2), out=out, **kwargs)

    def invalid_contiguity(self, **kwargs):
        out = cupy.zeros((4, 6), dtype=cupy.float64)[0:3:, 0:2:]
        with pytest.raises(ValueError):
            self.generate(size=(3, 2), out=out, **kwargs)

    def invalid_shape(self, **kwargs):
        out = cupy.zeros((3, 3), dtype=cupy.float64)
        with pytest.raises(ValueError):
            self.generate(size=(3, 2), out=out, **kwargs)

    def test_invalid_dtype_out(self):
        self.invalid_dtype_out()

    def test_invalid_contiguity(self):
        self.invalid_contiguity()

    def test_invalid_shape(self):
        self.invalid_shape()


@testing.parameterize(*common_distributions.uniform_params)
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestUniform(
    common_distributions.Uniform,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.exponential_params)
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestExponential(
    common_distributions.Exponential,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.poisson_params)
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestPoisson(
    common_distributions.Poisson,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.binomial_params)
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestBinomial(
    common_distributions.Binomial,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.beta_params)
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestBeta(
    common_distributions.Beta,
    GeneratorTestCase
):
    pass


@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestStandardExponential(
    InvalidOutsMixin,
    common_distributions.StandardExponential,
    GeneratorTestCase,
):
    pass


@testing.parameterize(*common_distributions.gamma_params)
@testing.fix_random()
class TestGamma(
    common_distributions.Gamma,
    GeneratorTestCase,
):
    pass


@testing.parameterize(*common_distributions.standard_gamma_params)
@testing.fix_random()
class TestStandardGamma(
    common_distributions.StandardGamma,
    GeneratorTestCase,
):
    pass


@testing.fix_random()
class TestStandardGammaInvalid(InvalidOutsMixin, GeneratorTestCase):

    target_method = 'standard_gamma'

    def test_invalid_dtype_out(self):
        self.invalid_dtype_out(shape=1.0)

    def test_invalid_contiguity(self):
        self.invalid_contiguity(shape=1.0)

        out = cupy.zeros((4, 6), order='F', dtype=cupy.float64)
        with pytest.raises(ValueError):
            self.generate(size=(4, 6), out=out, shape=1.0)

    def test_invalid_shape(self):
        self.invalid_shape(shape=1.0)

    def test_invalid_dtypes(self):
        for dtype in 'bhiqleFD':
            with pytest.raises(TypeError):
                self.generate(size=(3, 2), shape=1.0, dtype=dtype)


@testing.fix_random()
class TestStandardGammaEmpty(GeneratorTestCase):

    target_method = 'standard_gamma'

    def test_empty_shape(self):
        y = self.generate(shape=cupy.empty((1, 0)))
        assert y.shape == (1, 0)

    def test_empty_size(self):
        y = self.generate(1.0, size=(1, 0))
        assert y.shape == (1, 0)

    def test_empty_out(self):
        out = cupy.empty((1, 0))
        y = self.generate(cupy.empty((1, 0)), out=out)
        assert y is out
        assert y.shape == (1, 0)


@testing.with_requires('numpy>=1.17.0')
@testing.parameterize(*common_distributions.standard_normal_params)
@testing.fix_random()
class TestStandardNormal(
    common_distributions.StandardNormal,
    GeneratorTestCase
):
    pass


@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestStandardNormalInvalid(InvalidOutsMixin, GeneratorTestCase):

    target_method = 'standard_normal'

    def test_invalid_dtypes(self):
        for dtype in 'bhiqleFD':
            with pytest.raises(TypeError):
                self.generate(size=(3, 2), dtype=dtype)


@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestIntegers(GeneratorTestCase):
    target_method = 'integers'

    def test_integers_1(self):
        self.generate(3)

    def test_integers_2(self):
        self.generate(3, 4, size=(3, 2))

    def test_integers_empty1(self):
        self.generate(3, 10, size=0)

    def test_integers_empty2(self):
        self.generate(3, size=(4, 0, 5))

    def test_integers_overflow(self):
        self.generate(numpy.int8(-100), numpy.int8(100))

    def test_integers_float1(self):
        self.generate(-1.2, 3.4, 5)

    def test_integers_float2(self):
        self.generate(6.7, size=(2, 3))

    def test_integers_int64_1(self):
        self.generate(2**34, 2**40, 3)

    @_condition.repeat_with_success_at_least(10, 3)
    def test_integers_ks(self):
        self.check_ks(0.05)(
            low=100, high=1000, size=2000)

    @_condition.repeat_with_success_at_least(10, 3)
    def test_integers_ks_low(self):
        self.check_ks(0.05)(
            low=100, size=2000)

    @_condition.repeat_with_success_at_least(10, 3)
    def test_integers_ks_large(self):
        self.check_ks(0.05)(
            low=2**34, high=2**40, size=2000)

    @_condition.repeat_with_success_at_least(10, 3)
    def test_integers_ks_large2(self):
        self.check_ks(0.05)(
            2**40, size=2000)


@testing.parameterize(*[
    # Check values around, 2**31 < high <= 2**32 (used to error).
    {'high': 2**31, 'endpoint': False},
    {'high': 2**31 + 1, 'endpoint': False},
    {'high': 2**32, 'endpoint': False},  # full uint32 path
    {'high': 2**31, 'endpoint': True},
])
@testing.fix_random()
class TestIntegersLargeBound(GeneratorTestCase):
    target_method = 'integers'

    def test_integers_large_bound(self):
        out = self.generate(
            0, self.high, size=10000, dtype=numpy.int64,
            endpoint=self.endpoint)
        assert out.dtype == numpy.int64
        assert (0 <= out).all()
        if self.endpoint:
            assert (out <= self.high).all()
        else:
            assert (out < self.high).all()


@testing.parameterize(*[
    # The spans are 1.5x a power of two, so the mask is one bit wider than
    # the span and the rejection loop is exercised.  The 32-bit span also
    # exceeds 2**31, the range that used to overflow the kernel parameter.
    {'low': -2**30, 'high': 2**31 - 1},
    {'low': -2**61, 'high': 2**62 - 1},
])
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestIntegersLargeBoundKS(GeneratorTestCase):
    target_method = 'integers'

    @_condition.repeat_with_success_at_least(10, 3)
    def test_integers_large_bound_ks(self):
        self.check_ks(0.05)(self.low, self.high, size=2000)


@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestRandom(InvalidOutsMixin, GeneratorTestCase):
    # TODO(niboshi):
    #   Test soundness of distribution.
    #   Currently only reprocibility is checked.

    target_method = 'random'

    def test_random(self):
        self.generate(3)

    @testing.for_dtypes('fd')
    @_condition.repeat_with_success_at_least(10, 3)
    def test_random_ks(self, dtype):
        self.check_ks(0.05)(size=2000, dtype=dtype)


@testing.parameterize(*common_distributions.geometric_params)
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestGeometric(
    common_distributions.Geometric,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.hypergeometric_params)
@testing.with_requires('numpy>=1.17.0')
@testing.fix_random()
class TestHypergeometric(
    common_distributions.Hypergeometric,
    GeneratorTestCase
):
    pass


class TestHypergeometricValidation:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.gen = random.default_rng(seed=0)

    def test_hypergeometric_ngood_negative(self):
        with pytest.raises(ValueError):
            self.gen.hypergeometric(-1, 10, 5, size=10)

    def test_hypergeometric_nbad_negative(self):
        with pytest.raises(ValueError):
            self.gen.hypergeometric(10, -1, 5, size=10)

    def test_hypergeometric_nsample_negative(self):
        with pytest.raises(ValueError):
            self.gen.hypergeometric(10, 10, -1, size=10)

    def test_hypergeometric_nsample_zero(self):
        # Generator API allows nsample=0 (returns zeros), unlike legacy API
        out = self.gen.hypergeometric(5, 10, 0, size=10)
        testing.assert_array_equal(out, cupy.zeros(10, dtype=cupy.int64))

    def test_hypergeometric_nsample_equals_total(self):
        out = self.gen.hypergeometric(5, 10, 15, size=10)
        testing.assert_array_equal(out, cupy.full(10, 5, dtype=cupy.int64))

    def test_hypergeometric_nsample_exceeds_total(self):
        # nsample > ngood + nbad would previously cause an infinite
        # loop in the HRUA kernel. The kernel now routes this through
        # the HYP path which handles it safely.
        out = self.gen.hypergeometric(5, 10, 16, size=10)
        testing.assert_array_equal(out, cupy.full(10, 5, dtype=cupy.int64))

    def test_hypergeometric_ngood_zero(self):
        out = self.gen.hypergeometric(0, 10, 5, size=10)
        testing.assert_array_equal(out, cupy.zeros(10, dtype=cupy.int64))

    def test_hypergeometric_nbad_zero(self):
        out = self.gen.hypergeometric(5, 0, 5, size=10)
        testing.assert_array_equal(out, cupy.full(10, 5, dtype=cupy.int64))


@testing.parameterize(*common_distributions.power_params)
@testing.fix_random()
class TestPower(
    common_distributions.Power,
    GeneratorTestCase
):
    pass


@testing.with_requires('numpy>=1.17.0')
@pytest.mark.skipif(cupy.cuda.runtime.is_hip
                    and (int(
                        str(cupy.cuda.runtime.runtimeGetVersion())[:3]) < 403),
                    reason='HIP<4.3 not supported ')
class TestRandomStateThreadSafe(unittest.TestCase):

    def test_default_rng_thread_safe(self):
        def _f(func, args=()):
            cupy.cuda.Device().use()
            func(*args)

        seed = 10
        threads = [
            threading.Thread(
                target=_f, args=(cupy.random.default_rng, (seed,))),
            threading.Thread(target=_f, args=(cupy.random.default_rng)),
            threading.Thread(target=_f, args=(cupy.random.default_rng)),
            threading.Thread(target=_f, args=(cupy.random.default_rng)),
            threading.Thread(target=_f, args=(cupy.random.default_rng)),
            threading.Thread(target=_f, args=(cupy.random.default_rng)),
            threading.Thread(target=_f, args=(cupy.random.default_rng)),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        actual = cupy.random.default_rng(seed).standard_exponential()
        expected = cupy.random.default_rng(seed).standard_exponential()
        assert actual == expected


@testing.parameterize(*common_distributions.logseries_params)
@testing.fix_random()
class TestLogseries(
    common_distributions.Logseries,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.chisquare_params)
@testing.fix_random()
class TestChisquare(
    common_distributions.Chisquare,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.f_params)
@testing.fix_random()
class TestF(
    common_distributions.F,
    GeneratorTestCase
):
    pass


@testing.parameterize(*common_distributions.dirichlet_params)
@testing.fix_random()
class TestDrichlet(
    common_distributions.Dirichlet,

    GeneratorTestCase
):
    pass


def _is_odd(perm):
    # A permutation of n entries with c cycles has the parity of n - c.
    perm = perm.tolist()
    seen = [False] * len(perm)
    cycles = 0
    for i in range(len(perm)):
        if not seen[i]:
            cycles += 1
            while not seen[i]:
                seen[i] = True
                i = perm[i]
    return (len(perm) - cycles) % 2 == 1


def _chi_square_parity(perms):
    # Odd and even permutations are equally likely.
    odd = sum(_is_odd(perm) for perm in perms)
    return _hypothesis.chi_square_test(
        numpy.array([odd, len(perms) - odd]), numpy.full(2, len(perms) / 2))


@testing.parameterize(*testing.product({
    'a': [5, numpy.array([0.5, 1.5, 2.5, 3.5, 4.5])],
    'size': [None, 3, (2, 2), ()],
    'replace': [True, False],
    'p': [None, [0.1, 0.2, 0.3, 0.4, 0.0]],
}))
@testing.fix_random()
class TestChoice(GeneratorTestCase):

    target_method = 'choice'

    def test_shape_dtype_bounds(self):
        v = self.generate(self.a, self.size, self.replace, self.p)
        if self.size is None:
            assert v.shape == ()
        elif isinstance(self.size, int):
            assert v.shape == (self.size,)
        else:
            assert v.shape == self.size
        if isinstance(self.a, int):
            assert v.dtype == numpy.int64
            idx = v.get()
        else:
            assert v.dtype == self.a.dtype
            idx = (v.get() - 0.5).astype(numpy.int64)
        assert ((0 <= idx) & (idx < 5)).all()
        if self.p is not None:
            assert (idx != 4).all()
        if not self.replace:
            assert numpy.unique(idx).size == idx.size


@testing.parameterize(*testing.product({
    'a': [10, 257, 10000],
    'weighted': [False, True],
}))
@testing.fix_random()
class TestChoiceReplaceFalseUnique(GeneratorTestCase):

    target_method = 'choice'

    def test_unique(self):
        p = None
        if self.weighted:
            p = numpy.arange(1, self.a + 1) / (self.a * (self.a + 1) / 2)
        v = self.generate(self.a, self.a // 2, False, p).get()
        assert ((0 <= v) & (v < self.a)).all()
        assert numpy.unique(v).size == v.size


@testing.fix_random()
class TestChoiceInputs(GeneratorTestCase):

    target_method = 'choice'

    def test_axis(self):
        a = cupy.arange(12).reshape(3, 4)
        for replace in (True, False):
            v = self.generate(a, 2, replace, axis=1)
            assert v.shape == (3, 2)
            # Each drawn column is a column of `a`.
            testing.assert_array_equal(v, a[:, v[0]])

    def test_scalar_row(self):
        a = cupy.arange(12).reshape(3, 4)
        v = self.generate(a)
        assert v.shape == (4,)
        testing.assert_array_equal(v, a[v[0] // 4])

    def test_empty(self):
        for replace in (True, False):
            v = self.generate(0, 0, replace)
            assert v.shape == (0,)
            assert v.dtype == numpy.int64

    def test_device_array_likes(self):
        a = [cupy.array(10), cupy.array(20), cupy.array(30)]
        v = self.generate(a, 2, False).get()
        assert set(v.tolist()) <= {10, 20, 30}
        assert len(set(v.tolist())) == 2

    def test_integer_like(self):
        class Index:
            def __index__(self):
                return 4

        class ZeroDim:
            def __init__(self, a):
                self.a = a
                self.__cuda_array_interface__ = a.__cuda_array_interface__

        for a in (Index(), ZeroDim(cupy.array(4)),
                  numpy.array(4, dtype=object)):
            v = self.generate(a, 4, False).get()
            testing.assert_array_equal(numpy.sort(v), numpy.arange(4))

    def test_complex_p(self):
        rng = self.get_rng(cupy, testing.generate_seed())
        with pytest.raises(TypeError):
            rng.choice(2, p=numpy.array([0.5 + 2j, 0.5 - 2j]))

    def test_size(self):
        rng = self.get_rng(cupy, testing.generate_seed())
        assert rng.choice(5, numpy.array(2), False).shape == (2,)
        assert rng.choice(5, [2, 2], False).shape == (2, 2)
        for size in (True, 2.0):
            with pytest.raises(TypeError):
                rng.choice(5, size)
        for replace in (True, False):
            with pytest.raises(ValueError):
                rng.choice(5, (-1, -1), replace)
        # The number of samples, 2**64, would overflow a 64-bit product.
        with pytest.raises(ValueError):
            rng.choice(5, (2**32, 2**32), False)

    def test_p_tolerance(self):
        # As in NumPy, a float16 array may sum to 1 within float16 precision,
        # but a sequence of float16 values must sum to 1 in float64.
        rng = self.get_rng(cupy, testing.generate_seed())
        p = [numpy.float16(0.5), numpy.float16(0.49)]
        rng.choice(2, p=numpy.array(p))
        with pytest.raises(ValueError):
            rng.choice(2, p=p)


@testing.parameterize(
    {'a': 2**62},
    {'a': 2**62 + 1},
    {'a': 2**63 - 1},
)
@testing.fix_random()
class TestChoiceLargePopulation(GeneratorTestCase):

    target_method = 'choice'

    def test_unique(self):
        v = self.generate(self.a, 1000, False).get()
        assert ((0 <= v) & (v < self.a)).all()
        assert numpy.unique(v).size == v.size


@testing.fix_random()
class TestChoiceTooLargePopulation(GeneratorTestCase):

    def test_overflow(self):
        rng = self.get_rng(cupy, testing.generate_seed())
        for size in (1, 0):
            with pytest.raises(OverflowError):
                rng.choice(2**63, size, replace=False)


@testing.fix_random()
class TestChoiceRandomBits(GeneratorTestCase):

    def _rng(self):
        # The first entry gets the smallest 64 random bits, and the second
        # the largest.
        rng = self.get_rng(cupy, testing.generate_seed())
        rng._random_bits = lambda n: cupy.array(
            [0, 2**64 - 1], dtype=numpy.uint64)
        return rng

    def test_replace(self):
        p = cupy.full(4096, 1 / 4096)
        v = self._rng().choice(4096, 2, True, p)
        testing.assert_array_equal(v, [0, 4095])

    def test_replace_false(self):
        # Neither gets an infinite or a zero arrival time, which would put
        # the entry with the tiny weight first.
        v = self._rng().choice(2, 2, False, [1.0, 1e-300])
        testing.assert_array_equal(v, [0, 1])


@testing.fix_random()
class TestChoiceStatistical(GeneratorTestCase):

    target_method = 'choice'

    @_condition.repeat_with_success_at_least(10, 3)
    def test_replace(self):
        v = self.generate(3, 1000, True, [0.3, 0.3, 0.4]).get()
        counts = numpy.bincount(v, minlength=3)
        assert _hypothesis.chi_square_test(counts, [300, 300, 400])

    @_condition.repeat_with_success_at_least(10, 3)
    def test_replace_false_uniform(self):
        # Every ordered pair of distinct entries is equally likely.
        vals = cupy.stack(self.generate_many(4, 2, False, _count=1200)).get()
        counts = numpy.bincount(vals[:, 0] * 4 + vals[:, 1], minlength=16)
        assert (counts[::5] == 0).all()
        assert _hypothesis.chi_square_test(
            numpy.delete(counts, [0, 5, 10, 15]), numpy.full(12, 100))

    @_condition.repeat_with_success_at_least(10, 3)
    def test_replace_false_parity(self):
        # A sample of all entries but one decides the whole permutation.
        perms = self.generate_many(256, 256, False, _count=100)
        for v in self.generate_many(256, 255, False, _count=100):
            missing = cupy.setdiff1d(cupy.arange(256), v)
            perms.append(cupy.concatenate([v, missing]))
        assert _chi_square_parity(perms)

    @_condition.repeat_with_success_at_least(10, 3)
    def test_replace_false_weighted(self):
        # The ordered pair (i, j) is drawn with probability
        # p[i] * p[j] / (1 - p[i]).
        p = numpy.array([0.1, 0.2, 0.3, 0.4])
        vals = cupy.stack(
            self.generate_many(4, 2, False, p, _count=1000)).get()
        pairs = [(i, j) for i in range(4) for j in range(4) if i != j]
        counts = numpy.array([numpy.sum((vals[:, 0] == i) & (vals[:, 1] == j))
                              for i, j in pairs])
        expected = numpy.array([1000 * p[i] * p[j] / (1 - p[i])
                                for i, j in pairs])
        assert _hypothesis.chi_square_test(counts, expected)

    def test_replace_false_tiny_weight(self):
        # A tiny p must still rank after a large p and before a zero p.
        vals = self.generate_many(
            3, 2, False, [1.0, 0.0, 1e-310], _count=20)
        for v in vals:
            testing.assert_array_equal(v, [0, 2])


@testing.parameterize(
    {'a': 3.1, 'size': 1, 'replace': True, 'p': None},
    {'a': None, 'size': 1, 'replace': True, 'p': None},
    {'a': -3, 'size': 1, 'replace': True, 'p': None},
    {'a': 0, 'size': None, 'replace': True, 'p': None},
    {'a': [], 'size': 1, 'replace': True, 'p': None},
    {'a': 3, 'size': 1, 'replace': True, 'p': [[0.1, 0.2], [0.3, 0.4]]},
    {'a': 2, 'size': 1, 'replace': True, 'p': [0.1, 0.1, 0.8]},
    {'a': 3, 'size': 1, 'replace': True, 'p': [-0.1, 0.3, 0.8]},
    {'a': 3, 'size': 1, 'replace': True, 'p': [0.1, 0.1, 0.7]},
    {'a': 3, 'size': 1, 'replace': True, 'p': [0.5, numpy.nan, 0.5]},
    {'a': 3, 'size': 4, 'replace': False, 'p': None},
    {'a': 3, 'size': 2, 'replace': False, 'p': [0.0, 0.0, 1.0]},
)
@testing.fix_random()
class TestChoiceInvalid(GeneratorTestCase):

    def test_invalid(self):
        rng = self.get_rng(cupy, testing.generate_seed())
        with pytest.raises(ValueError):
            rng.choice(self.a, self.size, self.replace, self.p)


@testing.fix_random()
class TestPermutation(GeneratorTestCase):

    target_method = 'permutation'

    def test_int(self):
        for n in (0, 1, 5, 257, 10000):
            v = self.generate(n)
            assert v.dtype == numpy.int64
            testing.assert_array_equal(cupy.sort(v), cupy.arange(n))

    def test_array_is_copied(self):
        a = cupy.arange(10) * 2
        v = self.generate(a)
        testing.assert_array_equal(a, cupy.arange(10) * 2)
        testing.assert_array_equal(cupy.sort(v), a)

    def test_axis(self):
        a = cupy.arange(12).reshape(3, 4)
        v = self.generate(a, axis=-1)
        assert v.shape == (3, 4)
        # The columns are permuted together.
        testing.assert_array_equal(v, a[:, v[0]])

    def test_zero_dim(self):
        rng = self.get_rng(cupy, testing.generate_seed())
        with pytest.raises(numpy.exceptions.AxisError):
            rng.permutation(cupy.array(3))

    def test_empty(self):
        for x in (0, -3):
            v = self.generate(x)
            assert v.shape == (0,)
            assert v.dtype == numpy.int64
        assert self.generate(cupy.empty((0, 3)), axis=1).shape == (0, 3)

    @_condition.repeat_with_success_at_least(10, 3)
    def test_uniform(self):
        # Every order of three entries is equally likely.
        perms = list(itertools.permutations(range(3)))
        vals = [tuple(v.tolist())
                for v in self.generate_many(3, _count=600)]
        counts = numpy.array([vals.count(perm) for perm in perms])
        assert _hypothesis.chi_square_test(counts, numpy.full(6, 100))

    @_condition.repeat_with_success_at_least(10, 3)
    def test_parity(self):
        assert _chi_square_parity(self.generate_many(256, _count=200))


@testing.fix_random()
class TestShuffle(GeneratorTestCase):

    def _rngs(self):
        seed = testing.generate_seed()
        return self.get_rng(cupy, seed), self.get_rng(cupy, seed)

    def test_in_place(self):
        rng1, rng2 = self._rngs()
        a = cupy.arange(100)
        assert rng1.shuffle(a) is None
        assert (a != cupy.arange(100)).any()
        testing.assert_array_equal(cupy.sort(a), cupy.arange(100))
        b = cupy.arange(100)
        rng2.shuffle(b)
        testing.assert_array_equal(a, b)

    def test_axis(self):
        rng1, _ = self._rngs()
        a = cupy.arange(300).reshape(3, 100)
        rng1.shuffle(a, axis=1)
        assert (a[0] != cupy.arange(100)).any()
        testing.assert_array_equal(cupy.sort(a, axis=1),
                                   cupy.arange(300).reshape(3, 100))
        # The columns are shuffled together.
        testing.assert_array_equal(a, a[0] + cupy.arange(0, 300, 100)[:, None])

    def test_view(self):
        rng1, _ = self._rngs()
        base = cupy.arange(500).reshape(100, 5)
        rng1.shuffle(base[:, ::2])
        assert (base[:, 0] != cupy.arange(0, 500, 5)).any()
        testing.assert_array_equal(cupy.sort(base[:, 0]),
                                   cupy.arange(0, 500, 5))
        # The rows of the view are shuffled together, and the columns
        # outside it are untouched.
        testing.assert_array_equal(base[:, 2], base[:, 0] + 2)
        testing.assert_array_equal(base[:, 4], base[:, 0] + 4)
        testing.assert_array_equal(base[:, 1::2],
                                   cupy.arange(500).reshape(100, 5)[:, 1::2])

    def test_empty(self):
        rng1, _ = self._rngs()
        a = cupy.empty((0, 3))
        rng1.shuffle(a)
        assert a.shape == (0, 3)
        with pytest.raises(numpy.exceptions.AxisError):
            rng1.shuffle(a, axis=2)

    @_condition.repeat_with_success_at_least(10, 3)
    def test_parity(self):
        rng1, _ = self._rngs()
        perms = []
        for _ in range(200):
            a = cupy.arange(256)
            rng1.shuffle(a)
            perms.append(a.get())
        assert _chi_square_parity(perms)

    def test_invalid(self):
        rng1, _ = self._rngs()
        with pytest.raises(TypeError):
            rng1.shuffle(cupy.array(3))
        with pytest.raises(TypeError):
            rng1.shuffle([1, 2, 3])


@testing.parameterize(*testing.product({
    'bit_generator': ['XORWOW', 'MRG32k3a', 'Philox4x3210'],
}))
@testing.fix_random()
class TestPermutationsBitGenerators(unittest.TestCase):

    def _draw(self, seed):
        bit_generator = getattr(random._bit_generator, self.bit_generator)
        rng = cupy.random.Generator(bit_generator(seed=seed))
        p = cupy.arange(1, 101) / 5050
        a = cupy.arange(100)
        rng.shuffle(a)
        return [
            rng.choice(100, 10, False),
            rng.choice(100, 10, False, p),
            rng.choice(100, 10, True, p),
            rng.choice(100, 100, False),
            rng.permutation(100),
            a,
        ]

    def test_draws(self):
        seed = testing.generate_seed()
        vals = self._draw(seed)
        for v, w in zip(vals, self._draw(seed)):
            testing.assert_array_equal(v, w)
            assert ((0 <= v) & (v < 100)).all()
        for v in vals[:2]:
            assert numpy.unique(v.get()).size == 10
        for v in vals[3:]:
            testing.assert_array_equal(cupy.sort(v), cupy.arange(100))


@testing.slow
class TestLarge:
    @pytest.mark.thread_unsafe(reason="allocates large memory")
    def test_large(self):
        gen = random.Generator(random.XORWOW(1234))
        gen.random(2**31 + 1, dtype=cupy.int8)
