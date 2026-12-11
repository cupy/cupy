from __future__ import annotations

import contextlib
import functools
import math
import unittest
import warnings

import numpy as np
import pytest

import cupy
from cupy._core import _accelerator
from cupy.cuda import driver
from cupy.fft import config
from cupy.fft._fft import (_default_fft_func, _fft, _fftn,
                           _size_last_transform_axis)
from cupy import testing
from cupy.testing._loops import _wraps_partial


@testing.with_requires('numpy>=2.0')
@testing.parameterize(*testing.product({
    'name': ['fft2', 'ifft2', 'fftn', 'ifftn',
             'rfft2', 'irfft2', 'rfftn', 'irfftn'],
    'case': [
        ((3, 5), (4, -1), (-2, -1)),
        ((3, 5), (-1, -1), None),
        ((3, 5), (-1, 2), (1, 0)),
        ((3, 4, 5), (-1, 7, -1), (2, 0, 1)),
        ((3, 4, 5), (-1, 3), (0, 2)),
        ((5,), (-1,), (0,)),
    ],
    'order': ['C', 'F'],
    'enable_nd': [True, False],
}))
class TestFFTNegativeOneShape(unittest.TestCase):

    def setUp(self):
        self.planning_token = config._enable_nd_planning.set(self.enable_nd)

    def tearDown(self):
        config._enable_nd_planning.reset(self.planning_token)

    @testing.for_dtypes([np.float32, np.float64])
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-6,
                                 contiguous_check=False)
    def test_negative_one_shape(self, xp, dtype):
        shape, s, axes = self.case
        if not self.name.startswith('rfft'):
            dtype = np.dtype(dtype).char.upper()
        a = testing.shaped_random(shape, xp, dtype)
        a = xp.array(a, order=self.order)
        original = a.copy()
        # NumPy 2.0 deprecated axes=None with an explicit shape.
        if xp is np and axes is None:
            axes = tuple(range(-len(s), 0))
        result = getattr(xp.fft, self.name)(a, s=s, axes=axes)
        testing.assert_array_equal(a, original)
        return result


@pytest.fixture
def skip_forward_backward(request):
    if request.instance.norm in ('backward', 'forward'):
        if not (np.lib.NumpyVersion(np.__version__) >= '1.20.0'):
            pytest.skip('forward/backward is supported by NumPy 1.20+')


@contextlib.contextmanager
def use_nvmath_accelerator(enabled):
    old_accelerators = _accelerator.get_routine_accelerators()
    accelerators = [a for a in old_accelerators
                    if a != _accelerator.ACCELERATOR_NVMATH]
    if enabled:
        accelerators.append(_accelerator.ACCELERATOR_NVMATH)
    _accelerator.set_routine_accelerators(accelerators)
    try:
        yield
    finally:
        _accelerator.set_routine_accelerators(old_accelerators)


def nd_planning_states(states=[True, False], name='enable_nd'):
    """Decorator for parameterized tests with and without nd planning

    Tests are repeated with config.enable_nd_planning set to True and False

    Args:
         states(list of bool): The boolean cases to test.
         name(str): Argument name to which specified dtypes are passed.

    This decorator adds a keyword argument specified by ``name``
    to the test fixture. Then, it runs the fixtures in parallel
    by passing the each element of ``dtypes`` to the named
    argument.
    """
    def decorator(impl):
        @_wraps_partial(impl, name)
        def test_func(self, *args, **kw):
            # get original global planning state
            with pytest.warns(DeprecationWarning,
                              match='enable_nd_planning'):
                planning_state = config.enable_nd_planning
            try:
                for nd_planning in states:
                    try:
                        # enable or disable nd planning
                        with pytest.warns(DeprecationWarning,
                                          match='enable_nd_planning'):
                            config.enable_nd_planning = nd_planning

                        kw[name] = nd_planning
                        impl(self, *args, **kw)
                    except Exception:
                        print(name, 'is', nd_planning)
                        raise
            finally:
                # restore original global planning state
                with pytest.warns(DeprecationWarning,
                                  match='enable_nd_planning'):
                    config.enable_nd_planning = planning_state

        return test_func
    return decorator


def multi_gpu_config(gpu_configs=None):
    """Decorator for parameterized tests with different GPU configurations.

    Args:
        gpu_configs (list of list): The GPUs to test.

    .. notes:
        The decorated tests are skipped if no or only one GPU is available.
    """
    def decorator(impl):
        @functools.wraps(impl)
        def test_func(self, *args, **kw):
            use_multi_gpus = config._use_multi_gpus.get()
            _devices = config._devices.get()

            try:
                for gpus in gpu_configs:
                    try:
                        nGPUs = len(gpus)
                        assert nGPUs >= 2, 'Must use at least two gpus'
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                'ignore', 'Multi-GPU FFT is deprecated',
                                DeprecationWarning)
                            config.use_multi_gpus = True
                            config.set_cufft_gpus(gpus)

                        impl(self, *args, **kw)
                    except Exception:
                        print('GPU config is:', gpus)
                        raise
            finally:
                config._use_multi_gpus.set(use_multi_gpus)
                config._devices.set(_devices)

        return test_func
    return decorator


@pytest.mark.filterwarnings('ignore:.* is experimental:FutureWarning')
def test_multi_gpu_config_deprecated():
    use_multi_gpus = config._use_multi_gpus.get()
    _devices = config._devices.get()
    try:
        with pytest.warns(DeprecationWarning, match='Multi-GPU FFT'):
            config.use_multi_gpus = True
        with pytest.warns(DeprecationWarning, match='Multi-GPU FFT'):
            config.set_cufft_gpus([0, 1])
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            config.use_multi_gpus = False
    finally:
        config._use_multi_gpus.set(use_multi_gpus)
        config._devices.set(_devices)


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*testing.product({
    'n': [None, 0, 5, 10, 15],
    'shape': [(0,), (10, 0), (10,), (10, 10)],
    'norm': [None, 'backward', 'ortho', 'forward'],
}))
class TestFft:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.fft(a, n=self.n, norm=self.norm)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    # NumPy 1.17.0 and 1.17.1 raises ZeroDivisonError due to a bug
    @testing.with_requires('numpy!=1.17.0')
    @testing.with_requires('numpy!=1.17.1')
    def test_ifft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.ifft(a, n=self.n, norm=self.norm)


@testing.with_requires('numpy>=2.0')
@testing.parameterize(*testing.product({
    'shape': [(0, 10), (10, 0, 10), (10, 10), (10, 5, 10)],
    'data_order': ['F', 'C'],
    'axis': [0, 1, -1],
}))
class TestFftOrder:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        if self.data_order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.fft(a, axis=self.axis)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ifft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        if self.data_order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.ifft(a, axis=self.axis)


# Almost identical to the TestFft class, except that
# 1. multi-GPU cuFFT is used
# 2. the tested parameter combinations are adjusted to meet the requirements
@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*testing.product({
    'n': [None, 0, 64],
    'shape': [(0,), (0, 10), (64,), (4, 64)],
    'norm': [None, 'backward', 'ortho', 'forward'],
}))
@testing.multi_gpu(2)
@pytest.mark.skipif(cupy.cuda.runtime.is_hip,
                    reason='hipFFT does not support multi-GPU FFT')
class TestMultiGpuFft:

    @multi_gpu_config(gpu_configs=[[0, 1], [1, 0]])
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.fft(a, n=self.n, norm=self.norm)

    @multi_gpu_config(gpu_configs=[[0, 1], [1, 0]])
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    # NumPy 1.17.0 and 1.17.1 raises ZeroDivisonError due to a bug
    @testing.with_requires('numpy!=1.17.0')
    @testing.with_requires('numpy!=1.17.1')
    def test_ifft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.ifft(a, n=self.n, norm=self.norm)


# Almost identical to the TestFftOrder class, except that
# 1. multi-GPU cuFFT is used
# 2. the tested parameter combinations are adjusted to meet the requirements
@testing.with_requires('numpy>=2.0')
@testing.parameterize(*testing.product({
    'shape': [(10, 10), (10, 5, 10)],
    'data_order': ['F', 'C'],
    'axis': [0, 1, -1],
}))
@testing.multi_gpu(2)
@pytest.mark.skipif(cupy.cuda.runtime.is_hip,
                    reason='hipFFT does not support multi-GPU FFT')
class TestMultiGpuFftOrder:
    @multi_gpu_config(gpu_configs=[[0, 1], [1, 0]])
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        if self.data_order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.fft(a, axis=self.axis)

    @multi_gpu_config(gpu_configs=[[0, 1], [1, 0]])
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ifft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        if self.data_order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.ifft(a, axis=self.axis)


@testing.with_requires('numpy>=2.0')
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestDefaultPlanType:

    @nd_planning_states()
    def test_default_fft_func(self, enable_nd):
        # test cases where nd cuFFT plan is possible
        ca = cupy.ones((16, 16, 16))
        for axes in [(0, 1), (1, 2), None, (0, 1, 2)]:
            fft_func = _default_fft_func(ca, axes=axes)
            if enable_nd:
                # TODO(leofang): test newer ROCm versions
                if axes == (0, 1) and cupy.cuda.runtime.is_hip:
                    assert fft_func is _fft
                else:
                    assert fft_func is _fftn
            else:
                assert fft_func is _fft

        # only a single axis is transformed -> 1d plan preferred
        for axes in [(0, ), (1, ), (2, )]:
            assert _default_fft_func(ca, axes=axes) is _fft

        # non-contiguous axes -> nd plan not possible
        assert _default_fft_func(ca, axes=(0, 2)) is _fft

        # >3 axes transformed -> nd plan not possible
        ca = cupy.ones((2, 4, 6, 8))
        assert _default_fft_func(ca) is _fft

        # first or last axis not included -> nd plan not possible
        assert _default_fft_func(ca, axes=(1, )) is _fft

        # for rfftn
        ca = cupy.random.random((4, 2, 6))
        for s, axes in zip([(3, 4), None, (8, 7, 5)],
                           [(-2, -1), (0, 1), None]):
            fft_func = _default_fft_func(ca, s=s, axes=axes, value_type='R2C')
            if enable_nd:
                # TODO(leofang): test newer ROCm versions
                if axes == (0, 1) and cupy.cuda.runtime.is_hip:
                    assert fft_func is _fft
                else:
                    assert fft_func is _fftn
            else:
                assert fft_func is _fft

        # nd plan not possible if last axis is not 0 or ndim-1
        assert _default_fft_func(ca, axes=(2, 1), value_type='R2C') is _fft

        # for irfftn
        ca = cupy.random.random((4, 2, 6)).astype(cupy.complex128)
        for s, axes in zip([(3, 4), None, (8, 7, 5)],
                           [(-2, -1), (0, 1), None]):
            fft_func = _default_fft_func(ca, s=s, axes=axes, value_type='C2R')
            if enable_nd:
                # To get around hipFFT's bug, we don't use PlanNd for C2R
                # TODO(leofang): test newer ROCm versions
                if cupy.cuda.runtime.is_hip:
                    assert fft_func is _fft
                else:
                    assert fft_func is _fftn
            else:
                assert fft_func is _fft

        # nd plan not possible if last axis is not 0 or ndim-1
        assert _default_fft_func(ca, axes=(2, 1), value_type='C2R') is _fft


@testing.with_requires('numpy>=2.0')
@pytest.mark.skipif(10010 <= cupy.cuda.runtime.runtimeGetVersion() <= 11010,
                    reason='avoid a cuFFT bug (cupy/cupy#3777)')
@testing.slow
class TestFftAllocate:
    @pytest.mark.thread_unsafe(reason="does large allocations")
    def test_fft_allocate(self):
        # Check that a huge FFT succeeds when GPU memory is sufficient.
        # TODO(mizuno): Revisit this workaround after memory compaction is
        # implemented.
        pool = cupy.get_default_memory_pool()
        n = 100000007
        cupy.fft.config.clear_plan_cache()
        pool.free_all_blocks()
        free_memory, _ = cupy.cuda.Device().mem_info
        # Float32 input, complex64 input/output, and cuFFT's worst-case
        # workspace of eight complex64 arrays need n*(4 + 2*8 + 8*8) bytes
        # (~8.4 GB). Round up to 10 GiB for planning allocations and alignment.
        # https://docs.nvidia.com/cuda/cufft/index.html#fourier-transform-setup
        required_memory = 10 * 1024 ** 3
        if free_memory < required_memory:
            pytest.skip('Not enough GPU memory for cuFFT planning')

        b = cupy.empty(n, dtype=cupy.float32)
        try:
            cupy.fft.fft(b)
        finally:
            del b
            cupy.fft.config.clear_plan_cache()
            pool.free_all_blocks()


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': (1, 5), 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-1, -2)},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': None, 'axes': ()},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': (-2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -2, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': ()},
        {'shape': (2, 3, 4), 's': (2, 3), 'axes': (0, 1, 2)},
        {'shape': (2, 3, 4, 5), 's': None, 'axes': None},
        {'shape': (0, 5), 's': None, 'axes': None},
        {'shape': (2, 0, 5), 's': None, 'axes': None},
        {'shape': (0, 0, 5), 's': None, 'axes': None},
        {'shape': (3, 4), 's': (0, 5), 'axes': (-2, -1)},
        {'shape': (3, 4), 's': (1, 0), 'axes': (-2, -1)},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward']})
    )
))
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestFft2:

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fft2(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)

        with warnings.catch_warnings():
            # axis=None and s != None, NumPy 2.0
            warnings.simplefilter('ignore', DeprecationWarning)
            out = xp.fft.fft2(a, s=self.s, axes=self.axes, norm=self.norm)

        if self.axes is not None and not self.axes:
            assert out is a
            return out

        return out

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ifft2(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)

        with warnings.catch_warnings():
            # axis=None and s != None, NumPy 2.0
            warnings.simplefilter('ignore', DeprecationWarning)
            out = xp.fft.ifft2(a, s=self.s, axes=self.axes, norm=self.norm)

        if self.axes is not None and not self.axes:
            assert out is a
            return out

        return out


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': (1, 5), 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-1, -2)},
        {'shape': (3, 4), 's': None, 'axes': [-1, -2]},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': ()},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -2, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': ()},
        {'shape': (2, 3, 4), 's': (2, 3), 'axes': (0, 1, 2)},
        {'shape': (2, 3, 4), 's': (4, 3, 2), 'axes': (2, 0, 1)},
        {'shape': (2, 3, 4, 5), 's': None, 'axes': None},
        {'shape': (0, 5), 's': None, 'axes': None},
        {'shape': (2, 0, 5), 's': None, 'axes': None},
        {'shape': (0, 0, 5), 's': None, 'axes': None},
        # s coincides with shape as a raw tuple, but axes is not the
        # default order, so a real per-axis crop/pad is still required
        {'shape': (3, 2), 's': (3, 2), 'axes': (1, 0)},
        {'shape': (2, 3, 4), 's': (2, 3, 4), 'axes': (2, 1, 0)},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward']})
    )
))
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestFftn:

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fftn(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)

        with warnings.catch_warnings():
            # axis=None and s != None, NumPy 2.0
            warnings.simplefilter('ignore', DeprecationWarning)
            out = xp.fft.fftn(a, s=self.s, axes=self.axes, norm=self.norm)

        if self.axes is not None and not self.axes:
            assert out is a
            return out

        return out

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ifftn(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)

        with warnings.catch_warnings():
            # axis=None and s != None, NumPy 2.0
            warnings.simplefilter('ignore', DeprecationWarning)
            out = xp.fft.ifftn(a, s=self.s, axes=self.axes, norm=self.norm)

        if self.axes is not None and not self.axes:
            assert out is a
            return out

        return out


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': (1, 5), 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-1, -2)},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -2, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (2, 3), 'axes': (-2, -1)},
        {'shape': (2, 3, 4), 's': (2, 3), 'axes': (0, 1, 2)},
        {'shape': (0, 5), 's': None, 'axes': None},
        {'shape': (2, 0, 5), 's': None, 'axes': None},
        {'shape': (0, 0, 5), 's': None, 'axes': None},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward']})
    )
))
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestPlanCtxManagerFftn:

    @pytest.fixture(autouse=True)
    def skip_buggy(self):
        if cupy.cuda.runtime.is_hip:
            # TODO(leofang): test newer ROCm versions
            if (self.axes == (0, 1) and self.shape == (2, 3, 4)):
                pytest.skip("hipFFT's PlanNd for this case "
                            "is buggy, so Plan1d is generated "
                            "instead")

    @nd_planning_states()
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fftn(self, xp, dtype, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.fftn(a, s=self.s, axes=self.axes, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        plan = get_fft_plan(a, self.s, self.axes)
        with plan:
            return xp.fft.fftn(a, s=self.s, axes=self.axes, norm=self.norm)

    @nd_planning_states()
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ifftn(self, xp, dtype, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.ifftn(a, s=self.s, axes=self.axes, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        plan = get_fft_plan(a, self.s, self.axes)
        with plan:
            return xp.fft.ifftn(a, s=self.s, axes=self.axes, norm=self.norm)

    @nd_planning_states()
    @testing.for_complex_dtypes()
    def test_fftn_error_on_wrong_plan(self, dtype, enable_nd):
        if 0 in self.shape:
            pytest.skip('0 in shape')
        # This test ensures the context manager plan is picked up

        from cupyx.scipy.fftpack import get_fft_plan
        from cupy.fft import fftn
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd

        # can't get a plan, so skip
        if self.axes is not None:
            if self.s is not None:
                if len(self.s) != len(self.axes):
                    return
            elif len(self.shape) != len(self.axes):
                return

        a = testing.shaped_random(self.shape, cupy, dtype)
        bad_in_shape = tuple(2*i for i in self.shape)
        if self.s is None:
            bad_out_shape = bad_in_shape
        else:
            bad_out_shape = tuple(2*i for i in self.s)
        b = testing.shaped_random(bad_in_shape, cupy, dtype)
        plan_wrong = get_fft_plan(b, bad_out_shape, self.axes)

        with pytest.raises(ValueError) as ex, plan_wrong:
            fftn(a, s=self.s, axes=self.axes, norm=self.norm)
        # targeting a particular error
        assert 'The cuFFT plan and a.shape do not match' in str(ex.value)


def test_plan_nd_reuse_across_logical_batch_shapes():
    from cupyx.scipy.fftpack import get_fft_plan

    a = testing.shaped_random((2, 3, 8), cupy, cupy.float32)
    plan = get_fft_plan(a, axes=(1, 2), value_type='R2C')

    b = testing.shaped_random((1, 2, 3, 8), cupy, cupy.float32)
    with plan:
        actual = cupy.fft.rfftn(b, axes=(2, 3))
    expected = np.fft.rfftn(cupy.asnumpy(b), axes=(2, 3))

    assert actual.shape == (1, 2, 3, 5)
    testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-7)


def test_plan_nd_cache_reuse_across_logical_batch_shapes():
    cache = config.get_plan_cache()
    cache.clear()
    try:
        a = testing.shaped_random((2, 3, 8), cupy, cupy.float32)
        cupy.fft.rfftn(a, axes=(1, 2))
        assert cache.get_curr_size() == 1
        cached_plan = next(iter(cache))[1].plan

        b = testing.shaped_random((1, 2, 3, 8), cupy, cupy.float32)
        actual = cupy.fft.rfftn(b, axes=(2, 3))
        expected = np.fft.rfftn(cupy.asnumpy(b), axes=(2, 3))

        assert cache.get_curr_size() == 1
        assert next(iter(cache))[1].plan is cached_plan
        assert actual.shape == (1, 2, 3, 5)
        testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-7)
    finally:
        cache.clear()


def test_plan_nd_reuse_across_array_orders():
    from cupyx.scipy.fftpack import get_fft_plan

    a = testing.shaped_random((2, 3), cupy, cupy.complex64)
    plan = get_fft_plan(a)

    b = cupy.asfortranarray(
        testing.shaped_random((3, 2), cupy, cupy.complex64))
    with plan:
        actual = cupy.fft.fftn(b)
    expected = np.fft.fftn(cupy.asnumpy(b))

    assert actual.flags.f_contiguous
    testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-7)


def test_plan_nd_rejects_f_order_real_transform():
    from cupyx.scipy.fftpack import get_fft_plan

    a = testing.shaped_random((4, 4), cupy, cupy.float32)
    plan = get_fft_plan(a, value_type='R2C')
    b = cupy.asfortranarray(a)

    with pytest.raises(ValueError):
        with plan:
            cupy.fft.rfftn(b)


@pytest.mark.parametrize('api', ['old', 'new'])
def test_plan_nd_init_api(api):
    # Test that PlanNd constructor accepts order, last_axis, and last_size.
    from cupy.cuda.cufft import PlanNd, CUFFT_R2C
    from cupy.fft._fft import _get_cufft_plan_nd_args

    a = testing.shaped_random((2, 3, 8), cupy, cupy.float32)
    axes = (1, 2)
    # Get correct args via private helper (order is just checked)
    relevant_args = _get_cufft_plan_nd_args(
        a.shape, CUFFT_R2C, axes=axes, order='C', out_size=5)
    # But additionally pass order, last_axis, and last_size to test old API.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', 'Direct instantiation', DeprecationWarning)
        if api == 'old':
            plan = PlanNd(*relevant_args, 'C', 2, 5)
        else:
            plan = PlanNd(*relevant_args)

    # These are not relevant and could probably be removed:
    assert plan.order == ('C' if api == 'old' else None)
    assert plan.last_axis == (2 if api == 'old' else None)
    assert plan.last_size == (5 if api == 'old' else None)

    # get/check_output_array are unused by CuPy and need last_axis/last_size.
    out = cupy.empty((2, 3, 5), cupy.complex64)
    if api == 'old':
        assert plan.get_output_array(a).shape == out.shape
        assert plan.get_output_array(a).dtype == out.dtype
        plan.check_output_array(a, out)
        with pytest.raises(ValueError):
            plan.check_output_array(a, cupy.empty((2, 3, 8), cupy.complex64))
    else:
        with pytest.raises(RuntimeError):
            plan.get_output_array(a)
        with pytest.raises(RuntimeError):
            plan.check_output_array(a, out)

    with plan:
        cupy.fft.rfftn(a, axes=axes)


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*testing.product({
    'n': [None, 5, 10, 15],
    'shape': [(10,), ],
    'norm': [None, 'backward', 'ortho', 'forward'],
}))
class TestPlanCtxManagerFft:

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.fft(a, n=self.n, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        shape = (self.n,) if self.n is not None else None
        plan = get_fft_plan(a, shape=shape)
        assert isinstance(plan, cupy.cuda.cufft.Plan1d)
        with plan:
            return xp.fft.fft(a, n=self.n, norm=self.norm)

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ifft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.ifft(a, n=self.n, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        shape = (self.n,) if self.n is not None else None
        plan = get_fft_plan(a, shape=shape)
        assert isinstance(plan, cupy.cuda.cufft.Plan1d)
        with plan:
            return xp.fft.ifft(a, n=self.n, norm=self.norm)

    @testing.for_complex_dtypes()
    def test_fft_error_on_wrong_plan(self, dtype):
        # This test ensures the context manager plan is picked up

        from cupyx.scipy.fftpack import get_fft_plan
        from cupy.fft import fft

        a = testing.shaped_random(self.shape, cupy, dtype)
        bad_shape = tuple(5*i for i in self.shape)
        b = testing.shaped_random(bad_shape, cupy, dtype)
        plan_wrong = get_fft_plan(b)
        assert isinstance(plan_wrong, cupy.cuda.cufft.Plan1d)

        with pytest.raises(ValueError) as ex, plan_wrong:
            fft(a, n=self.n, norm=self.norm)
        # targeting a particular error
        assert 'Target array size does not match the plan.' in str(ex.value)


# Almost identical to the TestPlanCtxManagerFft class, except that
# 1. multi-GPU cuFFT is used
# 2. the tested parameter combinations are adjusted to meet the requirements
@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*testing.product({
    'n': [None, 64],
    'shape': [(64,), (128,)],
    'norm': [None, 'backward', 'ortho', 'forward', ''],
}))
@testing.multi_gpu(2)
@pytest.mark.skipif(cupy.cuda.runtime.is_hip,
                    reason='hipFFT does not support multi-GPU FFT')
class TestMultiGpuPlanCtxManagerFft:

    @multi_gpu_config(gpu_configs=[[0, 1], [1, 0]])
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_fft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.fft(a, n=self.n, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        shape = (self.n,) if self.n is not None else None
        plan = get_fft_plan(a, shape=shape)
        assert isinstance(plan, cupy.cuda.cufft.Plan1d)
        with plan:
            return xp.fft.fft(a, n=self.n, norm=self.norm)

    @multi_gpu_config(gpu_configs=[[0, 1], [1, 0]])
    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ifft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.ifft(a, n=self.n, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        shape = (self.n,) if self.n is not None else None
        plan = get_fft_plan(a, shape=shape)
        assert isinstance(plan, cupy.cuda.cufft.Plan1d)
        with plan:
            return xp.fft.ifft(a, n=self.n, norm=self.norm)

    @multi_gpu_config(gpu_configs=[[0, 1], [1, 0]])
    @testing.for_complex_dtypes()
    def test_fft_error_on_wrong_plan(self, dtype):
        # This test ensures the context manager plan is picked up

        from cupyx.scipy.fftpack import get_fft_plan
        from cupy.fft import fft

        a = testing.shaped_random(self.shape, cupy, dtype)
        bad_shape = tuple(4*i for i in self.shape)
        b = testing.shaped_random(bad_shape, cupy, dtype)
        plan_wrong = get_fft_plan(b)
        assert isinstance(plan_wrong, cupy.cuda.cufft.Plan1d)

        with pytest.raises(ValueError) as ex, plan_wrong:
            fft(a, n=self.n, norm=self.norm)
        # targeting a particular error
        if self.norm == '':
            # if norm is invalid, we still get ValueError, but it's raised
            # when checking norm, earlier than the plan check
            return  # skip
        assert 'Target array size does not match the plan.' in str(ex.value)


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-1, -2)},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, None), 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -2, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4, 5), 's': None, 'axes': (-3, -2, -1)},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward', '']})
    )
))
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestFftnContiguity:

    @pytest.fixture(autouse=True)
    def disable_nvmath(self):
        # Contiguity guarantees tested here are specific to native _fftn.
        with use_nvmath_accelerator(False):
            yield

    @nd_planning_states([True])
    @testing.for_all_dtypes()
    def test_fftn_orders(self, dtype, enable_nd):
        for order in ['C', 'F']:
            a = testing.shaped_random(self.shape, cupy, dtype)
            if order == 'F':
                a = cupy.asfortranarray(a)
            out = cupy.fft.fftn(a, s=self.s, axes=self.axes)

            fft_func = _default_fft_func(a, s=self.s, axes=self.axes)
            if fft_func is _fftn:
                # nd plans have output with contiguity matching the input
                assert out.flags.c_contiguous == a.flags.c_contiguous
                assert out.flags.f_contiguous == a.flags.f_contiguous
            else:
                # 1d planning case doesn't guarantee preserved contiguity
                pass

    @nd_planning_states([True])
    @testing.for_all_dtypes()
    def test_ifftn_orders(self, dtype, enable_nd):
        for order in ['C', 'F']:

            a = testing.shaped_random(self.shape, cupy, dtype)
            if order == 'F':
                a = cupy.asfortranarray(a)
            out = cupy.fft.ifftn(a, s=self.s, axes=self.axes)

            fft_func = _default_fft_func(a, s=self.s, axes=self.axes)
            if fft_func is _fftn:
                # nd plans have output with contiguity matching the input
                assert out.flags.c_contiguous == a.flags.c_contiguous
                assert out.flags.f_contiguous == a.flags.f_contiguous
            else:
                # 1d planning case doesn't guarantee preserved contiguity
                pass


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*testing.product({
    'n': [None, 5, 10, 15],
    'shape': [(10,), (10, 10)],
    'norm': [None, 'backward', 'ortho', 'forward', ''],
}))
class TestRfft:

    @testing.for_all_dtypes(no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_rfft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.rfft(a, n=self.n, norm=self.norm)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_irfft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        out = xp.fft.irfft(a, n=self.n, norm=self.norm)
        return out


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*testing.product({
    'n': [None, 5, 10, 15],
    'shape': [(10,)],
    'norm': [None, 'backward', 'ortho', 'forward'],
}))
class TestPlanCtxManagerRfft:

    @testing.for_all_dtypes(no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_rfft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.rfft(a, n=self.n, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        shape = (self.n,) if self.n is not None else None
        plan = get_fft_plan(a, shape=shape, value_type='R2C')
        assert isinstance(plan, cupy.cuda.cufft.Plan1d)
        with plan:
            return xp.fft.rfft(a, n=self.n, norm=self.norm)

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_irfft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.irfft(a, n=self.n, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        shape = (self.n,) if self.n is not None else None
        plan = get_fft_plan(a, shape=shape, value_type='C2R')
        assert isinstance(plan, cupy.cuda.cufft.Plan1d)
        with plan:
            return xp.fft.irfft(a, n=self.n, norm=self.norm)

    @testing.for_all_dtypes(no_complex=True)
    def test_rfft_error_on_wrong_plan(self, dtype):
        # This test ensures the context manager plan is picked up

        from cupyx.scipy.fftpack import get_fft_plan
        from cupy.fft import rfft

        a = testing.shaped_random(self.shape, cupy, dtype)
        bad_shape = tuple(5*i for i in self.shape)
        b = testing.shaped_random(bad_shape, cupy, dtype)
        plan_wrong = get_fft_plan(b, value_type='R2C')
        assert isinstance(plan_wrong, cupy.cuda.cufft.Plan1d)

        with pytest.raises(ValueError) as ex, plan_wrong:
            rfft(a, n=self.n, norm=self.norm)
        # targeting a particular error
        assert 'Target array size does not match the plan.' in str(ex.value)


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': (1, 5), 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-1, -2)},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -2, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (2, 3), 'axes': (0, 1, 2)},
        {'shape': (2, 3, 4, 5), 's': None, 'axes': None},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward', '']})
    )
))
class TestRfft2:

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes(no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_rfft2(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.rfft2(a, s=self.s, axes=self.axes, norm=self.norm)

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_irfft2(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        if (10020 >= cupy.cuda.runtime.runtimeGetVersion() >= 10010
                and int(cupy.cuda.device.get_compute_capability()) < 70
                and _size_last_transform_axis(
                    self.shape, self.s, self.axes) == 2):
            pytest.skip('work-around for cuFFT issue')
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.irfft2(a, s=self.s, axes=self.axes, norm=self.norm)


@testing.with_requires('numpy>=2.0')
@testing.parameterize(
    {'shape': (3, 4), 's': None, 'axes': (), 'norm': None},
    {'shape': (2, 3, 4), 's': None, 'axes': (), 'norm': None},
)
class TestRfft2EmptyAxes:

    @testing.for_all_dtypes(no_complex=True)
    def test_rfft2(self, dtype):
        for xp in (np, cupy):
            a = testing.shaped_random(self.shape, xp, dtype)
            with pytest.raises(IndexError):
                xp.fft.rfft2(a, s=self.s, axes=self.axes, norm=self.norm)

    @testing.for_all_dtypes()
    def test_irfft2(self, dtype):
        for xp in (np, cupy):
            a = testing.shaped_random(self.shape, xp, dtype)
            with pytest.raises(IndexError):
                xp.fft.irfft2(a, s=self.s, axes=self.axes, norm=self.norm)


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': (1, 5), 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-1, -2)},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -2, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (2, 3), 'axes': (0, 1, 2)},
        {'shape': (2, 3, 4, 5), 's': None, 'axes': None},
        # s coincides with shape as a raw tuple, but axes is not the
        # default order, so a real per-axis crop/pad is still required
        {'shape': (3, 2), 's': (3, 2), 'axes': (1, 0)},
        {'shape': (2, 3, 4), 's': (2, 3, 4), 'axes': (2, 1, 0)},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward', '']})
    )
))
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestRfftn:

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes(no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_rfftn(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.rfftn(a, s=self.s, axes=self.axes, norm=self.norm)

    @nd_planning_states()
    @testing.for_orders('CF')
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_irfftn(self, xp, dtype, order, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        if (10020 >= cupy.cuda.runtime.runtimeGetVersion() >= 10010
                and int(cupy.cuda.device.get_compute_capability()) < 70
                and _size_last_transform_axis(
                    self.shape, self.s, self.axes) == 2):
            pytest.skip('work-around for cuFFT issue')
        a = testing.shaped_random(self.shape, xp, dtype)
        if order == 'F':
            a = xp.asfortranarray(a)
        return xp.fft.irfftn(a, s=self.s, axes=self.axes, norm=self.norm)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offset', [0, 1])
@pytest.mark.parametrize('ndim', [1, 3])
@pytest.mark.parametrize('layout', ['view', 'strided', 'pointer'])
def test_rfft_input_alignment(
        dtype: type[np.float32 | np.float64], offset: int, ndim: int,
        layout: str) -> None:
    shape: tuple[int, ...] = (35,) * ndim
    backing: cupy.ndarray
    x: cupy.ndarray
    if layout == 'view':
        backing = cupy.ones(shape=(2,) + shape, dtype=dtype)
        x = backing[offset]
    elif layout == 'strided':
        backing = cupy.ones(shape=shape[:-1] + (2 * shape[-1],), dtype=dtype)
        x = backing[..., offset::2]
    else:
        backing = cupy.ones(shape=math.prod(shape) + 1, dtype=dtype)
        x = cupy.ndarray(
            shape=shape, dtype=dtype,
            memptr=backing.data + offset * backing.itemsize)
    assert x.data.ptr % (2 * x.itemsize) == offset * x.itemsize

    out: cupy.ndarray = (
        cupy.fft.rfft(x) if ndim == 1 else cupy.fft.rfftn(x))
    expected: np.ndarray = np.fft.rfftn(np.ones(shape=shape, dtype=dtype))
    testing.assert_allclose(
        actual=out, desired=expected,
        rtol=1e-5 if dtype is np.float32 else 1e-12,
        atol=1e-3 if dtype is np.float32 else 1e-9)
    testing.assert_array_equal(
        actual=backing, desired=np.ones(shape=backing.shape, dtype=dtype))


# Only those tests in which a legit plan can be obtained are kept
@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': (1, 5), 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (2, 3), 'axes': (0, 1, 2)},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward']})
    )
))
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestPlanCtxManagerRfftn:

    @pytest.fixture(autouse=True)
    def skip_buggy(self):
        if cupy.cuda.runtime.is_hip:
            # TODO(leofang): test newer ROCm versions
            if (self.axes == (0, 1) and self.shape == (2, 3, 4)):
                pytest.skip("hipFFT's PlanNd for this case "
                            "is buggy, so Plan1d is generated "
                            "instead")

    @nd_planning_states()
    @testing.for_all_dtypes(no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_rfftn(self, xp, dtype, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)

        if xp is np:
            return xp.fft.rfftn(a, s=self.s, axes=self.axes, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        plan = get_fft_plan(a, self.s, self.axes, value_type='R2C')
        with plan:
            return xp.fft.rfftn(a, s=self.s, axes=self.axes, norm=self.norm)

    @pytest.mark.skipif(cupy.cuda.runtime.is_hip,
                        reason="hipFFT's PlanNd for C2R is buggy")
    @nd_planning_states()
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_irfftn(self, xp, dtype, enable_nd):
        with pytest.warns(DeprecationWarning, match='enable_nd_planning'):
            assert config.enable_nd_planning == enable_nd
        a = testing.shaped_random(self.shape, xp, dtype)
        if xp is np:
            return xp.fft.irfftn(a, s=self.s, axes=self.axes, norm=self.norm)

        from cupyx.scipy.fftpack import get_fft_plan
        plan = get_fft_plan(a, self.s, self.axes, value_type='C2R')
        with plan:
            return xp.fft.irfftn(a, s=self.s, axes=self.axes, norm=self.norm)

    # TODO(leofang): write test_rfftn_error_on_wrong_plan()?


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*(
    testing.product_dict([
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (3, 4), 's': None, 'axes': (-2, -1)},
        {'shape': (3, 4), 's': None, 'axes': (-1, -2)},
        {'shape': (3, 4), 's': None, 'axes': (0,)},
        {'shape': (3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4), 's': (1, 4, 10), 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-3, -2, -1)},
        {'shape': (2, 3, 4), 's': None, 'axes': (-1, -2, -3)},
        {'shape': (2, 3, 4), 's': None, 'axes': (0, 1)},
        {'shape': (2, 3, 4), 's': None, 'axes': None},
        {'shape': (2, 3, 4, 5), 's': None, 'axes': None},
    ],
        testing.product({'norm': [None, 'backward', 'ortho', 'forward']})
    )
))
@pytest.mark.thread_unsafe(reason="`nd_planning_states` is not thread-safe")
class TestRfftnContiguity:

    @pytest.fixture(autouse=True)
    def use_native_path(self):
        # These assertions describe CuPy's own N-D plans. nvmath picks an
        # optimized output layout instead, which CuPy does not guarantee
        # either way, so pin the path rather than the layout.
        with use_nvmath_accelerator(False):
            yield

    @nd_planning_states([True])
    @testing.for_float_dtypes()
    def test_rfftn_orders(self, dtype, enable_nd):
        for order in ['C', 'F']:
            a = testing.shaped_random(self.shape, cupy, dtype)
            if order == 'F':
                a = cupy.asfortranarray(a)
            out = cupy.fft.rfftn(a, s=self.s, axes=self.axes)

            fft_func = _default_fft_func(a, s=self.s, axes=self.axes,
                                         value_type='R2C')
            if fft_func is _fftn:
                # nd plans have output with contiguity matching the input
                assert out.flags.c_contiguous == a.flags.c_contiguous
                assert out.flags.f_contiguous == a.flags.f_contiguous
            else:
                # 1d planning case doesn't guarantee preserved contiguity
                pass

    @nd_planning_states([True])
    @testing.for_all_dtypes()
    def test_ifftn_orders(self, dtype, enable_nd):
        for order in ['C', 'F']:

            a = testing.shaped_random(self.shape, cupy, dtype)
            if order == 'F':
                a = cupy.asfortranarray(a)
            out = cupy.fft.irfftn(a, s=self.s, axes=self.axes)

            fft_func = _default_fft_func(a, s=self.s, axes=self.axes,
                                         value_type='C2R')
            if fft_func is _fftn:
                # nd plans have output with contiguity matching the input
                assert out.flags.c_contiguous == a.flags.c_contiguous
                assert out.flags.f_contiguous == a.flags.f_contiguous
            else:
                # 1d planning case doesn't guarantee preserved contiguity
                pass


@testing.with_requires('numpy>=2.0')
@testing.parameterize(
    {'shape': (3, 4), 's': None, 'axes': (), 'norm': None},
    {'shape': (2, 3, 4), 's': None, 'axes': (), 'norm': None},
)
class TestRfftnEmptyAxes:

    @testing.for_all_dtypes(no_complex=True)
    def test_rfftn(self, dtype):
        for xp in (np, cupy):
            a = testing.shaped_random(self.shape, xp, dtype)
            with pytest.raises(IndexError):
                xp.fft.rfftn(a, s=self.s, axes=self.axes, norm=self.norm)

    @testing.for_all_dtypes()
    def test_irfftn(self, dtype):
        for xp in (np, cupy):
            a = testing.shaped_random(self.shape, xp, dtype)
            with pytest.raises(IndexError):
                xp.fft.irfftn(a, s=self.s, axes=self.axes, norm=self.norm)


@testing.with_requires('numpy>=2.0')
@pytest.mark.usefixtures('skip_forward_backward')
@testing.parameterize(*testing.product({
    'n': [None, 5, 10, 15],
    'shape': [(10,), (10, 10)],
    'norm': [None, 'backward', 'ortho', 'forward'],
}))
class TestHfft:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_hfft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        out = xp.fft.hfft(a, n=self.n, norm=self.norm)
        return out

    @testing.for_all_dtypes(no_complex=True)
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, accept_error=ValueError,
                                 contiguous_check=False)
    def test_ihfft(self, xp, dtype):
        a = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.ihfft(a, n=self.n, norm=self.norm)


@testing.with_requires('numpy>=2.0')
@testing.parameterize(
    {'n': 1, 'd': 1},
    {'n': 10, 'd': 0.5},
    {'n': 100, 'd': 2},
)
class TestFftfreq:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, contiguous_check=False)
    def test_fftfreq(self, xp, dtype):
        return xp.fft.fftfreq(self.n, self.d)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, contiguous_check=False)
    def test_rfftfreq(self, xp, dtype):
        return xp.fft.rfftfreq(self.n, self.d)


@testing.with_requires('numpy>=2.0')
@testing.parameterize(
    {'shape': (5,), 'axes': None},
    {'shape': (5,), 'axes': 0},
    {'shape': (10,), 'axes': None},
    {'shape': (10,), 'axes': 0},
    {'shape': (10, 10), 'axes': None},
    {'shape': (10, 10), 'axes': 0},
    {'shape': (10, 10), 'axes': (0, 1)},
)
class TestFftshift:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, contiguous_check=False)
    def test_fftshift(self, xp, dtype):
        x = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.fftshift(x, self.axes)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-7, contiguous_check=False)
    def test_ifftshift(self, xp, dtype):
        x = testing.shaped_random(self.shape, xp, dtype)
        return xp.fft.ifftshift(x, self.axes)


class TestThreading:

    def test_threading1(self):
        import threading
        from cupy.cuda.cufft import get_current_plan

        def thread_get_curr_plan():
            cupy.cuda.Device().use()
            return get_current_plan()

        new_thread = threading.Thread(target=thread_get_curr_plan)
        new_thread.start()

    def test_threading2(self):
        import threading

        a = cupy.arange(100, dtype=cupy.complex64).reshape(10, 10)

        def thread_do_fft():
            cupy.cuda.Device().use()
            b = cupy.fft.fftn(a)
            return b

        new_thread = threading.Thread(target=thread_do_fft)
        new_thread.start()


@pytest.mark.skipif(
    not driver._is_cuda_python(), reason='requires a CUDA-Python build')
@pytest.mark.thread_unsafe(reason='mutates the global accelerators')
class TestNvmathAccelerator:

    @pytest.fixture(autouse=True)
    def clear_cache(self):
        cache = config.get_plan_cache()
        try:
            yield
        finally:
            cache.clear()

    def test_nvmath_accelerator_selects_the_path(self):
        from cupy.fft import _fft_nvmath

        cache = config.get_plan_cache()
        a = testing.shaped_random((16,), cupy, cupy.complex64)

        cache.clear()
        with use_nvmath_accelerator(True):
            cupy.fft.fft(a)
        assert cache.get_curr_size() == 1
        assert isinstance(next(iter(cache))[1].plan, _fft_nvmath.CachedFFT)

        cache.clear()
        with use_nvmath_accelerator(False):
            cupy.fft.fft(a)
        assert cache.get_curr_size() == 1
        assert isinstance(next(iter(cache))[1].plan, cupy.cuda.cufft.Plan1d)
