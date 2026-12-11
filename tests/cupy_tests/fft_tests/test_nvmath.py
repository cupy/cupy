from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import Mock
import warnings

import numpy as np
import pytest

import cupy
from cupy import testing
from cupy.cuda import driver
from cupy.fft import config

from .test_fft import use_nvmath_accelerator

is_cuda_python = driver._is_cuda_python()


@pytest.fixture
def adapter():
    pytest.importorskip('nvmath.fft')
    from cupy.fft import _fft_nvmath
    return _fft_nvmath


def _create_key(adapter, operand, axes, fft_type, execution_device_id,
                overwrite=False):
    return adapter._create_key_from_metadata_uncached(
        operand.shape, operand.strides, operand.dtype,
        operand.data.device_id, axes, fft_type, execution_device_id,
        overwrite)


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
@pytest.mark.parametrize('accelerators,uses_nvmath', [
    (None, True),  # The default enables nvmath.
    ('nvmath', True),
    ('cub', False),
    ('', False),
])
def test_nvmath_lazy_import(accelerators, uses_nvmath):
    code = (
        'import sys, cupy\n'
        'assert "cupy.fft._fft_nvmath" not in sys.modules\n'
        'assert "nvmath" not in sys.modules\n'
        'cupy.fft.fft(cupy.empty((16,), dtype=cupy.complex64))\n'
        f'assert ("cupy.fft._fft_nvmath" in sys.modules) == {uses_nvmath}\n'
        f'assert ("nvmath" in sys.modules) == {uses_nvmath}\n'
    )
    env = os.environ.copy()
    env.pop('CUPY_ACCELERATORS', None)
    if accelerators is not None:
        env['CUPY_ACCELERATORS'] = accelerators
    subprocess.run([sys.executable, '-c', code], check=True, env=env)


@pytest.mark.parametrize('ndim,axes,expected', [
    (1, None, (0,)),
    (2, (0, 1), (0, 1)),
    (3, (-3, -2, -1), (0, 1, 2)),
    (2, [-2, -1], (0, 1)),
    (3, (-1,), (2,)),
    (3, (np.int64(-1),), (2,)),
    (3, (2, 0), (2, 0)),
    (3, (), ()),
    (3, (0, -3), None),
    (2, (2,), None),
    (2, (-3,), None),
    (3, -1, None),
    (2, 2, None),
    (3, (1.0,), None),
    (3, ((0, 1),), None),
    (3, (None,), None),
    (3, (np.array([0]),), None),
    (3, np.array([0, 1]), None),
    (4, None, (0, 1, 2, 3)),
    (4, (0, 1, 2, 3), (0, 1, 2, 3)),
    (5, (4, 0, -2, 1), (4, 0, 3, 1)),
    (0, None, ()),
    (0, (0,), None),
])
def test_normalize_axes(adapter, ndim, axes, expected):
    assert adapter._normalize_axes(ndim, axes) == expected


@pytest.mark.parametrize('ndim,axes,s,expected', [
    (3, None, (None, None), (1, 2)),
    (3, None, (), ()),
    (2, None, (1, 2, 3), None),
    (3, [2, 0], (4, None), (2, 0)),
    (3, (0, 1), (4,), None),
    (3, (0,), 4, None),
])
def test_normalize_axes_with_shape(adapter, ndim, axes, s, expected):
    assert adapter._normalize_axes(ndim, axes, s) == expected


@pytest.mark.parametrize('shape,s,axes,fft_type,expected', [
    ((4, 16), (None,), (1,), 'C2C', True),
    ((4, 16), (8,), (1,), 'C2C', False),
    ((4, 16), (16.0,), (1,), 'C2C', False),
    ((4, 16), (np.int64(16),), (1,), 'C2C', True),
    ((4, 16), (np.array([16, 32]),), (1,), 'C2C', False),
    ((4, 9), (16,), (1,), 'C2R', True),
    ((4, 9), (17,), (1,), 'C2R', False),
    # s[-1] pairs with axes[-1], not with the array's last axis.
    ((9, 4), (4, 16), (1, 0), 'C2R', True),
])
def test_is_default_shape(adapter, shape, s, axes, fft_type, expected):
    assert adapter._is_default_shape(shape, s, axes, fft_type) is expected


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
@pytest.mark.parametrize('name,dtype', [
    ('fft', cupy.complex64),
    ('ifft', cupy.complex64),
    ('rfft', cupy.float32),
    ('irfft', cupy.complex64),
])
@pytest.mark.parametrize('axis', [(0, 1), None, 0.0])
def test_1d_fft_rejects_invalid_axis(name, dtype, axis):
    a = cupy.empty((4, 8), dtype=dtype)
    with pytest.raises(TypeError):
        getattr(cupy.fft, name)(a, axis=axis)


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
@pytest.mark.parametrize('name,dtype', [
    ('fft2', cupy.complex64),
    ('ifft2', cupy.complex64),
    ('fftn', cupy.complex64),
    ('ifftn', cupy.complex64),
    ('rfft2', cupy.float32),
    ('irfft2', cupy.complex64),
    ('rfftn', cupy.float32),
    ('irfftn', cupy.complex64),
])
@pytest.mark.parametrize('axes', [-1, 0, (0.0,)])
def test_nd_fft_rejects_invalid_axes(name, dtype, axes):
    a = cupy.empty((4, 8), dtype=dtype)
    with pytest.raises(TypeError):
        getattr(cupy.fft, name)(a, axes=axes)


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
@pytest.mark.parametrize('shape,axes', [((4, 1), (-1,)), ((1, 4), (1, 0))])
def test_c2r_length_one_last_axis_falls_back_silently(adapter, shape, axes):
    a = cupy.empty(shape, dtype=cupy.complex64)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert adapter._try_use_nvmath(
            a, None, axes, None,
            fft_type='C2R', fft_direction='inverse') is None


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
def test_array_in_s_falls_back(adapter):
    # Native CuPy raises for such s, as NumPy does.
    a = cupy.empty((4, 8), dtype=cupy.complex64)
    assert adapter._try_use_nvmath(
        a, (np.array([4, 8]),), (-1,), None,
        fft_type='C2C', fft_direction='forward') is None


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
def test_stream_capture_falls_back_silently(adapter):
    a = cupy.empty((4, 16), dtype=cupy.complex64)
    stream = cupy.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture(
            mode=cupy.cuda.runtime.streamCaptureModeThreadLocal)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                assert adapter._try_use_nvmath(
                    a, None, (-1,), None,
                    fft_type='C2C', fft_direction='forward') is None
        finally:
            stream.end_capture()


@pytest.mark.parametrize('shape,axes,kind,scaling,expected', [
    ((4, 8, 16), (1, 2), 'C2C', 'N', 128),
    ((4, 8, 16), (0, 2), 'R2C', 'N', 64),
    ((4, 8, 9), (1, 2), 'C2R', 'N', 128),
    ((4, 8, 9), (2, 0), 'C2R', 'N', 54),
    ((4, 8, 9), (1, 2), 'C2R', 'SQRT_N', np.sqrt(128)),
    ((4, 8, 9), (1, 2), 'C2R', 'NONE', 1),
])
def test_normalization_divisor(adapter, shape, axes, kind, scaling, expected):
    divisor = adapter._Scaling[scaling].get_normalization_divisor(
        kind, shape, axes)
    assert divisor == expected


@pytest.mark.parametrize('norm,direction,expected', [
    ('backward', 'forward', 'NONE'),
    ('backward', 'inverse', 'N'),
    ('forward', 'forward', 'N'),
    ('forward', 'inverse', 'NONE'),
    ('ortho', 'forward', 'SQRT_N'),
    ('ortho', 'inverse', 'SQRT_N'),
])
def test_scaling_from_norm(adapter, norm, direction, expected):
    scaling = adapter._Scaling.from_norm(norm, direction)
    assert scaling is adapter._Scaling[expected]


@pytest.mark.parametrize('version,expected', [
    (11299, False), (11300, True), (12040, True),
])
def test_lto_support_follows_loaded_cufft_version(
        adapter, monkeypatch, version, expected):
    monkeypatch.setattr(adapter.nvmath_cufft, 'get_version',
                        Mock(return_value=version))
    adapter._supports_lto_callbacks.cache_clear()
    try:
        assert adapter._supports_lto_callbacks() is expected
    finally:
        adapter._supports_lto_callbacks.cache_clear()


@testing.multi_gpu(2)
def test_keys_distinguish_execution_devices(adapter):
    keys = []
    for device_id in (0, 1):
        with cupy.cuda.Device(device_id):
            operand = cupy.empty((4, 16), dtype=cupy.complex64)
            key, _, _, axes, options, _ = _create_key(
                adapter, operand, (1,), 'C2C', device_id)
            assert key == adapter.nvmath_fft.FFT.create_key(
                operand, axes=axes, options=options,
                execution=adapter._cuda_execution(device_id))
            keys.append(key)
    assert keys[0] != keys[1]


@testing.multi_gpu(2)
@pytest.mark.parametrize('execution_device_id', [0, 1])
@pytest.mark.parametrize('shape,axes,expected_permutation,expected_axes', [
    ((16, 4), (0,), (1, 0), (1,)),
    ((8, 12, 16, 20), (0, 2), (3, 1, 2, 0), (2, 3)),
])
def test_key_copies_operand_from_other_device(
        adapter, execution_device_id, shape, axes,
        expected_permutation, expected_axes):
    with cupy.cuda.Device(1 - execution_device_id):
        operand = cupy.empty(shape, dtype=cupy.complex64, order='F')
    key, dtype, permutation, axes, options, copied = _create_key(
        adapter, operand, axes, 'C2C', execution_device_id)
    assert (dtype, permutation, axes, options.inplace, copied) == (
        operand.dtype, expected_permutation, expected_axes, True, True)
    if permutation is not None:
        shape = tuple(shape[axis] for axis in permutation)
    with cupy.cuda.Device(execution_device_id):
        copied = cupy.empty(shape, dtype=dtype)
        assert key == adapter.nvmath_fft.FFT.create_key(
            copied, axes=axes, options=options,
            execution=adapter._cuda_execution(execution_device_id))


@pytest.mark.parametrize('shape,order,dtype,axes,fft_type,expected', [
    # Accepted layouts are used as is.
    ((4, 16), 'C', np.complex64, (1,), 'C2C', (None, (1,), False, False)),
    ((16, 4), 'F', np.complex64, (0,), 'C2C', (None, (0,), False, False)),
    # Promotion copies with the batch axes outermost and the FFT axes last,
    # both groups kept in memory order (with R2C/C2R keeping axes[-1] last).
    ((4, 16), 'C', np.float32, (1,), 'C2C', (None, (1,), True, True)),
    ((16, 4), 'F', np.float32, (0,), 'C2C', ((1, 0), (1,), True, True)),
    ((4, 6, 8), 'C', np.float32, (0, 1), 'C2C',
     ((2, 0, 1), (1, 2), True, True)),
    ((4, 6, 8), 'C', np.float32, (1, 0), 'C2C',
     ((2, 0, 1), (1, 2), True, True)),
    ((4, 6, 8), 'C', np.float32, (2, 1, 0), 'C2C',
     (None, (0, 1, 2), True, True)),
    ((4, 6, 8, 10), 'F', np.float32, (0, 1, 2), 'C2C',
     ((3, 2, 1, 0), (1, 2, 3), True, True)),
    ((8, 6, 4), 'C', np.float16, (2, 0), 'R2C',
     ((1, 2, 0), (1, 2), False, True)),
    ((8, 6, 4), 'C', np.float16, (2, 1, 0), 'R2C',
     ((1, 2, 0), (0, 1, 2), False, True)),
    ((8, 6, 4), 'C', np.float16, (1, 0, 2), 'R2C',
     (None, (0, 1, 2), False, True)),
])
def test_create_key_layouts(
        adapter, shape, order, dtype, axes, fft_type, expected):
    operand = cupy.empty(shape, dtype=dtype, order=order)
    _, _, permutation, new_axes, options, copied = _create_key(
        adapter, operand, axes, fft_type, cupy.cuda.Device().id)
    assert (permutation, new_axes, options.inplace, copied) == expected


@pytest.mark.parametrize('dtype,fft_type,inplace', [
    (np.complex64, 'C2C', True),
    (np.float32, 'R2C', False),
])
def test_rejected_layout_is_copied_as_nvmath_recommends(
        adapter, monkeypatch, dtype, fft_type, inplace):
    # Which layouts nvmath rejects may change, so the rejection is simulated.
    create_key = adapter.nvmath_fft.FFT.create_key_from_metadata

    def reject_strided(*args, strides=None, **kwargs):
        if strides is not None:
            raise adapter.nvmath_fft.UnsupportedLayoutError(
                'unsupported layout', permutation=[1, 3, 0, 2], axes=[2, 3])
        return create_key(*args, **kwargs)

    monkeypatch.setattr(
        adapter.nvmath_fft.FFT, 'create_key_from_metadata', reject_strided)
    operand = cupy.empty((8, 12, 16, 20), dtype=dtype)
    _, _, permutation, axes, options, copied = _create_key(
        adapter, operand, (0, 2), fft_type, cupy.cuda.Device().id)
    assert (permutation, axes, options.inplace, copied) == (
        (1, 3, 0, 2), (2, 3), inplace, True)


@pytest.mark.parametrize('layout', ['C', 'F', 'reversed', 'broadcast'])
@pytest.mark.parametrize('shape,axes,dtype,fft_type', [
    ((16,), (0,), np.complex64, 'C2C'),
    ((4, 16), (1,), np.complex64, 'C2C'),
    ((8, 12, 16, 20), (0, 2), np.complex64, 'C2C'),
    ((4, 16), (1,), np.float32, 'R2C'),
    ((8, 12, 16, 20), (0, 2), np.float32, 'R2C'),
    ((4, 9), (1,), np.complex64, 'C2R'),
    ((8, 12, 9, 20), (0, 2), np.complex64, 'C2R'),
    ((4, 16), (1,), np.float32, 'C2C'),
    ((4, 9), (1,), np.float32, 'C2R'),
])
def test_metadata_key_matches_operand(adapter, shape, axes, dtype,
                                      fft_type, layout):
    if layout == 'reversed':
        operand = cupy.empty(shape, dtype=dtype)[..., ::-1]
    elif layout == 'broadcast':
        operand = cupy.broadcast_to(
            cupy.empty((1,) + shape[1:], dtype=dtype), shape)
    else:
        operand = cupy.empty(shape, dtype=dtype, order=layout)
    device_id = operand.data.device_id
    key, dtype, permutation, axes, options, copied = _create_key(
        adapter, operand, axes, fft_type, device_id)
    if layout in ('reversed', 'broadcast'):
        assert copied
        assert options.inplace == (fft_type == 'C2C')
    if permutation is not None:
        operand = operand.transpose(permutation).astype(
            dtype, order='C', copy=True)
    elif copied:
        operand = operand.astype(dtype, order='C', copy=True)
    assert key == adapter.nvmath_fft.FFT.create_key(
        operand, axes=axes, options=options,
        execution=adapter._cuda_execution(device_id))


@pytest.fixture
def rejecting_adapter(adapter, monkeypatch):
    create_key = Mock(side_effect=ValueError('unsupported operand'))
    monkeypatch.setattr(
        adapter.nvmath_fft.FFT, 'create_key_from_metadata', create_key)
    adapter._create_key_from_metadata.cache_clear()
    with use_nvmath_accelerator(True):
        yield adapter, create_key
    adapter._create_key_from_metadata.cache_clear()


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
@pytest.mark.thread_unsafe(reason='patches nvmath and clears a shared cache')
class TestRejectedKeys:

    def test_rejection_is_cached_and_warned_once(self, rejecting_adapter):
        _, create_key = rejecting_adapter
        a = testing.shaped_random((4, 16), cupy, cupy.complex64)

        with pytest.warns(RuntimeWarning, match='nvmath-python') as record:
            for _ in range(3):
                cupy.fft.fft(a)
        assert len(record) == 1
        assert create_key.call_count == 1

    @pytest.mark.parametrize('name,shape', [
        ('fft', (4, 16)),
        ('fftn', (2, 3, 4, 5)),  # Chunked execution nests the rejection.
    ])
    def test_rejection_warns_at_callers_line(
            self, rejecting_adapter, name, shape):
        a = testing.shaped_random(shape, cupy, cupy.complex64)
        with pytest.warns(RuntimeWarning, match='nvmath-python') as record:
            getattr(cupy.fft, name)(a)
        assert record[0].filename == __file__

    def test_error_filter_raises_on_every_call(self, rejecting_adapter):
        _, create_key = rejecting_adapter
        a = testing.shaped_random((4, 16), cupy, cupy.complex64)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                'error', message='nvmath-python', category=RuntimeWarning)
            for _ in range(2):
                with pytest.raises(RuntimeWarning, match='nvmath-python'):
                    cupy.fft.fft(a)
        # A raising warning escapes the cache, so nothing is memoized.
        assert create_key.call_count == 2


# (function, input shape, input dtype, keyword arguments)
_NORMALIZED_FFTS = [
    ('ifft', (4, 16), cupy.complex64, {}),
    ('fft', (4, 16), cupy.complex128, {}),
    ('ifftn', (4, 6, 8), cupy.complex64, {'axes': [0, 2]}),
    ('rfft', (4, 16), cupy.float32, {}),
    ('irfft', (4, 9), cupy.complex64, {}),
    ('irfftn', (4, 6, 9), cupy.complex128, {'axes': (1, 2)}),
]

# Layouts nvmath rejects, so they run on a permuted copy: in place for C2C,
# out of place for R2C and C2R.
_PERMUTED_FFTS = [
    ('fftn', (8, 12, 16, 20), cupy.complex64, {'axes': (0, 2)}),
    ('ifft', (16, 24, 32), cupy.complex128, {'axis': 1}),
    ('rfftn', (8, 12, 16, 20), cupy.float32, {'axes': (0, 2)}),
    ('irfftn', (8, 12, 16, 11), cupy.complex64, {'axes': (0, 2)}),
]

# Inputs CuPy promotes before the transform, onto a C-contiguous copy that is
# permuted when nvmath rejects it.
_PROMOTED_FFTS = [
    ('fft', (4, 16), cupy.float32, {}),
    ('fft', (16, 4), cupy.float64, {'axis': 0}),
    ('ifftn', (6, 4, 8), cupy.float16, {'axes': (0, 2)}),
    ('rfftn', (8, 6, 4), cupy.float16, {'axes': (2, 0)}),
    ('irfft', (4, 9), cupy.float32, {}),
    ('irfftn', (6, 4, 5), cupy.float64, {'axes': (0, 2)}),
]

# C2C transforms over more than 3 axes, which run as chunks of up to 3 axes.
_CHUNKED_FFTS = [
    ('fftn', (4, 6, 8, 10), cupy.complex64, {}),
    ('ifftn', (3, 4, 5, 6, 7), cupy.complex128, {'axes': (4, 0, 2, 1)}),
    ('fftn', (2, 3, 4, 5, 6, 7), cupy.float32, {}),
]


@pytest.mark.skipif(
    not is_cuda_python, reason='requires a CUDA-Python build')
class TestNvmathNormalization:

    @pytest.fixture(autouse=True)
    def prepare_cache(self, adapter):
        self.adapter = adapter
        cache = config.get_plan_cache()
        old_size = cache.get_size()
        old_memsize = cache.get_memsize()
        cache.clear()
        cache.set_size(16)
        cache.set_memsize(-1)
        try:
            with use_nvmath_accelerator(True):
                yield
        finally:
            cache.clear()
            cache.set_size(old_size)
            cache.set_memsize(old_memsize)

    def _cached_plans(self):
        return [node.plan for _, node in config.get_plan_cache()]

    def _check(self, name, shape, dtype, kwargs, norm):
        a = testing.shaped_random(shape, cupy, dtype)
        self._check_operand(name, a, kwargs, norm)

    def _check_operand(self, name, a, kwargs, norm):
        before = a.copy()
        out = getattr(cupy.fft, name)(a, norm=norm, **kwargs)
        host = a.get()
        if host.dtype == np.float16:
            # NumPy applies 'ortho' scaling to float16 in half precision.
            host = host.astype(np.float32)
        expected = getattr(np.fft, name)(host, norm=norm, **kwargs)
        tol = 1e-4 if out.dtype in (cupy.complex64, cupy.float32) else 1e-10
        testing.assert_allclose(out, expected, rtol=tol, atol=tol)
        testing.assert_array_equal(a, before)

    def test_numpy_integer_axis(self):
        self._check(
            'fft', (4, 16), cupy.complex64,
            {'axis': np.int64(-1)}, None)
        plans = self._cached_plans()
        assert len(plans) == 1
        assert isinstance(plans[0], self.adapter.CachedFFT)

    @pytest.mark.parametrize('norm', [None, 'ortho', 'forward'])
    @pytest.mark.parametrize('name,shape,dtype,kwargs', _NORMALIZED_FFTS)
    def test_fused_normalization(self, name, shape, dtype, kwargs, norm):
        if not self.adapter._supports_lto_callbacks():
            pytest.skip('cuFFT does not support LTO callbacks')
        self._check(name, shape, dtype, kwargs, norm)
        plans = self._cached_plans()
        assert len(plans) == 1
        assert isinstance(plans[0], self.adapter.CachedFFT)
        scaled = (norm == 'ortho'
                  or (norm == 'forward') == name.startswith(('fft', 'rfft')))
        assert (plans[0]._cupy_normalization_scalar is not None) == scaled

    @pytest.mark.parametrize('norm', [None, 'ortho', 'forward'])
    @pytest.mark.parametrize('name,shape,dtype,kwargs', _NORMALIZED_FFTS)
    def test_unfused_normalization_on_older_cufft(
            self, monkeypatch, name, shape, dtype, kwargs, norm):
        monkeypatch.setattr(self.adapter, '_supports_lto_callbacks',
                            lambda: False)
        self._check(name, shape, dtype, kwargs, norm)
        plans = self._cached_plans()
        assert len(plans) == 1
        assert isinstance(plans[0], self.adapter.CachedFFT)
        assert plans[0]._cupy_normalization_scalar is None

    def test_unfused_normalization_shares_unscaled_plan(self, monkeypatch):
        monkeypatch.setattr(self.adapter, '_supports_lto_callbacks',
                            lambda: False)
        for norm in (None, 'ortho', 'forward'):
            self._check('ifft', (4, 16), cupy.complex64, {}, norm)
        assert len(self._cached_plans()) == 1

    def test_disabled_cache_skips_fused_epilog(self, monkeypatch):
        config.get_plan_cache().set_size(0)
        epilog = Mock(side_effect=AssertionError('should not build epilog'))
        monkeypatch.setattr(self.adapter, '_get_scaling_epilog', epilog)
        self._check('ifft', (4, 16), cupy.complex64, {}, None)
        epilog.assert_not_called()

    def test_cached_layout_keeps_each_norms_divisor(self):
        for norm in (None, 'ortho', 'forward', None, 'ortho'):
            self._check('ifft', (4, 16), cupy.complex64, {}, norm)

    @pytest.mark.parametrize('name,shape,dtype', [
        ('fft', (4, 16), cupy.complex64),
        ('ifft', (4, 16), cupy.complex64),
        ('rfft', (4, 16), cupy.float32),
        ('irfft', (4, 9), cupy.complex64),
    ])
    @pytest.mark.parametrize('layout', ['transpose', 'reshape'])
    def test_cached_plan_updates_axes(self, name, shape, dtype, layout):
        a = testing.shaped_random(shape, cupy, dtype)
        if layout == 'transpose':
            rebound, axis = a.T, 0
        else:
            rebound, axis = a.reshape(2, 2, shape[-1]), 2
        self._check_operand(name, a, {'axis': 1}, None)
        plans = self._cached_plans()
        assert len(plans) == 1
        plan = plans[0]
        assert isinstance(plan, self.adapter.CachedFFT)
        for operand, axis in ((rebound, axis), (rebound, axis), (a, 1)):
            self._check_operand(name, operand, {'axis': axis}, None)
            plans = self._cached_plans()
            assert len(plans) == 1
            assert plans[0] is plan
            assert plan.axes == (axis,)
            assert plan.operand_dim == operand.ndim

    @pytest.mark.parametrize('name,shape,dtype,kwargs', _PERMUTED_FFTS)
    def test_permuted_layouts(self, name, shape, dtype, kwargs):
        for norm in (None, 'ortho', None):
            self._check(name, shape, dtype, kwargs, norm)

    @pytest.mark.parametrize('layout', ['C', 'F', 'reversed'])
    @pytest.mark.parametrize('name,shape,dtype,kwargs', _PROMOTED_FFTS)
    def test_promoted_dtypes(self, name, shape, dtype, kwargs, layout):
        a = testing.shaped_random(shape, cupy, dtype)
        if layout == 'F':
            a = cupy.asfortranarray(a)
        elif layout == 'reversed':
            a = a[..., ::-1]
        for norm in (None, 'ortho'):
            self._check_operand(name, a, kwargs, norm)
        plans = self._cached_plans()
        assert plans
        assert all(isinstance(plan, self.adapter.CachedFFT) for plan in plans)

    @pytest.mark.parametrize('layout', ['C', 'F'])
    @pytest.mark.parametrize('name,shape,dtype,kwargs', _CHUNKED_FFTS)
    def test_chunked_axes(self, name, shape, dtype, kwargs, layout):
        a = testing.shaped_random(shape, cupy, dtype)
        if layout == 'F':
            a = cupy.asfortranarray(a)
        for norm in (None, 'ortho', 'forward'):
            self._check_operand(name, a, kwargs, norm)
        plans = self._cached_plans()
        assert len(plans) >= 2
        assert all(isinstance(plan, self.adapter.CachedFFT) for plan in plans)

    @pytest.mark.parametrize('layout', ['reversed', 'broadcast'])
    @pytest.mark.parametrize('name,shape,dtype,kwargs', _CHUNKED_FFTS)
    def test_chunked_nonpositive_strides(
            self, name, shape, dtype, kwargs, layout):
        if layout == 'reversed':
            a = testing.shaped_random(shape, cupy, dtype)[..., ::-1]
        else:
            a = cupy.broadcast_to(
                testing.shaped_random((1,) + shape[1:], cupy, dtype), shape)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for norm in (None, 'ortho', 'forward'):
                self._check_operand(name, a, kwargs, norm)
        plans = self._cached_plans()
        assert len(plans) >= 2
        assert all(isinstance(plan, self.adapter.CachedFFT) for plan in plans)

    @pytest.mark.parametrize('name', ['fftn', 'ifftn'])
    def test_rejected_later_chunk_finishes_natively(self, monkeypatch, name):
        try_use_nvmath = self.adapter._try_use_nvmath
        calls = []

        def reject_second_chunk(operand, *args, **kwargs):
            calls.append((args[1], kwargs['overwrite_operand']))
            if len(calls) == 2:
                return None
            return try_use_nvmath(operand, *args, **kwargs)

        # Keep the top-level dispatcher bound to the real function even if
        # this test runs before _maybe_nvmath() has cached it.
        monkeypatch.setattr(
            cupy.fft._fft, '_try_use_nvmath', try_use_nvmath)
        monkeypatch.setattr(
            self.adapter, '_try_use_nvmath', reject_second_chunk)
        self._check(name, (2, 3, 4, 5, 6), cupy.complex64, {}, 'ortho')
        # Innermost axes first; only the private intermediate is overwritten.
        assert calls == [((2, 3, 4), False), ((0, 1), True)]

    def test_promoted_layouts_share_plan(self):
        a = testing.shaped_random((8, 16), cupy, cupy.float32)
        for operand in (a, cupy.asfortranarray(a), a[:, ::-1]):
            self._check_operand('fft', operand, {}, None)
        assert len(self._cached_plans()) == 1

    @pytest.mark.parametrize('layout', ['reversed', 'broadcast'])
    @pytest.mark.parametrize('name,shape,dtype,kwargs', [
        ('fft', (4, 16), cupy.complex64, {}),
        ('rfft', (4, 16), cupy.float32, {}),
        ('irfft', (4, 9), cupy.complex64, {}),
        ('fftn', (8, 12, 16, 20), cupy.complex64, {'axes': (0, 2)}),
    ])
    def test_nonpositive_strides(self, name, shape, dtype, kwargs, layout):
        if layout == 'reversed':
            a = testing.shaped_random(shape, cupy, dtype)[..., ::-1]
        else:
            a = cupy.broadcast_to(
                testing.shaped_random((1,) + shape[1:], cupy, dtype), shape)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self._check_operand(name, a, kwargs, None)
        plans = self._cached_plans()
        assert len(plans) == 1
        assert isinstance(plans[0], self.adapter.CachedFFT)

    def test_direct_call_on_permuted_copys_layout_keeps_its_input(self):
        a = testing.shaped_random((8, 12, 16, 20), cupy, cupy.complex64)
        _, _, permutation, axes, options, _ = _create_key(
            self.adapter, a, (0, 2), 'C2C', a.device.id)
        assert options.inplace
        self._check_operand('fftn', a, {'axes': (0, 2)}, None)
        # Laid out like the private copy the call above transformed in place.
        b = a.transpose(permutation).copy()
        self._check_operand('fftn', b, {'axes': axes}, None)

    def test_direct_call_after_chunked_fft_keeps_its_input(self):
        # Chunk 1 caches an inplace=True plan for axis 0; a direct call on
        # axis 0 must use a separate out-of-place plan and keep its input.
        self._check('fftn', (2, 3, 4, 5), cupy.complex64, {}, None)
        self._check('fftn', (2, 3, 4, 5), cupy.complex64, {'axes': (0,)}, None)
        plans = self._cached_plans()
        assert len(plans) == 3
        assert all(isinstance(plan, self.adapter.CachedFFT) for plan in plans)

    def test_epilog_failure_falls_back_to_native(self, monkeypatch):
        error = RuntimeError('compilation failed')
        monkeypatch.setattr(self.adapter, '_supports_lto_callbacks',
                            lambda: True)
        monkeypatch.setattr(self.adapter, '_get_scaling_epilog',
                            Mock(side_effect=error))
        with pytest.warns(
                RuntimeWarning, match='compilation failed') as record:
            self._check('ifft', (4, 16), cupy.complex64, {}, None)
        assert record[0].filename == __file__
        plans = self._cached_plans()
        assert not any(
            isinstance(plan, self.adapter.CachedFFT) for plan in plans)

    @pytest.mark.parametrize('name,dtype', [
        ('rfftn', cupy.float32),
        ('irfftn', cupy.complex64),
    ])
    def test_high_rank_real_fft_falls_back_silently(self, name, dtype):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self._check(name, (2, 3, 4, 5), dtype, {}, None)
        plans = self._cached_plans()
        assert not any(
            isinstance(plan, self.adapter.CachedFFT) for plan in plans)

    # (function, input shape, input dtype, keyword arguments, equivalent
    # NumPy keyword arguments without deprecated forms of s)
    @pytest.mark.parametrize('name,shape,dtype,kwargs,numpy_kwargs', [
        ('fft', (4, 16), cupy.complex64, {'n': 16}, {}),
        ('fftn', (4, 6, 8), cupy.complex64, {'s': (None, None)},
         {'axes': (1, 2)}),
        ('rfftn', (4, 6, 8), cupy.float32, {'s': (8, 4), 'axes': (2, 0)},
         {'axes': (2, 0)}),
        ('irfft', (4, 9), cupy.complex64, {'n': 16}, {}),
        # cupy.fft.irfft keeps float16, as NumPy does.
        ('irfft', (4, 9), cupy.float16, {}, {}),
    ])
    def test_default_shape_runs_on_nvmath(
            self, name, shape, dtype, kwargs, numpy_kwargs):
        a = testing.shaped_random(shape, cupy, dtype)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = getattr(cupy.fft, name)(a, **kwargs)
        expected = getattr(np.fft, name)(a.get(), **numpy_kwargs)
        assert out.dtype == expected.dtype
        tol = {cupy.float16: 1e-2, cupy.complex64: 1e-4,
               cupy.float32: 1e-4}.get(out.dtype.type, 1e-10)
        testing.assert_allclose(out, expected, rtol=tol, atol=tol)
        plans = self._cached_plans()
        assert plans
        assert all(isinstance(plan, self.adapter.CachedFFT) for plan in plans)

    @pytest.mark.parametrize('dtype,real_dtype', [
        (np.float32, np.float32), (np.complex64, np.float32),
        (np.float64, np.float64), (np.complex128, np.float64),
    ])
    def test_epilogs_share_ltoir_and_own_scalars(self, dtype, real_dtype):
        dtype = np.dtype(dtype)
        first = self.adapter._get_scaling_epilog(dtype, 32)
        second = self.adapter._get_scaling_epilog(dtype, 128)
        assert first[0].ltoir is second[0].ltoir
        assert first[0].data != second[0].data
        for (epilog, scalar), value in ((first, 32), (second, 128)):
            assert epilog.data == scalar.data.ptr
            assert scalar.dtype == real_dtype
            assert scalar.get().tolist() == [1.0 / value]

    @testing.multi_gpu(2)
    @pytest.mark.parametrize('name,dtype,kwargs', [
        ('fft', cupy.complex64, {}),
        ('fft', cupy.float32, {}),
        ('fftn', cupy.complex64, {'axes': (0, 2)}),
        ('irfft', cupy.complex64, {}),
    ])
    def test_operand_on_other_device_runs_on_current_device(
            self, name, dtype, kwargs):
        if not cupy.cuda.runtime.deviceCanAccessPeer(0, 1):
            pytest.skip('requires peer access between devices 0 and 1')
        with cupy.cuda.Device(1):
            a = testing.shaped_random((4, 6, 9), cupy, dtype)
        with cupy.cuda.Device(0):
            out = getattr(cupy.fft, name)(a, norm='ortho', **kwargs)
            assert out.device.id == 0
            self._check_operand(name, a, kwargs, 'ortho')
        plans = self._cached_plans()
        assert plans
        assert all(isinstance(plan, self.adapter.CachedFFT) for plan in plans)
