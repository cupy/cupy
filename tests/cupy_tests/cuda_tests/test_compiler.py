from __future__ import annotations

import copy
import pickle
import unittest
from unittest import mock

import pytest

import cupy
from cupy.cuda import compiler


def cuda_version():
    # These NVRTC tests must gate on what compiler._get_arch() /
    # compile_using_nvrtc actually key on -- the NVRTC version -- not
    # runtimeGetVersion(), which reports the *build-time* cudart. The two
    # coincide for a source build but differ when a prebuilt wheel is tested
    # on a CUDA image of a different minor version.
    if cupy.cuda.runtime.is_hip:
        return 0
    major, minor = compiler._get_nvrtc_version()
    return major * 1000 + minor * 10


@unittest.skipIf(cupy.cuda.runtime.is_hip, 'CUDA specific tests')
@pytest.mark.thread_unsafe(reason="Uses mock.patch for (for most tests).")
class TestNvrtcArch(unittest.TestCase):
    def setUp(self):
        cupy.clear_memo()  # _get_arch result is cached

    def _check_get_arch(self, device_cc, expected_arch):
        with mock.patch('cupy.cuda.device.Device') as device_class:
            device_class.return_value.compute_capability = device_cc
            assert compiler._get_arch() == expected_arch
        cupy.clear_memo()  # _get_arch result is cached

    @unittest.skipUnless(
        9000 <= cuda_version() < 13000, 'Requires CUDA 9.x-12.x')
    def test_get_arch_cuda9(self):
        self._check_get_arch('62', '62')  # Tegra
        self._check_get_arch('70', '70')
        self._check_get_arch('72', '72')  # Tegra

    @unittest.skipUnless(10010 <= cuda_version(),
                         'Requires CUDA 10.1 or later')
    def test_get_arch_cuda101(self):
        self._check_get_arch('75', '75')

    @unittest.skipUnless(11000 <= cuda_version(),
                         'Requires CUDA 11.0 or later')
    def test_get_arch_cuda11(self):
        self._check_get_arch('80', '80')

    @unittest.skipUnless(12080 <= cuda_version(),
                         'Requires CUDA 12.8 or later')
    def test_get_arch_cuda128(self):
        self._check_get_arch('100', '100')
        self._check_get_arch('120', '120')

    def _compile(self, arch):
        compiler.compile_using_nvrtc('', arch=arch)

    @unittest.skipUnless(
        9000 <= cuda_version() < 13000, 'Requires CUDA 9.x-12.x')
    def test_compile_cuda9(self):
        # This test is intended to detect specification change in NVRTC API.

        # It should not fail.
        # (Do not test `compute_72` as it is for Tegra.)
        self._compile('70')

        # It should fail.
        self.assertRaises(
            compiler.CompileException, self._compile, '73')

    @unittest.skipUnless(10010 <= cuda_version() < 11000,
                         'Requires CUDA 10.1 or 10.2')
    def test_compile_cuda101(self):
        # This test is intended to detect specification change in NVRTC API.

        # It should not fail.
        # (Do not test `compute_72` as it is for Tegra.)
        self._compile('75')

        # It should fail. (compute_80 is not supported until CUDA 11)
        self.assertRaises(
            compiler.CompileException, self._compile, '80')

    @unittest.skipUnless(11000 <= cuda_version(),
                         'Requires CUDA 11.0 or later')
    def test_compile_cuda11(self):
        # This test is intended to detect specification change in NVRTC API.

        # It should not fail.
        self._compile('80')

        # It should fail.
        self.assertRaises(
            compiler.CompileException, self._compile, '83')


class TestNvrtcStderr(unittest.TestCase):

    @unittest.skipIf(cupy.cuda.runtime.is_hip,
                     'HIPRTC has different error message')
    def test1(self):
        # An error message contains the file name `kern.cu`
        with self.assertRaisesRegex(compiler.CompileException, 'kern.cu'):
            compiler.compile_using_nvrtc('a')

    @unittest.skipIf(not cupy.cuda.runtime.is_hip,
                     'NVRTC has different error message')
    def test2(self):
        with self.assertRaises(compiler.CompileException) as e:
            compiler.compile_using_nvrtc('a')
            assert "unknown type name 'a'" in e


class TestIsValidKernelName(unittest.TestCase):

    def test_valid(self):
        assert compiler.is_valid_kernel_name('valid_name_1')

    def test_empty(self):
        assert not compiler.is_valid_kernel_name('')

    def test_start_with_digit(self):
        assert not compiler.is_valid_kernel_name('0_invalid')

    def test_new_line(self):
        assert not compiler.is_valid_kernel_name('invalid\nname')

    def test_symbol(self):
        assert not compiler.is_valid_kernel_name('invalid$name')

    def test_space(self):
        assert not compiler.is_valid_kernel_name('invalid name')


class TestExceptionPicklable(unittest.TestCase):

    def test(self):
        e1 = compiler.CompileException('msg', 'fn.cu', 'fn', ('-ftz=true',))
        e2 = pickle.loads(pickle.dumps(e1))
        assert e1.args == e2.args
        assert str(e1) == str(e2)


class TestCompileWithCache:
    def test_compile_module_with_cache(self):
        compiler._compile_module_with_cache('__device__ void func() {}')

    @pytest.mark.thread_unsafe(reason='Mocks compiler entry point')
    @pytest.mark.parametrize('method', [
        'compile_with_cache', 'compile_to_ltoir',
    ])
    def test_include_paths_added_later(self, method):
        from cupy._core import core

        options = ('-I/user/headers',)
        with (
            mock.patch.object(compiler, '_compile_module_with_cache') as call,
            mock.patch.object(core, '_get_header_source',
                              side_effect=AssertionError('Unexpected read')),
        ):
            call.return_value = None
            getattr(core, method)('', options=options)
        assert call.call_args.args[1] == options + ('--std=c++17',)
        assert call.call_args.kwargs['use_bundled_headers']
        assert call.call_args.kwargs['use_toolkit_headers']


@pytest.mark.thread_unsafe(reason='Patches HIP compiler state')
@pytest.mark.parametrize('version,needs_headers', [
    (305, True), (40400000, False),
])
def test_hip_headers_loaded_lazily(version, needs_headers, monkeypatch):
    from cupy._core import core

    getter = mock.Mock(return_value='#pragma once\nstruct CachedHeader {};\n')
    monkeypatch.setattr(core, '_get_header_source', getter)
    monkeypatch.setattr(compiler, '_cuda_hip_version', version)
    monkeypatch.setattr(compiler, '_hip_extra_source', None)
    for source in ('// first kernel', '// second kernel'):
        converted = compiler._convert_to_hip_source(source, is_hiprtc=True)
        assert ('struct CachedHeader' in converted) == needs_headers
        assert source in converted
    assert getter.call_count == int(needs_headers)


@pytest.mark.thread_unsafe(reason='Patches compiler cache state')
class TestHeaderCache:
    @pytest.fixture
    def cache_backend(self, tmp_path, monkeypatch):
        from cupy._core import _header_cache_keys
        from cupy.cuda._compiler_cache import DiskKernelCacheBackend

        cache = copy.deepcopy(_header_cache_keys.HEADER_CACHE_KEYS)
        backend = DiskKernelCacheBackend(str(tmp_path / 'cache'))
        save = mock.Mock(wraps=backend.save)
        monkeypatch.setattr(backend, 'save', save)
        monkeypatch.setattr(compiler, '_kernel_cache_backend', backend)
        monkeypatch.setattr(_header_cache_keys, 'HEADER_CACHE_KEYS', cache)
        monkeypatch.setenv('CUPY_CACHE_IN_MEMORY', '0')
        return cache, save

    @pytest.mark.parametrize('bundled', [False, True])
    def test_injected_options_and_cache_paths(self, bundled, monkeypatch):
        from cupy._core import core

        # A cached LTO payload exercises the compiler's key construction and
        # option injection without invoking NVRTC or requiring a GPU.
        backend = mock.Mock()
        backend.load.return_value = b'cached LTO'
        preprocess = mock.Mock(return_value=b'compiler version')
        monkeypatch.setattr(compiler, '_kernel_cache_backend', backend)
        monkeypatch.setattr(compiler, '_preprocess', preprocess)
        monkeypatch.setattr(compiler, '_empty_file_preprocess_cache', {})
        monkeypatch.setattr(compiler, '_get_nvrtc_version', lambda: (13, 0))
        monkeypatch.setattr(compiler, '_get_arch_for_options_for_nvrtc',
                            lambda arch: ('-arch=compute_80', 'ptx'))
        paths = {'bundled': '/first/cupy', 'runtime': '/cuda/include'}
        monkeypatch.setattr(core, 'add_cupy_include_dirs',
                            lambda opts: (f'-I{paths["bundled"]}',) + opts)
        monkeypatch.setattr(core, 'add_runtime_include_dirs',
                            lambda opts: opts + (f'-I{paths["runtime"]}',))

        def compile():
            return compiler._compile_with_cache_cuda(
                '', ('--std=c++17',), '80', to_ltoir=True,
                use_bundled_headers=bundled, use_toolkit_headers=True)

        assert compile() == b'cached LTO'
        injected = preprocess.call_args.args[1]
        assert '-I/cuda/include' in injected
        assert ('-I/first/cupy' in injected) == bundled
        paths['bundled'] = '/second/cupy'
        compile()
        assert backend.load.call_args_list[0] == backend.load.call_args_list[1]
        paths['runtime'] = '/other/cuda/include'
        compile()
        assert backend.load.call_args_list[1] != backend.load.call_args_list[2]

    @pytest.mark.parametrize('header,group', [
        ('cupy/float16.cuh', 'float16'),
        ('cupy/xsf/config.h', 'xsf'),
    ])
    def test_selective_invalidation(self, header, group, cache_backend):
        from cupy._core import core

        cache, save = cache_backend
        source = (f'#include <{header}>\n'
                  'extern "C" __global__ void header_cache_test() {}')

        core.compile_with_cache(source)
        assert save.call_count == 1
        # Updating an unused group must preserve the cached binary.
        cache['keys']['build'] = 'changed unused group'
        cache['keys']['full'] = 'changed full key'
        core.compile_with_cache(source)
        assert save.call_count == 1
        cache['keys'][group] = 'changed selected group'
        core.compile_with_cache(source)
        assert save.call_count == 2

    @pytest.mark.parametrize('custom_include_path', [False, True])
    def test_external_wrapper_invalidation(
            self, tmp_path, custom_include_path, cache_backend,
            allow_full_header_cache):
        from cupy._core import core

        cache, save = cache_backend
        wrapper = tmp_path / 'wrapper.h'
        wrapper.write_text('#include <cupy/xsf/config.h>\n')
        # Both absolute and search-path includes must recognize the unknown
        # header and select the full key.
        header = 'wrapper.h' if custom_include_path else wrapper.as_posix()
        source = (f'#include "{header}"\n'
                  'extern "C" __global__ void header_cache_test() {}')
        options = (f'-I{tmp_path}',) if custom_include_path else ()
        core.compile_with_cache(source, options)
        core.compile_with_cache(source, options)
        assert save.call_count == 1
        cache['keys']['full'] = 'changed transitive xsf dependency'
        core.compile_with_cache(source, options)
        assert save.call_count == 2

    def test_strict_unknown_header(self):
        from cupy._core import _header_cache_keys

        # conftest enables strict checking throughout the suite.
        with pytest.raises(_header_cache_keys._UnknownHeaderError,
                           match='user_wrapper.h'):
            compiler._compile_module_with_cache(
                '#include "user_wrapper.h"', arch='80')


@pytest.mark.thread_unsafe(reason="Patches compiler globals and platform.")
@pytest.mark.parametrize('machine,expected_arch', [
    ('AMD64', 'x64'),
    ('ARM64', 'arm64'),
])
def test_get_cudadevrt_path_windows(
        monkeypatch, tmp_path, machine, expected_arch):
    expected = tmp_path / 'lib' / expected_arch / 'cudadevrt.lib'
    expected.parent.mkdir(parents=True)
    expected.write_bytes(b'')
    monkeypatch.setattr(compiler, '_cudadevrt', None)
    monkeypatch.setattr(compiler, '_win32', True)
    monkeypatch.setattr(compiler.platform, 'machine', lambda: machine)
    monkeypatch.setattr(cupy.cuda, 'get_cuda_path', lambda: str(tmp_path))
    assert compiler._get_cudadevrt_path() == (
        f'{tmp_path}/lib/{expected_arch}/cudadevrt.lib'
    )


@pytest.mark.skipif(cupy.cuda.runtime.is_hip, reason='CUDA NVRTC specific')
@pytest.mark.thread_unsafe(reason='Mutates module PCH flags via monkeypatch')
class TestNvrtcPCH:

    def _patch_compile_env(self, monkeypatch):
        monkeypatch.setattr(compiler.runtime, 'is_hip', False)
        monkeypatch.setattr(compiler, '_get_nvrtc_version', lambda: (12, 8))
        monkeypatch.setattr(
            compiler,
            '_get_arch_for_options_for_nvrtc',
            lambda arch=None: ('-arch=sm_80', 'cubin'),
        )
        monkeypatch.setattr(compiler, '_pch_heap_settled', False)
        monkeypatch.delenv('NVRTC_PCH_HEAP_SIZE', raising=False)
        monkeypatch.delenv('NVRTC_DISABLE_PCH', raising=False)

    def test_pch_option_and_heap_configuration(self, monkeypatch):
        self._patch_compile_env(monkeypatch)
        monkeypatch.setattr(compiler, '_use_pch', True)

        get_heap = mock.MagicMock(return_value=256 * 1024 * 1024)
        set_heap = mock.MagicMock()
        monkeypatch.setattr(compiler, '_get_nvrtc_pch_heap_size', get_heap)
        monkeypatch.setattr(compiler, '_set_nvrtc_pch_heap_size', set_heap)

        captured_opts = []

        def fake_compile(self, options=(), log_stream=None):
            captured_opts.append(options)
            return b'', {}

        monkeypatch.setattr(compiler._NVRTCProgram, 'compile', fake_compile)

        compiler._compile_using_nvrtc_no_warning(
            'extern "C" __global__ void k() {}',
            arch='80',
            cache_in_memory=True,
        )
        assert '--pch' in captured_opts[-1]
        set_heap.assert_called_once_with(512 * 1024 * 1024)
        assert compiler._pch_heap_settled is True

        # Subsequent compiles latch and do not re-query or resize.
        compiler._compile_using_nvrtc_no_warning(
            'extern "C" __global__ void k() {}',
            arch='80',
            cache_in_memory=True,
        )
        assert get_heap.call_count == 1
        assert set_heap.call_count == 1

        # Explicit PCH options must not get an extra --pch appended.
        for explicit in (
            '--pch',
            '-pch',
            '--create-pch=/tmp/a.pch',
            '--use-pch=/tmp/a.pch',
        ):
            compiler._compile_using_nvrtc_no_warning(
                'extern "C" __global__ void k() {}',
                options=(explicit,),
                arch='80',
                cache_in_memory=True,
            )
            assert captured_opts[-1].count('--pch') == (
                1 if explicit == '--pch' else 0
            )

    def test_explicit_create_pch_first_settles_heap(self, monkeypatch):
        # An initial --create-pch must settle CuPy's heap decision so an
        # intervening automatic compile does not reallocate and invalidate the
        # recorded base address before --use-pch.
        self._patch_compile_env(monkeypatch)
        monkeypatch.setattr(compiler, '_use_pch', True)

        set_heap = mock.MagicMock()
        monkeypatch.setattr(
            compiler,
            '_get_nvrtc_pch_heap_size',
            mock.MagicMock(return_value=256 * 1024 * 1024),
        )
        monkeypatch.setattr(compiler, '_set_nvrtc_pch_heap_size', set_heap)
        monkeypatch.setattr(
            compiler._NVRTCProgram,
            'compile',
            lambda self, options=(), log_stream=None: (b'', {}),
        )

        compiler._compile_using_nvrtc_no_warning(
            'extern "C" __global__ void k() {}',
            options=('--create-pch=/tmp/explicit.pch',),
            arch='80',
            cache_in_memory=True,
        )
        assert compiler._pch_heap_settled is True
        set_heap.assert_not_called()

        compiler._compile_using_nvrtc_no_warning(
            'extern "C" __global__ void k2() {}',
            arch='80',
            cache_in_memory=True,
        )
        compiler._compile_using_nvrtc_no_warning(
            'extern "C" __global__ void k3() {}',
            options=('--use-pch=/tmp/explicit.pch',),
            arch='80',
            cache_in_memory=True,
        )
        set_heap.assert_not_called()

    def test_explicit_auto_pch_triggers_bump_when_enabled(self, monkeypatch):
        self._patch_compile_env(monkeypatch)
        monkeypatch.setattr(compiler, '_use_pch', True)

        set_heap = mock.MagicMock()
        monkeypatch.setattr(
            compiler,
            '_get_nvrtc_pch_heap_size',
            mock.MagicMock(return_value=256 * 1024 * 1024),
        )
        monkeypatch.setattr(compiler, '_set_nvrtc_pch_heap_size', set_heap)
        monkeypatch.setattr(
            compiler._NVRTCProgram,
            'compile',
            lambda self, options=(), log_stream=None: (b'', {}),
        )

        compiler._compile_using_nvrtc_no_warning(
            'extern "C" __global__ void k() {}',
            options=('--pch',),
            arch='80',
            cache_in_memory=True,
        )
        set_heap.assert_called_once_with(512 * 1024 * 1024)

    @pytest.mark.parametrize('custom_heap,size_env,disable_env', [
        (256 * 1024 * 1024, '268435456', None),
        (0, '0', None),
        (256 * 1024 * 1024, None, ''),
        (256 * 1024 * 1024, None, '1'),
        (128 * 1024 * 1024, None, None),
        (1024 * 1024 * 1024, None, None),
    ])
    def test_pch_heap_respects_user_override(
            self, monkeypatch, custom_heap, size_env, disable_env):
        self._patch_compile_env(monkeypatch)
        monkeypatch.setattr(compiler, '_use_pch', True)
        if size_env is not None:
            monkeypatch.setenv('NVRTC_PCH_HEAP_SIZE', size_env)
        if disable_env is not None:
            monkeypatch.setenv('NVRTC_DISABLE_PCH', disable_env)

        monkeypatch.setattr(
            compiler,
            '_get_nvrtc_pch_heap_size',
            mock.MagicMock(return_value=custom_heap),
        )
        set_heap = mock.MagicMock()
        monkeypatch.setattr(compiler, '_set_nvrtc_pch_heap_size', set_heap)

        compiler._ensure_pch_heap_size()
        set_heap.assert_not_called()
        assert compiler._pch_heap_settled is True

    def test_pch_heap_error_warns_and_latches(self, monkeypatch):
        self._patch_compile_env(monkeypatch)
        monkeypatch.setattr(compiler, '_use_pch', True)
        fail = mock.MagicMock(side_effect=RuntimeError('boom'))
        monkeypatch.setattr(compiler, '_get_nvrtc_pch_heap_size', fail)

        with pytest.warns(RuntimeWarning, match='Failed to configure'):
            compiler._ensure_pch_heap_size()
        assert compiler._pch_heap_settled is True

        # Second invocation is a no-op rather than warning/failing repeatedly.
        compiler._ensure_pch_heap_size()
        assert fail.call_count == 1

    def test_concurrent_ensure_waits_for_resize(self, monkeypatch):
        import threading

        self._patch_compile_env(monkeypatch)
        entered_set = threading.Event()
        allow_finish = threading.Event()
        resize_done = False
        t2_observed_done = []

        monkeypatch.setattr(
            compiler,
            '_get_nvrtc_pch_heap_size',
            mock.MagicMock(return_value=256 * 1024 * 1024),
        )

        def slow_set(size):
            nonlocal resize_done
            entered_set.set()
            assert allow_finish.wait(timeout=5.0)
            resize_done = True

        set_spy = mock.MagicMock(side_effect=slow_set)
        monkeypatch.setattr(compiler, '_set_nvrtc_pch_heap_size', set_spy)

        def worker2():
            assert entered_set.wait(timeout=5.0)
            compiler._ensure_pch_heap_size()
            t2_observed_done.append(resize_done)

        t1 = threading.Thread(target=compiler._ensure_pch_heap_size)
        t2 = threading.Thread(target=worker2)
        t1.start()
        t2.start()
        assert entered_set.wait(timeout=5.0)
        allow_finish.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert t2_observed_done == [True]
        set_spy.assert_called_once_with(512 * 1024 * 1024)

    @pytest.mark.skipif(
        cuda_version() < 12080, reason='Requires NVRTC 12.8 or later')
    def test_cuda_bindings_pch_heap_subprocess(self):
        import os
        import subprocess
        import sys

        pytest.importorskip('cuda.bindings.nvrtc')

        # Run in fresh subprocesses so process-global NVRTC PCH heap state
        # in the pytest worker is never freed or reallocated mid-suite.
        script = (
            'from cuda.bindings import nvrtc as cb_nvrtc\n'
            'from cupy.cuda import compiler\n'
            'orig = compiler._get_nvrtc_pch_heap_size()\n'
            'assert orig == 256 * 1024 * 1024\n'
            'custom = 128 * 1024 * 1024\n'
            '(st,) = cb_nvrtc.nvrtcSetPCHHeapSize(custom)\n'
            'assert int(st) == 0\n'
            'compiler._ensure_pch_heap_size()\n'
            'assert compiler._get_nvrtc_pch_heap_size() == custom\n'
            'compiler._pch_heap_settled = False\n'
            'compiler._set_nvrtc_pch_heap_size(256 * 1024 * 1024)\n'
            'compiler._ensure_pch_heap_size()\n'
            'st, val = cb_nvrtc.nvrtcGetPCHHeapSize()\n'
            'assert int(st) == 0 and val == 512 * 1024 * 1024\n'
        )
        env = os.environ.copy()
        env.pop('NVRTC_PCH_HEAP_SIZE', None)
        env.pop('NVRTC_DISABLE_PCH', None)
        subprocess.run([sys.executable, '-c', script], env=env, check=True)

        env_zero = os.environ.copy()
        env_zero.pop('NVRTC_DISABLE_PCH', None)
        env_zero['NVRTC_PCH_HEAP_SIZE'] = '0'
        script_zero = (
            'from cupy.cuda import compiler\n'
            'assert compiler._get_nvrtc_pch_heap_size() == 0\n'
            'compiler._ensure_pch_heap_size()\n'
            'assert compiler._get_nvrtc_pch_heap_size() == 0\n'
        )
        subprocess.run(
            [sys.executable, '-c', script_zero], env=env_zero, check=True)

    @pytest.mark.slow
    @pytest.mark.skipif(
        cuda_version() < 12080, reason='Requires NVRTC 12.8 or later')
    def test_live_pch_reuse_cub_and_ndimage(self, tmp_path):
        import os
        import shutil
        import subprocess
        import sys

        pytest.importorskip('cuda.bindings.nvrtc')

        pch_dir = tmp_path / 'pch'
        cache_dir = tmp_path / 'cache'
        pch_dir.mkdir()
        cache_dir.mkdir()

        script = f"""
import io
import numpy as np
from cuda.bindings import nvrtc as cb_nvrtc
import cupy
from cupy.cuda import compiler
from cupy._core import _accelerator
from cupyx.scipy import ndimage as cp_ndi
from cupyx.scipy.ndimage import _spline_prefilter_core

pch_dir = {str(pch_dir)!r}
logs = []
orig_compile = compiler._NVRTCProgram.compile

def spy_compile(self, options=(), log_stream=None):
    buf = io.StringIO()
    if '--pch' in options:
        options = options + (
            f'--pch-dir={{pch_dir}}',
            '--pch-messages=true',
        )
    res = orig_compile(self, options, buf)
    msg = buf.getvalue()
    if log_stream is not None:
        log_stream.write(msg)
    if '--pch' in options:
        logs.append(msg)
    return res

compiler._NVRTCProgram.compile = spy_compile

# 1. ElementwiseKernel + spline prefilter RawKernel share _cupy_header PCH.
x32 = cupy.arange(256, dtype=cupy.float32)
ew_plain = cupy.ElementwiseKernel(
    'float32 x', 'float32 y', 'y = x + 1.0f', 'test_pch_ew_plain',
)
ew_plain(x32)
st, heap_bytes = cb_nvrtc.nvrtcGetPCHHeapSize()
assert int(st) == 0 and heap_bytes == 512 * 1024 * 1024
assert any('creating precompiled header' in m for m in logs)

logs.clear()
cupy.clear_memo()
spline_kern = _spline_prefilter_core.get_raw_spline1d_kernel(
    axis=0, ndim=2, mode='mirror', order=3, type_decls='',
)
spline_kern.compile()
assert len(logs) == 1
assert 'using precompiled header' in logs[0]

# 2. ndimage filter and cupy.bitwise_count share the cuda_workaround.h PCH.
img = cupy.ones((32, 32), dtype=cupy.float32)
arr_u32 = cupy.arange(64, dtype=cupy.uint32)
logs.clear()
out_f = cp_ndi.gaussian_filter(img, sigma=1.0)
np.testing.assert_allclose(cupy.asnumpy(out_f), 1.0, atol=1e-5)
assert any('creating precompiled header' in m for m in logs)
assert any('using precompiled header' in m for m in logs)

logs.clear()
bc = cupy.bitwise_count(arr_u32)
assert int(bc[7].get()) == 3
assert len(logs) == 1
assert 'using precompiled header' in logs[0]

# 3. Two-pass CUB ReductionKernel creates one PCH and reuses it in Pass 2.
_accelerator.set_reduction_accelerators(['cub'])
rx = cupy.ones(65536, dtype=cupy.float64)
cupy.clear_memo()
logs.clear()
cub_red = cupy.ReductionKernel(
    'float64 x', 'float64 y',
    'x * 2.0', 'a + b', 'y = a', '0.0', 'test_pch_cub_twopass',
)
out = cub_red(rx)
assert abs(float(out.get()) - 131072.0) < 1e-6
assert len(logs) == 2
assert 'creating precompiled header' in logs[0]
assert 'using precompiled header' in logs[1]
"""
        env = os.environ.copy()
        env.pop('NVRTC_PCH_HEAP_SIZE', None)
        env.pop('NVRTC_DISABLE_PCH', None)
        env['CUPY_NVRTC_USE_PCH'] = '1'
        env['CUPY_CACHE_DIR'] = str(cache_dir)
        env['TMPDIR'] = str(pch_dir)
        try:
            subprocess.run([sys.executable, '-c', script], env=env, check=True)
        finally:
            shutil.rmtree(pch_dir, ignore_errors=True)
            shutil.rmtree(cache_dir, ignore_errors=True)
