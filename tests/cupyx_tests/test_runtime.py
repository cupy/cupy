from __future__ import annotations

import unittest
from unittest import mock

import cupy
import cupyx


def _get_error_func(error, *args, **kwargs):
    def raise_error(*_args, **_kwargs):
        raise error(*args, **kwargs)
    return raise_error


class TestRuntime(unittest.TestCase):
    def test_runtime(self):
        runtime = cupyx.get_runtime_info()
        assert cupy.__version__ == runtime.cupy_version
        assert cupy.__version__ in str(runtime)

    def test_error(self):
        runtime = cupyx.get_runtime_info()
        assert 'Error' not in str(runtime)

        with mock.patch(
                'cupy_backends.cuda.api.runtime.driverGetVersion',
                side_effect=_get_error_func(
                    cupy.cuda.runtime.CUDARuntimeError, 0)):
            runtime = cupyx.get_runtime_info()
            assert 'CUDARuntimeError' in str(runtime)

        with mock.patch(
                'cupy_backends.cuda.api.runtime.runtimeGetVersion',
                side_effect=_get_error_func(
                    cupy.cuda.runtime.CUDARuntimeError, 0)):
            runtime = cupyx.get_runtime_info()
            assert 'CUDARuntimeError' in str(runtime)


def test_optional_lib_not_built_reports_all_none():
    with (
        mock.patch.object(
            cupy._util, 'cutensor_build_ver', None, create=True
        ),
        mock.patch.object(
            cupy._util, 'cusparselt_build_ver', None, create=True
        ),
        mock.patch.object(cupy._util, 'nccl_build_ver', None, create=True),
        mock.patch.object(
            cupy._util, 'numpy_build_ver', '2.4.0', create=True
        ),
        mock.patch(
            'cupyx._runtime._load_and_get_path',
            return_value='/fake/lib.so',
        ),
    ):
        info = cupyx.get_runtime_info(full=True)
        assert info.numpy_build_version == '2.4.0'
        assert 'NumPy Build Version' in str(info)
        assert 'NumPy Runtime Version' in str(info)
        assert info.nccl_build_version is None
        assert info.nccl_runtime_version is None
        assert info.nccl_path is None
        assert info.cutensor_build_version is None
        assert info.cutensor_version is None
        assert info.cutensor_path is None
        assert info.cusparselt_build_version is None
        assert info.cusparselt_version is None
        assert info.cusparselt_path is None


def test_optional_lib_built_but_missing_at_runtime():
    orig_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'cupy_backends.cuda.libs' and set(fromlist) & {
            'nccl', '_cutensor', '_cusparselt'
        }:
            raise ImportError('missing runtime library')
        return orig_import(name, globals, locals, fromlist, level)

    with (
        mock.patch.object(
            cupy._util, 'nccl_build_ver', 23007, create=True
        ),
        mock.patch.object(
            cupy._util, 'cutensor_build_ver', 20401, create=True
        ),
        mock.patch.object(
            cupy._util, 'cusparselt_build_ver', 801, create=True
        ),
        mock.patch.object(
            cupy._util, 'numpy_build_ver', '2.4.0', create=True
        ),
        mock.patch.object(
            cupy._environment, '_can_attempt_preload', return_value=False
        ),
        mock.patch('builtins.__import__', side_effect=fake_import),
    ):
        info = cupyx.get_runtime_info(full=True)
        assert info.nccl_build_version == 23007
        assert info.nccl_runtime_version is None
        assert info.nccl_path is None
        assert info.cutensor_build_version == 20401
        assert info.cutensor_version is None
        assert info.cutensor_path is None
        assert info.cusparselt_build_version == 801
        assert info.cusparselt_version is None
        assert info.cusparselt_path is None
