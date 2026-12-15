from __future__ import annotations

from unittest import mock

import pytest

from cupy import _environment
import cupy_backends.cuda.libs as cuda_libs


@pytest.mark.thread_unsafe(reason='mutates _environment preload state')
def test_preload_cutensor_loads_cutensor_mg():
    calls = []

    def fake_load(name):
        calls.append(name)
        return f'loaded:{name}'

    with (
        mock.patch.object(
            _environment, '_can_attempt_preload', return_value=True
        ),
        mock.patch.dict(_environment._preload_libs, {'cutensor': None}),
        mock.patch(
            'cuda.pathfinder.load_nvidia_dynamic_lib', side_effect=fake_load
        ),
    ):
        _environment._preload_library('cutensor')
        assert calls == ['cutensorMg', 'cutensor']
        assert _environment._preload_libs['cutensor']['pathfinder'] == [
            'loaded:cutensorMg',
            'loaded:cutensor',
        ]


@pytest.mark.skipif(
    cuda_libs._runtime.is_hip, reason='CUDA-only dynamic library loading'
)
def test_libs_getattr_cutensor_loads_cutensor_mg():
    calls = []

    def fake_load(name):
        calls.append(name)
        return f'loaded:{name}'

    sentinel = object()
    with (
        mock.patch.object(
            cuda_libs._pathfinder,
            'load_nvidia_dynamic_lib',
            side_effect=fake_load,
        ),
        mock.patch.object(
            cuda_libs._importlib, 'import_module', return_value=sentinel
        ) as import_mock,
    ):
        assert cuda_libs.__getattr__('_cutensor') is sentinel
        assert calls == ['cutensorMg', 'cutensor']
        import_mock.assert_called_once_with(
            'cupy_backends.cuda.libs._cutensor'
        )
