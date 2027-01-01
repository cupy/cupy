from __future__ import annotations

from distutils import ccompiler
from distutils import sysconfig
import os
import unittest

import pytest

from cupy_builder import cupy_setup_build
from cupy_builder._context import Context
from cupy_builder import install_build as build
from . import _from_install_import

_build_shared = _from_install_import('_build_shared')


test_hip = bool(int(os.environ.get('CUPY_INSTALL_USE_HIP', '0')))


def test_stable_numpy_include_dir(monkeypatch, tmp_path):
    fake_inc = tmp_path / 'venv_numpy' / 'include'
    (fake_inc / 'numpy').mkdir(parents=True)
    (fake_inc / 'numpy' / 'arrayobject.h').write_text('// header\n')
    monkeypatch.setattr(
        cupy_setup_build.np, 'get_include', lambda: str(fake_inc))
    src_root = tmp_path / 'src'
    src_root.mkdir()
    ctx = Context(str(src_root), _env={}, _argv=[])

    monkeypatch.setattr(cupy_setup_build.sys, 'exec_prefix', '/same')
    monkeypatch.setattr(cupy_setup_build.sys, 'base_exec_prefix', '/same')
    assert cupy_setup_build._stable_numpy_include_dir(ctx) == str(fake_inc)

    monkeypatch.setattr(cupy_setup_build.sys, 'exec_prefix', '/tmp/build-env')
    stable = cupy_setup_build._stable_numpy_include_dir(ctx)
    assert stable == str(src_root / 'build' / 'numpy_include')
    assert (src_root / 'build' / 'numpy_include' / 'numpy'
            / 'arrayobject.h').read_text() == '// header\n'


@pytest.mark.parametrize(
    ('machine', 'expected'),
    [('AMD64', 'x64'), ('x86_64', 'x64'), ('ARM64', 'arm64'),
     ('aarch64', 'arm64')])
def test_get_win32_cuda_arch(monkeypatch, machine, expected):
    monkeypatch.setattr(build.platform, 'machine', lambda: machine)
    assert build._get_win32_cuda_arch() == expected


class TestGetCudaPath:

    @pytest.fixture(autouse=True)
    def _isolate(self, monkeypatch, tmp_path):
        for name in ('CUPY_INSTALL_USE_HIP', 'CUPY_USE_CUDA_PYTHON',
                     'CUDA_PATH', 'CUDA_HOME'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(build, '_cuda_path', 'NOT_INITIALIZED')
        self.nvcc_root = str(tmp_path / 'nvcc_root')
        monkeypatch.setattr(
            build.utils, 'search_on_path',
            lambda names: os.path.join(self.nvcc_root, 'bin', 'nvcc'))

    def test_cuda_python_tries_cuda_path_or_home_first(
            self, monkeypatch, tmp_path):
        cuda_path = str(tmp_path / 'cuda')
        os.makedirs(cuda_path)
        monkeypatch.setattr(_build_shared, '_get_cuda_path', lambda: cuda_path)
        assert build.get_cuda_path() == cuda_path

    def test_cuda_python_falls_back_when_it_does_not_exist(
            self, monkeypatch, tmp_path):
        missing = str(tmp_path / 'missing')
        monkeypatch.setattr(_build_shared, '_get_cuda_path', lambda: missing)
        assert build.get_cuda_path() == os.path.normpath(self.nvcc_root)

    def test_cuda_python_falls_back_when_neither_is_set(self, monkeypatch):
        def neither():
            raise RuntimeError('Environment variable CUDA_PATH or CUDA_HOME '
                               'is not set')

        monkeypatch.setattr(_build_shared, '_get_cuda_path', neither)
        assert build.get_cuda_path() == os.path.normpath(self.nvcc_root)

    @pytest.mark.parametrize('env', [
        {'CUPY_INSTALL_USE_HIP': '1'}, {'CUPY_USE_CUDA_PYTHON': '0'}])
    def test_no_pathfinder_without_cuda_python(self, monkeypatch, env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(
            _build_shared, '_get_cuda_path',
            lambda: pytest.fail('cuda.pathfinder must not be used'))
        assert build.get_cuda_path() == os.path.normpath(self.nvcc_root)


class TestCheckVersion(unittest.TestCase):

    def setUp(self):
        ctx = Context('.', _env={}, _argv=[])
        self.compiler = ccompiler.new_compiler()
        sysconfig.customize_compiler(self.compiler)
        self.settings = build.get_compiler_setting(ctx, test_hip)

    @pytest.mark.skipif(not test_hip, reason='For ROCm/HIP environment')
    def test_check_hip_version(self):
        with self.assertRaises(RuntimeError):
            build.get_hip_version()
        assert build.check_hip_version(
            self.compiler, self.settings)
        assert isinstance(build.get_hip_version(), int)
        assert isinstance(build.get_hip_version(True), str)
