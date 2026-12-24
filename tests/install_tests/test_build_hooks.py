from __future__ import annotations

import os

import pytest

from cupy_builder._context import Context
from . import _from_install_import

_build_shared = _from_install_import('_build_shared')
build_hooks = _from_install_import('build_hooks')


_CACHED = (
    '_cuda_python_table', '_bindings_floors', '_nvmath_floor',
    '_determine_cuda_major_version', 'cuda_python_versions',
)


def _clear_caches():
    for function in (
            *(getattr(build_hooks, name) for name in _CACHED),
            _build_shared._get_cuda_path):
        if hasattr(function, 'cache_clear'):
            function.cache_clear()


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for name in (
            'CUPY_INSTALL_USE_HIP', 'CUPY_USE_CUDA_PYTHON',
            'CUPY_INCLUDE_PATH', 'CUDA_PATH', 'CUDA_HOME',
            'CONDA_OVERRIDE_CUDA', 'CONDA_BUILD_CROSS_COMPILATION'):
        monkeypatch.delenv(name, raising=False)
    _clear_caches()
    yield
    _clear_caches()


def _write_cuda_h(tmp_path, cuda_version):
    include = tmp_path / 'include'
    include.mkdir(parents=True, exist_ok=True)
    (include / 'cuda.h').write_text(f'#define CUDA_VERSION {cuda_version}\n')
    return str(tmp_path)


def _use_cuda_path(monkeypatch, cuda_path):
    monkeypatch.setattr(build_hooks, '_get_cuda_path', lambda: cuda_path)


def _no_cuda_lookup(monkeypatch):
    def fail():
        pytest.fail('builds without CUDA Python must not look up CUDA here')
    monkeypatch.setattr(build_hooks, '_get_cuda_path', fail)
    monkeypatch.setattr(_build_shared, '_get_cuda_path', fail)


def _fake_bindings(monkeypatch, version, cuda_version=None):
    def installed_cuda_bindings():
        if version is None:
            raise ModuleNotFoundError(
                "No module named 'cuda.bindings'", name='cuda.bindings')
        if cuda_version is not None:
            return version, cuda_version
        major, minor = (int(part) for part in version.split('.')[:2])
        return version, major * 1000 + minor * 10

    monkeypatch.setattr(
        build_hooks, '_installed_cuda_bindings', installed_cuda_bindings)


def _fake_nvmath(monkeypatch, version):
    def installed_nvmath():
        if version is None:
            raise ModuleNotFoundError(
                "No module named 'nvmath'", name='nvmath')
        return version

    monkeypatch.setattr(build_hooks, '_installed_nvmath', installed_nvmath)


def _floor(major):
    return build_hooks._bindings_floors()[major]


def _floor_str(major):
    return build_hooks.format_version(_floor(major))


def _nvmath_floor_str():
    return build_hooks.format_version(build_hooks._nvmath_floor())


def _header_of(triple, minor_offset=0):
    return triple[0] * 1000 + (triple[1] + minor_offset) * 10


@pytest.mark.parametrize('env', [
    {},
    {'CUPY_USE_CUDA_PYTHON': '1'},
    {'CUPY_USE_CUDA_PYTHON': '0'},
    {'CUPY_INSTALL_USE_HIP': '0'},
    {'CUPY_INSTALL_USE_HIP': '1'},
    {'CUPY_INSTALL_USE_HIP': '1', 'CUPY_USE_CUDA_PYTHON': '0'},
])
def test_build_mode_matches_context(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    ctx = Context('.', _env=env, _argv=[])
    assert build_hooks.use_hip() == ctx.use_hip
    assert build_hooks.use_cuda_python() == ctx.use_cuda_python


class TestGetCudaMajorVersion:

    @pytest.mark.parametrize(('cuda_version', 'expected_major'), [
        (12000, '12'), (12090, '12'), (13000, '13'), (13040, '13')])
    def test_cuda_headers_parsing(
            self, tmp_path, monkeypatch, cuda_version, expected_major):
        _use_cuda_path(monkeypatch, _write_cuda_h(tmp_path, cuda_version))
        assert build_hooks._determine_cuda_major_version() == expected_major

    def test_cupy_include_path_takes_precedence(self, tmp_path, monkeypatch):
        cuda_path = _write_cuda_h(tmp_path / 'cuda', 12090)
        extra = tmp_path / 'extra'
        extra.mkdir()
        (extra / 'cuda.h').write_text('#  define CUDA_VERSION 13040\n')
        monkeypatch.setenv('CUPY_INCLUDE_PATH', str(extra))
        _use_cuda_path(monkeypatch, cuda_path)
        assert build_hooks._determine_cuda_major_version() == '13'

    @pytest.mark.parametrize('variable', ['CUDA_PATH', 'CUDA_HOME'])
    def test_cuda_path_or_home(self, tmp_path, monkeypatch, variable):
        pytest.importorskip('cuda.pathfinder')
        from cuda.pathfinder import get_cuda_path_or_home
        get_cuda_path_or_home.cache_clear()
        monkeypatch.setenv(variable, _write_cuda_h(tmp_path, 12090))
        try:
            assert build_hooks._determine_cuda_major_version() == '12'
        finally:
            get_cuda_path_or_home.cache_clear()

    def test_falls_back_to_nvcc_on_path(self, tmp_path, monkeypatch):
        cuda_path = _write_cuda_h(tmp_path, 13000)
        nvcc = os.path.join(cuda_path, 'bin', 'nvcc')

        def no_cuda_path():
            raise RuntimeError('neither is set')

        monkeypatch.setattr(_build_shared, '_get_cuda_path', no_cuda_path)
        monkeypatch.setattr(build_hooks.shutil, 'which', lambda name: nvcc)
        assert build_hooks._determine_cuda_major_version() == '13'

    def test_missing_cuda_is_a_build_error(self, monkeypatch):
        def no_cuda():
            raise RuntimeError('no CUDA')

        monkeypatch.setattr(build_hooks, '_get_cuda_path', no_cuda)
        with pytest.raises(RuntimeError, match='CUDA_PATH or CUDA_HOME'):
            build_hooks._determine_cuda_major_version()

    def test_cuda_h_without_version_is_a_build_error(
            self, tmp_path, monkeypatch):
        (tmp_path / 'include').mkdir()
        (tmp_path / 'include' / 'cuda.h').write_text('/* no version */\n')
        _use_cuda_path(monkeypatch, str(tmp_path))
        with pytest.raises(
                RuntimeError, match='Cannot determine CUDA major version'):
            build_hooks._determine_cuda_major_version()

    @pytest.mark.parametrize('env', [
        {'CUPY_INSTALL_USE_HIP': '1'}, {'CUPY_USE_CUDA_PYTHON': '0'}])
    def test_none_without_cuda_python(self, monkeypatch, env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        _no_cuda_lookup(monkeypatch)
        assert build_hooks._determine_cuda_major_version() is None
        assert build_hooks.cuda_python_versions() is None


class TestBuildConfigurationCheck:

    @pytest.mark.parametrize('major', [12, 13])
    def test_floor_bindings_and_matching_header_pass(
            self, tmp_path, monkeypatch, major):
        floor = _floor(major)
        _fake_bindings(monkeypatch, f'{_floor_str(major)}+g1234abc')
        _fake_nvmath(monkeypatch, f'{_nvmath_floor_str()}.dev3+gabcdef0')
        cuda_path = _write_cuda_h(tmp_path, _header_of(floor))
        assert build_hooks._check_build_configuration(
            cuda_path, str(major)) == (
                f'{_nvmath_floor_str()}.dev3', _floor_str(major))

    @pytest.mark.parametrize('minor_offset', [1, 5])
    def test_newer_header_than_bindings_passes(
            self, tmp_path, monkeypatch, minor_offset):
        floor = _floor(13)
        _fake_bindings(monkeypatch, _floor_str(13))
        _fake_nvmath(monkeypatch, _nvmath_floor_str())
        cuda_path = _write_cuda_h(tmp_path, _header_of(floor, minor_offset))
        build_hooks._check_build_configuration(cuda_path, '13')

    def test_older_header_than_bindings_fails(self, tmp_path, monkeypatch):
        _fake_bindings(monkeypatch, '13.5.0')
        _fake_nvmath(monkeypatch, _nvmath_floor_str())
        cuda_path = _write_cuda_h(tmp_path, 13040)
        with pytest.raises(RuntimeError) as excinfo:
            build_hooks._check_build_configuration(cuda_path, '13')
        message = str(excinfo.value)
        assert message.startswith(
            'CuPy needs CUDA 13.5 or newer headers '
            'to build with the installed cuda-bindings 13.5.0, but ')
        assert os.path.realpath(
            os.path.join(cuda_path, 'include', 'cuda.h')) in message
        assert 'is CUDA 13.4.' in message

    def test_bindings_below_the_floor_fail(self, tmp_path, monkeypatch):
        floor = _floor(13)
        below = (f'{floor[0]}.{floor[1]}.{floor[2] - 1}' if floor[2]
                 else f'{floor[0]}.{floor[1] - 1}.99')
        _fake_bindings(monkeypatch, below)
        cuda_path = _write_cuda_h(tmp_path, 13040)
        with pytest.raises(
                RuntimeError,
                match=r'requires cuda-bindings >= 13\.\d+\.\d+ for CUDA 13'):
            build_hooks._check_build_configuration(cuda_path, '13')

    def test_bindings_of_another_major_fail(self, tmp_path, monkeypatch):
        _fake_bindings(monkeypatch, _floor_str(13))
        cuda_path = _write_cuda_h(tmp_path, 12090)
        with pytest.raises(
                RuntimeError,
                match=('This CuPy build is for CUDA 12, but the installed '
                       f'cuda-bindings is {_floor_str(13)}')):
            build_hooks._check_build_configuration(cuda_path, '12')

    def test_development_bindings_pass_on_their_generated_header(
            self, tmp_path, monkeypatch):
        floor = _floor(13)
        new_header = _header_of(floor, 1)
        _fake_bindings(
            monkeypatch, f'{_floor_str(13)}.dev5+gabcdef0',
            cuda_version=new_header)
        _fake_nvmath(monkeypatch, _nvmath_floor_str())
        cuda_path = _write_cuda_h(tmp_path, new_header)
        build_hooks._check_build_configuration(cuda_path, '13')

    def test_missing_bindings_is_a_build_error(self, tmp_path, monkeypatch):
        _fake_bindings(monkeypatch, None)
        cuda_path = _write_cuda_h(tmp_path, 13040)
        with pytest.raises(
                RuntimeError, match='requires cuda-bindings to build'):
            build_hooks._check_build_configuration(cuda_path, '13')

    def test_unparseable_bindings_version_is_a_build_error(
            self, tmp_path, monkeypatch):
        _fake_bindings(monkeypatch, '0.1.dev1+g0d22cb444')
        cuda_path = _write_cuda_h(tmp_path, 13040)
        with pytest.raises(
                RuntimeError,
                match='Cannot parse the installed cuda-bindings version'):
            build_hooks._check_build_configuration(cuda_path, '13')

    def test_unsupported_major_is_a_build_error(self, tmp_path, monkeypatch):
        _fake_bindings(monkeypatch, '14.0.0')
        cuda_path = _write_cuda_h(tmp_path, 14000)
        with pytest.raises(RuntimeError, match='does not support CUDA 14'):
            build_hooks._check_build_configuration(cuda_path, '14')

    def test_missing_nvmath_is_a_build_error(self, tmp_path, monkeypatch):
        _fake_bindings(monkeypatch, _floor_str(13))
        _fake_nvmath(monkeypatch, None)
        cuda_path = _write_cuda_h(tmp_path, _header_of(_floor(13)))
        with pytest.raises(
                RuntimeError, match='requires nvmath-python to build'):
            build_hooks._check_build_configuration(cuda_path, '13')

    @pytest.mark.parametrize('nvmath_version', ['1.0.0', '2.0.0', '0.1.dev1'])
    def test_unsupported_nvmath_is_a_build_error(
            self, tmp_path, monkeypatch, nvmath_version):
        _fake_bindings(monkeypatch, _floor_str(13))
        _fake_nvmath(monkeypatch, nvmath_version)
        cuda_path = _write_cuda_h(tmp_path, _header_of(_floor(13)))
        with pytest.raises(
                RuntimeError,
                match=f'requires nvmath-python>={_nvmath_floor_str()},<2'):
            build_hooks._check_build_configuration(cuda_path, '13')

    def test_versions_are_checked_once_per_process(
            self, tmp_path, monkeypatch):
        calls = []
        _use_cuda_path(monkeypatch, _write_cuda_h(tmp_path, 13050))
        monkeypatch.setattr(
            build_hooks, '_check_build_configuration',
            lambda cuda_path, cuda_major: calls.append(cuda_major) or (
                '1.1.0', '13.5.0'))
        assert build_hooks.cuda_python_versions() == ('1.1.0', '13.5.0')
        assert build_hooks.cuda_python_versions() == ('1.1.0', '13.5.0')
        assert calls == ['13']


class TestFloorsFromPyproject:

    def test_the_checkout_declares_both_majors(self):
        floors = build_hooks._bindings_floors()
        assert list(floors) == [12, 13]
        assert all(floor[0] == major for major, floor in floors.items())
        assert build_hooks.nvmath_requirement().startswith('nvmath-python>=')

    @pytest.mark.parametrize(('table', 'match'), [
        ('nvmath-python = "1.1.0"\ncuda-bindings = { 13 = "13.4" }\n',
         "pin cuda-bindings for CUDA 13 as '13.<minor>.<patch>'"),
        ('nvmath-python = "1.1.0"\ncuda-bindings = { 13 = "12.9.0" }\n',
         "pin cuda-bindings for CUDA 13 as '13.<minor>.<patch>'"),
        ('nvmath-python = "1.1"\ncuda-bindings = { 13 = "13.0.1" }\n',
         "pin nvmath-python as '<major>.<minor>.<patch>'"),
    ])
    def test_malformed_table_is_a_build_error(
            self, tmp_path, monkeypatch, table, match):
        pyproject = tmp_path / 'pyproject.toml'
        pyproject.write_text(f'[tool.cupy.cuda-python]\n{table}')
        monkeypatch.setattr(build_hooks, '_PYPROJECT_PATH', pyproject)
        _use_cuda_path(monkeypatch, _write_cuda_h(tmp_path, 13040))
        with pytest.raises(RuntimeError, match=r'pyproject\.toml: .*' + match):
            build_hooks._get_cuda_bindings_require()


class TestBuildRequirement:

    @staticmethod
    def _extra(major):
        return [build_hooks.nvmath_requirement(),
                f'cuda-core[minimal-sysctk{major}]']

    @pytest.mark.parametrize('major', [12, 13])
    def test_caps_at_the_headers_minor(self, tmp_path, monkeypatch, major):
        from packaging.specifiers import SpecifierSet

        floor = _floor(major)
        _use_cuda_path(
            monkeypatch, _write_cuda_h(tmp_path, _header_of(floor, 1)))
        requirement, *extra = build_hooks._get_cuda_bindings_require()
        assert requirement == (
            f'cuda-bindings>={_floor_str(major)},<{major}.{floor[1] + 2}')
        assert extra == self._extra(major)
        specifiers = SpecifierSet(requirement.removeprefix('cuda-bindings'))
        assert specifiers.contains(_floor_str(major))
        assert specifiers.contains(f'{major}.{floor[1] + 1}.0')
        assert not specifiers.contains(f'{major}.{floor[1] + 2}.0')

    def test_requests_the_floor_alone_when_the_header_is_below_it(
            self, tmp_path, monkeypatch):
        floor = _floor(12)
        _use_cuda_path(
            monkeypatch, _write_cuda_h(tmp_path, _header_of(floor, -1)))
        assert build_hooks._get_cuda_bindings_require() == [
            f'cuda-bindings>={_floor_str(12)},<13', *self._extra(12)]

    def test_unsupported_major_names_the_supported_ones(
            self, tmp_path, monkeypatch):
        _use_cuda_path(monkeypatch, _write_cuda_h(tmp_path, 11080))
        with pytest.raises(
                RuntimeError, match='does not support CUDA 11.*12, 13'):
            build_hooks._get_cuda_bindings_require()

    @pytest.mark.parametrize('env', [
        {'CUPY_INSTALL_USE_HIP': '1'}, {'CUPY_USE_CUDA_PYTHON': '0'}])
    def test_nothing_without_cuda_python(self, monkeypatch, env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        _no_cuda_lookup(monkeypatch)
        monkeypatch.setattr(
            build_hooks._build_meta, 'get_requires_for_build_wheel',
            lambda config_settings: ['setuptools-requirement'])
        assert build_hooks.get_requires_for_build_wheel() == [
            'setuptools-requirement']

    @pytest.mark.parametrize('hook', ['wheel', 'editable'])
    def test_hooks_add_the_requirements(self, tmp_path, monkeypatch, hook):
        _use_cuda_path(monkeypatch, _write_cuda_h(tmp_path, 13050))
        monkeypatch.setattr(
            build_hooks._build_meta, f'get_requires_for_build_{hook}',
            lambda config_settings: ['setuptools-requirement'])
        requires = getattr(build_hooks, f'get_requires_for_build_{hook}')()
        assert requires == [
            'setuptools-requirement',
            *build_hooks._get_cuda_bindings_require()]
