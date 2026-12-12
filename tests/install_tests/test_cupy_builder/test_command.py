from __future__ import annotations

import os
import sys
import time

import pytest
import setuptools
from setuptools.dist import Distribution

import _build_shared
from cupy_builder import _command
from cupy_builder._command import filter_files_by_extension
from cupy_builder._context import Context


def test_filter_files_by_extension():
    sources_cpp = ['a.cpp', 'b.cpp']
    sources_pyx = ['c.pyx']
    sources = sources_cpp + sources_pyx
    assert filter_files_by_extension(
        sources, '.cpp') == (sources_cpp, sources_pyx)
    assert filter_files_by_extension(
        sources, '.pyx') == (sources_pyx, sources_cpp)
    assert filter_files_by_extension(
        sources, '.cu') == ([], sources)
    assert filter_files_by_extension(
        sources_cpp, '.cpp') == (sources_cpp, [])
    assert filter_files_by_extension(
        sources_cpp, '.pyx') == ([], sources_cpp)


@pytest.mark.parametrize('force', [False, True])
def test_compile_device_code_honors_force(tmp_path, monkeypatch, force):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'k.cu').write_text('')
    obj_ext = 'obj' if sys.platform == 'win32' else 'o'
    obj = tmp_path / 'build' / 'temp.device_objects' / f'k.cu.{obj_ext}'
    obj.parent.mkdir(parents=True)
    obj.write_text('')
    # Up to date: newer than the source.
    later = time.time() + 3600
    os.utime(obj, (later, later))
    compiled = []
    for cls in (_command.DeviceCompilerUnix, _command.DeviceCompilerWin32):
        monkeypatch.setattr(
            cls, 'compile',
            lambda self, obj, src, ext: compiled.append(src))

    ctx = Context('.', _env={}, _argv=[])
    ext = setuptools.Extension('k', ['k.cu', 'k.cpp'])
    sources, objects = _command.compile_device_code(ctx, ext, force=force)
    assert sources == ['k.cpp']
    assert objects == [f'build/temp.device_objects/k.cu.{obj_ext}']
    assert compiled == (['k.cu'] if force else [])


@pytest.mark.parametrize('flag', [False, True])
def test_build_config_change_forces_build_ext(monkeypatch, flag):
    monkeypatch.setattr(_build_shared, 'force_build_ext', flag)
    cmd = _command.custom_build_ext(
        Distribution({'name': 'cupy', 'version': '0'}))
    cmd.finalize_options()
    assert bool(cmd.force) is flag
