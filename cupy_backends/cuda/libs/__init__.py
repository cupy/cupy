from __future__ import annotations

import importlib as _importlib
import os as _os
import sys as _sys
import types as _types
import warnings as _warnings

from cupy_backends.cuda.api import runtime as _runtime

if not _runtime.is_hip:
    from cuda import pathfinder as _pathfinder


# All submodules are already made lazily loaded (and they should continue
# remaining so). The problem we are solving is we want to load the required
# C library before the submodule that needs it is imported. This list of
# submodules are supported by the pathfinder.
#
# Note: Do NOT add "nvrtc" here. It is run-time linked instead of dynamically
# linked, so its loading is further deferred (to inside SoftLink).
_submodules = (
    'cublas', 'cusolver', 'cusparse', 'curand', 'nccl', '_cutensor',
    '_cusparselt',
)
_submodules_runtime_link = (
    'nvrtc', 'nvtx', 'cutensor', 'cusparselt',
)


def _warn_deprecated(message: str) -> None:
    skip = {
        'cupy_backends.cuda.libs',
        'cupy_backends.cuda.libs.cutensor',
        'cupy_backends.cuda.libs.cusparselt',
        'cupy.cuda.cutensor',
        'importlib',
    }
    level = 2
    frame: _types.FrameType | None = _sys._getframe(1)
    while frame is not None:
        fname = frame.f_code.co_filename
        if 'importlib' in fname and '_bootstrap' in fname:
            frame = frame.f_back
            continue
        if frame.f_globals.get('__name__') in skip:
            level += 1
            frame = frame.f_back
            continue
        break
    _warnings.warn(message, DeprecationWarning, stacklevel=level)


def __getattr__(name):
    if not _runtime.is_hip and name in _submodules:
        try:
            if name == '_cusparselt':
                pathfinder_names = ('cusparseLt',)
            elif name == '_cutensor':
                # _cutensor's extension links against both libcutensorMg and
                # libcutensor, which cuda-pathfinder exposes separately.
                pathfinder_names = ('cutensorMg', 'cutensor')
            else:
                pathfinder_names = (name,)
            for pathfinder_name in pathfinder_names:
                _pathfinder.load_nvidia_dynamic_lib(pathfinder_name)
        except _pathfinder.DynamicLibNotFoundError as e:
            if _os.environ.get('CUPY_CI') is None:
                raise ImportError(str(e)) from e

    if name in (_submodules + _submodules_runtime_link):
        return _importlib.import_module(f'cupy_backends.cuda.libs.{name}')

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")
