"""Private CoreIR execution backends, imported on demand."""

from __future__ import annotations
from .cupy import CuPyBackend

__all__ = ["CuPyBackend"]


def __getattr__(name):
    if name == 'CuPyBackend':
        return CuPyBackend
    raise AttributeError(name)
