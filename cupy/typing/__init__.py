from __future__ import annotations

from typing import TYPE_CHECKING

from cupy.typing._types import ArrayLike  # NOQA
from cupy.typing._types import DTypeLike  # NOQA
from cupy.typing._types import NDArray  # NOQA

if TYPE_CHECKING:
    from numpy.typing import NBitBase as NBitBase

__all__ = ['ArrayLike', 'DTypeLike', 'NBitBase', 'NDArray']


def __getattr__(name: str) -> object:
    if name == 'NBitBase':
        import numpy.typing
        return numpy.typing.NBitBase
    raise AttributeError(
        f"module '{__name__}' has no attribute '{name}'")
