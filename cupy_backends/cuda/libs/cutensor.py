from __future__ import annotations

# Use a `from` import so `libs.__getattr__` runs cuda-pathfinder first.
from cupy_backends.cuda.libs import _cutensor
from cupy_backends.cuda.libs import _warn_deprecated
from cupy_backends.cuda.libs._cutensor import *  # noqa: F401, F403

# Preserve Cython C-API lookup for extensions compiled against the old module.
__pyx_capi__ = _cutensor.__pyx_capi__

_warn_deprecated(
    'cuTENSOR and cuTENSORMg bindings are deprecated in CuPy 14.3 and will '
    'be removed in a future release. Use nvmath.bindings.cutensor and '
    'nvmath.bindings.cutensorMp (which replaces cuTENSORMg) instead.'
)
