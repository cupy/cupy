from __future__ import annotations

# Use a `from` import so `libs.__getattr__` runs cuda-pathfinder first.
from cupy_backends.cuda.libs import _cusparselt  # noqa: F401
from cupy_backends.cuda.libs import _warn_deprecated
from cupy_backends.cuda.libs._cusparselt import *  # noqa: F401, F403

_warn_deprecated(
    'cuSPARSELt bindings are deprecated in CuPy 14.3 and will be removed in '
    'a future release. Use nvmath.bindings.cusparseLt instead.'
)
