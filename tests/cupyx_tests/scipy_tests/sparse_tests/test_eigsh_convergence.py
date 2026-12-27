from __future__ import annotations
import warnings

import pytest

import cupy
from cupy import testing
from cupyx.scipy.sparse.linalg import eigsh


@pytest.mark.parametrize('return_eigenvectors', [True, False])
@pytest.mark.parametrize('b, maxiter, warn', [
    (1., 3, True),       # First sweep misses the tolerance.
    (1.e-6, 3, False),   # Converges exactly at the limit.
    (1.e-6, 5, False),   # Converges before the limit.
    (1., 4, True),       # A restart takes the count past the limit.
])
def test_eigsh_maxiter_warning(b, maxiter, warn, return_eigenvectors):
    # With v0=e1 the first three Lanczos vectors are e1, e2, e3.
    # The smallest Ritz value is 2-sqrt(2) and the residual is b/2.
    a = cupy.array([[2., 1., 0., 0.],
                    [1., 2., 1., 0.],
                    [0., 1., 2., b],
                    [0., 0., b, 2.]])
    v0 = cupy.array([1., 0., 0., 0.])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        result = eigsh(a, k=1, which='SA', v0=v0, ncv=3, tol=1.e-6,
                       maxiter=maxiter,
                       return_eigenvectors=return_eigenvectors)

    messages = [m for m in caught if m.category is RuntimeWarning]
    assert len(messages) == int(warn)
    if warn:
        assert 'eigsh did not converge' in str(messages[0].message)
    w = result[0] if return_eigenvectors else result
    assert w.shape == (1,)
    if maxiter == 3:
        testing.assert_allclose(w, [2 - 2**0.5], rtol=1.e-12)
