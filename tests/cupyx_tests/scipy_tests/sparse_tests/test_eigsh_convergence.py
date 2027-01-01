from __future__ import annotations
import re
import warnings

import pytest

import cupy
from cupy import testing
from cupyx.scipy.sparse.linalg import _eigen, eigsh, svds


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
        message = str(messages[0].message)
        assert 'eigsh did not converge' in message
        assert f'maxiter={maxiter}' in message
        assert messages[0].filename == __file__
    w = result[0] if return_eigenvectors else result
    assert w.shape == (1,)
    if maxiter == 3:
        testing.assert_allclose(w, [2 - 2**0.5], rtol=1.e-12)


@pytest.mark.thread_unsafe(reason='monkeypatches _eigsh_solve_ritz')
@pytest.mark.parametrize('tol, warn', [(5.e-8, True), (0., False)])
def test_eigsh_no_room_to_restart(monkeypatch, tol, warn):
    # k = n - 1 leaves no room to restart, even with the default maxiter.
    # Fix the trailing beta to avoid relying on roundoff in a full basis.
    # It affects only the residual estimates, not the Ritz pairs.
    solve_ritz = _eigen._eigsh_solve_ritz

    def fixed_beta(alpha, beta, *args):
        beta = beta.copy()
        beta[-1] = 1.e-7
        return solve_ritz(alpha, beta, *args)

    monkeypatch.setattr(_eigen, '_eigsh_solve_ritz', fixed_beta)
    a = cupy.array([[2., 1., 0.],
                    [1., 2., 1.],
                    [0., 1., 2.]], dtype=cupy.float32)
    v0 = cupy.array([1., 0., 0.], dtype=a.dtype)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        w, _ = eigsh(a, k=2, which='SA', v0=v0, tol=tol)

    testing.assert_allclose(w, [2 - 2**0.5, 2], rtol=1.e-6)
    messages = [m for m in caught if m.category is RuntimeWarning]
    assert len(messages) == int(warn)
    if warn:
        message = str(messages[0].message)
        assert 'no room to restart' in message
        assert 'maxiter' not in message
        # Only the first pair misses its threshold, even though the second
        # has the larger absolute residual.
        match = re.search(
            r'Estimated Ritz residual (\S+) \(threshold ([^)]+)\)', message)
        assert match is not None
        assert float(match[1]) == pytest.approx(5.e-8)
        assert float(match[2]) == pytest.approx(tol * (2 - 2**0.5))


@pytest.mark.parametrize('return_singular_vectors', [True, False])
def test_svds_convergence_warning(return_singular_vectors):
    # The normal equations are tridiagonal. Three steps from e1 omit e4.
    a = cupy.eye(4) + cupy.eye(4, k=1)
    v0 = cupy.array([1., 0., 0., 0.])
    with pytest.warns(RuntimeWarning, match='svds') as caught:
        result = svds(a, k=1, v0=v0, ncv=3, maxiter=3, tol=1.e-6,
                      return_singular_vectors=return_singular_vectors)

    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert 'normal equations' in str(caught[0].message)
    s = result[1] if return_singular_vectors else result
    assert s.shape == (1,)
