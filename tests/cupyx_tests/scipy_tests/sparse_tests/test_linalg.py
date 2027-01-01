from __future__ import annotations

import functools
import sys
import unittest
import warnings

import numpy
import pytest
try:
    import scipy.sparse
    import scipy.sparse.linalg
    import scipy.stats
except ImportError:
    pass

import cupy
from cupyx import cusparse, cusolver
from cupy import testing
from cupy.cuda import driver
from cupy.cuda import runtime
from cupy.testing import _condition
from cupyx.scipy import sparse
import cupyx.scipy.sparse.linalg  # NOQA


@testing.parameterize(*testing.product({
    'dtype': [numpy.float32, numpy.float64],
}))
@testing.with_requires('scipy')
@pytest.mark.skipif(runtime.is_hip, reason='lsqr not supported')
class TestLsqr(unittest.TestCase):

    def setUp(self):
        rvs = scipy.stats.randint(0, 15).rvs
        self.A = scipy.sparse.random(50, 50, density=0.2, data_rvs=rvs)
        self.b = numpy.random.randint(15, size=50)

    def test_size(self):
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            A = sp.csr_matrix(self.A, dtype=self.dtype)
            b = xp.array(numpy.append(self.b, [1]), dtype=self.dtype)
            with pytest.raises(ValueError):
                sp.linalg.lsqr(A, b)

    def test_shape(self):
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            A = sp.csr_matrix(self.A, dtype=self.dtype)
            b = xp.array(numpy.tile(self.b, (2, 1)), dtype=self.dtype)
            with pytest.raises(ValueError):
                sp.linalg.lsqr(A, b)

    @_condition.retry(10)
    @testing.for_dtypes([numpy.float32, numpy.float64], name='b_dtype')
    @testing.numpy_cupy_allclose(atol=1e-1, sp_name='sp')
    def test_csrmatrix(self, xp, sp, b_dtype):
        A = sp.csr_matrix(self.A, dtype=self.dtype)
        b = xp.array(self.b, dtype=b_dtype)
        x = sp.linalg.lsqr(A, b)
        return x[0]

    @_condition.retry(10)
    @testing.numpy_cupy_allclose(atol=1e-1, sp_name='sp')
    def test_ndarray(self, xp, sp):
        A = xp.array(self.A.toarray(), dtype=self.dtype)
        b = xp.array(self.b, dtype=self.dtype)
        x = sp.linalg.lsqr(A, b)
        return x[0]

    def test_strided_rhs(self):
        A = sparse.csr_matrix(cupy.diag([2.0, 3.0]), dtype=self.dtype)
        b = cupy.array([2.0, 0.0, 6.0, 0.0], dtype=self.dtype)[::2]
        assert not b.flags.c_contiguous
        x = sparse.linalg.lsqr(A, b)[0]
        testing.assert_array_almost_equal(x, [1.0, 2.0], decimal=3)


@pytest.mark.skipif(runtime.is_hip, reason='lsqr not supported')
@pytest.mark.parametrize('a_dtype,b_dtype', [
    (cupy.complex64, cupy.float32),
    (cupy.float32, cupy.complex128),
])
def test_lsqr_rejects_complex(a_dtype, b_dtype):
    A = sparse.eye(2, format='csr', dtype=a_dtype)
    b = cupy.ones(2, dtype=b_dtype)
    with pytest.raises(TypeError, match='Invalid dtype'):
        sparse.linalg.lsqr(A, b)


@testing.parameterize(*testing.product({
    'ord': [None, -numpy.inf, -2, -1, 0, 1, 2, 3, numpy.inf, 'fro'],
    'dtype': [
        numpy.float32,
        numpy.float64,
        numpy.complex64,
        numpy.complex128
    ],
    'axis': [None, (0, 1), (1, -2)],
}))
@testing.with_requires('scipy')
class TestMatrixNorm:

    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-4, sp_name='sp',
                                 accept_error=(ValueError,
                                               NotImplementedError))
    def test_matrix_norm(self, xp, sp):
        if runtime.is_hip and self.ord in (1, -1, numpy.inf, -numpy.inf):
            pytest.xfail('csc spmv is buggy')
        if self.ord == 2:
            pytest.xfail('ord=2 is not implemented in cupy')
        if (self.dtype == numpy.float32
                and self.ord in (1, -1, numpy.inf, -numpy.inf)
                and testing.installed('scipy>=1.18')):
            # SciPy 1.18 upcasts anything that safely casts to float64
            # (`np.can_cast(x.dtype, float)`) before reducing, so float32
            # input now yields a float64 norm.  CuPy keeps float32.  Only
            # these four orders are affected; the others return earlier.
            # TODO: decide whether to follow the upcast when the minimum
            # SciPy version reaches 1.18.
            pytest.xfail('SciPy 1.18 upcasts float32 input to float64')
        a = xp.arange(9, dtype=self.dtype) - 4
        b = a.reshape((3, 3))
        b = sp.csr_matrix(b, dtype=self.dtype)
        return sp.linalg.norm(b, ord=self.ord, axis=self.axis)


@testing.with_requires('scipy')
class TestFrobeniusNormEdgeCases:

    @pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo', 'dia'])
    @testing.numpy_cupy_allclose(sp_name='sp')
    def test_bool_frobenius_norm(self, fmt, xp, sp):
        if fmt == 'dia':
            data = xp.array([[True, True, False], [False, True, True]],
                            dtype=bool)
            b = sp.dia_matrix((data, xp.array([0, 1])), shape=(2, 3))
        else:
            a = xp.array([[True, False, True], [False, True, False]],
                         dtype=bool)
            b = getattr(sp, fmt + '_matrix')(a)
        return sp.linalg.norm(b)

    def test_dia_frobenius_norm_excludes_padding(self):
        # Out-of-bounds DIA padding entries must not contribute to the norm.
        data = cupy.array([[True, True, True], [True, True, True]], dtype=bool)
        offsets = cupy.array([0, 1])
        b = sparse.dia_matrix((data, offsets), shape=(2, 3))
        testing.assert_allclose(
            sparse.linalg.norm(b), cupy.linalg.norm(b.toarray()))

    @pytest.mark.parametrize('fmt', ['coo', 'csr', 'csc'])
    @testing.numpy_cupy_allclose(sp_name='sp')
    def test_frobenius_norm_duplicates(self, fmt, xp, sp):
        data = xp.array([3.0, 4.0, 2.0])
        row = xp.array([0, 0, 1])
        col = xp.array([0, 0, 1])
        coo = sp.coo_matrix((data, (row, col)), shape=(2, 2))
        if fmt == 'coo':
            m = coo
        else:
            indptr = xp.array([0, 2, 3])
            indices = xp.array([0, 0, 1])
            m = getattr(sp, fmt + '_matrix')((data, indices, indptr),
                                             shape=(2, 2))
        return sp.linalg.norm(m)


@testing.parameterize(*testing.product({
    'ord': [None, -numpy.inf, -2, -1, 0, 1, 2, numpy.inf, 'fro'],
    'dtype': [
        numpy.float32,
        numpy.float64,
        numpy.complex64,
        numpy.complex128
    ],
    'transpose': [True, False],
    'axis': [0, (1,), (-2,), -1],
})
)
@testing.with_requires('scipy')
class TestVectorNorm:

    @testing.numpy_cupy_allclose(rtol=1e-3, atol=1e-4, sp_name='sp',
                                 accept_error=(ValueError,))
    def test_vector_norm(self, xp, sp):
        if runtime.is_hip:
            if (self.axis in (0, (-2,))
                    and self.ord in (-2, -1, 0, 1, 2, None)):
                pytest.xfail('csc spmv is buggy')

        if testing.installed('scipy>=1.18'):
            # SciPy 1.18 rewrote `scipy.sparse.linalg.norm`; three of the
            # changes are not mirrored in CuPy yet, one per condition below.
            # TODO: adopt the first two, and check whether the third is an
            # upstream regression, before the minimum SciPy version is 1.18.

            # `ord=0` now goes through `count_nonzero(axis=...)`, whose
            # integer dtype differs from CuPy's cast to `int_` when reducing
            # along the minor axis of the stored format -- `b` below is CSR,
            # or CSC once transposed.
            row_axis = self.axis in (0, (-2,))
            if self.ord == 0 and row_axis == self.transpose:
                pytest.xfail('SciPy 1.18 uses count_nonzero() for ord=0')
            # The generic `ord` path lost its `ravel()`, so for spmatrix
            # input it returns `(1, n)` where CuPy returns `(n,)`.
            if self.ord in (-1, -2):
                pytest.xfail('SciPy 1.18 no longer ravels the generic ord '
                             'result for spmatrix input')
            # Everything that reaches the reduction is upcast beforehand
            # (`np.can_cast(x.dtype, float)`), so float32 yields a float64
            # norm.  `ord=0` returns before that, and `ord='fro'` raises a
            # ValueError that both back-ends agree on.
            if self.dtype == numpy.float32 and self.ord not in (0, 'fro'):
                pytest.xfail('SciPy 1.18 upcasts float32 input to float64')

        a = xp.arange(9, dtype=self.dtype) - 4
        b = a.reshape((3, 3))
        b = sp.csr_matrix(b, dtype=self.dtype)
        if self.transpose:
            b = b.T
        return sp.linalg.norm(b, ord=self.ord, axis=self.axis)

# TODO : TestVsNumpyNorm


@testing.parameterize(*testing.product({
    'which': ['LM', 'LA', 'SA'],
    'k': [3, 6, 12],
    'return_eigenvectors': [True, False],
    'use_linear_operator': [True, False],
}))
@testing.with_requires('scipy')
class TestEigsh:
    n = 30
    density = 0.33
    tol = {numpy.float32: 1e-5, numpy.complex64: 1e-5, 'default': 1e-12}
    res_tol = {'f': 1e-5, 'd': 1e-12}

    def _make_matrix(self, dtype, xp):
        shape = (self.n, self.n)
        a = testing.shaped_random(shape, xp, dtype=dtype)
        mask = testing.shaped_random(shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        a = a * a.conj().T
        return a

    def _test_eigsh(self, a, xp, sp):
        # Fix the start vector as SciPy defaults to a random one (gh-10396).
        v0 = testing.shaped_random((self.n,), xp, a.dtype)
        ret = sp.linalg.eigsh(a, k=self.k, which=self.which, v0=v0,
                              return_eigenvectors=self.return_eigenvectors)
        if self.return_eigenvectors:
            w, x = ret
            # Check the residuals to see if eigenvectors are correct.
            ax_xw = a @ x - xp.multiply(x, w.reshape(1, self.k))
            res = xp.linalg.norm(ax_xw) / xp.linalg.norm(w)
            tol = self.res_tol[numpy.dtype(a.dtype).char.lower()]
            assert (res < tol)
        else:
            w = ret
        return xp.sort(w)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format == 'csc':
            pytest.xfail('may be buggy')  # trans=True

        a = self._make_matrix(dtype, xp)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_eigsh(a, xp, sp)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a = self._make_matrix(dtype, xp)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_eigsh(a, xp, sp)

    degenerate_tol = {'f': 1e-5, 'd': 1e-10}

    @testing.for_dtypes('fdFD')
    def test_degenerate(self, dtype):
        # A degenerate spectrum exhausts the Krylov space (beta -> 0).
        # Without a breakdown guard this normalized by ~0 and returned NaN
        # (gh-6446, gh-7495). Check the identity yields all-ones, no NaN.
        if self.use_linear_operator:
            pytest.skip()
        a = sparse.identity(self.n, dtype=dtype, format='csr')
        w = sparse.linalg.eigsh(a, k=self.k, which=self.which,
                                return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        tol = self.degenerate_tol[numpy.dtype(dtype).char.lower()]
        cupy.testing.assert_allclose(
            cupy.sort(w), cupy.ones(self.k), rtol=tol, atol=tol)

    clustered_tol = {'f': 1e-4, 'd': 1e-6}
    # Residuals need more room than the eigenvalues in single
    # precision: measured in review at up to 1.8e-4 relative over 1,200
    # solves on two cards, and 2.0e-4 over 8,000 further single-precision
    # solves, against 1e-4 here (cupy/cupy#10260).
    clustered_res_tol = {'f': 4e-4, 'd': 1e-6}

    @testing.for_dtypes('fdFD')
    def test_clustered_large_k(self, dtype):
        # A spectrum with only a few distinct eigenvalues exhausts its
        # Krylov space almost immediately (a 2-value spectrum has Krylov
        # dimension ~2): without the breakdown guard this returned NaN or
        # ghost/overflow Ritz values (~1e+217) at larger k (gh-7168,
        # gh-6769). The top-k eigenvalues are k exact copies of 50.
        if self.use_linear_operator or self.which != 'LA':
            pytest.skip()
        n, k = 200, 20
        evals = cupy.concatenate(
            [cupy.ones(n // 2, dtype='d'),
             50.0 * cupy.ones(n // 2, dtype='d')])
        q, _ = cupy.linalg.qr(testing.shaped_random((n, n), cupy,
                                                    dtype=dtype, seed=0))
        a = ((q * evals) @ q.conj().T).astype(dtype)
        w = sparse.linalg.eigsh(sparse.csr_matrix(a), k=k, which='LA',
                                return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        assert bool((cupy.abs(w) < 1e3).all())      # no ghost / overflow
        tol = self.clustered_tol[numpy.dtype(dtype).char.lower()]
        cupy.testing.assert_allclose(
            cupy.sort(w), cupy.full(k, 50.0), rtol=tol, atol=tol)

    @testing.for_dtypes('fdFD')
    def test_clustered_large_k_gaussian(self, dtype):
        # The same two-value spectrum under a gaussian-QR rotation, with a
        # pinned start vector. Reported in review: this rotation returns
        # ghost Ritz values up to ~1e307 (NaN on stock) where the rotation
        # above happens to converge, because the restart locks duplicate
        # rows into the basis once an eigenvalue is degenerate. Both the
        # rotation and v0 are built on the host with seeded numpy, so the
        # input does not depend on GPU RNG.
        if self.use_linear_operator or self.which != 'LA':
            pytest.skip()
        n, k = 200, 20
        rng = numpy.random.default_rng(1)
        q, _ = numpy.linalg.qr(rng.standard_normal((n, n)))
        evals = numpy.concatenate(
            [numpy.ones(n // 2), 50.0 * numpy.ones(n // 2)])
        a = cupy.asarray((q * evals) @ q.T).astype(dtype)
        v0 = cupy.asarray(
            numpy.random.default_rng(1).random(n)).astype(dtype)
        w, x = sparse.linalg.eigsh(sparse.csr_matrix(a), k=k, which='LA',
                                   v0=v0, return_eigenvectors=True)
        assert not bool(cupy.isnan(w).any())
        assert bool((cupy.abs(w) < 1e3).all())      # no ghost / overflow
        tol = self.clustered_tol[numpy.dtype(dtype).char.lower()]
        cupy.testing.assert_allclose(
            cupy.sort(w.real), cupy.full(k, 50.0), rtol=tol, atol=tol)
        # True residual of every returned pair, not just the eigenvalues:
        # this is the path where a fabricated locked pair would surface.
        r = cupy.linalg.norm(sparse.csr_matrix(a) @ x - x * w[None, :],
                             axis=0)
        res_tol = self.clustered_res_tol[numpy.dtype(dtype).char.lower()]
        assert bool((r <= res_tol * 50.0).all())

    @testing.for_dtypes('fdFD')
    def test_null_space_start(self, dtype):
        # v0 exactly in the null space of a singular A: beta and the norm
        # estimate both start at 0, so the breakdown test must be
        # non-strict (<=) for the reseed to fire -- with strict < the
        # whole Krylov space silently stays zero and eigsh returns zeros.
        if self.use_linear_operator or self.which != 'LA':
            pytest.skip()
        n = 10
        a = sparse.diags(cupy.arange(n).astype(dtype)).tocsr()
        v0 = cupy.zeros(n, dtype=dtype)
        v0[0] = 1                      # eigenvector of eigenvalue 0
        w = sparse.linalg.eigsh(a, k=2, which='LA', v0=v0,
                                return_eigenvectors=False)
        # with '<' this returned [0, 0]; with '<=' the reseeds explore true
        # eigendirections. (A dead v0 plus ncv = n - 1 leaves one dimension
        # unexplored and the exact-invariant res = 0 stop ends there, so the
        # result is genuine nonzero eigenvalues, not necessarily the
        # extremal pair -- inherited Lanczos semantics.)
        w = cupy.sort(w.real)
        assert not bool(cupy.isnan(w).any())
        assert float(w.min()) > 0.5
        cupy.testing.assert_allclose(w, cupy.around(w), atol=1e-4)

    @testing.for_dtypes('fdFD')
    def test_negative_semidefinite_la(self, dtype):
        # 'LA' on a negative-semidefinite operator with nullity >= k: the
        # zero eigenvalues ARE the largest algebraic targets, so the reseed
        # bias must not steer away from the null space -- 'LA' biases by
        # (A + anorm*I), which keeps the null space alive (see
        # _restart_ortho).
        if self.use_linear_operator or self.which != 'LA':
            pytest.skip()
        a = sparse.diags(cupy.concatenate(
            [cupy.zeros(5), -cupy.ones(5)]).astype(dtype)).tocsr()
        w = sparse.linalg.eigsh(a, k=5, which='LA',
                                return_eigenvectors=False)
        cupy.testing.assert_allclose(w.real, cupy.zeros(5), atol=1e-5)

    @testing.for_dtypes('fdFD')
    def test_semidefinite_la_null_not_targeted(self, dtype):
        # The mirror image of the test above: on a POSITIVE-semidefinite (or
        # indefinite) operator with a null space, zero is NOT an LA target,
        # so the reseed must keep annihilating null candidates rather than
        # spending Krylov slots on them. The shift is therefore applied only
        # when no positive Rayleigh quotient has been observed.
        if self.use_linear_operator or self.which != 'LA':
            pytest.skip()
        for vals in ([1.0, 2.0, 3.0] + [0.0] * 7,
                     [2.0, -3.0] + [0.0] * 8):
            a = sparse.diags(
                cupy.asarray(vals).astype(dtype)).tocsr()
            w = sparse.linalg.eigsh(a, k=3, which='LA',
                                    return_eigenvectors=False)
            ref = cupy.sort(cupy.asarray(vals).astype(
                cupy.asarray(vals).real.dtype))[-3:]
            cupy.testing.assert_allclose(
                cupy.sort(w.real), ref, atol=1e-4)

    # strict=False (pyproject sets xfail_strict): with the default v0 seeded
    # the outcome no longer varies run to run (every instance fails on an
    # A100), but the input B @ C is not symmetric, so what eigsh returns
    # for it is unspecified and the comparison itself is what gh-5001 has
    # to settle. Non-strict until the test is redefined.
    @pytest.mark.xfail(
        reason='eigsh works wrong (#5001)',
        raises=AssertionError,
        strict=False,
    )
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_dense_low_rank(self, dtype, xp, sp):
        n = self.n
        rank = 5
        # density is ignored.
        a = testing.shaped_random((n, rank), xp, dtype=dtype, scale=1).dot(
            testing.shaped_random((rank, n), xp, dtype=dtype, scale=1))
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_eigsh(a, xp, sp)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_shift_invert(self, dtype, xp, sp):
        # shift-invert mode mirrors scipy for the 'eigenvalues nearest sigma'
        # ('LM' on the inverted operator) case only.
        if self.use_linear_operator or self.which != 'LM':
            pytest.skip()
        a = self._make_matrix(dtype, xp)
        a = sp.csr_matrix(a)
        # A - sigma*I = A + I is well away from singular at sigma = -1
        # (cond 142 real, 349 complex); 'LM' then returns the k eigenvalues
        # nearest sigma.
        # Fix the start vector as SciPy defaults to a random one (gh-10396).
        v0 = testing.shaped_random((self.n,), xp, a.dtype)
        ret = sp.linalg.eigsh(a, k=self.k, sigma=-1.0, which='LM', v0=v0,
                              return_eigenvectors=self.return_eigenvectors)
        if self.return_eigenvectors:
            w, x = ret
            ax_xw = a @ x - xp.multiply(x, w.reshape(1, self.k))
            res = xp.linalg.norm(ax_xw) / xp.linalg.norm(w)
            # Shift-invert puts a triangular solve in every matvec, so
            # its residual is legitimately larger than the plain path's
            # and res_tol is too tight to reuse: measured worst over six
            # runs is 7.7e-6 for complex64 against that 1e-5, and 5.8e-13
            # for complex128 against its 1e-12.
            si_tol = {'f': 1e-4, 'd': 1e-11}
            assert res < si_tol[numpy.dtype(a.dtype).char.lower()]
        else:
            w = ret
        return xp.sort(w)

    def test_invalid(self):
        if self.use_linear_operator is True:
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a = xp.diag(xp.ones((self.n, ), dtype='f'))
            with pytest.raises(ValueError):
                sp.linalg.eigsh(xp.ones((2, 1), dtype='f'))
            with pytest.raises(ValueError):
                sp.linalg.eigsh(a, k=0)
        xp, sp = cupy, sparse
        a = xp.diag(xp.ones((self.n, ), dtype='f'))
        with pytest.raises(ValueError):
            sp.linalg.eigsh(xp.ones((1,), dtype='f'))
        with pytest.raises(TypeError):
            sp.linalg.eigsh(xp.ones((2, 2), dtype='i'))
        with pytest.raises(ValueError):
            sp.linalg.eigsh(a, k=self.n)
        with pytest.raises(ValueError):
            sp.linalg.eigsh(a, k=self.k, which='XX')

    @testing.for_dtypes('fdFD')
    def test_smallest_magnitude(self, dtype):
        # which='SM' is an alias for shift-invert at sigma=0 (eigenvalues
        # nearest 0 == smallest in magnitude). Cupy-only: compare the alias to
        # explicit sigma=0 shift-invert and to a dense reference (scipy's plain
        # 'SM' Lanczos is unreliable, so it is not used as the oracle here).
        if self.use_linear_operator or self.which != 'LM':
            pytest.skip()
        eigsh = cupyx.scipy.sparse.linalg.eigsh
        rt = self.res_tol[numpy.dtype(dtype).char.lower()]
        a = self._make_matrix(dtype, cupy)
        a = a + cupy.eye(self.n, dtype=a.dtype)   # PD (invertible at sigma=0)
        a = sparse.csr_matrix(a)
        w_sm = eigsh(a, k=self.k, which='SM', return_eigenvectors=False)
        w_si = eigsh(a, k=self.k, sigma=0, which='LM',
                     return_eigenvectors=False)
        # the alias must match explicit shift-invert at sigma=0 ...
        testing.assert_allclose(
            cupy.sort(w_sm), cupy.sort(w_si), rtol=rt, atol=rt)
        # ... and both are the k smallest-magnitude eigenvalues (dense ref).
        ref = numpy.linalg.eigvalsh(cupy.asnumpy(a.toarray()))
        ref = numpy.sort(ref[numpy.argsort(numpy.abs(ref))[:self.k]])
        testing.assert_allclose(
            cupy.asnumpy(cupy.sort(w_sm)), ref, rtol=rt, atol=rt)

    def test_starting_vector(self):
        eigsh = cupyx.scipy.sparse.linalg.eigsh
        n = 100

        # Make symmetric matrix
        aux = cupy.random.randn(n, n)
        matrix = (aux + aux.T) / 2.0

        # Find reference eigenvector
        ew, ev = eigsh(matrix, k=1)
        v = ev[:, 0]

        # Obtain non-converged eigenvector from random initial guess.
        ew_aux, ev_aux = eigsh(matrix, k=1, ncv=1, maxiter=0)
        v_aux = cupy.copysign(ev_aux[:, 0], v)

        # Obtain eigenvector using known eigenvector as initial guess.
        ew_v0, ev_v0 = eigsh(matrix, k=1, v0=v.copy(), ncv=1, maxiter=0)
        v_v0 = cupy.copysign(ev_v0[:, 0], v)

        assert cupy.linalg.norm(v - v_v0) < cupy.linalg.norm(v - v_aux)


@pytest.mark.parametrize('dtype', list('fdFD'))
@pytest.mark.parametrize('case', ['original', 'scaled', 'outlier'])
def test_eigsh_relative_residual(dtype, case):
    single = numpy.dtype(dtype).char.lower() == 'f'
    diag = cupy.linspace(1., 2., 80, dtype=dtype.lower())
    if case == 'scaled':
        # Keep the scaled Ritz values above the near-zero floor.
        diag *= 2. ** (-12 if single else -25)
    elif case == 'outlier':
        diag[-1] = 100. if single else 1e5
    a = sparse.diags(diag).tocsr().astype(dtype)
    tol = 1e-4 if single else 1e-6
    w, v = sparse.linalg.eigsh(a, k=3, ncv=12, tol=tol,
                               v0=cupy.ones(diag.shape, dtype=dtype))
    residuals = cupy.linalg.norm(a @ v - v * w, axis=0)
    assert bool((residuals <= tol * cupy.abs(w)).all())
    testing.assert_allclose(w, diag[-3:], rtol=tol, atol=0)


@pytest.mark.parametrize('dtype', list('fdFD'))
@pytest.mark.parametrize('use_default_tol', [True, False])
def test_eigsh_shift_invert_relative_residual(dtype, use_default_tol):
    n, k, ncv = 48, 6, 16
    single = numpy.dtype(dtype).char.lower() == 'f'
    tol = 0. if use_default_tol else (1e-4 if single else 1e-6)
    scale = 2. ** (11 if single else 22)
    sigma = 2 * scale
    off = numpy.ones(n - 1)
    shifted = scale * (3 * numpy.eye(n) - numpy.diag(off, 1)
                       - numpy.diag(off, -1))
    a = cupy.asarray(shifted + sigma * numpy.eye(n), dtype=dtype)
    inverse = cupy.asarray(numpy.linalg.inv(shifted), dtype=dtype)
    calls = 0

    def solve(x):
        nonlocal calls
        calls += 1
        return inverse @ x

    opinv = sparse.linalg.LinearOperator(a.shape, matvec=solve, dtype=a.dtype)
    rng = numpy.random.default_rng(101)
    start = rng.standard_normal(n)
    if numpy.dtype(dtype).kind == 'c':
        start = start + 1j * rng.standard_normal(n)
    v0 = cupy.asarray(start, dtype=dtype)
    w, v = sparse.linalg.eigsh(a, k=k, sigma=sigma, OPinv=opinv, ncv=ncv,
                               v0=v0, tol=tol, maxiter=600)
    assert ncv < calls < 600

    theta = 1 / (w - sigma)
    residual = cupy.linalg.norm(inverse @ v - v * theta, axis=0)
    limit = max(tol, 100 * numpy.finfo(dtype).eps)
    assert bool((residual <= limit * abs(theta)).all())
    testing.assert_allclose(w - sigma, numpy.linalg.eigvalsh(shifted)[:k],
                            rtol=limit, atol=0)


@testing.with_requires('scipy')
class TestEigshLateNormDiscovery:
    # An operator with wide dynamic range and a v0 orthogonal to its
    # dominant eigenspace -- what a deflation workflow produces -- makes
    # the first sweep honestly underestimate ||A||, and a later reseed
    # legitimately discovers it. A divergence guard measured against the
    # first sweep's own estimate mistakes that for corruption; one
    # measured against a true bound on ||A|| cannot.
    @testing.for_dtypes('fdFD')
    @pytest.mark.parametrize('big', [1e4, 1e6])
    def test_dominant_eigenvalue_hidden_from_v0(self, dtype, big):
        n = 400
        d = numpy.ones(n)
        d[0] = big
        a = sparse.diags(cupy.asarray(d.astype(
            numpy.dtype(dtype).char.lower()))).tocsr().astype(dtype)
        v0 = numpy.random.default_rng(0).random(n)
        v0[0] = 0.0                        # exactly orthogonal to e_0
        v0 = cupy.asarray((v0 / numpy.linalg.norm(v0)).astype(dtype))
        w, x = sparse.linalg.eigsh(a, k=6, which='LA', v0=v0,
                                   return_eigenvectors=True)
        assert not bool(cupy.isnan(w).any())
        assert bool((cupy.abs(w) <= 8 * big).all())
        # The point of the test: the dominant eigenvalue hidden from v0
        # must actually be discovered -- six copies of 1 would otherwise
        # satisfy the two assertions above.
        assert abs(float(cupy.abs(w).max()) - big) <= 1e-6 * big
        # And every returned pair must be a true eigenpair, not a value
        # that the projected residual alone declared converged.
        r = cupy.linalg.norm(a @ x - x * w[None, :], axis=0)
        tol = {'f': 1e-4, 'd': 1e-9}[numpy.dtype(dtype).char.lower()]
        assert bool((r <= tol * big).all())


@testing.with_requires('scipy')
class TestEigshNormBound:
    # The divergence guard compares the Lanczos ||A|| estimate against a
    # true upper bound computed from the operator's entries. A previous
    # revision used cupy.abs() on a sparse matrix, which raises and was
    # swallowed, so the bound was None -- and the guard inert -- for every
    # sparse operator (cupy/cupy#10257). Pin the bound on all three sparse
    # formats and confirm it is unavailable (None) for a LinearOperator.
    @testing.for_dtypes('fdFD')
    @pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo'])
    def test_sparse_bound_matches_dense(self, dtype, fmt):
        from cupyx.scipy.sparse.linalg import _eigen
        a = testing.shaped_random((40, 40), cupy, dtype=dtype, seed=0)
        a = a + a.conj().T
        expected = float(cupy.abs(a).sum(axis=1).max())
        sp_a = sparse.csr_matrix(a).asformat(fmt)
        got = _eigen._norm_upper_bound(sp_a)
        assert got is not None
        assert abs(got - expected) <= 1e-5 * expected

    @testing.for_dtypes('fdFD')
    def test_dense_bound_matches_reference(self, dtype):
        # The dense path reduces |a| row-wise in one kernel; pin it against
        # the expression it replaces.
        from cupyx.scipy.sparse.linalg import _eigen
        a = testing.shaped_random((40, 40), cupy, dtype=dtype, seed=0)
        a = a + a.conj().T
        expected = float(cupy.abs(a).sum(axis=1).max())
        got = _eigen._norm_upper_bound(a)
        assert got is not None
        assert abs(got - expected) <= 1e-5 * expected

    @testing.for_dtypes('fd')
    def test_bound_reads_the_compressed_axis(self, dtype):
        # Each layout is read along the axis it compresses, so pin which
        # sum comes back on a matrix whose row and column sums differ. The
        # two are equal for the Hermitian input eigsh requires, where
        # either bounds ||A||_2. Neither bounds it for a general matrix.
        from cupyx.scipy.sparse.linalg import _eigen
        a = testing.shaped_random((40, 40), cupy, dtype=dtype, seed=1)
        a_abs = cupy.abs(a)
        row_max = float(a_abs.sum(axis=1).max())
        col_max = float(a_abs.sum(axis=0).max())
        sp_a = sparse.csr_matrix(a)
        csr_bound = _eigen._norm_upper_bound(sp_a)
        csc_bound = _eigen._norm_upper_bound(sp_a.asformat('csc'))
        assert abs(csr_bound - row_max) <= 1e-5 * row_max
        assert abs(csc_bound - col_max) <= 1e-5 * col_max

    def test_linear_operator_has_no_bound(self):
        from cupyx.scipy.sparse.linalg import _eigen
        a = sparse.csr_matrix(cupy.eye(8))
        lo = sparse.linalg.aslinearoperator(a)
        assert _eigen._norm_upper_bound(lo.H @ lo) is None


@testing.parameterize(*testing.product({
    'k': [3, 6, 12],
    'return_eigenvectors': [True, False],
    'use_linear_operator': [True, False],
}))
@testing.with_requires('scipy')
class TestEigshSM:
    # which='SM' against scipy, on sparse formats and dense, with and without
    # a MatrixLinearOperator wrapper. a * a.conj().T is the ELEMENTWISE
    # product, so the matrix is Hermitian but indefinite and 'SM' asks for an
    # interior eigenvalue; the automatic sub-zero shift therefore lands inside
    # the spectrum, not below it. (From cupy/cupy#10067.)
    n = 30
    density = 0.33
    tol = {numpy.float32: 1e-4, numpy.complex64: 1e-4, 'default': 1e-10}
    res_tol = {'f': 1e-5, 'd': 1e-12}

    def _make_matrix(self, dtype, xp):
        shape = (self.n, self.n)
        a = testing.shaped_random(shape, xp, dtype=dtype)
        mask = testing.shaped_random(shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        a = a * a.conj().T
        return a

    def _test_eigsh(self, a, a_norm, xp, sp):
        # Fix start vector as SciPy defaults to a random one (gh-10375).
        v0 = testing.shaped_random((self.n,), xp, a.dtype)
        ret = sp.linalg.eigsh(a, k=self.k, which='SM', v0=v0,
                              return_eigenvectors=self.return_eigenvectors)
        if self.return_eigenvectors:
            w, x = ret
            # Residual scaled by norm(a): norm(w) is ~0 for 'SM'.
            ax_xw = a @ x - xp.multiply(x, w.reshape(1, self.k))
            res = xp.linalg.norm(ax_xw) / a_norm
            tol = self.res_tol[numpy.dtype(a.dtype).char.lower()]
            assert (res < tol)
        else:
            w = ret
        return xp.sort(w)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format == 'csc':
            pytest.xfail('may be buggy')  # trans=True
        a = self._make_matrix(dtype, xp)
        a_norm = xp.linalg.norm(a)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_eigsh(a, a_norm, xp, sp)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a = self._make_matrix(dtype, xp)
        a_norm = xp.linalg.norm(a)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_eigsh(a, a_norm, xp, sp)


@testing.parameterize(*testing.product({
    'which': ['LM', 'LA', 'SA'],
    'k': [3, 6],
    'return_eigenvectors': [True, False],
    'format': ['dense', 'csr'],
}))
@testing.with_requires('scipy')
class TestEigshSigma:
    # sigma= against scipy: `which` applies to the transformed values
    # 1 / (w - sigma), so 'LA'/'SA' pick the k eigenvalues nearest sigma from
    # above / below. (From cupy/cupy#10067.)
    n = 30
    density = 0.33
    sigma = 0.5
    tol = {numpy.float32: 1e-4, numpy.complex64: 1e-4, 'default': 1e-10}
    res_tol = {'f': 1e-5, 'd': 1e-12}

    def _make_matrix(self, dtype, xp):
        shape = (self.n, self.n)
        a = testing.shaped_random(shape, xp, dtype=dtype)
        mask = testing.shaped_random(shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        a = a * a.conj().T
        return a

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_sigma(self, dtype, xp, sp):
        a = self._make_matrix(dtype, xp)
        a_norm = xp.linalg.norm(a)
        if self.format == 'csr':
            a = sp.csr_matrix(a)
        # Fix the start vector as SciPy defaults to a random one (gh-10396).
        v0 = testing.shaped_random((self.n,), xp, a.dtype)
        ret = sp.linalg.eigsh(a, k=self.k, sigma=self.sigma,
                              which=self.which, v0=v0,
                              return_eigenvectors=self.return_eigenvectors)
        if self.return_eigenvectors:
            w, x = ret
            ax_xw = a @ x - xp.multiply(x, w.reshape(1, self.k))
            res = xp.linalg.norm(ax_xw) / a_norm
            tol = self.res_tol[numpy.dtype(a.dtype).char.lower()]
            assert (res < tol)
        else:
            w = ret
        if numpy.dtype(dtype).kind == 'c':
            # scipy returns complex results in inconsistent order
            w = xp.sort(w)
        return w


@testing.with_requires('scipy')
class TestEigshShiftInvertInvalid:
    n = 30

    def test_sigma_with_sm(self):
        a = cupy.diag(cupy.ones((self.n,), dtype='f'))
        with pytest.raises(ValueError):
            sparse.linalg.eigsh(a, k=3, which='SM', sigma=1.0)

    def test_linear_operator_without_opinv(self):
        # A matrix-free operator cannot be factorized; without OPinv this
        # must raise rather than silently do something else.
        a = cupy.diag(cupy.ones((self.n,), dtype='f'))
        op = sparse.linalg.LinearOperator(
            (self.n, self.n), matvec=lambda x: a @ x, dtype=a.dtype)
        with pytest.raises(TypeError):
            sparse.linalg.eigsh(op, k=3, which='SM')
        with pytest.raises(TypeError):
            sparse.linalg.eigsh(op, k=3, sigma=0.5)

    @pytest.mark.parametrize('kw', [{'M': 1}, {'Minv': 1},
                                    {'mode': 'buckling'},
                                    {'mode': 'cayley'}])
    def test_unimplemented_scipy_arguments(self, kw):
        # Accepted in the signature so the API matches scipy, but refused
        # until someone implements them.
        a = cupy.diag(cupy.ones((self.n,), dtype='f'))
        with pytest.raises(NotImplementedError):
            sparse.linalg.eigsh(a, k=3, **kw)
        sparse.linalg.eigsh(a, k=3, mode='normal',
                            return_eigenvectors=False)

    @pytest.mark.parametrize('which', ['LM', 'SM'])
    def test_bad_dtype_reports_before_the_shift(self, which):
        # Validation runs before the shift-invert dispatch, so an integer
        # matrix gets the same TypeError on every path. It used to die
        # inside numpy.finfo with a ValueError while computing the
        # automatic shift for 'SM'.
        # Dense: cupy's sparse formats reject an integer dtype at
        # construction, which would never reach eigsh.
        a = cupy.eye(self.n, dtype='i')
        with pytest.raises(TypeError):
            sparse.linalg.eigsh(a, k=3, which=which)

    def test_bad_which_reports_against_a(self):
        a = sparse.csr_matrix(cupy.eye(self.n, dtype='d'))
        with pytest.raises(ValueError):
            sparse.linalg.eigsh(a, k=3, which='XX', sigma=0.5)


@testing.with_requires('scipy')
class TestLanczosThreeTermUpdate:
    # On the first step of the first sweep jb is -1: there is no previous
    # vector, and on a raw argument beta[-1] reads one element before the
    # buffer. axpy's alpha == 0 quick return used to cover both; an
    # elementwise kernel has no quick return, so the skip is explicit.
    # The tests poison what an unguarded kernel would read, so they
    # cannot pass by luck.

    def _tol(self, dtype):
        return 1e-5 if numpy.dtype(dtype).char in 'fF' else 1e-12

    @testing.for_dtypes('fdFD')
    def test_first_step_skips_the_previous_vector_term(self, dtype):
        from cupyx.scipy.sparse.linalg import _eigen
        n, ncv, ja = 64, 8, 0
        real = numpy.dtype(dtype).char.lower()
        v = testing.shaped_random((n,), cupy, dtype=dtype, seed=0)
        u = testing.shaped_random((n,), cupy, dtype=dtype, seed=1)
        alpha = testing.shaped_random((ncv,), cupy, dtype=dtype, seed=2)
        # Neither of these may be touched when jb < 0.
        beta = cupy.full((ncv,), numpy.nan, dtype=real)
        v_prev = cupy.full((n,), numpy.nan, dtype=dtype)
        expected = u - alpha[ja] * v
        _eigen._kernel_three_term(v, v_prev, alpha, beta, ja, -1, u)
        assert bool(cupy.isfinite(u).all())
        cupy.testing.assert_allclose(u, expected, rtol=self._tol(dtype),
                                     atol=0)

    @testing.for_dtypes('fdFD')
    def test_later_steps_apply_both_terms(self, dtype):
        from cupyx.scipy.sparse.linalg import _eigen
        n, ncv, ja, jb = 64, 8, 3, 2
        real = numpy.dtype(dtype).char.lower()
        v = testing.shaped_random((n,), cupy, dtype=dtype, seed=0)
        v_prev = testing.shaped_random((n,), cupy, dtype=dtype, seed=1)
        u = testing.shaped_random((n,), cupy, dtype=dtype, seed=2)
        alpha = testing.shaped_random((ncv,), cupy, dtype=dtype, seed=3)
        beta = testing.shaped_random((ncv,), cupy, dtype=real, seed=4)
        expected = u - (alpha[ja] * v + beta[jb].astype(dtype) * v_prev)
        _eigen._kernel_three_term(v, v_prev, alpha, beta, ja, jb, u)
        cupy.testing.assert_allclose(u, expected, rtol=self._tol(dtype),
                                     atol=0)

    @testing.for_dtypes('fdFD')
    def test_first_sweep_reads_neither_v_prev_nor_beta(self, dtype):
        # beta starts one element into a NaN-filled buffer, so the
        # out-of-bounds beta[-1] lands on a NaN; the basis is NaN-filled
        # because the row the update reaches for on step 0 is V[-1].
        from cupyx.scipy.sparse.linalg import _eigen
        n, ncv = 128, 8
        real = numpy.dtype(dtype).char.lower()
        b = testing.shaped_random((n, n), cupy, dtype=dtype, seed=0)
        a = sparse.csr_matrix(b + b.conj().T)
        V = cupy.full((ncv, n), numpy.nan, dtype=dtype)
        v0 = testing.shaped_random((n,), cupy, dtype=dtype, seed=1)
        V[0] = v0 / cupy.linalg.norm(v0)
        u = cupy.zeros((n,), dtype=dtype)
        alpha = cupy.zeros((ncv,), dtype=dtype)
        beta_buf = cupy.full((ncv + 1,), numpy.nan, dtype=real)
        beta = beta_buf[1:]
        beta[...] = 0
        _eigen._lanczos_fast(a, n, ncv)(a, V, u, alpha, beta, 0, 1)
        # A spurious beta[-1] * v term is projected straight back out of u
        # by the reorthogonalization that follows, but it survives in
        # alpha[0] -- so alpha, not u, is what pins the guard.
        v = V[0]
        av = a @ v
        rq = cupy.sum(v.conj() * av)
        atol = self._tol(dtype) * float(cupy.linalg.norm(av))
        assert bool(cupy.isfinite(u).all())
        cupy.testing.assert_allclose(alpha[0], rq, rtol=0, atol=atol)
        cupy.testing.assert_allclose(beta[0], cupy.linalg.norm(av - rq * v),
                                     rtol=0, atol=atol)


class TestLanczosGramDecoupleGuard:
    # gh-10257: the sweep-boundary Gram branch infers a breakdown position
    # q = j - 1 from the basis row j that lost orthogonality, and then sets
    # beta[q] = 0. That is only harmless while beta[q] is itself at the
    # roundoff floor -- decoupling perturbs the spectrum by at most beta[q].
    # Orthogonality is also lost at perfectly ordinary beta when a Ritz value
    # converges (Paige), so the position is guarded rather than trusted.
    #
    # _lanczos_checked takes the sweep function as an argument, so the state
    # that reaches the branch is constructed directly instead of searched for.

    @staticmethod
    def _resweep(V, start, i_end, seed):
        # A real re-sweep regenerates rows [start, i_end) from the repaired
        # V[start - 1], so they come back orthonormal to the prefix. The stub
        # has to do the same: leaving stale rows in place would make the
        # NEXT row fail the Gram check against the freshly reseeded one, and
        # the test would be measuring its own scaffolding.
        b = cupy.asnumpy(V)
        rs = numpy.random.RandomState(seed)
        for i in range(start, i_end):
            w = rs.standard_normal(b.shape[1])
            for _ in range(2):                   # CGS2
                w -= b[:i].T @ (b[:i] @ w)
            b[i] = w / numpy.linalg.norm(w)
        V[...] = cupy.asarray(b)

    def _call(self, beta_at_q):
        from cupyx.scipy.sparse.linalg import _eigen
        n, ncv = 32, 8
        dtype = numpy.float64
        rs = numpy.random.RandomState(0)
        q, _ = numpy.linalg.qr(rs.standard_normal((n, ncv)))
        basis = numpy.ascontiguousarray(q.T)     # orthonormal rows
        basis[5] = basis[3]                      # Gram row 5 fails => q = 4
        beta_np = numpy.full(ncv, 0.5)
        beta_np[6] = 1e-18        # a coupling at the floor: opens the Gram
        beta_np[4] = beta_at_q    # the coupling the branch wants to zero

        calls = []

        def lanczos(a, V, u, alpha, beta, start, i_end):
            calls.append(start)
            if len(calls) > 1:                   # first sweep: corrupt state
                self._resweep(V, start, i_end, len(calls))

        return _eigen._lanczos_checked(
            None, lanczos,
            cupy.asarray(basis), cupy.zeros(n, dtype=dtype),
            cupy.ones(ncv, dtype=dtype), cupy.asarray(beta_np),
            1, ncv, 64.0 * float(numpy.finfo(dtype).eps))

    def test_large_beta_at_gram_position_is_declined(self):
        # The Gram branch infers position 4, but beta[4] = 0.5 sits far above
        # ortho_rtol * anorm, so decoupling there would discard a real
        # coupling. The branch must DECLINE the position -- leave beta[4]
        # intact and carry on -- not zero it and not abort the solve.
        anorm, shift, work, _, beta_host = self._call(0.5)
        assert numpy.isfinite(anorm) and anorm > 0
        assert beta_host[4] == 0.5

    def test_small_beta_at_gram_position_is_repaired(self):
        # Same corrupt basis, but the coupling there really is negligible:
        # the branch may decouple, and the sweep returns a finite ||A||.
        # 1e-10 is inside the allow window: anorm_run[4] = 2, so
        # break_rtol * anorm = 2.8e-14 and ortho_rtol * anorm = 3.0e-8.
        # `hits` therefore leaves p = 6 and only the Gram branch can reach
        # position 4. A coupling at the floor would be picked up by `hits`
        # first (p = q = 4, so `q < p` is False) and this branch would
        # never run.
        anorm, shift, work, _, beta_host = self._call(1e-10)
        assert numpy.isfinite(anorm) and anorm > 0
        assert shift == 0.0
        assert work > 0
        assert beta_host[4] == 0.0      # only the Gram branch zeroes this


@pytest.mark.thread_unsafe(reason='monkeypatches _lanczos_checked')
class TestEigshRestartVectorOrtho:
    # gh-10257: after a thick restart V[k+1] is projected against V[:k] with
    # beta_k, the coupling row the Ritz arrowhead predicts, which makes it
    # the only vector in the sweep built without measured overlaps. On a
    # clustered spectrum the cancellation there leaves it short of
    # orthogonality to the basis it extends, and the next sweep starts from
    # it. _lanczos_checked is called with i_start = k + 1 immediately after
    # that row is formed, so wrapping it reads the restart state at the one
    # point where it exists.
    #
    # float64 only, and the margin is four orders wide on both sides: a
    # float32 bar this close to sqrt(eps) would be a platform test
    # (gh-10543).

    @staticmethod
    def _clustered(n, dtype, seed):
        # Four clusters of n/4, paired at a separation of 1e-8, so k = 6
        # with which='LM' asks for 6 vectors out of a near-degenerate block
        # of n/2 and the solve has to restart to find them.
        rs = numpy.random.RandomState(seed)
        q, _ = numpy.linalg.qr(rs.standard_normal((n, n)))
        d = numpy.repeat([1.0, 1.0 + 1e-8, 5.0, 5.0 + 1e-8], n // 4)
        a = numpy.asarray((q * d) @ q.T, dtype=dtype)
        return sparse.csr_matrix(cupy.asarray((a + a.T) / 2))

    @staticmethod
    def _restart_overlaps(monkeypatch, a, k, ncv, v0):
        from cupyx.scipy.sparse.linalg import _eigen
        inner = _eigen._lanczos_checked
        seen = []

        def spy(a_, lanczos, V, u, alpha, beta, i_start, *args, **kwargs):
            if i_start > 0:
                q = i_start - 1
                c = V[:q + 1].conj() @ V[q + 1]
                seen.append(float(cupy.abs(c).max()))
            return inner(a_, lanczos, V, u, alpha, beta, i_start,
                         *args, **kwargs)

        monkeypatch.setattr(_eigen, '_lanczos_checked', spy)
        sparse.linalg.eigsh(a, k=k, ncv=ncv, which='LM', v0=v0,
                            return_eigenvectors=False)
        return seen

    def test_restart_vector_stays_orthogonal(self, monkeypatch):
        n, k, ncv, dtype = 128, 6, 14, numpy.float64
        a = self._clustered(n, dtype, 0)
        v0 = cupy.asarray(
            numpy.random.RandomState(7).standard_normal(n).astype(dtype))
        seen = self._restart_overlaps(monkeypatch, a, k, ncv, v0)
        # A problem that never restarts would pass vacuously.
        assert len(seen) > 0
        # Measured on this matrix: 5.6e-17 with the pass, and 7e-09 to
        # 2.4e-08 over three seeds without it.
        bar = 1e4 * float(numpy.finfo(dtype).eps)
        assert max(seen) < bar, (max(seen), bar)


@testing.with_requires('scipy')
class TestEigshTinyN:
    # n = 2 forces ncv = n - 1 = 1, so the sweep yields a single row and the
    # breakdown walk has no interior beta to inspect. Regression guard: the
    # running-max array is empty there, and indexing it raised IndexError
    # before the first Ritz solve. With v0 an exact eigenvector the first
    # sweep converges (res = 0), which is the path that must keep working;
    # a non-converging n = 2 input still hits the separate V[k+1] bound
    # issue tracked in #10220.
    @testing.for_dtypes('fdFD')
    def test_n2_exact_v0(self, dtype):
        a = cupy.array([[2, 0], [0, 1]], dtype=dtype)
        v0 = cupy.array([1, 0], dtype=dtype)
        w = sparse.linalg.eigsh(sparse.csr_matrix(a), k=1, which='LM',
                                v0=v0, return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        cupy.testing.assert_allclose(w.real, cupy.array([2.0]),
                                     rtol=1e-5, atol=1e-5)


@testing.parameterize(*testing.product({
    'which': ['LM', 'SA'],
    'shift': [0.0, 0.5],
}))
@testing.with_requires('scipy')
class TestEigshDegenerateHermitian:
    # Hermitian, well-posed, and silently wrong on stock: B @ B^H with
    # rank 5 << n has an eigenvalue of multiplicity n - 5, so the Krylov
    # space is exhausted after ~5 steps and stock normalizes by ~0 --
    # returning NaN, or ghost Ritz values, depending on the draw. The
    # +0.5*I variant moves the degenerate block off zero, so a failure
    # cannot be dismissed as a null-space artifact.
    #
    # The exact spectrum is known analytically, which matters here: a
    # dense eigvalsh of the n x n matrix is LESS accurate than eigsh on
    # the degenerate block (measured 1.9e-3 vs 3e-4 in float32), so it is
    # not a usable reference. B^H B is only rank x rank and carries the
    # nonzero eigenvalues exactly; everything else is the shift.
    n = 100
    rank = 5
    k = 6

    @testing.for_dtypes('fdFD')
    def test_low_rank_gram(self, dtype):
        b = testing.shaped_random((self.n, self.rank), cupy, dtype=dtype,
                                  seed=0)
        a = b @ b.conj().T
        a = (a + a.conj().T) / 2              # exactly Hermitian
        if self.shift:
            a = a + self.shift * cupy.eye(self.n, dtype=dtype)

        # Exact spectrum: rank nonzero eigenvalues from the small Gram,
        # the rest are the shift (multiplicity n - rank).
        nonzero = cupy.linalg.eigvalsh(b.conj().T @ b) + self.shift
        if self.which == 'LM':
            expected = cupy.sort(cupy.concatenate(
                [nonzero, cupy.asarray([self.shift], dtype=nonzero.dtype)]))
        else:                                  # 'SA': the degenerate block
            expected = cupy.full((self.k,), self.shift,
                                 dtype=nonzero.dtype)

        w, x = sparse.linalg.eigsh(sparse.csr_matrix(a), k=self.k,
                                   which=self.which,
                                   return_eigenvectors=True)
        assert not bool(cupy.isnan(w).any())
        assert bool(cupy.isfinite(w).all())
        # True residual of every pair, scaled by ||A|| rather than |w|
        # because the degenerate block sits at the shift (possibly 0).
        r = cupy.linalg.norm(sparse.csr_matrix(a) @ x - x * w[None, :],
                             axis=0)
        rtol = {'f': 1e-4, 'd': 1e-9}[numpy.dtype(dtype).char.lower()]
        assert bool((r <= rtol * float(cupy.abs(nonzero).max())).all())
        # Absolute tolerance must scale with ||A||: the degenerate block
        # sits at the roundoff floor of the largest eigenvalue, not at an
        # absolute one. Same 64*eps*||A|| scale the solver itself uses.
        anorm = float(cupy.abs(nonzero).max())
        eps = float(numpy.finfo(numpy.dtype(dtype).char.lower()).eps)
        cupy.testing.assert_allclose(
            cupy.sort(w.real), cupy.sort(expected.real),
            rtol=1e-4, atol=64 * eps * anorm)


@testing.with_requires('scipy')
class TestSvdsV0:
    """v0= passthrough (scipy-compatible): reproducibility + parity."""

    def _mat(self, xp, m=60, n=45):
        return testing.shaped_random((m, n), xp, dtype='d', scale=1)

    def test_v0_deterministic(self):
        # v0 pins the trajectory start, which removes the run-to-run TIME
        # variance; it is NOT bitwise: the adjoint half of the Gram apply
        # is a transpose-mode cuSPARSE SpMV whose default algorithm uses
        # atomics, so accumulation order (and the last bits of the
        # result) still varies between identical calls.
        a = sparse.csr_matrix(self._mat(cupy))
        v0 = testing.shaped_random((45,), cupy, dtype='d', scale=1, seed=7)
        v0_in = v0.copy()
        s1 = sparse.linalg.svds(a, k=5, v0=v0,
                                return_singular_vectors=False)
        s2 = sparse.linalg.svds(a, k=5, v0=v0,
                                return_singular_vectors=False)
        cupy.testing.assert_allclose(cupy.sort(s1), cupy.sort(s2),
                                     rtol=1e-9, atol=1e-9)
        # v0 is an input, not a workspace: the caller's array is unchanged.
        cupy.testing.assert_array_equal(v0, v0_in)

    def test_v0_matches_scipy(self):
        import numpy
        import scipy.sparse
        import scipy.sparse.linalg
        a_np = testing.shaped_random((60, 45), numpy, dtype='d', scale=1)
        v0_np = testing.shaped_random((45,), numpy, dtype='d', scale=1,
                                      seed=7)
        s_sp = numpy.sort(scipy.sparse.linalg.svds(
            scipy.sparse.csr_matrix(a_np), k=5, v0=v0_np,
            return_singular_vectors=False))
        s_cp = cupy.sort(sparse.linalg.svds(
            sparse.csr_matrix(cupy.asarray(a_np)), k=5,
            v0=cupy.asarray(v0_np), return_singular_vectors=False))
        numpy.testing.assert_allclose(cupy.asnumpy(s_cp), s_sp, rtol=1e-8,
                                      atol=1e-8)

    def test_v0_wide_matrix_length(self):
        # v0 length is min(a.shape) regardless of orientation
        a = sparse.csr_matrix(self._mat(cupy, m=45, n=60))
        v0 = testing.shaped_random((45,), cupy, dtype='d', scale=1, seed=3)
        s = sparse.linalg.svds(a, k=5, v0=v0,
                               return_singular_vectors=False)
        assert not bool(cupy.isnan(s).any())


class TestRng:
    # rng= selects the source of the default start vector (and, in svds,
    # of the columns completing the singular vectors of a rank-deficient
    # input): None draws from a fresh generator so calls start differently,
    # an int is reproducible, a CuPy generator is advanced in place, and v0
    # takes precedence. Only CuPy's own generators are accepted -- a NumPy
    # generator, the cupy.random module and anything else raise TypeError.

    def test_resolve_and_draw(self):
        from cupyx.scipy.sparse.linalg import _eigen
        n = 50
        u1 = _eigen._default_v0(n, 'd', _eigen._resolve_rng(None))
        u2 = _eigen._default_v0(n, 'd', _eigen._resolve_rng(None))
        assert not bool((u1 == u2).all())                 # fresh entropy
        u7a = _eigen._default_v0(n, 'd', _eigen._resolve_rng(7))
        u7b = _eigen._default_v0(n, 'd', _eigen._resolve_rng(7))
        cupy.testing.assert_array_equal(u7a, u7b)          # int reproduces
        assert u7a.dtype == cupy.float64 and u7a.shape == (n,)
        for rs in (cupy.random.RandomState(3), cupy.random.default_rng(3)):
            rs = _eigen._resolve_rng(rs)
            first = _eigen._default_v0(n, 'f', rs)
            second = _eigen._default_v0(n, 'f', rs)   # advanced in place
            assert isinstance(first, cupy.ndarray)
            assert first.dtype == cupy.float32 and first.shape == (n,)
            assert not bool((first == second).all())
        # Only CuPy generators: a NumPy one would draw on the host, and the
        # cupy.random module (the global state) has no scipy counterpart.
        for bad in ('seed', cupy.random, numpy.random.RandomState(3),
                    numpy.random.default_rng(3)):
            with pytest.raises(TypeError):
                _eigen._resolve_rng(bad)

    @testing.for_dtypes('fdFD')
    def test_eigsh(self, dtype):
        b = testing.shaped_random((120, 120), cupy, dtype=dtype, seed=0)
        a = sparse.csr_matrix(b + b.conj().T)
        tol = 1e-5 if numpy.dtype(dtype).char in 'fF' else 1e-10
        w1 = sparse.linalg.eigsh(a, k=6, return_eigenvectors=False, rng=11)
        w2 = sparse.linalg.eigsh(a, k=6, return_eigenvectors=False, rng=11)
        cupy.testing.assert_allclose(cupy.sort(w1.real), cupy.sort(w2.real),
                                     rtol=tol, atol=0)
        # v0 takes precedence over rng
        v0 = testing.shaped_random((120,), cupy, dtype=dtype, seed=1)
        w3 = sparse.linalg.eigsh(a, k=6, v0=v0, return_eigenvectors=False)
        w4 = sparse.linalg.eigsh(a, k=6, v0=v0, return_eigenvectors=False,
                                 rng=cupy.random.default_rng(2))
        cupy.testing.assert_allclose(cupy.sort(w3.real), cupy.sort(w4.real),
                                     rtol=tol, atol=0)

    def test_svds(self):
        a = sparse.csr_matrix(
            testing.shaped_random((60, 45), cupy, dtype='d', seed=0))
        s1 = sparse.linalg.svds(a, k=5, rng=11, return_singular_vectors=False)
        s2 = sparse.linalg.svds(a, k=5, rng=11, return_singular_vectors=False)
        cupy.testing.assert_allclose(cupy.sort(s1), cupy.sort(s2),
                                     rtol=1e-9, atol=1e-9)
        with pytest.raises(TypeError):
            sparse.linalg.svds(a, k=5, rng='seed')
        # eigsh accepts 'SM' now; svds must not pass it through, or it
        # would hunt the smallest eigenvalues of a.H @ a while everything
        # downstream assumes the largest.
        for bad in ('SM', 'LA'):
            with pytest.raises(ValueError):
                sparse.linalg.svds(a, k=5, which=bad)
        # The generator also drives the columns completing the singular
        # vectors of a rank-deficient input: same seed, same completion;
        # different seed, different completion.
        m, n, rank = 40, 30, 3
        b = (testing.shaped_random((m, rank), cupy, dtype='d', seed=0)
             @ testing.shaped_random((rank, n), cupy, dtype='d', seed=1))
        b = sparse.csr_matrix(b)
        u1, _, vt1 = sparse.linalg.svds(
            b, k=6, rng=cupy.random.default_rng(5))
        u2, _, vt2 = sparse.linalg.svds(
            b, k=6, rng=cupy.random.default_rng(5))
        u3, _, _ = sparse.linalg.svds(b, k=6, rng=cupy.random.default_rng(6))
        # A singular vector is defined up to sign, and the Ritz solve does
        # not fix it between runs (gh-10286): compare each column up to its
        # sign, i.e. require |u1^H u2| = I and |vt1 vt2^H| = I.
        for x, y in ((u1, u2), (vt1.T, vt2.T)):
            g = cupy.abs(x.conj().T @ y)
            cupy.testing.assert_allclose(g, cupy.eye(g.shape[0]),
                                         rtol=1e-8, atol=1e-8)
        # A different seed completes the rank-deficient part differently.
        g3 = cupy.abs(u1[:, rank:].conj().T @ u3[:, rank:])
        assert not bool(cupy.allclose(g3, cupy.eye(6 - rank), atol=1e-6))

    @pytest.mark.parametrize('kw', [{'sigma': 5.5}, {'which': 'SM'}])
    def test_shift_invert_forwards_rng(self, kw):
        # Shift-invert returns before drawing a start vector and recurses
        # into eigsh on (A - sigma*I)^-1, so it is the INNER call that
        # draws. rng has to travel with it or sigma= and which='SM'
        # silently ignore it. Asserting on the eigenvalues would not catch
        # that: this problem converges to the same spectrum from any
        # start. Assert instead that the generator was consumed.
        n = 40
        a = sparse.diags(cupy.arange(1, n + 1, dtype='d')).tocsr()
        rs = cupy.random.default_rng(11)
        sparse.linalg.eigsh(a, k=4, rng=rs, return_eigenvectors=False, **kw)
        untouched = cupy.random.default_rng(11).random((4,))
        assert not bool((rs.random((4,)) == untouched).all())


@testing.parameterize(*testing.product({
    'shape': [(30, 29), (29, 29), (29, 30)],
    'k': [3, 6, 12],
    'return_vectors': [True, False],
    'use_linear_operator': [True, False],
}))
@testing.with_requires('scipy')
class TestSvds:
    density = 0.33
    tol = {numpy.float32: 1e-4, numpy.complex64: 2e-4, 'default': 1e-12}

    def _make_matrix(self, dtype, xp):
        a = testing.shaped_random(self.shape, xp, dtype=dtype)
        mask = testing.shaped_random(self.shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        return a

    def _test_svds(self, a, xp, sp):
        # The default start is random (gh-10239): pin CuPy's draw so the
        # comparison against the fixed scipy reference is deterministic.
        kwargs = {'rng': 0} if xp is cupy else {}
        ret = sp.linalg.svds(a, k=self.k,
                             return_singular_vectors=self.return_vectors,
                             **kwargs)
        if self.return_vectors:
            u, s, vt = ret
            # Check the results with u @ s @ vt, as singular vectors don't
            # necessarily match.
            return u @ xp.diag(s) @ vt
        else:
            return xp.sort(ret)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format in ('csr', 'csc'):
            pytest.xfail('may be buggy')  # trans=True

        a = self._make_matrix(dtype, xp)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_svds(a, xp, sp)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a = self._make_matrix(dtype, xp)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_svds(a, xp, sp)

    @testing.for_dtypes('fdFD')
    def test_rank_deficient(self, dtype):
        # A rank-deficient matrix gives A^H A a large null space, exhausting
        # the Krylov space; without a breakdown guard svds collapsed to all
        # zeros (gh-8009). Check it recovers the top-k singular values.
        if self.use_linear_operator:
            pytest.skip()
        m, n = self.shape
        rank = min(m, n) // 2
        a = (testing.shaped_random((m, rank), cupy, dtype=dtype, seed=0)
             @ testing.shaped_random((rank, n), cupy, dtype=dtype, seed=1))
        if numpy.dtype(dtype).char.lower() == 'd':
            svds_tol, cmp_tol = 0, 1e-4
        else:
            svds_tol, cmp_tol = 1e-6, 5e-2
        s = sparse.linalg.svds(sparse.csr_matrix(a), k=self.k, tol=svds_tol,
                               return_singular_vectors=False)
        assert not bool(cupy.isnan(s).any())
        ref = cupy.sort(cupy.linalg.svd(a, compute_uv=False)[:self.k])
        cupy.testing.assert_allclose(
            cupy.sort(s), ref, rtol=cmp_tol, atol=cmp_tol * float(ref.max()))

    low_rank_wide_tol = {'f': 1e-2, 'd': 1e-6}

    @testing.for_dtypes('fdFD')
    def test_low_rank_wide(self, dtype):
        # gh-8009's exact regime: rank 5 in a 100x1000 matrix, so A^H A has
        # a 95% null space. The breakdown reseed must be biased out of the
        # null space (one application of the operator, see _restart_ortho)
        # -- an unbiased canonical reseed wastes the Krylov slots on
        # eigenvalue-0 directions and default ncv recovers only 1-3 of the
        # 5 true values. Runs once (not per class parameter).
        if (self.use_linear_operator or self.return_vectors
                or self.shape != (30, 29) or self.k != 6):
            pytest.skip()
        rank = 5
        a = (testing.shaped_random((100, rank), cupy, dtype=dtype, seed=0)
             @ testing.shaped_random((rank, 1000), cupy, dtype=dtype,
                                     seed=1))
        s = cupy.sort(sparse.linalg.svds(sparse.csr_matrix(a), k=6,
                      return_singular_vectors=False))
        assert not bool(cupy.isnan(s).any())
        ref = cupy.linalg.svd(a, compute_uv=False)[:rank]
        tol = self.low_rank_wide_tol[numpy.dtype(dtype).char.lower()]
        cupy.testing.assert_allclose(
            cupy.sort(s[1:]), cupy.sort(ref), rtol=tol,
            atol=tol * float(ref.max()))
        assert float(s[0]) < 1e-3 * float(ref.max())   # the rank-6 value ~ 0

    def test_low_rank_coordinate_null(self):
        # gh-8009's literal reproducer: eye(100, 1000) with rows 5+ zeroed
        # makes A^H A a COORDINATE projector, so every canonical reseed
        # lands exactly in the null space (bias_op @ e_j == 0); the varied
        # dense probe in _restart_ortho is what recovers all five values.
        if (self.use_linear_operator or self.return_vectors
                or self.shape != (30, 29) or self.k != 6):
            pytest.skip()
        a = cupy.eye(100, 1000, dtype='d')
        a[5:] = 0
        s = cupy.sort(sparse.linalg.svds(sparse.csr_matrix(a), k=6,
                      return_singular_vectors=False))
        assert not bool(cupy.isnan(s).any())
        cupy.testing.assert_allclose(s[1:], cupy.ones(5), atol=1e-8)
        assert float(s[0]) < 1e-6

    # strict=False (pyproject sets xfail_strict): with the default v0 seeded
    # the split is deterministic -- on an A100 the 26 instances without
    # singular vectors or with m < n pass and the 10 with vectors and
    # m >= n fail, identically across runs -- so this is gh-5001 proper,
    # not the start vector. Non-strict until the split is confirmed on
    # CI hardware; the passing instances can then be asserted.
    @pytest.mark.xfail(
        reason='eigsh works wrong (#5001)',
        raises=AssertionError,
        strict=False,
    )
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_dense_low_rank(self, dtype, xp, sp):
        m, n = self.shape
        rank = 5
        # density is ignored.
        a = testing.shaped_random((m, rank), xp, dtype=dtype, scale=1).dot(
            testing.shaped_random((rank, n), xp, dtype=dtype, scale=1))
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_svds(a, xp, sp)

    def test_invalid(self):
        if self.use_linear_operator is True:
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a = xp.diag(xp.ones(self.shape, dtype='f'))
            with pytest.raises(ValueError):
                sp.linalg.svds(a, k=0)
        xp, sp = cupy, sparse
        a = xp.diag(xp.ones(self.shape, dtype='f'))
        with pytest.raises(ValueError):
            sp.linalg.svds(xp.ones((1,), dtype='f'))
        with pytest.raises(TypeError):
            sp.linalg.svds(xp.ones((2, 2), dtype='i'))
        with pytest.raises(ValueError):
            sp.linalg.svds(a, k=min(self.shape))
        with pytest.raises(ValueError):
            sp.linalg.svds(a, k=self.k, which='SM')


@testing.with_requires('scipy')
class TestEigshSvdsSmallNcv:
    # Regression tests for gh-9278: eigsh's thick-restart step wrote past
    # the end of the Lanczos basis (`V[k+1]`) whenever the default `ncv`
    # ended up <= k + 1, which the old `min(..., n - 1)` cap allowed for
    # matrices small relative to k.
    tol = {numpy.float32: 1e-4, numpy.complex64: 1e-4, 'default': 1e-8}

    @pytest.mark.parametrize('n,k', [(3, 1), (4, 2), (5, 3), (100, 98)])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_eigsh(self, n, k, dtype, xp, sp):
        aux = testing.shaped_random((n, n), xp, dtype=dtype, scale=1)
        a = aux + aux.conj().T
        # Fix the start vector as SciPy defaults to a random one (gh-10396).
        v0 = testing.shaped_random((n,), xp, a.dtype)
        w, _ = sp.linalg.eigsh(a, k=k, v0=v0)
        return xp.sort(w)

    @pytest.mark.parametrize(
        'shape,k', [((4, 3), 1), ((5, 4), 2), ((6, 5), 3)])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_svds(self, shape, k, dtype, xp, sp):
        a = testing.shaped_random(shape, xp, dtype=dtype, scale=1)
        s = sp.linalg.svds(a, k=k, return_singular_vectors=False)
        return xp.sort(s)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_svds_large_k(self, dtype, xp, sp):
        m, n, k = 100, 99, 97
        a = xp.zeros((m, n), dtype=dtype)
        a[:n, :] = xp.diag(xp.linspace(1, 2, n, dtype=dtype))
        s = sp.linalg.svds(a, k=k, return_singular_vectors=False)
        return xp.sort(s)

    @testing.for_dtypes('fdFD')
    def test_eigsh_k_equals_n_minus_1(self, dtype):
        # k == n - 1 is the extreme case allowed by eigsh's own input
        # validation (k < n). Even after capping ncv at n, the
        # thick-restart step still has no room to restart (ncv == k + 1),
        # so the fix also skips restarting once ncv == n, since that
        # already spans the full Krylov space. scipy's own eigsh has an
        # unrelated k >= N - 1 special case for complex Hermitian input
        # (it falls back to a dense scipy.linalg.eig with a differently
        # shaped result), so numpy.linalg.eigvalsh is the oracle here
        # instead of scipy.
        n, k = 100, 99
        aux = testing.shaped_random((n, n), cupy, dtype=dtype, scale=1)
        a = aux + aux.conj().T
        w, _ = cupyx.scipy.sparse.linalg.eigsh(a, k=k, which='SA')
        expected = numpy.sort(numpy.linalg.eigvalsh(cupy.asnumpy(a)))[:k]
        tol = self.tol[dtype] if dtype in self.tol else self.tol['default']
        testing.assert_allclose(
            cupy.sort(w), expected, rtol=tol, atol=tol)


@testing.parameterize(*testing.product({
    'x0': [None, 'ones'],
    'M': [None, 'jacobi'],
    'atol': [None, 'select-by-dtype'],
    'b_ndim': [1, 2],
    'use_linear_operator': [False, True],
}))
@testing.with_requires('scipy')
class TestCg:
    n = 30
    density = 0.33
    _atol = {'f': 1e-5, 'd': 1e-12}

    def _make_matrix(self, dtype, xp):
        dtype = numpy.dtype(dtype)
        shape = (self.n, 10)
        a = testing.shaped_random(shape, xp, dtype=dtype.char.lower(), scale=1)
        if dtype.char in 'FD':
            a = a + 1j * testing.shaped_random(
                shape, xp, dtype=dtype.char.lower(), scale=1)
        mask = testing.shaped_random(shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        a = a @ a.conj().T
        a = a + xp.diag(xp.ones((self.n,), dtype=dtype.char.lower()))
        M = None
        if self.M == 'jacobi':
            M = xp.diag(1.0 / xp.diag(a))
        return a, M

    def _make_normalized_vector(self, dtype, xp):
        b = testing.shaped_random((self.n,), xp, dtype=dtype)
        return b / xp.linalg.norm(b)

    def _test_cg(self, dtype, xp, sp, a, M):
        dtype = numpy.dtype(dtype)
        b = self._make_normalized_vector(dtype, xp)
        if self.b_ndim == 2:
            b = b.reshape(self.n, 1)
        x0 = None
        if self.x0 == 'ones':
            x0 = xp.ones((self.n,), dtype=dtype)
        atol = 0.0
        if self.atol == 'select-by-dtype':
            atol = self._atol[dtype.char.lower()]
        return sp.linalg.cg(a, b, x0=x0, M=M, atol=atol)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a, M = self._make_matrix(dtype, xp)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
            if M is not None:
                M = sp.linalg.aslinearoperator(M)
        return self._test_cg(dtype, xp, sp, a, M)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format == 'csc':
            pytest.xfail('may be buggy')  # trans=True

        a, M = self._make_matrix(dtype, xp)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        if M is not None:
            M = sp.coo_matrix(M).asformat(format)
            if self.use_linear_operator:
                M = sp.linalg.aslinearoperator(M)
        return self._test_cg(dtype, xp, sp, a, M)

    @testing.with_requires('scipy')
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_empty(self, dtype, xp, sp):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        a = xp.empty((0, 0), dtype=dtype)
        b = xp.empty((0,), dtype=dtype)
        if self.atol is None and xp == numpy:
            return sp.linalg.cg(a, b)
        else:
            return sp.linalg.cg(a, b)

    @testing.for_dtypes('fdFD')
    def test_callback(self, dtype):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        xp, sp = cupy, sparse
        a, M = self._make_matrix(dtype, xp)
        b = self._make_normalized_vector(dtype, xp)
        is_called = False

        def callback(x):
            print(xp.linalg.norm(b - a @ x))
            nonlocal is_called
            is_called = True
        sp.linalg.cg(a, b, callback=callback)
        assert is_called

    def test_invalid(self):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a, M = self._make_matrix('f', xp)
            b = self._make_normalized_vector('f', xp)
            ng_a = xp.ones((self.n, ), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cg(ng_a, b, atol=self.atol)
            ng_a = xp.ones((self.n, self.n + 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cg(ng_a, b, atol=self.atol)
            ng_a = xp.ones((self.n, self.n, 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cg(ng_a, b, atol=self.atol)
            ng_b = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cg(a, ng_b, atol=self.atol)
            ng_b = xp.ones((self.n, 2), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cg(a, ng_b, atol=self.atol)
            ng_x0 = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cg(a, b, x0=ng_x0, atol=self.atol)
            ng_M = xp.diag(xp.ones((self.n + 1,), dtype='f'))
            with pytest.raises(ValueError):
                sp.linalg.cg(a, b, M=ng_M, atol=self.atol)
        xp, sp = cupy, sparse
        b = self._make_normalized_vector('f', xp)
        ng_a = xp.ones((self.n, self.n), dtype='i')
        with pytest.raises(TypeError):
            sp.linalg.cg(ng_a, b, atol=self.atol)


@testing.parameterize(*testing.product({
    'x0': [None, 'ones'],
    'M': [None, 'jacobi'],
    'atol': [None, 'select-by-dtype'],
    'b_ndim': [1, 2],
    'use_linear_operator': [False, True],
}))
@testing.with_requires('scipy')
class TestBicgstab:
    n = 30
    density = 0.33
    _atol = {'f': 1e-5, 'd': 1e-12}

    def _make_matrix(self, dtype, xp):
        dtype = numpy.dtype(dtype)
        shape = (self.n, 10)
        a = testing.shaped_random(shape, xp, dtype=dtype.char.lower(), scale=1)
        if dtype.char in 'FD':
            a = a + 1j * testing.shaped_random(
                shape, xp, dtype=dtype.char.lower(), scale=1)
        mask = testing.shaped_random(shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        a = a @ a.conj().T
        a = a + xp.diag(xp.ones((self.n,), dtype=dtype.char.lower()))
        M = None
        if self.M == 'jacobi':
            M = xp.diag(1.0 / xp.diag(a))
        return a, M

    def _make_normalized_vector(self, dtype, xp):
        b = testing.shaped_random((self.n,), xp, dtype=dtype)
        return b / xp.linalg.norm(b)

    def _test_bicgstab(self, dtype, xp, sp, a, M):
        dtype = numpy.dtype(dtype)
        b = self._make_normalized_vector(dtype, xp)
        if self.b_ndim == 2:
            b = b.reshape(self.n, 1)
        x0 = None
        if self.x0 == 'ones':
            x0 = xp.ones((self.n,), dtype=dtype)
        atol = 0.0
        if self.atol == 'select-by-dtype':
            atol = self._atol[dtype.char.lower()]
        return sp.linalg.bicgstab(a, b, x0=x0, M=M, atol=atol)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a, M = self._make_matrix(dtype, xp)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
            if M is not None:
                M = sp.linalg.aslinearoperator(M)
        return self._test_bicgstab(dtype, xp, sp, a, M)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format == 'csc':
            pytest.xfail('may be buggy')  # trans=True

        a, M = self._make_matrix(dtype, xp)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        if M is not None:
            M = sp.coo_matrix(M).asformat(format)
            if self.use_linear_operator:
                M = sp.linalg.aslinearoperator(M)
        return self._test_bicgstab(dtype, xp, sp, a, M)

    @testing.with_requires('scipy')
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_empty(self, dtype, xp, sp):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        a = xp.empty((0, 0), dtype=dtype)
        b = xp.empty((0,), dtype=dtype)
        return sp.linalg.bicgstab(a, b)

    @testing.for_dtypes('fdFD')
    def test_callback(self, dtype):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        xp, sp = cupy, sparse
        a, M = self._make_matrix(dtype, xp)
        b = self._make_normalized_vector(dtype, xp)
        is_called = False

        def callback(x):
            print(xp.linalg.norm(b - a @ x))
            nonlocal is_called
            is_called = True
        sp.linalg.bicgstab(a, b, callback=callback)
        assert is_called

    def test_invalid(self):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a, M = self._make_matrix('f', xp)
            b = self._make_normalized_vector('f', xp)
            ng_a = xp.ones((self.n, ), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.bicgstab(ng_a, b, atol=self.atol)
            ng_a = xp.ones((self.n, self.n + 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.bicgstab(ng_a, b, atol=self.atol)
            ng_a = xp.ones((self.n, self.n, 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.bicgstab(ng_a, b, atol=self.atol)
            ng_b = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.bicgstab(a, ng_b, atol=self.atol)
            ng_b = xp.ones((self.n, 2), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.bicgstab(a, ng_b, atol=self.atol)
            ng_x0 = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.bicgstab(a, b, x0=ng_x0, atol=self.atol)
            ng_M = xp.diag(xp.ones((self.n + 1,), dtype='f'))
            with pytest.raises(ValueError):
                sp.linalg.bicgstab(a, b, M=ng_M, atol=self.atol)
        xp, sp = cupy, sparse
        b = self._make_normalized_vector('f', xp)
        ng_a = xp.ones((self.n, self.n), dtype='i')
        with pytest.raises(TypeError):
            sp.linalg.bicgstab(ng_a, b, atol=self.atol)


@testing.parameterize(*testing.product({
    'x0': [None, 'ones'],
    'M': [None, 'jacobi'],
    'atol': [None, 'select-by-dtype'],
    'b_ndim': [1, 2],
    'restart': [None, 10],
    'use_linear_operator': [False, True],
}))
@testing.with_requires('scipy')
class TestGmres:
    n = 30
    density = 0.2
    _atol = {'f': 1e-5, 'd': 1e-12}

    # TODO(kataoka): Fix the `lstsq` call in CuPy's `gmres`
    @pytest.fixture(autouse=True)
    def ignore_futurewarning(self):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore', '`rcond` parameter will change', FutureWarning,
            )
            yield

    def _make_matrix(self, dtype, xp):
        dtype = numpy.dtype(dtype)
        shape = (self.n, self.n)
        a = testing.shaped_random(shape, xp, dtype=dtype, scale=1)
        mask = testing.shaped_random(shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        diag = xp.diag(testing.shaped_random(
            (self.n,), xp, dtype=dtype.char.lower(), scale=1) + 1)
        a[diag > 0] = 0
        a = a + diag
        M = None
        if self.M == 'jacobi':
            M = xp.diag(1.0 / xp.diag(a))
        return a, M

    def _make_normalized_vector(self, dtype, xp):
        b = testing.shaped_random((self.n,), xp, dtype=dtype, scale=1)
        return b / xp.linalg.norm(b)

    def _test_gmres(self, dtype, xp, sp, a, M):
        dtype = numpy.dtype(dtype)
        b = self._make_normalized_vector(dtype, xp)
        if self.b_ndim == 2:
            b = b.reshape(self.n, 1)
        x0 = None
        if self.x0 == 'ones':
            x0 = xp.ones((self.n,), dtype=dtype)
        atol = 0.0
        if self.atol == 'select-by-dtype':
            atol = self._atol[dtype.char.lower()]
        return sp.linalg.gmres(
            a, b, x0=x0, restart=self.restart, M=M, atol=atol)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a, M = self._make_matrix(dtype, xp)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
            if M is not None:
                M = sp.linalg.aslinearoperator(M)
        return self._test_gmres(dtype, xp, sp, a, M)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format == 'csc':
            pytest.xfail('may be buggy')  # trans=True

        a, M = self._make_matrix(dtype, xp)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        if M is not None:
            M = sp.coo_matrix(M).asformat(format)
            if self.use_linear_operator:
                M = sp.linalg.aslinearoperator(M)
        return self._test_gmres(dtype, xp, sp, a, M)

    @testing.with_requires('scipy')
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_empty(self, dtype, xp, sp):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.restart is None and self.use_linear_operator is False):
            pytest.skip()
        a = xp.empty((0, 0), dtype=dtype)
        b = xp.empty((0,), dtype=dtype)
        if self.atol is None and xp == numpy:
            return sp.linalg.gmres(a, b)
        else:
            return sp.linalg.gmres(a, b)

    @testing.for_dtypes('fdFD')
    def test_callback(self, dtype):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.restart is None and self.use_linear_operator is False):
            pytest.skip()
        xp, sp = cupy, sparse
        a, M = self._make_matrix(dtype, xp)
        b = self._make_normalized_vector(dtype, xp)
        is_called = False

        def callback1(x):
            print(xp.linalg.norm(b - a @ x))
            nonlocal is_called
            is_called = True
        sp.linalg.gmres(a, b, callback=callback1, callback_type='x')
        assert is_called
        is_called = False

        def callback2(pr_norm):
            print(pr_norm)
            nonlocal is_called
            is_called = True
        sp.linalg.gmres(a, b, callback=callback2, callback_type='pr_norm')
        assert is_called

    def test_invalid(self):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.restart is None and self.use_linear_operator is False):
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a, M = self._make_matrix('f', xp)
            b = self._make_normalized_vector('f', xp)
            ng_a = xp.ones((self.n, ), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.gmres(ng_a, b)
            ng_a = xp.ones((self.n, self.n + 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.gmres(ng_a, b)
            ng_a = xp.ones((self.n, self.n, 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.gmres(ng_a, b)
            ng_b = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.gmres(a, ng_b)
            ng_b = xp.ones((self.n, 2), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.gmres(a, ng_b)
            ng_x0 = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.gmres(a, b, x0=ng_x0)
            ng_M = xp.diag(xp.ones((self.n + 1,), dtype='f'))
            with pytest.raises(ValueError):
                sp.linalg.gmres(a, b, M=ng_M)
            ng_callback_type = '?'
            with pytest.raises(ValueError):
                sp.linalg.gmres(a, b, callback_type=ng_callback_type)
        xp, sp = cupy, sparse
        b = self._make_normalized_vector('f', xp)
        ng_a = xp.ones((self.n, self.n), dtype='i')
        with pytest.raises(TypeError):
            sp.linalg.gmres(ng_a, b)


@testing.with_requires('scipy')
class TestGmresInfo:

    def test_nonconvergence_with_restart_maxiter_mismatch(self):
        n = 48
        indices = numpy.arange(n, dtype=numpy.float64)
        a_cpu = 1.0 / (indices[:, None] + indices[None, :] + 1.0)
        a = sparse.csr_matrix(cupy.asarray(a_cpu))
        x_true = cupy.asarray(numpy.random.default_rng(0).standard_normal(n))
        b = a @ x_true
        tol = 1e-12

        x, info = sparse.linalg.gmres(
            a, b, restart=2, maxiter=3, atol=tol, rtol=tol)
        rel_res = cupy.linalg.norm(a @ x - b) / cupy.linalg.norm(b)

        assert rel_res > tol
        assert info != 0


def skip_HIP_spMM_error(outer=()):
    def decorator(impl):
        @functools.wraps(impl)
        def test_func(self, *args, **kw):
            if (runtime.is_hip and self.inner_modification == 'sparse'
                    and self.outer_modification in outer):
                pytest.xfail('spMM is buggy')  # trans=True
            impl(self, *args, **kw)
        return test_func
    return decorator


@testing.parameterize(*testing.product({
    'dtype': [numpy.float32, numpy.float64, numpy.complex64, numpy.complex128],
    'outer_modification': [
        'normal', 'transpose', 'hermitian'],
    'inner_modification': [
        'normal', 'sparse', 'linear_operator', 'class_matvec', 'class_matmat'],
    'M': [1, 6],
    'N': [1, 7],
}))
@testing.with_requires('scipy')
class TestLinearOperator:

    # modified from scipy
    # class that defines parametrized custom cases
    # adapted from scipy's analogous tests
    def _inner_cases(self, xp, sp, A):
        # creating base-matrix-like class with default
        # matrix-vector and adjoint-matrix-vector impl

        def mv(x):
            return A.dot(x)

        def rmv(x):
            return A.T.conj().dot(x)

        # defining the user-defined classes
        class BaseMatlike(sp.linalg.LinearOperator):

            def __init__(self):
                super().__init__(A.dtype, A.shape)

            def _adjoint(self):
                shape = self.shape[1], self.shape[0]
                return sp.linalg.LinearOperator(
                    matvec=rmv, rmatvec=mv, dtype=self.dtype, shape=shape)

        class HasMatvec(BaseMatlike):

            def _matvec(self, x):
                return mv(x)

        class HasMatmat(BaseMatlike):

            def _matmat(self, x):
                return mv(x)

        if self.inner_modification == 'normal':
            return sp.linalg.aslinearoperator(A)
        if self.inner_modification == 'sparse':
            # TODO(asi1024): Fix to return contiguous matrix.
            return sp.linalg.aslinearoperator(sp.csr_matrix(A))
        if self.inner_modification == 'linear_operator':
            return sp.linalg.LinearOperator(
                matvec=mv, rmatvec=rmv, dtype=A.dtype, shape=A.shape)
        if self.inner_modification == 'class_matvec':
            return HasMatvec()
        if self.inner_modification == 'class_matmat':
            return HasMatmat()
        assert False

    def _generate_linear_operator(self, xp, sp):
        A = testing.shaped_random((self.M, self.N), xp, self.dtype)

        if self.outer_modification == 'normal':
            return self._inner_cases(xp, sp, A)
        if self.outer_modification == 'transpose':
            # From SciPy 1.4 (scipy/scipy#9064)
            return self._inner_cases(xp, sp, A.T).T
        if self.outer_modification == 'hermitian':
            return self._inner_cases(xp, sp, A.T.conj()).H
        assert False

    # The `(N, 1)` case below is deprecated in SciPy 1.18, an error in 1.20.
    # TODO: call `matmat` for it before allowing SciPy 1.20.
    @pytest.mark.filterwarnings(
        "ignore:Calling `matvec` on 'column vectors':FutureWarning")
    @skip_HIP_spMM_error(outer=('transpose', 'hermitian'))
    @testing.numpy_cupy_allclose(sp_name='sp', rtol=1e-6)
    def test_matvec(self, xp, sp):
        linop = self._generate_linear_operator(xp, sp)
        x_1dim = testing.shaped_random((self.N,), xp, self.dtype)
        x_2dim = testing.shaped_random((self.N, 1), xp, self.dtype)
        return linop.matvec(x_1dim), linop.matvec(x_2dim)

    @skip_HIP_spMM_error(outer=('transpose', 'hermitian'))
    @testing.numpy_cupy_allclose(
        sp_name='sp', rtol=1e-6, contiguous_check=False)
    def test_matmat(self, xp, sp):
        linop = self._generate_linear_operator(xp, sp)
        x = testing.shaped_random((self.N, 8), xp, self.dtype)
        return linop.matmat(x)

    # The `(M, 1)` case below is deprecated in SciPy 1.18, an error in 1.20.
    # TODO: call `rmatmat` for it before allowing SciPy 1.20.
    @pytest.mark.filterwarnings(
        "ignore:Calling `rmatvec` on 'column vectors':FutureWarning")
    @skip_HIP_spMM_error(outer=('normal',))
    @testing.numpy_cupy_allclose(sp_name='sp', rtol=1e-6)
    def test_rmatvec(self, xp, sp):
        linop = self._generate_linear_operator(xp, sp)
        x_1dim = testing.shaped_random((self.M,), xp, self.dtype)
        x_2dim = testing.shaped_random((self.M, 1), xp, self.dtype)
        return linop.rmatvec(x_1dim), linop.rmatvec(x_2dim)

    @skip_HIP_spMM_error(outer=('normal',))
    @testing.numpy_cupy_allclose(
        sp_name='sp', rtol=1e-6, contiguous_check=False)
    def test_rmatmat(self, xp, sp):
        linop = self._generate_linear_operator(xp, sp)
        x = testing.shaped_random((self.M, 8), xp, self.dtype)
        return linop.rmatmat(x)

    @skip_HIP_spMM_error(outer=('transpose', 'hermitian'))
    @testing.numpy_cupy_allclose(
        sp_name='sp', rtol=1e-6, contiguous_check=False)
    def test_dot(self, xp, sp):
        linop = self._generate_linear_operator(xp, sp)
        x0 = testing.shaped_random((self.N,), xp, self.dtype)
        x1 = testing.shaped_random((self.N, 1), xp, self.dtype)
        x2 = testing.shaped_random((self.N, 8), xp, self.dtype)
        return linop.dot(x0), linop.dot(x1), linop.dot(x2)

    @skip_HIP_spMM_error(outer=('transpose', 'hermitian'))
    @testing.numpy_cupy_allclose(
        sp_name='sp', rtol=1e-6, contiguous_check=False)
    def test_mul(self, xp, sp):
        linop = self._generate_linear_operator(xp, sp)
        x0 = testing.shaped_random((self.N,), xp, self.dtype)
        x1 = testing.shaped_random((self.N, 1), xp, self.dtype)
        x2 = testing.shaped_random((self.N, 8), xp, self.dtype)
        return linop * x0, linop * x1, linop * x2


@testing.parameterize(*testing.product({
    'lower': [True, False],
    'unit_diagonal': [True, False],
    'nrhs': [None, 1, 4],
    'order': ['C', 'F']
}))
@testing.with_requires('scipy')
@pytest.mark.skipif(not cusparse.check_availability('csrsm2'),
                    reason='no working implementation')
class TestSpsolveTriangular:

    n = 10
    density = 0.5

    def _make_matrix(self, dtype, xp):
        a_shape = (self.n, self.n)
        a = testing.shaped_random(a_shape, xp, dtype=dtype, scale=1)
        mask = testing.shaped_random(a_shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        diag = xp.diag(xp.ones((self.n,), dtype=dtype))
        a = a + diag
        if self.lower:
            a = xp.tril(a)
        else:
            a = xp.triu(a)
        b_shape = (self.n,) if self.nrhs is None else (self.n, self.nrhs)
        b = testing.shaped_random(b_shape, xp, dtype=dtype, order=self.order)
        return a, b

    def _test_spsolve_triangular(self, sp, a, b):
        return sp.linalg.spsolve_triangular(a, b, lower=self.lower,
                                            unit_diagonal=self.unit_diagonal)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(
        rtol=1e-5, atol=1e-5, sp_name='sp', contiguous_check=False,
        type_check=False,  # "XXX: Dtypes differ on np2.0 / win scipy1.14
    )
    def test_sparse(self, format, dtype, xp, sp):
        a, b = self._make_matrix(dtype, xp)
        a = sp.coo_matrix(a).asformat(format)
        return self._test_spsolve_triangular(sp, a, b)

    def test_invalid_cases(self):
        dtype = 'float64'
        if not (self.lower and self.unit_diagonal and self.nrhs == 4 and
                self.order == 'C'):
            pytest.skip()

        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a, b = self._make_matrix(dtype, xp)
            a = sp.csr_matrix(a)

            # a is not a square matrix
            ng_a = sp.csr_matrix(xp.ones((self.n + 1, self.n), dtype=dtype))
            with pytest.raises(ValueError):
                self._test_spsolve_triangular(sp, ng_a, b)
            # b is not a 1D/2D matrix
            ng_b = xp.ones((1, self.n, self.nrhs), dtype=dtype)
            with pytest.raises(ValueError):
                self._test_spsolve_triangular(sp, a, ng_b)
            # mismatched shape
            ng_b = xp.ones((self.n + 1, self.nrhs), dtype=dtype)
            with pytest.raises(ValueError):
                self._test_spsolve_triangular(sp, a, ng_b)

        xp, sp = cupy, sparse
        a, b = self._make_matrix(dtype, xp)
        a = sp.csr_matrix(a)

        # unsupported dtype
        ng_a = sp.csr_matrix(xp.ones((self.n, self.n), dtype='bool'))
        with pytest.raises(TypeError):
            self._test_spsolve_triangular(sp, ng_a, b)
        # a is not spmatrix
        ng_a = xp.ones((self.n, self.n), dtype=dtype)
        with pytest.raises(TypeError):
            self._test_spsolve_triangular(sp, ng_a, b)
        # b is not cupy ndarray
        ng_b = numpy.ones((self.n, self.nrhs), dtype=dtype)
        with pytest.raises(TypeError):
            self._test_spsolve_triangular(sp, a, ng_b)


@testing.parameterize(*testing.product({
    'tol': [0, 1e-5],
    'reorder': [0, 1, 2, 3],
}))
@testing.with_requires('scipy')
@pytest.mark.skipif(runtime.is_hip, reason='csrlsvqr not available')
class TestCsrlsvqr:

    n = 8
    density = 0.75
    _test_tol = {'f': 1e-5, 'd': 1e-12}

    def _setup(self, dtype):
        dtype = numpy.dtype(dtype)
        a_shape = (self.n, self.n)
        a = testing.shaped_random(
            a_shape, numpy, dtype=dtype, scale=2 / self.n)
        a_mask = testing.shaped_random(a_shape, numpy, dtype='f', scale=1)
        a[a_mask > self.density] = 0
        a_diag = numpy.diag(numpy.ones((self.n,), dtype=dtype))
        a = a + a_diag
        b = testing.shaped_random((self.n,), numpy, dtype=dtype)
        test_tol = self._test_tol[dtype.char.lower()]
        return a, b, test_tol

    @testing.for_dtypes('fdFD')
    def test_csrlsvqr(self, dtype):
        a, b, test_tol = self._setup(dtype)
        ref_x = numpy.linalg.solve(a, b)
        cp_a = cupy.array(a)
        sp_a = cupyx.scipy.sparse.csr_matrix(cp_a)
        cp_b = cupy.array(b)
        x = cusolver.csrlsvqr(sp_a, cp_b, tol=self.tol,
                              reorder=self.reorder)
        cupy.testing.assert_allclose(x, ref_x, rtol=test_tol,
                                     atol=test_tol)


@pytest.mark.skipif(runtime.is_hip, reason='csrlsvqr not available')
@testing.with_requires('scipy')
class TestSpSolve:
    def _check_spsolve(self, xp, sp, dtyp):
        n, nb = 5, 3

        a = xp.diag(xp.arange(n) + 1)
        sa = sp.csr_matrix(a.astype(dtyp))

        # prepare b to be non-contiguous
        b = xp.arange((2*n*nb), dtype=dtyp).reshape((2*n, nb))
        b = b[::2, :]
        result = sp.linalg.spsolve(sa, b)
        return result

    @pytest.mark.parametrize('dtyp', ['float32', 'complex64'])
    @testing.numpy_cupy_allclose(sp_name='sp', atol=5e-7)
    def test_spsolve_single(self, xp, sp, dtyp):
        return self._check_spsolve(xp, sp, dtyp)

    @pytest.mark.parametrize('dtyp', ['float64', 'complex128'])
    @testing.numpy_cupy_allclose(sp_name='sp', atol=1e-14)
    def test_spsolve_double(self, xp, sp, dtyp):
        return self._check_spsolve(xp, sp, dtyp)


def _eigen_vec_transform(block_vec, xp):
    """Helper to swap sign of each eigen vector based on the first
    non-zero element. ie, to standardize the first non-zero element
    of eigen vector as positive. This helps in comparing equivalence
    of eigen vectors"""
    direction = testing.shaped_random((block_vec.shape[0], 1),
                                      xp=xp, seed=123)
    direction = xp.where(block_vec.T.dot(direction) >= 0, 1, -1).T
    # shape of mask: (block_vec.shape[0], 1)
    # each eigenvector is multiplied by a 1 or -1 (scalar)
    # this is done by broadcasting mask
    return block_vec * direction


@testing.with_requires('scipy')
@pytest.mark.skipif(runtime.is_hip and driver.get_build_version() < 402,
                    reason='syevj not available')
# tests adapted from scipy's tests of lobpcg
class TestLOBPCG:

    def _generate_input_for_elastic_rod(self, n, xp):
        """Build the matrices for the generalized eigenvalue problem of the
        fixed-free elastic rod vibration model.
        """
        L = 1.0
        le = L / n
        rho = 7.85e3
        S = 1.e-4
        E = 2.1e11
        mass = rho * S * le / 6.
        k = E * S / le
        A = k * (xp.diag(xp.r_[2. * xp.ones(n - 1), 1]) -
                 xp.diag(xp.ones(n - 1), 1) - xp.diag(xp.ones(n - 1), -1))
        B = mass * (xp.diag(xp.r_[4. * xp.ones(n - 1), 2]) +
                    xp.diag(xp.ones(n - 1), 1) + xp.diag(xp.ones(n - 1), -1))
        return A, B

    def _generate_input_for_mikota_pair(self, n, xp):
        """Build a pair of full diagonal matrices for the generalized eigenvalue
        problem. The Mikota pair acts as a nice test since the eigenvalues are
        the squares of the integers n, n=1,2,...
        """  # NOQA
        x = xp.arange(1, n + 1)
        B = xp.diag(1. / x)
        y = xp.arange(n - 1, 0, -1)
        z = xp.arange(2 * n - 1, 0, -2)
        A = xp.diag(z) - xp.diag(y, -1) - xp.diag(y, 1)
        return A, B

    def _generate_random_initial_ortho_eigvec(self, m, n, xp=numpy, seed=0):
        """helper to generate orthogonal, random initial approximation for
        eigen vectors.
        """
        V = testing.shaped_random((m, n), xp=numpy, seed=seed)
        # TODO : use cupy's native linalg.orth() once implemented
        X = scipy.linalg.orth(V)
        return xp.asarray(X)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_small_generate_input_for_elastic_rod(self, xp, sp):
        A, B = self._generate_input_for_elastic_rod(10, xp)
        n = A.shape[0]
        X = self._generate_random_initial_ortho_eigvec(n, 10, xp)
        eigvals, eigvecs = sp.linalg.lobpcg(A,
                                            X, B=B,
                                            tol=1e-5, maxiter=30,
                                            largest=False)
        return eigvals, _eigen_vec_transform(eigvecs, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_small_generate_input_for_mikota_pair(self, xp, sp):
        A, B = self._generate_input_for_mikota_pair(10, xp)
        n = A.shape[0]
        X = self._generate_random_initial_ortho_eigvec(n, 10, xp)
        eigvals, eigvecs = sp.linalg.lobpcg(A,
                                            X, B=B,
                                            tol=1e-5, maxiter=30,
                                            largest=False)
        return eigvals, _eigen_vec_transform(eigvecs, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_regression(self, xp, sp):
        """Check the eigenvalue of the identity matrix is one.
        """
        n = 10
        X = xp.ones((n, 1))
        A = xp.identity(n)
        w, v = sp.linalg.lobpcg(A, X)
        return w, _eigen_vec_transform(v, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_diagonal(self, xp, sp):
        """Check for diagonal matrices.
        """
        # The system of interest is of size n x n.
        n = 100
        # We care about only m eigenpairs.
        m = 4
        # Define the generalized eigenvalue problem Av = cBv
        # where (c, v) is a generalized eigenpair,
        # We choose A to be the diagonal matrix whose entries are 1..n
        # and where B is chosen to be the identity matrix.
        vals = xp.arange(1, n + 1, dtype=float)
        A = sp.diags([vals], [0], (n, n))
        B = sp.eye(n)
        # Let the preconditioner M be the inverse of A.
        M = sp.diags([1. / vals], [0], (n, n))
        # Pick random initial vectors.
        X = testing.shaped_random((n, m), xp=xp, seed=1234)
        # Require that the returned eigenvectors be in the orthogonal
        # complement of the first few standard basis vectors (Y)
        m_excluded = 3
        Y = xp.eye(n, m_excluded)
        eigvals, vecs = sp.linalg.lobpcg(A, X, B, M=M, Y=Y, tol=1e-4,
                                         maxiter=40, largest=False)
        return eigvals, _eigen_vec_transform(vecs, xp)

    def _generate_A_for_fiedler(self, n, p, xp):
        """Check for fiedler vector computation"""
        # fiedler vector computation based on scipy's tests
        # https://github.com/scipy/scipy/blob/ab1c0907fe9255582397db04592d6066745018d3/scipy/sparse/linalg/eigen/lobpcg/tests/test_lobpcg.py#L140
        col = numpy.zeros(n)
        col[1] = 1
        A = scipy.linalg.toeplitz(col)
        D = numpy.diag(A.sum(axis=1))
        return xp.asarray(D - A)

    def _generate_small_X_for_fiedler(self, n, p, xp):
        tmp = xp.pi * xp.arange(n) / n
        analytic_V = xp.cos(xp.outer(xp.arange(n) + 1 / 2, tmp))
        return analytic_V[:, :p]

    def _generate_large_X_for_fiedler(self, n, p, xp):
        tmp = xp.pi * xp.arange(n) / n
        analytic_V = xp.cos(xp.outer(xp.arange(n) + 1 / 2, tmp))
        return analytic_V[:, -p:]

    def _generate_approximate_X_for_fiedler(self, n, p, xp):
        fiedler_guess = xp.concatenate((xp.ones(n // 2),
                                        -xp.ones(n - n // 2)))
        return xp.vstack((xp.ones(n), fiedler_guess)).T

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_fiedler_small_8(self, xp, sp):
        """Check the dense workaround path for small matrices
           for small fiedler eigen values and vectors
        """
        # This triggers the dense path because 8 < 2*5.
        A = self._generate_A_for_fiedler(8, 2, xp)
        X = self._generate_small_X_for_fiedler(8, 2, xp)
        lobpcg_w, lobpcg_V = sp.linalg.lobpcg(A, X, largest=False)
        return lobpcg_w, _eigen_vec_transform(lobpcg_V, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_fiedler_large_8(self, xp, sp):
        """Check the dense workaround path for small matrices
           for large fiedler eigen values and vectors
        """
        # This triggers the dense path because 8 < 2*5.
        A = self._generate_A_for_fiedler(8, 2, xp)
        X = self._generate_large_X_for_fiedler(8, 2, xp)
        lobpcg_w, lobpcg_V = sp.linalg.lobpcg(A, X, largest=False)
        return lobpcg_w, _eigen_vec_transform(lobpcg_V, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_fiedler_approximate_8(self, xp, sp):
        """Check the dense workaround path for small matrices
           for approximately-formed fiedler eigen values and vectors
        """
        # This triggers the dense path because 8 < 2*5.
        A = self._generate_A_for_fiedler(8, 2, xp)
        X = self._generate_approximate_X_for_fiedler(8, 2, xp)
        lobpcg_w, lobpcg_V = sp.linalg.lobpcg(A, X, largest=False)
        return lobpcg_w, _eigen_vec_transform(lobpcg_V, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_fiedler_small_12(self, xp, sp):
        """Check the dense workaround path is avoided for non-small
           fiedler matrices and small eigen values and vectors
        """
        A = self._generate_A_for_fiedler(12, 2, xp)
        X = self._generate_small_X_for_fiedler(12, 2, xp)
        lobpcg_w, lobpcg_V = sp.linalg.lobpcg(A, X, largest=False)
        return lobpcg_w, _eigen_vec_transform(lobpcg_V, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_fiedler_large_12(self, xp, sp):
        """Check the dense workaround path is avoided for non-small
           fiedler matrices and large eigen values and vectors
        """
        A = self._generate_A_for_fiedler(12, 2, xp)
        X = self._generate_large_X_for_fiedler(12, 2, xp)
        lobpcg_w, lobpcg_V = sp.linalg.lobpcg(A, X, largest=False)
        return lobpcg_w, _eigen_vec_transform(lobpcg_V, xp)

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    def test_fiedler_approximate_12(self, xp, sp):
        """Check the dense workaround path is avoided for non-small,
           approximately generated fiedler matrices
        """
        A = self._generate_A_for_fiedler(12, 2, xp)
        X = self._generate_approximate_X_for_fiedler(12, 2, xp)
        lobpcg_w, lobpcg_V = sp.linalg.lobpcg(A, X, largest=False)
        return lobpcg_w, _eigen_vec_transform(lobpcg_V, xp)

    # Older SciPy calls numpy.isfortran in the verbose LOBPCG norm checks.
    @pytest.mark.filterwarnings(
        r"ignore:numpy\.isfortran is deprecated:DeprecationWarning:"
        r"scipy\.linalg\._misc")
    @testing.numpy_cupy_allclose(
        rtol=1e-5, atol=5e-3 if runtime.is_hip else 1e-3, sp_name='sp',
        contiguous_check=False)
    def test_random_initial_float32(self, xp, sp):
        """Check lobpcg in float32 for specific initial.
        """
        n = 50
        m = 4
        # Use dtype=float to avoid SciPy 1.17 FutureWarning for
        # integer input to ``diags``.
        vals = -xp.arange(1, n + 1, dtype=float)
        A = sp.diags([vals], [0], (n, n))
        A = A.astype(xp.float32)
        X = testing.shaped_random((n, m), xp=xp, seed=3)
        eigvals, vecs = sp.linalg.lobpcg(A, X, tol=1e-3, maxiter=50,
                                         verbosityLevel=1)
        return eigvals, _eigen_vec_transform(vecs, xp)

    @pytest.mark.xfail(
        runtime.is_hip and driver.get_build_version() >= 5_00_00000,
        reason='ROCm 5.0+ may have a bug')
    @pytest.mark.xfail(
        cupy.cuda.cusolver._getVersion() >= (11, 4, 5),  # CUDA 12.1.1+
        reason='cuSOLVER in CUDA 12.1+ may have a bug',
        strict=False,  # Seems only failing with Volta (V100 / T4)
    )
    def test_maxit_None(self):
        """Check lobpcg if maxit=None runs 20 iterations (the default)
        by checking the size of the iteration history output, which should
        be the number of iterations plus 2 (initial and final values).
        """
        def make(xp, sp):
            vals = -xp.arange(1, n + 1)
            A = sp.diags([vals], [0], (n, n))
            A = A.astype(xp.float32)
            X = testing.shaped_random((n, m), xp=xp, seed=1566950023)
            return A, X
        n = 50
        m = 4
        A, X = make(cupy, sparse)
        w, _, l_h = sparse.linalg.lobpcg(
            A, X, tol=1e-8, maxiter=None, retLambdaHistory=True)

        # Assert the eigenavlues against SciPy
        A_np, X_np = make(numpy, scipy.sparse)
        w_np, _ = scipy.sparse.linalg.lobpcg(
            A_np, X_np, tol=1e-8, maxiter=None)
        testing.assert_allclose(w, w_np, rtol=1e-5)

        # Assert the number of iterations
        assert len(l_h) == 22


@testing.with_requires('scipy')
@testing.parameterize(*testing.product({
    'A_sparsity': [True, False],
    'B_sparsity': [True, False],
    'A_dtype': [cupy.float32, cupy.float64],
    'preconditioner_sparsity': [True, False],
    'preconditioner_dtype': [None, cupy.float32, cupy.float64],
    'X_dtype': [cupy.float32, cupy.float64],
    'Y_dtype': [cupy.float32, cupy.float64],
    'sparse_format': ['coo', 'csr', 'csc']
}))
# test class for testing against diagonal matrices overall various data types
class TestLOBPCGForDiagInput:

    @pytest.fixture(autouse=True)
    def setUp(self):
        if runtime.is_hip:
            if driver.get_build_version() < 402:
                pytest.skip('syevj not available')
            if (((self.A_sparsity is True) or (self.B_sparsity is True)
                    or (self.preconditioner_sparsity is True))
                    and self.sparse_format == 'csc'):
                pytest.xfail('spMM not working')

    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 contiguous_check=False)
    @pytest.mark.slow
    def test_diagonal_data_types(self, xp, sp):
        """Check lobpcg for diagonal matrices for all matrix types.
        """
        n = 40
        m = 4
        # Define the generalized eigenvalue problem Av = cBv
        # where (c, v) is a generalized eigenpair,
        # and where we choose A  and B to be diagonal.
        vals = xp.arange(1, n + 1)
        # A and B matrices based on parametrization
        A = sp.diags([vals * vals], [0], (n, n), format=self.sparse_format)
        A = A.astype(xp.dtype(self.A_dtype))
        A = A if self.A_sparsity is True else A.toarray()

        B = sp.diags([vals], [0], (n, n), format=self.sparse_format)
        B = B if self.B_sparsity is True else B.toarray()

        M_LO = None
        if self.preconditioner_dtype is not None:
            M = sp.diags([1. / vals], [0], (n, n), format=self.sparse_format)
            M = M if self.preconditioner_sparsity else M.toarray()

            def fun(x):
                return M @ x
            # Define Preconditioner function as Linear Operator
            M_LO = sp.linalg.LinearOperator(matvec=fun,
                                            matmat=fun,
                                            shape=(n, n),
                                            dtype=xp.dtype(self.preconditioner_dtype))  # NOQA

        # Cannot be sparse array
        X = testing.shaped_random((n, m), xp=xp, dtype=xp.dtype(self.X_dtype),
                                  seed=1234)

        # Require that returned eigenvectors be in the orthogonal
        # complement of the first few standard basis vectors
        # (Cannot be sparse array)
        m_excluded = 3
        Y = xp.eye(n, m_excluded, dtype=xp.dtype(self.Y_dtype))
        # core call to lobpcg solver
        eigvals, eigvecs = sp.linalg.lobpcg(A, X, B=B, M=M_LO, Y=Y,
                                            tol=1e-4, maxiter=100,
                                            largest=False)
        return eigvals, _eigen_vec_transform(eigvecs, xp)


@testing.parameterize(*testing.product({
    'format': ['csr', 'csc', 'coo'],
    'nrhs': [None, 1, 4],
    'order': ['C', 'F']
}))
@testing.with_requires('scipy')
@pytest.mark.skipif(not (cusparse.check_availability('spsm')
                         or cusparse.check_availability('csrsm2')),
                    reason='no working implementation')
class TestSplu:

    n = 10
    density = 0.5

    def _make_matrix(self, dtype, xp, sp, density=None):
        if density is None:
            density = self.density
        a_shape = (self.n, self.n)
        a = testing.shaped_random(a_shape, xp, dtype=dtype, scale=2 / self.n)
        mask = testing.shaped_random(a_shape, xp, dtype='f', scale=1)
        a[mask > density] = 0
        diag = xp.diag(xp.ones((self.n,), dtype=dtype))
        a = a + diag
        if self.format == 'csr':
            a = sp.csr_matrix(a)
        elif self.format == 'csc':
            a = sp.csc_matrix(a)
        elif self.format == 'coo':
            a = sp.coo_matrix(a)
        b_shape = (self.n,) if self.nrhs is None else (self.n, self.nrhs)
        b = testing.shaped_random(b_shape, xp, dtype=dtype, order=self.order)
        return a, b

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_splu(self, dtype, xp, sp):
        a, b = self._make_matrix(dtype, xp, sp)
        return sp.linalg.splu(a).solve(b)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_factorized(self, dtype, xp, sp):
        a, b = self._make_matrix(dtype, xp, sp)
        return sp.linalg.factorized(a)(b)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_splu_solve_repeated(self, dtype, xp, sp):
        # Subsequent solves reuse the cached cusparseSpSM analysis (#8580)
        # and must agree with scipy just like the first one.
        a, b = self._make_matrix(dtype, xp, sp)
        lu = sp.linalg.splu(a)
        x0 = lu.solve(b)
        x1 = lu.solve(2 * b)
        x2 = lu.solve(b - x1)
        return x0, x1, x2

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_splu_solve_trans_interleaved(self, dtype, xp, sp):
        # Each (factor, trans) pair keeps its own cached analysis; make
        # sure interleaving them returns correct results throughout.
        a, b = self._make_matrix(dtype, xp, sp)
        lu = sp.linalg.splu(a)
        results = []
        for trans in ('N', 'T', 'H', 'N', 'T', 'H'):
            results.append(lu.solve(b + len(results), trans=trans))
        return results

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_splu_solve_rhs_shape_change(self, dtype, xp, sp):
        # Changing the rhs shape or layout between calls must re-run the
        # cusparseSpSM analysis, then hit the cache again on the way back.
        a, b = self._make_matrix(dtype, xp, sp)
        b1 = b if b.ndim == 2 else b.reshape(-1, 1)
        b2 = xp.concatenate([b1, 2 * b1], axis=1)
        lu = sp.linalg.splu(a)
        x0 = lu.solve(b)
        x1 = lu.solve(b2)
        x2 = lu.solve(b)
        return x0, x1, x2

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_spilu(self, dtype, xp, sp):
        a, b = self._make_matrix(dtype, xp, sp)
        return sp.linalg.spilu(a).solve(b)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_spilu_0(self, dtype, xp, sp):
        # Note: We don't know how to compute ILU(0) with
        # scipy.sprase.linalg.spilu, so in this test we use a matrix where the
        # format is a sparse matrix but is actually a dense matrix.
        a, b = self._make_matrix(dtype, xp, sp, density=1.0)
        if xp == cupy:
            # Set fill_factor=1 to computes ILU(0) using cuSparse
            ainv = sp.linalg.spilu(a, fill_factor=1)
        else:
            ainv = sp.linalg.spilu(a)
        return ainv.solve(b)


@testing.parameterize(*testing.product({
    'damp': [0.0, 1.0, 2.0],
    'format': ['coo', 'csr', 'csc'],
    'm': [30, 40, 50],
    'n': [20, 30],
    'x0': [None, 'ones'],
    'use_linear_operator': [False, True],
}))
@testing.with_requires('scipy')
class TestLsmr:

    density = 0.01

    def _make_matrix(self, xp, dtype):
        shape = (self.m, self.n)
        a = testing.shaped_random(shape, xp, dtype, scale=1)
        mask = testing.shaped_random(shape, xp, scale=1)
        a[mask > self.density] = 0
        return a

    def _make_normalized_vector(self, xp, dtype):
        b = testing.shaped_random((self.m,), xp, dtype, scale=1)
        return b / xp.linalg.norm(b)

    def _test_lsmr(self, xp, sp, a):
        b = self._make_normalized_vector(xp, a.dtype)
        x0 = None
        if self.x0 == 'ones':
            x0 = xp.ones((self.n,))
        return sp.linalg.lsmr(a, b, x0=x0, damp=self.damp)

    @testing.for_float_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose(rtol=1e-1, atol=1e-1, sp_name='sp')
    def test_sparse(self, xp, sp, dtype):
        if runtime.is_hip and self.format in ('csr', 'csc'):
            pytest.xfail('may be buggy')  # trans=True

        if (self.damp == 0 and self.x0 == 'ones' and self.n != 20):
            pytest.skip()
        a = self._make_matrix(xp, dtype)
        a = sp.coo_matrix(a).asformat(self.format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_lsmr(xp, sp, a)[0]

    @testing.for_float_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose(rtol=1e-1, atol=1e-1, sp_name='sp')
    def test_dense(self, xp, sp, dtype):
        if (self.damp == 0 and self.x0 == 'ones' and self.n != 20):
            pytest.skip()
        a = self._make_matrix(xp, dtype)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_lsmr(xp, sp, a)[0]

    @testing.for_float_dtypes(no_float16=True)
    def test_invalid(self, dtype):
        if not (self.x0 is None and self.use_linear_operator is False):
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a = self._make_matrix(xp, dtype)
            b = self._make_normalized_vector(xp, dtype)
            ng_a = xp.ones((self.m, ))
            with pytest.raises(ValueError):
                sp.linalg.lsmr(ng_a, b)
            ng_a = xp.ones((self.m, self.n, 1))
            with pytest.raises(ValueError):
                sp.linalg.lsmr(ng_a, b)
            ng_b = xp.ones((self.m + 1,))
            with pytest.raises(ValueError):
                sp.linalg.lsmr(a, ng_b)
            ng_b = xp.ones((self.m, 2))
            with pytest.raises(ValueError):
                sp.linalg.lsmr(a, ng_b)
            ng_x0 = xp.ones((self.n + 1,))
            with pytest.raises(ValueError):
                sp.linalg.lsmr(a, b, x0=ng_x0)


@testing.parameterize(*testing.product({
    'x0': [None, 'ones'],
    'M': [None, 'jacobi'],
    'atol': [None, 'select-by-dtype'],
    'b_ndim': [1, 2],
    'use_linear_operator': [False, True],
}))
@testing.with_requires('scipy')
class TestCgs:
    n = 30
    density = 0.33
    _atol = {'f': 1e-5, 'd': 1e-12}

    def _make_matrix(self, dtype, xp):
        dtype = numpy.dtype(dtype)
        shape = (self.n, 10)
        a = testing.shaped_random(shape, xp, dtype=dtype.char.lower(), scale=1)
        if dtype.char in 'FD':
            a = a + 1j * testing.shaped_random(
                shape, xp, dtype=dtype.char.lower(), scale=1)
        mask = testing.shaped_random(shape, xp, dtype='f', scale=1)
        a[mask > self.density] = 0
        a = a @ a.conj().T
        a = a + xp.diag(xp.ones((self.n,), dtype=dtype.char.lower()))
        M = None
        if self.M == 'jacobi':
            M = xp.diag(1.0 / xp.diag(a))
        return a, M

    def _make_normalized_vector(self, dtype, xp):
        b = testing.shaped_random((self.n,), xp, dtype=dtype)
        return b / xp.linalg.norm(b)

    def _test_cgs(self, dtype, xp, sp, a, M):
        dtype = numpy.dtype(dtype)
        b = self._make_normalized_vector(dtype, xp)
        if self.b_ndim == 2:
            b = b.reshape(self.n, 1)
        x0 = None
        if self.x0 == 'ones':
            x0 = xp.ones((self.n,), dtype=dtype)
        atol = 0.0
        if self.atol == 'select-by-dtype':
            atol = self._atol[dtype.char.lower()]
        return sp.linalg.cgs(a, b, x0=x0, M=M, atol=atol)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a, M = self._make_matrix(dtype, xp)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
            if M is not None:
                M = sp.linalg.aslinearoperator(M)
        return self._test_cgs(dtype, xp, sp, a, M)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format == 'csc':
            pytest.xfail('may be buggy')  # trans=True

        a, M = self._make_matrix(dtype, xp)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        if M is not None:
            M = sp.coo_matrix(M).asformat(format)
            if self.use_linear_operator:
                M = sp.linalg.aslinearoperator(M)
        return self._test_cgs(dtype, xp, sp, a, M)

    @testing.with_requires('scipy')
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp')
    def test_empty(self, dtype, xp, sp):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        a = xp.empty((0, 0), dtype=dtype)
        b = xp.empty((0,), dtype=dtype)
        if self.atol is None and xp == numpy:
            return sp.linalg.cgs(a, b)
        else:
            return sp.linalg.cgs(a, b)

    @testing.for_dtypes('fdFD')
    def test_callback(self, dtype):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        xp, sp = cupy, sparse
        a, M = self._make_matrix(dtype, xp)
        b = self._make_normalized_vector(dtype, xp)
        is_called = False

        def callback(x):
            print(xp.linalg.norm(b - a @ x))
            nonlocal is_called
            is_called = True
        sp.linalg.cgs(a, b, callback=callback)
        assert is_called

    def test_invalid(self):
        if not (self.x0 is None and self.M is None and self.atol is None and
                self.use_linear_operator is False):
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a, M = self._make_matrix('f', xp)
            b = self._make_normalized_vector('f', xp)
            ng_a = xp.ones((self.n, ), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cgs(ng_a, b, atol=self.atol)
            ng_a = xp.ones((self.n, self.n + 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cgs(ng_a, b, atol=self.atol)
            ng_a = xp.ones((self.n, self.n, 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cgs(ng_a, b, atol=self.atol)
            ng_b = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cgs(a, ng_b, atol=self.atol)
            ng_b = xp.ones((self.n, 2), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cgs(a, ng_b, atol=self.atol)
            ng_x0 = xp.ones((self.n + 1,), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.cgs(a, b, x0=ng_x0, atol=self.atol)
            ng_M = xp.diag(xp.ones((self.n + 1,), dtype='f'))
            with pytest.raises(ValueError):
                sp.linalg.cgs(a, b, M=ng_M, atol=self.atol)
        xp, sp = cupy, sparse
        b = self._make_normalized_vector('f', xp)
        ng_a = xp.ones((self.n, self.n), dtype='i')
        with pytest.raises(TypeError):
            sp.linalg.cgs(ng_a, b, atol=self.atol)


@testing.parameterize(*testing.product({
    'format': ['coo', 'csr', 'csc'],
    'm': [30, 40],
    'x0': [None, 'ones'],
    'M': [None, 'jacobi'],
    'shift': [0, 1],
    'use_linear_operator': [False, True],
}))
@testing.with_requires('scipy')
class TestMinres:

    density = 0.01

    def _make_matrix(self, xp):
        shape = (self.m, self.m)
        a = testing.shaped_random(shape, xp, scale=1)
        mask = testing.shaped_random(shape, xp, scale=1)
        a[mask > self.density] = 0
        M = None
        if self.M == 'jacobi':
            M = xp.diag(1.0 / xp.diag(a))
        return a, M

    def _make_normalized_vector(self, xp):
        b = testing.shaped_random((self.m,), xp, scale=1)
        return b / xp.linalg.norm(b)

    def _test_minres(self, xp, sp, a, M):
        b = self._make_normalized_vector(xp)
        x0 = None
        if self.x0 == 'ones':
            x0 = xp.ones((self.m,))
        return sp.linalg.minres(a, b, x0=x0, M=M)[0]

    # SciPy 1.18 keeps the intermediate Givens rotation in the system dtype
    # (`norm([gbar, beta]).astype(xtype)`), so a float32 system now yields a
    # float32 solution; before that it was silently promoted to float64,
    # which is what CuPy still returns.
    # TODO: preserve the input dtype in `cupyx.scipy.sparse.linalg.minres`
    # and re-enable the dtype check when the minimum SciPy version is 1.18.
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 type_check=False)
    def test_sparse(self, xp, sp):
        if runtime.is_hip and self.format == 'csc':
            pytest.xfail('may be buggy')  # trans=True
        a, M = self._make_matrix(xp)
        a = sp.coo_matrix(a).asformat(self.format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        if M is not None:
            M = sp.coo_matrix(M).asformat(self.format)
            if self.use_linear_operator:
                M = sp.linalg.aslinearoperator(M)
        return self._test_minres(xp, sp, a, M)

    # See `test_sparse` above for why the dtype check is disabled.
    @testing.numpy_cupy_allclose(rtol=1e-5, atol=1e-5, sp_name='sp',
                                 type_check=False)
    def test_dense(self, xp, sp):
        a, M = self._make_matrix(xp)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
            if M is not None:
                M = sp.linalg.aslinearoperator(M)
        return self._test_minres(xp, sp, a, M)

    def test_invalid(self):
        if not (self.x0 is None and self.M is None
                and self.use_linear_operator is False):
            pytest.skip()
        for xp, sp in ((numpy, scipy.sparse), (cupy, sparse)):
            a, M = self._make_matrix(xp)
            b = self._make_normalized_vector(xp)
            ng_a = xp.ones((self.m, ))
            with pytest.raises(ValueError):
                sp.linalg.minres(ng_a, b)
            ng_a = xp.ones((self.m, self.m + 1))
            with pytest.raises(ValueError):
                sp.linalg.minres(ng_a, b)
            ng_a = xp.ones((self.m, self.m, 1), dtype='f')
            with pytest.raises(ValueError):
                sp.linalg.minres(ng_a, b)
            ng_b = xp.ones((self.m + 1,))
            with pytest.raises(ValueError):
                sp.linalg.minres(a, ng_b)
            ng_b = xp.ones((self.m, 2))
            with pytest.raises(ValueError):
                sp.linalg.minres(a, ng_b)
            ng_x0 = xp.ones((self.m + 1,))
            with pytest.raises(ValueError):
                sp.linalg.minres(a, b, x0=ng_x0)
            ng_M = xp.diag(xp.ones((self.m + 1,)))
            with pytest.raises(ValueError):
                sp.linalg.minres(a, b, M=ng_M)

    def test_callback(self):
        if not (self.x0 is None and self.M is None and
                self.use_linear_operator is False):
            pytest.skip()
        xp, sp = cupy, sparse
        a, M = self._make_matrix(xp)
        b = self._make_normalized_vector(xp)
        is_called = False

        def callback(x):
            nonlocal is_called
            is_called = True
        sp.linalg.minres(a, b, callback=callback)
        assert is_called


def _gapped_matrix(n, density, dtype, xp, seed=0):
    """Diagonal with unit gaps plus a small nonsymmetric perturbation.

    The spectrum sits within ~0.3 of ``1 .. n``, so the ``k`` targets of every
    ``which`` are unambiguous and real parts are separated by O(1).
    """
    pert = testing.shaped_random((n, n), xp, dtype=dtype, scale=1, seed=seed)
    mask = testing.shaped_random((n, n), xp, dtype='f', scale=1, seed=seed + 1)
    pert[mask > density] = 0
    return 0.1 * pert + xp.diag(xp.arange(1, n + 1).astype(dtype))


def _rotation_blocks(nblk, dtype, xp):
    """Block upper triangular with 2x2 rotation blocks ``r_j * R(t_j)``.

    Eigenvalues are exactly ``r_j * exp(+-i t_j)``: block triangular means the
    spectrum is the union of the block spectra, so no dense eigensolver is
    needed as a reference.  The magnitudes ``r_j`` are distinct so an 'LM'
    selection cannot tie, and the strictly-upper coupling makes it non-normal
    without touching the spectrum.

    Returns ``(a, spec)``.
    """
    n = 2 * nblk
    a = numpy.zeros((n, n), dtype=numpy.dtype(dtype))
    r = numpy.arange(1.0, nblk + 1)
    t = 0.3 + 0.05 * numpy.arange(nblk)
    for j in range(nblk):
        c, s = numpy.cos(t[j]), numpy.sin(t[j])
        a[2 * j:2 * j + 2, 2 * j:2 * j + 2] = r[j] * numpy.array(
            [[c, -s], [s, c]])
    rng = numpy.random.default_rng(0)
    a += 0.1 * numpy.triu(rng.standard_normal((n, n)), 2).astype(
        numpy.dtype(dtype))
    spec = numpy.concatenate([r * numpy.exp(1j * t),
                              r * numpy.exp(-1j * t)])
    return xp.asarray(a), spec


@testing.parameterize(*testing.product({
    'which': ['LM', 'SM', 'LR', 'SR'],
    'k': [3, 6],
    'return_eigenvectors': [True, False],
    'use_linear_operator': [True, False],
}))
@testing.with_requires('scipy')
class TestEigs:
    n = 30
    density = 0.33
    tol = {numpy.float32: 1e-4, numpy.complex64: 1e-4, 'default': 1e-10}
    res_tol = {'f': 1e-4, 'd': 1e-10}

    def _test_eigs(self, a, a_norm, xp, sp):
        # Fix the start vector: SciPy defaults to a random one (gh-10396).
        v0 = testing.shaped_random((self.n,), xp, a.dtype, seed=2)
        ret = sp.linalg.eigs(a, k=self.k, which=self.which, v0=v0,
                             return_eigenvectors=self.return_eigenvectors)
        if self.return_eigenvectors:
            w, x = ret
            # Residual scaled by ||A||, not by |w|: 'SM' and 'SR' targets can
            # be small, and a nonsymmetric residual is not bounded by |w|.
            ax_xw = a @ x - xp.multiply(x, w.reshape(1, self.k))
            res = xp.linalg.norm(ax_xw) / a_norm
            assert res < self.res_tol[numpy.dtype(a.dtype).char.lower()]
        else:
            w = ret
            assert isinstance(w, xp.ndarray)   # not a 1-tuple
        return xp.sort(w)

    @pytest.mark.parametrize('format', ['csr', 'csc', 'coo'])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_sparse(self, format, dtype, xp, sp):
        if runtime.is_hip and format == 'csc':
            pytest.xfail('may be buggy')  # trans=True
        a = _gapped_matrix(self.n, self.density, dtype, xp)
        a_norm = xp.linalg.norm(a)
        a = sp.coo_matrix(a).asformat(format)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_eigs(a, a_norm, xp, sp)

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_dense(self, dtype, xp, sp):
        a = _gapped_matrix(self.n, self.density, dtype, xp)
        a_norm = xp.linalg.norm(a)
        if self.use_linear_operator:
            a = sp.linalg.aslinearoperator(a)
        return self._test_eigs(a, a_norm, xp, sp)


@testing.parameterize(*testing.product({
    'which': ['LM', 'LR', 'SR'],
    'k': [3, 6],
    'return_eigenvectors': [True, False],
    'format': ['dense', 'csr'],
}))
@testing.with_requires('scipy')
class TestEigsSigma:
    # sigma= against scipy. `which` applies to the transformed values
    # 1 / (w - sigma), as in scipy, so 'LM' gives the k eigenvalues nearest
    # sigma. sigma sits between two diagonal entries so that no eigenvalue is
    # equidistant from it: with an exact tie the selection is a coin flip and
    # scipy's and this solver's can differ legitimately.
    n = 30
    density = 0.33
    sigma = 10.4
    tol = {numpy.float32: 1e-3, numpy.complex64: 1e-3, 'default': 1e-8}
    res_tol = {'f': 1e-3, 'd': 1e-8}

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_sigma(self, dtype, xp, sp):
        a = _gapped_matrix(self.n, self.density, dtype, xp)
        a_norm = xp.linalg.norm(a)
        if self.format == 'csr':
            a = sp.csr_matrix(a)
        v0 = testing.shaped_random((self.n,), xp, a.dtype, seed=2)
        ret = sp.linalg.eigs(a, k=self.k, sigma=self.sigma, which=self.which,
                             v0=v0,
                             return_eigenvectors=self.return_eigenvectors)
        if self.return_eigenvectors:
            w, x = ret
            ax_xw = a @ x - xp.multiply(x, w.reshape(1, self.k))
            res = xp.linalg.norm(ax_xw) / a_norm
            assert res < self.res_tol[numpy.dtype(a.dtype).char.lower()]
        else:
            w = ret
        return xp.sort(w)


@testing.parameterize(*testing.product({
    'k': [3, 6],
    'return_eigenvectors': [True, False],
}))
@testing.with_requires('scipy')
class TestEigsSM:
    # which='SM' without sigma. scipy runs ARPACK's own 'SM' mode on A; this
    # solver shifts to the origin and inverts, as eigsh does, so the two take
    # different paths to the same k eigenvalues.
    n = 30
    density = 0.33
    tol = {numpy.float32: 1e-3, numpy.complex64: 1e-3, 'default': 1e-8}

    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_sm(self, dtype, xp, sp):
        a = _gapped_matrix(self.n, self.density, dtype, xp)
        a = sp.csr_matrix(a)
        v0 = testing.shaped_random((self.n,), xp, a.dtype, seed=2)
        ret = sp.linalg.eigs(a, k=self.k, which='SM', v0=v0,
                             return_eigenvectors=self.return_eigenvectors)
        w = ret[0] if self.return_eigenvectors else ret
        return xp.sort(w)

    @testing.for_dtypes('fdFD')
    def test_sm_singular(self, dtype):
        # 'SM' shifts to the origin, which makes A - sigma*I exactly singular
        # whenever A is -- the very inputs 'SM' is most used for. The shift is
        # nudged off zero by sqrt(eps) on the operator scale, as in eigsh;
        # without that nudge the factorization raises instead of returning
        # the three zero eigenvalues.
        vals = cupy.concatenate(
            [cupy.zeros(3), cupy.arange(1, self.n - 2)]).astype(dtype)
        a = sparse.diags(vals).tocsr()
        w = cupyx.scipy.sparse.linalg.eigs(a, k=3, which='SM',
                                           return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        testing.assert_allclose(cupy.abs(w), cupy.zeros(3), atol=1e-4)

    def test_sm_over_a_wide_dynamic_range_when_singular(self):
        # The nonsingular case keeps the shift at the exact origin. This one
        # cannot: A is singular there, so a shift off it is used, and that
        # shift has to stay small against the smallest NONZERO eigenvalue or
        # 'SM' selects by the wrong distance. At sqrt(eps) * 2e8 = -2.98 the
        # zero eigenvalue maps to 0.336 and -1 to 0.505, so k=1 returned -1
        # and missed the zero it was asked for.
        d = cupy.asarray([0.0, -1.0, 0.25, 1e8, 2e8], dtype='d')
        a = sparse.diags(d).tocsr()
        w1 = cupyx.scipy.sparse.linalg.eigs(a, k=1, which='SM', rng=7,
                                            return_eigenvectors=False)
        testing.assert_allclose(cupy.asnumpy(w1).real, [0.0],
                                rtol=1e-8, atol=1e-8)
        w3 = cupyx.scipy.sparse.linalg.eigs(a, k=3, which='SM', rng=7,
                                            return_eigenvectors=False)
        got = cupy.asnumpy(w3).real
        # Ascending magnitude, which for the automatic shift is ordering by
        # |w| and not by distance from the shift the solve actually used.
        testing.assert_allclose(got, [0.0, 0.25, -1.0], rtol=1e-8, atol=1e-8)

    def test_sm_over_a_wide_dynamic_range(self):
        # The automatic shift is scaled by the LARGEST entry of A, so on a
        # spectrum spanning nine orders it is not small against the smallest
        # eigenvalues: here sqrt(eps) * 2e8 = -2.98, which sits nearer -1
        # than 0.25 and used to return -1 for k=1 and the reversed order for
        # k=2. A is nonsingular, so the shift stays at the exact origin and
        # 'SM' means what it says.
        d = cupy.asarray([-1.0, 0.25, 1e8, 2e8], dtype='d')
        a = sparse.diags(d).tocsr()
        w1 = cupyx.scipy.sparse.linalg.eigs(a, k=1, which='SM',
                                            return_eigenvectors=False)
        testing.assert_allclose(cupy.asnumpy(w1).real, [0.25],
                                rtol=1e-10, atol=1e-10)
        w2 = cupyx.scipy.sparse.linalg.eigs(a, k=2, which='SM',
                                            return_eigenvectors=False)
        got = cupy.asnumpy(w2).real
        # Ascending magnitude, as documented for 'SM', and both values are
        # the right ones.
        testing.assert_allclose(got, [0.25, -1.0], rtol=1e-10, atol=1e-10)


@testing.with_requires('scipy')
class TestEigsComplexSpectrum:
    # A spectrum that is genuinely complex, with an exact analytic oracle:
    # block upper triangular with 2x2 rotation blocks r_j * R(t_j) on the
    # diagonal, whose eigenvalues are r_j * exp(+-i t_j). Block triangular
    # means the spectrum is exactly the union of the block spectra, so no
    # dense eigensolver is needed as a reference, and the magnitudes r_j are
    # distinct so the 'LM' selection cannot tie.
    #
    # This is the test that would catch taking .real when mapping a
    # shift-invert result back: the imaginary parts here are O(1), not noise.
    nblk = 10
    k = 4

    @pytest.mark.parametrize('which', ['LI', 'SI'])
    @testing.for_dtypes('fdFD')
    def test_imaginary_part_selection(self, which, dtype):
        # 'LI'/'SI' have no eigsh analogue: a Hermitian spectrum is real, so
        # every eigenvalue ties at an imaginary part of zero and the
        # selection is arbitrary (the docstring says so). Here the spectrum
        # is genuinely complex and the imaginary parts are distinct, so the
        # selection is well defined and has an exact oracle.
        #
        # The selected set lies entirely in one half plane, which is the
        # strongest form of this check: it is not closed under conjugation,
        # so a solver that symmetrized, or took .real anywhere, cannot
        # produce it.
        a, spec = _rotation_blocks(self.nblk, dtype, cupy)
        v0 = testing.shaped_random((a.shape[0],), cupy, a.dtype, seed=3)
        w, x = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=self.k, which=which, v0=v0)
        order = (numpy.argsort(-spec.imag) if which == 'LI'
                 else numpy.argsort(spec.imag))
        want = spec[order][:self.k]
        got = cupy.asnumpy(w).astype('complex128')

        sign = 1.0 if which == 'LI' else -1.0
        assert bool((numpy.sign(got.imag) == sign).all())
        tol = {'f': 2e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        scale = float(numpy.abs(want).max())
        testing.assert_allclose(numpy.sort(got.real), numpy.sort(want.real),
                                rtol=tol, atol=tol * scale)
        testing.assert_allclose(numpy.sort(got.imag), numpy.sort(want.imag),
                                rtol=tol, atol=tol * scale)
        # In double: at float32 the residual evaluation itself carries
        # eps * ||A|| * ||x||, the same order as the residual being
        # measured, so the bar would partly be measuring its own arithmetic.
        ad = a.astype('complex128')
        xd = x.astype('complex128')
        wd = w.astype('complex128')
        r = cupy.linalg.norm(ad @ xd - xd * wd[None, :], axis=0)
        res_tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        assert bool((r <= res_tol * float(cupy.linalg.norm(a))).all())

    @testing.for_dtypes('fdFD')
    @pytest.mark.parametrize('sigma', [None, 6.9 + 5.8j])
    def test_conjugate_pairs(self, dtype, sigma):
        a, spec = _rotation_blocks(self.nblk, dtype, cupy)
        v0 = testing.shaped_random((a.shape[0],), cupy, a.dtype, seed=3)
        w, x = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=self.k, which='LM', sigma=sigma, v0=v0)
        assert not bool(cupy.isnan(w).any())

        if sigma is None:
            want = spec[numpy.argsort(-numpy.abs(spec))][:self.k]
        else:
            # 'LM' on the transformed values is the k nearest sigma. This
            # sigma is off the real axis and its k nearest are NOT closed
            # under conjugation, so a map-back that took .real, or that
            # assumed pairs, cannot pass.
            want = spec[numpy.argsort(numpy.abs(spec - sigma))][:self.k]
        got = cupy.asnumpy(w).astype('complex128')

        # Real and imaginary parts are compared as sorted sets, not
        # index-aligned. A conjugate pair has equal real parts only up to
        # roundoff here (the iteration runs in complex arithmetic and does
        # not return exact conjugates), so a lexicographic sort can order a
        # pair either way and an aligned diff would report 2*|imag|.
        tol = {'f': 2e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        scale = float(numpy.abs(want).max())
        testing.assert_allclose(numpy.sort(got.real), numpy.sort(want.real),
                                rtol=tol, atol=tol * scale)
        testing.assert_allclose(numpy.sort(got.imag), numpy.sort(want.imag),
                                rtol=tol, atol=tol * scale)
        # Not noise: the whole point of carrying complex arithmetic.
        assert numpy.abs(got.imag).min() > 0.5

        r = cupy.linalg.norm(a @ x - x * w[None, :], axis=0)
        res_tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        assert bool((r <= res_tol * float(cupy.linalg.norm(a))).all())


@testing.with_requires('scipy')
class TestEigsRestart:
    nblk = 10
    k = 4

    # The thick restart is what this solver is, and nothing above exercises
    # it on a complex spectrum: with the default
    # ncv = min(n, max(2*k + 1, 20)) this matrix is n = 20, so the first
    # Krylov cycle already spans the whole space and the restart never runs.
    # Measured across the suite: TestEigs restarts a median of 24 times per
    # case and the Grcar class 72, but the complex-spectrum, degenerate,
    # small-ncv and defective classes ran at ZERO restarts in every case.
    # So this class forces the restart with an explicit ncv and keeps the
    # analytic oracle, which is the only way to ask whether a conjugate pair
    # survives being carried across a restart boundary.
    #
    # An explicit ncv below the 2*k + 1 floor is raised to it, which on this
    # matrix still gives 13 restarts for 'LM', 15 for 'LI' and 281 for 'SR',
    # so the floor does not defeat the forcing.
    #
    # The relation a restart has to preserve is A W = W H_r + f b^T, derived
    # in _restart. Reading W, H_r and the coupling row back out after each
    # restart, ||A W - W H_r - f b^T||_F / ||A W||_F stays at 5.9e-16 to
    # 1.2e-15 in complex128 and 2.4e-07 to 5.9e-07 in complex64, over six
    # matrix families and three consecutive restarts, the same on an A100 and
    # an H200. The basis is complex even for real input, since a real
    # nonsymmetric matrix has complex eigenvectors, and measuring that
    # relation in the input dtype instead truncates the imaginary part of the
    # Ritz rotation and reports O(1) on every family with a complex spectrum.
    # test_restart_relation_holds asserts that relation directly; the cases
    # after it check the analytic oracle and the true residual
    # ||A x - w x|| instead.

    @pytest.mark.thread_unsafe
    @pytest.mark.parametrize('with_scipy', [True, False])
    def test_rank_truncation_spans_the_retained_columns(self, with_scipy,
                                                        monkeypatch):
        # The rank test has one job: return a basis for the span of the
        # retained Ritz coefficients. Plain QR with a mask over diag(R) does
        # not. On these columns, e1, e1 + delta*e2 and (e2 + e3)/sqrt(2), the
        # second is dependent to within delta, and masking it out drops the
        # Q column that happens to point along e2, which the independent
        # third column needs. The retained basis then misses that direction
        # entirely and the restart relation breaks.
        #
        # This is the case the truncation is insurance against, driven
        # directly: it has never fired on any matrix measured here, so no
        # end-to-end case reaches it.
        mod = sys.modules[cupyx.scipy.sparse.linalg.eigs.__module__]
        if not with_scipy:
            monkeypatch.setattr(mod, '_scipy_available', False)
        r2 = 1.0 / numpy.sqrt(2.0)
        skeep = numpy.array([[1.0, 1.0, 0.0],
                             [0.0, 1e-18, r2],
                             [0.0, 0.0, r2]], dtype=numpy.complex128)
        q = mod._orth_retained(skeep)
        assert q.shape[0] == 3 and 1 <= q.shape[1] <= 3
        testing.assert_allclose(q.conj().T @ q,
                                numpy.eye(q.shape[1], dtype=q.dtype),
                                rtol=1e-12, atol=1e-12)
        resid = float(numpy.linalg.norm(q @ (q.conj().T @ skeep) - skeep))
        assert resid <= 1e-8 * float(numpy.linalg.norm(skeep)), (
            q.shape, resid)

    @testing.for_dtypes('fdFD')
    def test_restart_relation_holds(self, dtype):
        # A W = W H_r + f b^T, read straight off the internals over three
        # consecutive restarts. Driving _arnoldi and _restart by hand is the
        # only way to see W, H_r and b: eigs returns none of them, and the
        # end-to-end cases above can only observe the relation through
        # whether the eigenvalues come out right, which a wrong conjugation
        # in b can survive whenever the kept coefficients are nearly real.
        #
        # _rotation_blocks has a genuinely complex spectrum, so the kept Ritz
        # coefficients are complex and e_m^T Q is too. The relation is
        # measured in the complex WORK dtype: measuring it in the input dtype
        # truncates the imaginary part of the rotation and reports O(1) on
        # every family with a complex spectrum.
        mod = sys.modules[cupyx.scipy.sparse.linalg.eigs.__module__]
        a, _ = _rotation_blocks(self.nblk, dtype, cupy)
        asp = sparse.csr_matrix(a)
        n = a.shape[0]
        work = mod._work_dtype(a.dtype)
        ncv = 10

        V = cupy.zeros((ncv + 1, n), dtype=work)
        H = cupy.zeros((ncv + 1, ncv), dtype=work)
        v0 = testing.shaped_random((n,), cupy, a.dtype, seed=3).astype(work)
        V[0] = v0 / float(cupy.linalg.norm(v0))
        stats = {'matvecs': 0, 'restarts': 0, 'breakdowns': 0, 'iters': 0}
        rng = mod._resolve_rng(11)
        eps = float(numpy.finfo(cupy.zeros(1, work).real.dtype).eps)
        break_eps = eps * max(float(numpy.sqrt(n)), 1.0)

        def matvec(v):
            return asp @ v

        r = 0
        worst = 0.0
        for _ in range(3):
            mod._arnoldi(matvec, V, H, r, ncv, work, stats, break_eps, rng)
            f_norm = float(abs(cupy.asnumpy(H[ncv, ncv - 1])))
            Hs = cupy.asnumpy(H[:ncv, :ncv])
            w_all, S = numpy.linalg.eig(Hs)
            res_all = f_norm * numpy.abs(S[ncv - 1, :])
            order = mod._metric(w_all, 'LM')
            f = V[ncv].copy()
            r = mod._restart(H, V, ncv, self.k, mod._DEFAULT_EXTRA, f_norm,
                             work, Hs, S, res_all, order)
            # W holds the rotated basis in rows, so the math W is V[:r].T.
            # H[r, :r] already carries ||f|| b^T and f = ||f|| V[ncv], so the
            # coupling term is V[ncv] outer H[r, :r].
            w_mat = V[:r].T
            lhs = asp @ w_mat
            rhs = w_mat @ H[:r, :r] + f[:, None] * H[r, :r][None, :]
            rel = (float(cupy.linalg.norm(lhs - rhs))
                   / max(float(cupy.linalg.norm(lhs)), 1e-300))
            worst = max(worst, rel)
            V[r] = V[ncv]
        assert stats['restarts'] == 0        # driven by hand, not by the core
        bar = {'f': 1e-5, 'd': 1e-13}[numpy.dtype(dtype).char.lower()]
        assert worst <= bar, (worst, bar)

    @pytest.mark.parametrize('which', ['LM', 'LI'])
    @testing.for_dtypes('fdFD')
    def test_pairs_survive_restarts(self, which, dtype):
        a, spec = _rotation_blocks(self.nblk, dtype, cupy)
        v0 = testing.shaped_random((a.shape[0],), cupy, a.dtype, seed=3)
        w, x = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=self.k, which=which, ncv=2 * self.k,
            v0=v0, maxiter=20000)
        assert not bool(cupy.isnan(w).any())
        order = (numpy.argsort(-numpy.abs(spec)) if which == 'LM'
                 else numpy.argsort(-spec.imag))
        want = spec[order][:self.k]
        got = cupy.asnumpy(w).astype('complex128')
        tol = {'f': 2e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        scale = float(numpy.abs(want).max())
        testing.assert_allclose(numpy.sort(got.real), numpy.sort(want.real),
                                rtol=tol, atol=tol * scale)
        testing.assert_allclose(numpy.sort(got.imag), numpy.sort(want.imag),
                                rtol=tol, atol=tol * scale)
        r = cupy.linalg.norm(a @ x - x * w[None, :], axis=0)
        res_tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        assert bool((r <= res_tol * float(cupy.linalg.norm(a))).all())

    @pytest.mark.parametrize('which', ['LI', 'SI'])
    @testing.for_dtypes('fdFD')
    def test_imaginary_selection_at_minimal_ncv(self, which, dtype):
        # Regression for a selection bug found by forcing the restart. At
        # ncv = k + 2 the thick restart dropped a target from the basis and
        # converged on a genuine but non-extremal eigenpair: three of four
        # returned pairs were the true largest-imaginary ones and the fourth
        # was 0.955+0.296j, the SMALLEST positive imaginary part, in place of
        # 5.777+3.952j. All four were eigenpairs of A to 1e-13 with residuals
        # ~2e-13, so the residual test could not see it.
        #
        # That failure no longer reproduces. Its cause was retention, not
        # ncv: _DEFAULT_EXTRA was 16, which saturates the restart's nkeep to
        # ncv - 1 and leaves one new Arnoldi direction per sweep. With
        # retention at 0 this matrix is correct at every ncv from k + 2 up
        # (1.6e-14 at ncv = 6, 7, 8 and 9). The test is kept because the
        # thin-ncv path is still the one that produced a silent wrong answer
        # once, and because eigs floors an explicit ncv at ARPACK's 2 * k + 1
        # regardless, which this asserts is applied.
        #
        # There is no scipy compatibility to preserve here: ARPACK's real
        # nonsymmetric mode cannot split a conjugate pair, so on real input
        # its 'LI' returns a conjugate-closed set at every ncv, including
        # ncv = n. Checked on this matrix -- scipy returns imaginary parts
        # [-6.82, -5.80, +5.80, +6.82] instead of the true
        # [+3.95, +4.84, +5.80, +6.82], and gets it right only when the same
        # matrix is cast to complex first. That is why 'LI'/'SI' are absent
        # from the scipy-parity grid and tested against the analytic oracle.
        a, spec = _rotation_blocks(self.nblk, dtype, cupy)
        v0 = testing.shaped_random((a.shape[0],), cupy, a.dtype, seed=3)
        w = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=self.k, which=which, ncv=self.k + 2,
            v0=v0, maxiter=20000, return_eigenvectors=False)
        order = (numpy.argsort(-spec.imag) if which == 'LI'
                 else numpy.argsort(spec.imag))
        want = spec[order][:self.k]
        got = cupy.asnumpy(w).astype('complex128')
        tol = {'f': 2e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        scale = float(numpy.abs(want).max())
        testing.assert_allclose(numpy.sort(got.imag), numpy.sort(want.imag),
                                rtol=tol, atol=tol * scale)


@testing.with_requires('scipy')
class TestEigsSemisimple:
    # A semisimple (diagonalizable) eigenvalue of multiplicity 2, as opposed
    # to the Jordan block above. In exact arithmetic a single-vector Krylov
    # space holds one direction per DISTINCT eigenvalue: every Krylov vector
    # keeps the start vector's ratio inside the degenerate eigenspace, so an
    # unblocked Arnoldi should not resolve both copies from one start vector.
    #
    # It does anyway, and this test pins that it does. Measured over k in
    # (2, 3) x {diagonal, dense orthogonal similarity} x four dtypes: 0
    # breakdowns, 0 to 1 restarts, and in every case two Ritz values at
    # lambda whose eigenvectors are independent (smallest-to-largest
    # singular value ratio 0.62 to 0.98, numerical rank 2) and are genuine,
    # with residuals 3.5e-15 and 2.7e-14 and no component outside the true
    # eigenspace.
    #
    # The mechanism is roundoff, not the reseed: an earlier version of this
    # comment credited the breakdown reseed for supplying the second
    # direction, which is wrong, since there are no breakdowns here.
    # Roundoff breaks the exact ratio, and because the whole eigenspace
    # shares one eigenvalue, whatever the method converges to inside it is
    # a true eigenvector. So this is an observed property of this solver on
    # these matrices and not a guarantee; a blocked method would be the way
    # to guarantee it.
    #
    # This pins behavior, not parity: scipy's own answer here is
    # start-vector dependent, so "matches ARPACK" is the wrong bar.
    n = 20
    lam = 5.0

    @pytest.mark.parametrize('rotate', [False, True])
    @pytest.mark.parametrize('k', [2, 3])
    @testing.for_dtypes('fdFD')
    def test_double_eigenvalue(self, k, rotate, dtype):
        d = numpy.concatenate([[self.lam, self.lam],
                               numpy.arange(10.0, 10.0 + self.n - 2)])
        if rotate:
            q, _ = numpy.linalg.qr(
                numpy.random.default_rng(5).standard_normal(
                    (self.n, self.n)))
            a = cupy.asarray(((q * d) @ q.T).astype(numpy.dtype(dtype)))
        else:
            a = sparse.diags(
                cupy.asarray(d).astype(dtype)).tocsr()
        w = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a) if rotate else a, k=k, which='SM', rng=0,
            return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        tol = {'f': 1e-4, 'd': 1e-9}[numpy.dtype(dtype).char.lower()]
        want = numpy.sort(d[numpy.argsort(numpy.abs(d))][:k])
        testing.assert_allclose(cupy.asnumpy(cupy.sort(w.real)), want,
                                rtol=tol, atol=tol)
        # Both copies, not one copy twice-counted or one copy plus a filler.
        assert int((numpy.abs(cupy.asnumpy(w.real) - self.lam)
                   < tol).sum()) == 2

    @testing.for_dtypes('fdFD')
    def test_reproducible_across_runs(self, dtype):
        # The second copy is found by the breakdown reseed, so the answer
        # depends on the reseed direction. Pin that a fixed v0 gives a
        # bit-identical result, otherwise the multiplicity test above is
        # silently sampling and could pass or fail by draw.
        d = numpy.concatenate([[self.lam, self.lam],
                               numpy.arange(10.0, 10.0 + self.n - 2)])
        a = sparse.diags(cupy.asarray(d).astype(dtype)).tocsr()
        v0 = testing.shaped_random((self.n,), cupy, dtype, seed=11)
        runs = [cupyx.scipy.sparse.linalg.eigs(
            a, k=2, which='SM', v0=v0, return_eigenvectors=False)
            for _ in range(3)]
        for later in runs[1:]:
            testing.assert_array_equal(runs[0], later)


@testing.with_requires('scipy')
class TestEigsNonNormal:
    # A Grcar matrix: unit diagonal, three unit superdiagonals, -1 on the
    # subdiagonal. The standard pseudospectra stress case, and the one class
    # of input a Hermitian solver never sees -- its eigenvector basis is
    # nearly singular (measured cond(V) = 2.8e+06 at n = 40, 5.1e+17 at
    # n = 100), so the eigenvalues themselves are barely determined.
    #
    # Deliberately NOT a parity test. Over this class's own grid of four
    # dtypes x ('LM', 'LR', 'SR', 'LI'), scipy's ARPACK fails to
    # converge on
    # this matrix in 4 of the 16 combinations, and where both converge the
    # eigenvalues differ by 1.6e-02 to 4.9e+00 -- total disagreement on a
    # matrix whose norm is of order 5, which is the conditioning and not a
    # defect in either solver. (An earlier version of this comment said 10
    # of 16 and "~1e-2"; neither reproduces, and scipy's convergence cannot
    # depend on this code, so the first was simply wrong and the second
    # quoted the low end of the range as if it were the range.)
    #
    # So the oracle here is the
    # residual, which stays meaningful however ill-conditioned the
    # eigenvalues are, plus containment in a norm bound. 'LR' is the loose
    # one, as expected: the pseudospectrum is widest at the right edge.
    n = 40
    bands = 3

    def _grcar(self, dtype, xp):
        a = numpy.zeros((self.n, self.n), dtype=numpy.dtype(dtype))
        numpy.fill_diagonal(a, 1.0)
        for j in range(1, self.bands + 1):
            numpy.fill_diagonal(a[:, j:], 1.0)
        numpy.fill_diagonal(a[1:, :], -1.0)
        return xp.asarray(a)

    @pytest.mark.filterwarnings('ignore::RuntimeWarning')
    @pytest.mark.parametrize('which', ['LM', 'LR', 'SR', 'LI'])
    @testing.for_dtypes('fdFD')
    def test_residual_and_bound(self, which, dtype):
        a = self._grcar(dtype, cupy)
        v0 = testing.shaped_random((self.n,), cupy, a.dtype, seed=2)
        w, x = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=4, which=which, v0=v0, maxiter=5000)
        assert not bool(cupy.isnan(w).any())
        assert bool(cupy.isfinite(w).all())
        # No ghost Ritz value: every eigenvalue lies inside the 1-norm bound.
        assert float(cupy.abs(w).max()) <= float(
            cupy.linalg.norm(a, 1)) * (1 + 1e-6)
        r = cupy.linalg.norm(a @ x - x * w[None, :], axis=0)
        res_tol = {'f': 2e-3, 'd': 1e-5}[numpy.dtype(dtype).char.lower()]
        assert bool((r <= res_tol * float(cupy.linalg.norm(a))).all())


@testing.with_requires('scipy')
class TestEigsDefective:
    # A genuinely defective eigenvalue: a 2x2 Jordan block at lambda = 2 with
    # only one eigenvector, so no eigenbasis exists and the Hermitian case
    # has nothing to say about it. The solver must return the eigenvalue
    # twice and not diverge or NaN.
    #
    # The tolerance is not arbitrary. A defective eigenvalue of multiplicity
    # m splits under a perturbation of size epsilon by epsilon**(1/m), so a
    # 2x2 block cannot be resolved better than sqrt(eps) no matter what the
    # solver does: measured 8.9e-16 .. 4.6e-08 over five start vectors in
    # double against sqrt(eps) = 1.5e-08, and 1.2e-07 .. 5.9e-05 in single
    # against 3.5e-04. The spread is the point, not the best case: a start
    # vector can land close to the invariant subspace and do far better
    # than the bound, so the bound is what the tolerance must respect.
    # A 3x3 block would be eps**(1/3), ~1e-05, which is why
    # the block here is 2x2: large enough to be defective, small enough that
    # the bound still says something.
    n = 20
    m = 2
    lam = 2.0

    def _build(self, dtype, xp):
        a = numpy.diag(numpy.arange(10.0, 10.0 + self.n)).astype(
            numpy.dtype(dtype))
        a[:self.m, :self.m] = (
            self.lam * numpy.eye(self.m, dtype=numpy.dtype(dtype))
            + numpy.diag(numpy.ones(self.m - 1, dtype=numpy.dtype(dtype)), 1))
        return xp.asarray(a)

    @testing.for_dtypes('fdFD')
    def test_jordan_block(self, dtype):
        a = self._build(dtype, cupy)
        w = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=self.m, which='SM', rng=0,
            return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        eps = float(numpy.finfo(
            numpy.dtype(numpy.dtype(dtype).char.lower())).eps)
        assert bool((cupy.abs(w - self.lam)
                     <= 20 * numpy.sqrt(eps)).all())


@testing.with_requires('scipy')
class TestEigsReturnsDeviceArrays:
    # The guard for the bug that broke 182 of 200 tests on the first GPU run.
    # The projected eigenproblem is solved host-side with numpy.linalg.eig, so
    # `w` is born a numpy array; it was returned that way while `x` came back
    # from the device. Every cupy.isnan(w), cupy.sort(w) or w[None, :] against
    # a device `x` then raised TypeError.
    #
    # Nothing about that is visible from the host path, where both arrays are
    # numpy and every assertion passes, so the host suite stayed green through
    # it. This class asserts the invariant directly, on every return path, and
    # is the only test here that would have caught it before a GPU ran.
    n = 30

    def _cases(self, a, opinv):
        return {
            'plain': dict(k=3),
            'which_LR': dict(k=3, which='LR'),
            'which_LI': dict(k=3, which='LI'),
            'SM': dict(k=3, which='SM'),
            'sigma': dict(k=3, sigma=10.4),
            'sigma_complex': dict(k=3, sigma=10.4 + 0.5j),
            'opinv': dict(k=3, sigma=10.4, OPinv=opinv),
            'explicit_ncv': dict(k=3, ncv=8),
            'v0': dict(k=3, v0=a.diagonal() + 1),
        }

    @pytest.mark.filterwarnings('ignore::RuntimeWarning')
    @testing.for_dtypes('fdFD')
    def test_every_return_path_is_a_device_array(self, dtype):
        dense = _gapped_matrix(self.n, 0.33, dtype, cupy)
        a = sparse.csr_matrix(dense)
        shifted = dense - 10.4 * cupy.eye(self.n, dtype=dtype)
        opinv = sparse.linalg.aslinearoperator(cupy.linalg.inv(shifted))

        for name, kw in self._cases(dense, opinv).items():
            w, x = cupyx.scipy.sparse.linalg.eigs(a, **kw)
            assert isinstance(w, cupy.ndarray), (name, 'w', type(w))
            assert isinstance(x, cupy.ndarray), (name, 'x', type(x))
            assert type(w) is type(x), (name, type(w), type(x))

            w_only = cupyx.scipy.sparse.linalg.eigs(
                a, return_eigenvectors=False, **kw)
            assert isinstance(w_only, cupy.ndarray), (name, type(w_only))
            # Not a 1-tuple, which scipy would never return.
            assert w_only.shape == (kw['k'],), (name, w_only.shape)

            # And the ops the bug actually broke, so a regression surfaces
            # here, not in whichever test happens to touch w first.
            assert not bool(cupy.isnan(w).any()), name
            cupy.sort(w)
            x * w[None, :]

    @testing.for_dtypes('fdFD')
    def test_result_dtype_matches_eigsh_promotion(self, dtype):
        # float32/complex64 in, complex64 out; float64/complex128 in,
        # complex128 out. Same promotion eigsh uses, and the reason a
        # single-precision input must not silently cost double-precision
        # work on the device.
        a = sparse.csr_matrix(_gapped_matrix(self.n, 0.33, dtype, cupy))
        w, x = cupyx.scipy.sparse.linalg.eigs(a, k=3)
        want = (numpy.complex64 if numpy.dtype(dtype).char in 'fF'
                else numpy.complex128)
        assert w.dtype == want, (w.dtype, want)
        assert x.dtype == want, (x.dtype, want)


@testing.with_requires('scipy')
class TestEigsBreakdownScale:
    # The breakdown threshold is relative to ||A v_j|| for the CURRENT column
    # j, taken as hypot(||h_j||, beta) and carrying no state between columns.
    # Scaling A cannot test whether that scale is the right one: it
    # multiplies beta and the scale by the same factor, so the ratio is
    # invariant and the sweep in test_low_rank_is_scale_invariant only proves
    # the threshold is relative and not absolute. The dimension that
    # discriminates is how far ||A v_j|| sits below the true ||A|| when the
    # first Krylov direction misses the dominant invariant subspace.
    #
    # Both cases below are built so ||A v_0|| << ||A||: case B by nine
    # orders. They pass because the scale is per-column and local: the
    # roundoff in beta at step j comes from orthogonalizing A v_j and not
    # from ||A|| globally, so no decision point needs a global estimate.
    #
    # An earlier version accumulated a running maximum of previous column
    # norms instead. That fires a spurious reseed in single precision and not
    # in double, and it is what these cases are built to keep out.
    #
    # The CONSTANT in front of eps is a separate question from the scale, and
    # this matrix does constrain it from below: in single precision one
    # column's roundoff lands between 5.5 and 30 eps, so a threshold of
    # sqrt(n) * eps = 5.5 eps misses a genuine breakdown here and the count
    # splits 14 against 15. The upper constraint comes from the other
    # direction and from
    # TestEigsThresholdScale.test_a_legitimate_small_beta_survives_at_large_n,
    # at n = 2**20. The shipped threshold, n * eps capped at 1024 * eps,
    # is what satisfies both.
    n = 30

    def _check(self, a, v0, dtype):
        want = numpy.sort(numpy.abs(numpy.linalg.eigvals(
            cupy.asnumpy(a).astype('complex128'))))[::-1][:3]
        w = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=3, which='LM', v0=v0, maxiter=20000,
            return_eigenvectors=False)
        assert bool(cupy.isfinite(w).all())
        # The ghost signature: a Ritz value above ||A||.
        assert float(cupy.abs(w).max()) <= float(
            cupy.linalg.norm(a)) * (1 + 1e-5)
        tol = {'f': 1e-5, 'd': 1e-10}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(
            numpy.sort(cupy.asnumpy(cupy.abs(w)))[::-1], want,
            rtol=tol, atol=tol * float(want[0]))

    def _dominant(self, dtype):
        rs = numpy.random.RandomState(0)
        a = numpy.zeros((self.n, self.n), dtype=numpy.dtype(dtype))
        a[0, 0] = 1e6
        b = rs.rand(self.n - 1, 3).astype(numpy.dtype(dtype))
        c = rs.rand(3, self.n - 1).astype(numpy.dtype(dtype))
        a[1:, 1:] = b @ c
        a[0, 1:] = rs.rand(self.n - 1).astype(numpy.dtype(dtype))
        v0 = numpy.zeros(self.n, dtype=numpy.dtype(dtype))
        v0[1:] = rs.rand(self.n - 1).astype(numpy.dtype(dtype))
        v0[0] = 1e-12
        return a, v0

    def _spread(self, dtype):
        rs = numpy.random.RandomState(1)
        scales = numpy.logspace(-3, 6, self.n).astype(numpy.dtype(dtype))
        b = rs.rand(self.n, 4).astype(numpy.dtype(dtype))
        c = rs.rand(4, self.n).astype(numpy.dtype(dtype))
        a = ((b @ c) * scales[None, :]).astype(numpy.dtype(dtype))
        v0 = numpy.zeros(self.n, dtype=numpy.dtype(dtype))
        v0[0] = 1.0
        return a, v0

    @testing.for_dtypes('fdFD')
    def test_dominant_subspace_missed_by_v0(self, dtype):
        # A[0,0] = 1e6 dominates, the tail is rank 3 so the Krylov space
        # exhausts in a few steps, and v0 is orthogonal to e_0 up to 1e-12.
        # Measured: ||A v_0|| = 6.4e+01 against ||A||_F = 1.0e+06.
        a, v0 = self._dominant(dtype)
        self._check(cupy.asarray(a), cupy.asarray(v0), dtype)

    @staticmethod
    def _counted(monkeypatch):
        """Capture the solver's own stats for one call.

        ``eigs`` exposes no statistics, so the count is read by wrapping the
        private core, which is how the shipped ``eigsh`` tests reach restart
        and Lanczos state (``_eigen._kernel_three_term``,
        ``_lanczos_checked``).
        """
        # Patch the module that defines eigs, so the name it resolves at
        # call time is the patched one.
        mod = sys.modules[cupyx.scipy.sparse.linalg.eigs.__module__]
        seen = {}
        inner = mod._eigs_core

        def wrapper(*args, **kwargs):
            w, x, stats = inner(*args, **kwargs)
            seen.update(stats)
            return w, x, stats

        monkeypatch.setattr(mod, '_eigs_core', wrapper)
        return seen

    # thread_unsafe: _counted replaces a module-level name, so a threaded
    # run could see another test's wrapper and count its sweeps. Same reason
    # TestEigshRestartVectorOrtho carries the marker.
    @pytest.mark.thread_unsafe
    @pytest.mark.parametrize('case', ['dominant', 'spread'])
    def test_breakdown_count_is_precision_independent(self, case,
                                                      monkeypatch):
        # The discriminator for the dual of the ghost bug. A threshold scaled
        # by a running max over previous columns gives a step whose own
        # ||A v_j|| is small a threshold set by the largest column, so a
        # legitimate small beta is declared a breakdown and the subspace is
        # reseeded away -- a lost direction from an invented breakdown,
        # and not a ghost from a missed one.
        #
        # Correctness alone does not expose it: a reseed can still reach the
        # right answer by another route. The genuine breakdown count is a
        # property of the matrix and v0, so it must not depend on precision.
        # Measured with the running max, 'dominant' gave 17 in single
        # against 16 in double; with the current column it is 15 in both.
        # The accuracy cost was real too -- that case's 'LI' error went from
        # 7.99e-01 to 2.64e-07 in single once the spurious reseed stopped.
        #
        # The count is asserted directly and not through a cross-
        # precision accuracy proxy, because a proxy passes clean when a
        # spurious reseed fires in BOTH precisions, which is the case this
        # matrix happens not to be.
        #
        # rng is pinned because a breakdown reseeds from it. The count is a
        # property of the matrix, v0 and the generator, so the two
        # precisions have to be handed the same one or they diverge at the
        # first breakdown for a reason that has nothing to do with the
        # threshold under test. _reseed_direction draws in float64 whatever
        # the solve's precision is, which is what makes one seed enough.
        build = (self._dominant if case == 'dominant' else self._spread)
        counts = {}
        for dtype in ('f', 'd'):
            seen = self._counted(monkeypatch)
            a, v0 = build(dtype)
            cupyx.scipy.sparse.linalg.eigs(
                sparse.csr_matrix(cupy.asarray(a)), k=3, which='LM',
                v0=cupy.asarray(v0), maxiter=20000, rng=11,
                return_eigenvectors=False)
            counts[dtype] = seen['breakdowns']
        assert counts['f'] == counts['d'], counts

    @testing.for_dtypes('fd')
    def test_imaginary_selection_under_a_tie(self, dtype):
        # The 'spread' matrix is rank 4, so its spectrum is 26 zeros plus
        # -8.329e+04, +2.028e+06 and one conjugate pair at
        # +1.781e+04 +- 4.103e+04j. Asking for k = 3 by largest imaginary
        # part therefore has one determined answer, +4.103e+04j, and two
        # slots drawn from the 28 eigenvalues tied at an imaginary part of
        # zero.
        #
        # Both halves are asserted, because the determined half is a real
        # contract: the k sorted imaginary parts must match the dense
        # answer's to the precision of the dtype. Measured 2.1e-01 in
        # single, which on a scale of 4.103e+04 is a relative 5.2e-06, and
        # 4.5e-10 in double. WHICH of the 28 tied values fills the other
        # two slots is not specified and is not asserted.
        a, v0 = self._spread(dtype)
        anorm = float(numpy.linalg.norm(a))
        spec = numpy.linalg.eigvals(a.astype('complex128'))
        w = cupy.asnumpy(cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(cupy.asarray(a)), k=3, which='LI',
            v0=cupy.asarray(v0), maxiter=20000, return_eigenvectors=False))
        tol = {'f': 1e-4, 'd': 1e-9}[numpy.dtype(dtype).char]
        # Every value returned is a genuine eigenvalue of A.
        for value in w:
            assert numpy.abs(spec - value).min() <= tol * max(anorm, 1.0)
        # And the imaginary parts are the k largest, ties included.
        want = numpy.sort(spec.imag)[::-1][:3]
        scale = max(float(numpy.abs(spec.imag).max()), 1.0)
        numpy.testing.assert_allclose(
            numpy.sort(w.imag)[::-1], want, rtol=tol, atol=tol * scale)

    @testing.for_dtypes('fdFD')
    def test_column_norm_spread_with_v0_in_the_small_part(self, dtype):
        # Column norms spanning 1e-3 to 1e+6 with v0 = e_0, so the first
        # Krylov direction lands in the smallest column. Measured:
        # ||A v_0|| = 2.8e-03 against ||A||_F = 6.3e+06, a nine-order gap.
        # The threshold at each step uses that step's own ||A v_j||, so the
        # gap to ||A|| never enters it.
        a, v0 = self._spread(dtype)
        self._check(cupy.asarray(a), cupy.asarray(v0), dtype)


@testing.with_requires('scipy')
class TestEigsAutoShiftScale:
    """The automatic 'SM' shift is scaled by the largest entry of A.

    So it has to be the largest entry of A, and not the largest number the
    storage format happens to be holding. DIA keeps a rectangle of
    diagonals whose corners fall outside the matrix, and a value sitting in
    one of those corners is not in A at all.
    """

    @testing.for_dtypes('fd')
    def test_dia_padding_does_not_move_the_shift(self, dtype):
        # The entries are diag(0, -1, 2, 3). The 1e+20 occupies the unused
        # slot of diagonal +1, which addresses row -1, and never appears.
        data = cupy.asarray([[0.0, -1.0, 2.0, 3.0],
                             [1e20, 0.0, 0.0, 0.0]], dtype=dtype)
        a = sparse.dia_matrix((data, cupy.asarray([0, 1])), shape=(4, 4))
        testing.assert_allclose(
            a.toarray(),
            cupy.diag(cupy.asarray([0.0, -1.0, 2.0, 3.0], dtype=dtype)),
            rtol=0, atol=0)
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=1, which='SM', return_eigenvectors=False)
        got = abs(complex(cupy.asnumpy(w)[0]))
        # A is singular, so the origin is refused and the shift taken is
        # eps * scale. Scaled by max|.data| that is 1.2e+13 in float32 and
        # 2.2e+04 in float64, and either puts -1 nearer the shift than the
        # zero, so k=1 returns -1. Scaled by the real entries it is 3 * eps
        # and the zero is what comes back.
        assert got < 1e-6, got


@testing.with_requires('scipy')
class TestEigsDefectiveShift:
    """The automatic 'SM' shift on a maximally defective matrix.

    The nilpotent Jordan block is singular, so the shift at the origin is
    refused and the ladder moves on. Its resolvent grows like
    1 / |sigma| ** n, which is what makes the next rung unusable in float32:
    eps * scale = 1.19e-07 factorizes on nonzero pivots and applies at
    3.5e+41, past the complex64 range, so every Arnoldi vector after the
    first used to come back inf and the eigenvalues nan. float64 reaches
    8.3e+93 at that rung, inside complex128, and keeps it.
    """

    n = 6

    @pytest.mark.parametrize('fmt', ['dense', 'sparse'])
    @testing.for_dtypes('fd')
    def test_a_defective_shift_is_rejected_before_it_overflows(
            self, dtype, fmt):
        a = cupy.diag(cupy.ones((self.n - 1,), dtype=dtype), 1)
        if fmt == 'sparse':
            a = sparse.csr_matrix(a)
        # v0 = ones is Copilot's case: it has a component on every one of
        # the Jordan chain's vectors, so nothing cancels the growth.
        v0 = cupy.ones((self.n,), dtype=dtype)
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=1, which='SM', v0=v0, return_eigenvectors=False)
        got = cupy.asnumpy(w)
        assert numpy.isfinite(got).all()
        # Every eigenvalue of a nilpotent matrix is zero, and what comes
        # back is the shift: -3.4527e-04 in float32, which is the sqrt(eps)
        # rung the probe left standing, and -2.2204e-16 in float64, which
        # is the eps rung. The Ritz value of the inverse lands well above
        # 1 / |sigma| in both, so the 1 / w term contributes nothing and the
        # answer is sigma to the last bit. The bound below is set from those
        # two, not from tol: the transformed problem is conditioned at
        # 1 / |sigma| ** n, and a defective eigenvalue of multiplicity n
        # perturbs as the n-th root regardless, which in float32 would
        # permit 0.069.
        assert abs(got[0]) < 1e-2


@testing.with_requires('scipy')
class TestEigsShiftInvertInvalid:
    n = 30

    def test_sigma_with_sm(self):
        a = cupy.diag(cupy.ones((self.n,), dtype='f'))
        with pytest.raises(ValueError):
            cupyx.scipy.sparse.linalg.eigs(a, k=3, which='SM', sigma=1.0)

    def test_linear_operator_without_opinv(self):
        # A matrix-free operator cannot be factorized; without OPinv this must
        # raise and not surface as an AttributeError from .astype.
        a = cupy.diag(cupy.ones((self.n,), dtype='f'))
        op = sparse.linalg.LinearOperator(
            (self.n, self.n), matvec=lambda x: a @ x, dtype=a.dtype)
        with pytest.raises(TypeError):
            cupyx.scipy.sparse.linalg.eigs(op, k=3, which='SM')
        with pytest.raises(TypeError):
            cupyx.scipy.sparse.linalg.eigs(op, k=3, sigma=0.5)

    def test_matrix_linear_operator_with_sigma(self):
        # A MatrixLinearOperator does carry its matrix, so shift-invert works
        # on it: this is the case the TypeError above must not swallow.
        a = sparse.csr_matrix(cupy.diag(cupy.arange(1, self.n + 1,
                                                    dtype='d')))
        op = sparse.linalg.aslinearoperator(a)
        w = cupyx.scipy.sparse.linalg.eigs(op, k=3, sigma=5.4,
                                           return_eigenvectors=False)
        testing.assert_allclose(cupy.sort(w.real), cupy.asarray([4., 5., 6.]),
                                rtol=1e-8, atol=1e-8)

    @pytest.mark.parametrize('kw', [{'M': 1}, {'Minv': 1}, {'OPpart': 'r'}])
    def test_unimplemented_scipy_arguments(self, kw):
        # Accepted in the signature so the API matches scipy, but refused
        # until someone implements them. OPpart does not apply at all: this
        # runs in complex arithmetic, so there is no real/imaginary split.
        a = cupy.diag(cupy.ones((self.n,), dtype='f'))
        with pytest.raises(NotImplementedError):
            cupyx.scipy.sparse.linalg.eigs(a, k=3, **kw)

    @pytest.mark.parametrize('which', ['LM', 'SM'])
    def test_bad_dtype_reports_before_the_shift(self, which):
        # Validation runs before the shift-invert dispatch, so an integer
        # matrix gets the same TypeError on every path, instead of dying
        # inside numpy.finfo while computing the automatic 'SM' shift.
        a = cupy.eye(self.n, dtype='i')
        with pytest.raises(TypeError):
            cupyx.scipy.sparse.linalg.eigs(a, k=3, which=which)

    def test_bad_which_reports_against_a(self):
        a = sparse.csr_matrix(cupy.eye(self.n, dtype='d'))
        with pytest.raises(ValueError):
            cupyx.scipy.sparse.linalg.eigs(a, k=3, which='XX', sigma=0.5)
        with pytest.raises(ValueError):
            # 'LA'/'SA' are eigsh's spelling and are not defined for a
            # nonsymmetric spectrum; they must not fall through to a metric.
            cupyx.scipy.sparse.linalg.eigs(a, k=3, which='LA')

    @pytest.mark.parametrize('k', [0, -1, 30, 31])
    def test_bad_k(self, k):
        a = sparse.csr_matrix(cupy.eye(self.n, dtype='d'))
        with pytest.raises(ValueError):
            cupyx.scipy.sparse.linalg.eigs(a, k=k)

    def test_non_square(self):
        a = sparse.csr_matrix(cupy.ones((4, 5), dtype='d'))
        with pytest.raises(ValueError):
            cupyx.scipy.sparse.linalg.eigs(a, k=2)

    def test_opinv_without_sigma(self):
        a = sparse.csr_matrix(cupy.eye(self.n, dtype='d'))
        op = sparse.linalg.aslinearoperator(a)
        with pytest.raises(ValueError):
            cupyx.scipy.sparse.linalg.eigs(a, k=3, OPinv=op)

    def test_v0_wrong_length(self):
        a = sparse.csr_matrix(cupy.eye(self.n, dtype='d'))
        with pytest.raises(ValueError):
            cupyx.scipy.sparse.linalg.eigs(
                a, k=3, v0=cupy.ones(self.n + 1, dtype='d'))

    @pytest.mark.parametrize('form', ['dense', 'sparse'])
    def test_singular_sm_survives_an_error_filter(self, form):
        # The docstring tells callers to turn RuntimeWarning into an error to
        # get scipy's refusal on nonconvergence. Under that setting the
        # zero-pivot warning lu_factor raises on the first, exact-origin
        # factorization used to abort the call before the automatic shift
        # could try another one, so dense singular 'SM' failed for a reason
        # that has nothing to do with convergence.
        d = cupy.arange(30, dtype='d')
        a = cupy.diag(d)
        a = sparse.csr_matrix(a) if form == 'sparse' else a
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            w = cupyx.scipy.sparse.linalg.eigs(
                a, k=2, which='SM', rng=7, maxiter=20000,
                return_eigenvectors=False)
        got = numpy.sort(numpy.abs(cupy.asnumpy(w)))
        # The zero comes back exactly. The pair next to it does not, and the
        # loose bound below is the tolerance this solve actually promises,
        # not a concession.
        #
        # A singular A maps its zero eigenvalue to 1 / sigma under the
        # shift, which for the automatic eps * scale shift is 1.6e+14 here.
        # The transformed spectrum then spans fourteen orders of magnitude,
        # the eps * ||A|| floor on the transformed problem is 3.4e-02, and
        # every transformed value except the one nearest the shift is free
        # to sit anywhere inside that floor. Measured on an A100: 1.011934,
        # identical for the dense and sparse paths to every digit. An
        # explicit sigma recovers 1.0 to 3e-11 at -1e-08 and to 1e-13 at
        # -1e-04, so the error is the distance from the origin and not the
        # solve. Asserting 1e-07 here, as this test first did, asserts
        # something the convergence criterion never offered.
        assert got[0] < 1e-12, got
        testing.assert_allclose(got[1], 1.0, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize('form', ['dense', 'sparse'])
    def test_sigma_at_an_eigenvalue_raises(self, form):
        # sigma on an eigenvalue makes A - sigma*I exactly singular, which is
        # documented to raise. The dense path needs its own check for it:
        # cupyx.scipy.linalg.lu_factor only WARNS and hands back the singular
        # factors, so without one the solve ran on into triangular solves
        # against a zero pivot.
        a = cupy.eye(self.n, dtype='d')
        a = sparse.csr_matrix(a) if form == 'sparse' else a
        with pytest.raises(RuntimeError, match='singular'):
            cupyx.scipy.sparse.linalg.eigs(a, k=3, sigma=1.0)

    @pytest.mark.thread_unsafe
    def test_unrelated_factorization_error_is_not_rewritten(self,
                                                            monkeypatch):
        # splu raises RuntimeError for an absent scipy as well, and telling
        # that caller to move sigma sends them after the wrong thing. Only
        # the exactly-singular factorization becomes the sigma message.
        mod = sys.modules[cupyx.scipy.sparse.linalg.eigs.__module__]

        def boom(*args, **kwargs):
            raise RuntimeError('scipy is not available')

        monkeypatch.setattr(mod, 'splu', boom)
        a = sparse.csr_matrix(cupy.eye(self.n, dtype='d'))
        with pytest.raises(RuntimeError) as excinfo:
            cupyx.scipy.sparse.linalg.eigs(a, k=3, sigma=0.5)
        # The original text has to survive, and the sigma claim must not be
        # made. Asserting only the first passes even when the error is
        # wrapped, because the wrapper quotes the original inside it.
        assert 'scipy is not available' in str(excinfo.value)
        assert 'singular' not in str(excinfo.value).lower()


@testing.with_requires('scipy')
class TestEigsOPinv:
    # A caller-supplied OPinv must give the same answer as factorizing
    # internally. The operator here is the explicit dense inverse, which is a
    # different factorization path from splu, so agreement is a real check
    # and not a tautology.
    n = 30
    sigma = 10.4

    @testing.for_dtypes('fd')
    def test_opinv_matches_internal(self, dtype):
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        asp = sparse.csr_matrix(a)
        v0 = testing.shaped_random((self.n,), cupy, a.dtype, seed=2)
        shifted = a - self.sigma * cupy.eye(self.n, dtype=dtype)
        opinv = sparse.linalg.aslinearoperator(cupy.linalg.inv(shifted))

        w_int = cupyx.scipy.sparse.linalg.eigs(
            asp, k=4, sigma=self.sigma, v0=v0, return_eigenvectors=False)
        w_ext = cupyx.scipy.sparse.linalg.eigs(
            asp, k=4, sigma=self.sigma, OPinv=opinv, v0=v0,
            return_eigenvectors=False)
        tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(cupy.sort(w_int), cupy.sort(w_ext),
                                rtol=tol, atol=tol)

    @pytest.mark.parametrize('form', ['dense', 'sparse'])
    @testing.for_dtypes('fd')
    def test_opinv_as_a_bare_matrix(self, form, dtype):
        # A matrix is a legitimate OPinv and used to raise TypeError on the
        # first Arnoldi step, because a matrix is not callable. eigsh
        # normalizes the same input through aslinearoperator.
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        asp = sparse.csr_matrix(a)
        v0 = testing.shaped_random((self.n,), cupy, a.dtype, seed=2)
        inv = cupy.linalg.inv(a - self.sigma * cupy.eye(self.n, dtype=dtype))
        opinv = sparse.csr_matrix(inv) if form == 'sparse' else inv

        w_int = cupyx.scipy.sparse.linalg.eigs(
            asp, k=4, sigma=self.sigma, v0=v0, return_eigenvectors=False)
        w_ext = cupyx.scipy.sparse.linalg.eigs(
            asp, k=4, sigma=self.sigma, OPinv=opinv, v0=v0,
            return_eigenvectors=False)
        tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(cupy.sort(w_int), cupy.sort(w_ext),
                                rtol=tol, atol=tol)

    @testing.for_dtypes('fd')
    def test_real_opinv_that_casts_its_argument(self, dtype):
        # The Arnoldi vectors are complex whatever A is, and a real operator
        # that casts its right-hand side drops their imaginary part and
        # applies the wrong operator. That is not hypothetical: a real
        # splu(...).solve does exactly this cast (SuperLU.solve runs
        # rhs.astype(self.L.dtype)). An operator declaring a real dtype is
        # therefore applied to the real and imaginary parts separately, so
        # the cast below is lossless and the answer matches the internal
        # factorization.
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        asp = sparse.csr_matrix(a)
        v0 = testing.shaped_random((self.n,), cupy, a.dtype, seed=2)
        inv = cupy.linalg.inv(a - self.sigma * cupy.eye(self.n, dtype=dtype))
        seen = []

        def mv(v):
            seen.append(v.dtype)
            return inv @ v.astype(inv.dtype)

        opinv = sparse.linalg.LinearOperator(
            (self.n, self.n), matvec=mv, dtype=inv.dtype)
        w_int = cupyx.scipy.sparse.linalg.eigs(
            asp, k=4, sigma=self.sigma, v0=v0, return_eigenvectors=False)
        w_ext = cupyx.scipy.sparse.linalg.eigs(
            asp, k=4, sigma=self.sigma, OPinv=opinv, v0=v0,
            return_eigenvectors=False)
        # The operator was handed real vectors, so its own cast lost nothing.
        assert seen and all(numpy.dtype(d).kind == 'f' for d in seen)
        tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(cupy.sort(w_int), cupy.sort(w_ext),
                                rtol=tol, atol=tol)


@testing.with_requires('scipy')
class TestEigsDegenerate:
    # Degenerate and low-rank spectra exhaust the Krylov space (beta -> 0).
    # Without the breakdown reseed the step normalizes by ~0 and returns NaN
    # or ghost Ritz values, which is how the same class of bug showed up in
    # eigsh (gh-6446, gh-7495, gh-7168).
    n = 30

    @pytest.mark.parametrize('which', ['LM', 'LR', 'SR'])
    @testing.for_dtypes('fdFD')
    def test_identity(self, which, dtype):
        a = sparse.identity(self.n, dtype=dtype, format='csr')
        w = cupyx.scipy.sparse.linalg.eigs(a, k=6, which=which,
                                           return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        testing.assert_allclose(cupy.sort(w.real), cupy.ones(6),
                                rtol=1e-4, atol=1e-4)
        testing.assert_allclose(w.imag, cupy.zeros(6), atol=1e-4)

    @pytest.mark.parametrize(
        'scale', [1e-8, 1e-4, 1e0, 1e1, 1e2, 1e3, 1e4])
    @testing.for_dtypes('fdFD')
    def test_low_rank_is_scale_invariant(self, scale, dtype):
        # Regression for a breakdown-detection bug. `beta` is a norm of
        # A @ v, so its roundoff floor is eps * ||A||, not eps. The
        # breakdown threshold was absolute (eps * n), so once ||A|| >> 1 a
        # beta that was pure noise sat far above it, the breakdown went
        # undetected, and V[j+1] = w / beta normalized noise into the basis.
        #
        # On this rank-5 matrix at ||A|| = 4e+04 in single precision that
        # returned a largest Ritz value of 3.0e+05 against a true 3.7e+04 --
        # an order of magnitude above ||A||, which no eigenvalue can be. It
        # surfaced on GPU at unit scale and reproduced on the host at x10,
        # so it was latent in both and not a device difference. The
        # threshold is now relative to the current Hessenberg column norm,
        # which is ||A v_j||, the scale beta's roundoff floor is actually
        # set by. See TestEigsBreakdownScale for why it is the current
        # column and not a running max over previous ones.
        #
        # The sweep is the point: a single scale cannot distinguish a
        # correct relative test from an absolute one that happens to be
        # calibrated for that scale. It has to straddle unit scale, because
        # a floor of the form max(||A v_j||, 1.0) is inert above 1 and
        # turns the test absolute again below it. That floor was present
        # and the sweep ran 1e0..1e4 only, so it passed: in single
        # precision at scale 1e-8 the largest relative error was 2.0e-02
        # against a bar of 1e-5, with ten spurious restarts.
        rank = 5
        b = testing.shaped_random((self.n, rank), cupy, dtype=dtype, seed=0)
        c = testing.shaped_random((rank, self.n), cupy, dtype=dtype, seed=1)
        a = (b * numpy.dtype(dtype).type(scale)) @ c
        anorm = float(cupy.linalg.norm(a))
        want = numpy.sort(numpy.abs(numpy.linalg.eigvals(
            cupy.asnumpy(a).astype('complex128'))))[::-1][:3]
        w = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=3, which='LM', rng=0,
            return_eigenvectors=False)
        assert bool(cupy.isfinite(w).all())
        # No Ritz value above ||A||: that is the ghost signature.
        assert float(cupy.abs(w).max()) <= anorm * (1 + 1e-5)
        tol = {'f': 1e-5, 'd': 1e-10}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(
            numpy.sort(cupy.asnumpy(cupy.abs(w)))[::-1], want,
            rtol=tol, atol=tol * float(want[0]))

    @testing.for_dtypes('fdFD')
    def test_low_rank(self, dtype):
        # rank 5 << n: one eigenvalue of multiplicity n - 5, so the Krylov
        # space is exhausted after ~5 steps. The nonzero spectrum is the
        # spectrum of the small rank x rank product, exactly.
        rank = 5
        b = testing.shaped_random((self.n, rank), cupy, dtype=dtype, seed=0)
        c = testing.shaped_random((rank, self.n), cupy, dtype=dtype, seed=1)
        a = b @ c
        want = cupy.asnumpy(cupy.asarray(numpy.linalg.eigvals(
            cupy.asnumpy(c @ b).astype('complex128'))))
        w = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=3, which='LM', return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        assert bool(cupy.isfinite(w).all())
        top = numpy.sort(numpy.abs(want))[::-1][:3]
        tol = {'f': 2e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(
            numpy.sort(cupy.asnumpy(cupy.abs(w)))[::-1], top,
            rtol=tol, atol=tol * float(top[0]))

    @pytest.mark.parametrize('m', [4, 8, 16, 30])
    @pytest.mark.filterwarnings('ignore::RuntimeWarning')
    @testing.for_dtypes('fdFD')
    def test_nilpotent(self, m, dtype):
        # A single Jordan block of size m with eigenvalue 0: every eigenvalue
        # is 0 and there is one eigenvector, so the Arnoldi residual never
        # falls below tol and the run must terminate on maxiter with finite
        # output instead of looping or returning NaN.
        #
        # The returned values are NOT near 0 and cannot be. A defective
        # eigenvalue of multiplicity m splits under a perturbation of size
        # epsilon by epsilon**(1/m), and here m is the whole matrix, so the
        # floor is eps**(1/m) -- which is 0.30 in double at m = 30, not a
        # roundoff-level quantity. Measured against that law: m=4 gives
        # 0.0000 (predicted 0.0001), m=8 gives 0.0100 (0.0110), m=16 gives
        # 0.0955 (0.1051), m=30 gives 0.3245 (0.3008). Measured ratio to
        # eps**(1/m) over those m and all four dtypes: 0.27 to 2.49. So the
        # assertion is the law with a factor of 4, 1.6x headroom on the
        # worst observed ratio, plus containment in the numerical range,
        # since ||A||_2 = 1 bounds every Ritz value.
        #
        # An earlier version of this test asserted |w| < 1e-3 and failed on
        # GPU at 0.5548 in float32. The solver was right and the test was
        # wrong.
        k = min(3, m - 1)
        a = sparse.diags(cupy.ones(m - 1, dtype=dtype), 1,
                         shape=(m, m)).tocsr()
        w = cupyx.scipy.sparse.linalg.eigs(a, k=k, which='LM', maxiter=2000,
                                           rng=0, return_eigenvectors=False)
        assert bool(cupy.isfinite(w).all())
        assert not bool(cupy.isnan(w).any())
        eps = float(numpy.finfo(
            numpy.dtype(numpy.dtype(dtype).char.lower())).eps)
        assert float(cupy.abs(w).max()) <= 4.0 * eps ** (1.0 / m)
        assert float(cupy.abs(w).max()) <= 1.0 + 1e-6      # ||A||_2 = 1


@testing.with_requires('scipy')
class TestEigsSmallNcv:
    # The parallel of gh-9278 for eigs: whenever the default ncv ends up
    # <= k + 1 the thick-restart step has no room to restart, and the
    # residual column V[ncv] is the one that gets written past the end of the
    # basis. scipy's eigs requires k < n - 1, so numpy.linalg.eigvals is the
    # oracle for the two widest cases.
    tol = {numpy.float32: 1e-3, numpy.complex64: 1e-3, 'default': 1e-8}

    @pytest.mark.parametrize('n,k', [(4, 1), (5, 2), (6, 3), (100, 97)])
    @testing.for_dtypes('fdFD')
    @testing.numpy_cupy_allclose(rtol=tol, atol=tol, sp_name='sp')
    def test_eigs(self, n, k, dtype, xp, sp):
        a = _gapped_matrix(n, 1.0, dtype, xp)
        v0 = testing.shaped_random((n,), xp, a.dtype, seed=2)
        w, _ = sp.linalg.eigs(a, k=k, v0=v0)
        return xp.sort(w)

    @pytest.mark.parametrize('k_off', [1, 2])
    @testing.for_dtypes('fdFD')
    def test_k_near_n(self, k_off, dtype):
        # k == n - 1 and k == n - 2 are the extreme cases this solver's own
        # validation allows (k < n). scipy's eigs refuses k >= n - 1, so the
        # oracle is a dense eigvals.
        n = 20
        k = n - k_off
        a = _gapped_matrix(n, 1.0, dtype, cupy)
        w = cupyx.scipy.sparse.linalg.eigs(a, k=k, which='LM',
                                           return_eigenvectors=False)
        # Oracle in double whatever the case dtype is: eigvals at float32
        # on this matrix works at eps * ||A||, which is the same order as
        # the bar it is being used to set.
        want = numpy.sort(numpy.abs(numpy.linalg.eigvals(
            cupy.asnumpy(a).astype('complex128'))))[::-1][:k]
        tol = self.tol.get(numpy.dtype(dtype).type, self.tol['default'])
        testing.assert_allclose(
            numpy.sort(cupy.asnumpy(cupy.abs(w)))[::-1], want,
            rtol=tol, atol=tol * float(want[0]))

    @pytest.mark.filterwarnings('ignore::RuntimeWarning')
    @testing.for_dtypes('fd')
    def test_ncv_below_the_floor(self, dtype):
        # An explicit ncv that leaves no restart room is raised to the
        # 2 * k + 1 floor instead of indexing past the basis.
        n, k = 30, 6
        a = _gapped_matrix(n, 1.0, dtype, cupy)
        w = cupyx.scipy.sparse.linalg.eigs(a, k=k, ncv=k, which='LM',
                                           return_eigenvectors=False)
        assert w.shape == (k,)
        assert bool(cupy.isfinite(w).all())


@testing.with_requires('scipy')
class TestEigsStartVector:
    n = 30

    @testing.for_dtypes('fdFD')
    def test_v0_in_an_invariant_subspace(self, dtype):
        # v0 an exact eigenvector: beta is 0 on the first step, so the
        # breakdown test must fire and reseed. With a strict comparison the
        # Krylov space stays one-dimensional and the result is k copies of a
        # single eigenvalue.
        a = sparse.diags(cupy.arange(1, self.n + 1).astype(dtype)).tocsr()
        v0 = cupy.zeros(self.n, dtype=dtype)
        v0[0] = 1
        w = cupyx.scipy.sparse.linalg.eigs(a, k=3, which='LM', v0=v0,
                                           return_eigenvectors=False)
        assert not bool(cupy.isnan(w).any())
        tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(
            cupy.sort(w.real),
            cupy.asarray([self.n - 2, self.n - 1, self.n], dtype=w.real.dtype),
            rtol=tol, atol=tol)

    @testing.for_dtypes('fd')
    def test_rng_is_reproducible(self, dtype):
        # No v0 and the same rng seed must give the same answer; two seeds on
        # a well-separated spectrum must still agree on the eigenvalues.
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        kw = dict(k=4, which='LM', return_eigenvectors=False)
        w0 = cupyx.scipy.sparse.linalg.eigs(a, rng=7, **kw)
        w1 = cupyx.scipy.sparse.linalg.eigs(a, rng=7, **kw)
        w2 = cupyx.scipy.sparse.linalg.eigs(a, rng=8, **kw)
        testing.assert_array_equal(w0, w1)
        tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(cupy.sort(w0.real), cupy.sort(w2.real),
                                rtol=tol, atol=tol)

    @testing.for_dtypes('fd')
    def test_rng_accepts_either_generator_object(self, dtype):
        # The docstring documents an int, a cupy Generator and a cupy
        # RandomState, and eigsh's own tests cover all three. Only the int
        # was covered here, which left _resolve_rng's isinstance branch
        # unexercised for eigs.
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        kw = dict(k=4, which='LM', return_eigenvectors=False)
        ref = cupyx.scipy.sparse.linalg.eigs(a, rng=3, **kw)
        tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        for rs in (cupy.random.RandomState(3), cupy.random.default_rng(3)):
            w = cupyx.scipy.sparse.linalg.eigs(a, rng=rs, **kw)
            assert not bool(cupy.isnan(w).any())
            testing.assert_allclose(cupy.sort(w.real), cupy.sort(ref.real),
                                    rtol=tol, atol=tol)

    @testing.for_dtypes('fd')
    def test_a_breakdown_draws_from_either_generator_object(self, dtype):
        # _reseed_direction is reached only on breakdown, so this is the one
        # path that calls standard_normal on the object the caller passed.
        # RandomState and Generator spell that method with different
        # signatures, so an int-only test proves nothing about either.
        # v0 an exact eigenvector makes beta 0 on the first step.
        a = sparse.diags(cupy.arange(1, self.n + 1).astype(dtype)).tocsr()
        v0 = cupy.zeros(self.n, dtype=dtype)
        v0[0] = 1
        tol = {'f': 1e-3, 'd': 1e-8}[numpy.dtype(dtype).char.lower()]
        want = cupy.asarray([self.n - 2, self.n - 1, self.n])
        for rs in (cupy.random.RandomState(5), cupy.random.default_rng(5)):
            w = cupyx.scipy.sparse.linalg.eigs(
                a, k=3, which='LM', v0=v0, rng=rs,
                return_eigenvectors=False)
            assert not bool(cupy.isnan(w).any())
            testing.assert_allclose(cupy.sort(w.real),
                                    want.astype(w.real.dtype),
                                    rtol=tol, atol=tol)

    def test_an_unsupported_rng_raises(self):
        a = _gapped_matrix(self.n, 0.33, 'd', cupy)
        for bad in ('seed', cupy.random, numpy.random.RandomState(3), 1.5,
                    numpy.random.default_rng(3)):
            with pytest.raises(TypeError):
                cupyx.scipy.sparse.linalg.eigs(a, k=2, rng=bad)


@testing.with_requires('scipy')
class TestEigsTol:
    # Coverage for `tol` itself. Every other eigs test runs at the default,
    # so before this class the convergence criterion could be replaced
    # wholesale and 223 of 224 cases still passed.
    #
    # rng is pinned in every case here. Without it `_default_v0` draws a
    # fresh start vector per call and whether a given solve meets tol moves
    # between runs: an unpinned version of the tol=0 case passed twice and
    # failed once on the same A100 and the same build.
    n = 60

    @pytest.mark.parametrize('tol', [0, 1e-10, 1e-6, 1e-2])
    @testing.for_dtypes('fdFD')
    def test_true_residual_respects_tol(self, tol, dtype):
        # The stopping test is on the Ritz estimate |beta_m * s[m-1, i]|,
        # which for a normalized Ritz vector IS ||A x - w x||, so the
        # contract is assertable on the quantity a caller can measure.
        # The bar is the criterion itself: tol * |w_i| per pair, floored at
        # eps * ||A||, with slack for the dense norms used to check it.
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        w, x = cupyx.scipy.sparse.linalg.eigs(a, k=4, which='LM',
                                              tol=tol, rng=11)
        r = cupy.linalg.norm(a @ x - x * w[None, :], axis=0)
        eps = float(numpy.finfo(numpy.dtype(dtype).char.lower()).eps)
        anorm = float(cupy.linalg.norm(a))
        bar = max(tol, eps) * cupy.abs(w) + eps * anorm
        assert bool((r <= 16 * bar).all())

    def _grcar(self, dtype, xp, bands=3):
        a = numpy.zeros((self.n, self.n), dtype=numpy.dtype(dtype))
        numpy.fill_diagonal(a, 1.0)
        for j in range(1, bands + 1):
            numpy.fill_diagonal(a[:, j:], 1.0)
        numpy.fill_diagonal(a[1:, :], -1.0)
        return xp.asarray(a)

    @testing.for_dtypes('fdFD')
    def test_a_loose_tol_stops_sooner_than_a_tight_one(self, dtype):
        # Asking for less must not cost more. Grcar is non-normal enough
        # that machine precision takes many sweeps, so a loose tol stops at
        # a visibly larger residual instead of running on to the floor.
        a = self._grcar(dtype, cupy)
        kw = dict(k=4, which='LM', maxiter=5000, rng=11)
        w_loose, x_loose = cupyx.scipy.sparse.linalg.eigs(a, tol=1e-3, **kw)
        w_tight, x_tight = cupyx.scipy.sparse.linalg.eigs(a, tol=0, **kw)
        r_loose = float(cupy.linalg.norm(
            a @ x_loose - x_loose * w_loose[None, :], axis=0).max())
        r_tight = float(cupy.linalg.norm(
            a @ x_tight - x_tight * w_tight[None, :], axis=0).max())
        assert r_tight <= r_loose * (1 + 1e-6)

    @testing.for_dtypes('fd')
    def test_tol_is_measured_on_the_transformed_problem(self, dtype):
        # The docstring says tol applies to 1 / (w - sigma) in shift-invert
        # mode. Check it there and not on the back-mapped values, whose
        # residual is scaled by |w - sigma|**2 and need not meet tol.
        sigma = 0.5
        tol = 1e-6
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        w, x = cupyx.scipy.sparse.linalg.eigs(a, k=3, sigma=sigma,
                                              tol=tol, rng=11)
        wdt = cupy.result_type(a.dtype, numpy.complex64)
        op = cupy.linalg.inv(
            a.astype(wdt) - wdt.type(sigma) * cupy.eye(self.n, dtype=wdt))
        w_t = 1.0 / (w - wdt.type(sigma))
        r = cupy.linalg.norm(op @ x - x * w_t[None, :], axis=0)
        eps = float(numpy.finfo(numpy.dtype(dtype).char.lower()).eps)
        bar = tol * cupy.abs(w_t) + eps * float(cupy.linalg.norm(op))
        assert bool((r <= 16 * bar).all())


@testing.with_requires('scipy')
class TestEigsMaxiterWarning:
    # Falling short of tol is announced, and the values still come back.
    #
    # The warning is asserted at maxiter=1, which stops after one sweep:
    # _eigs_core sets stats['iters'] to ncv before the loop, so a first
    # sweep that misses tol takes the maxiter branch at once. Grcar at
    # which='LR' leaves a residual of 1.67 there against a threshold of
    # 2.7e-15 in double and 1.5e-06 in single, measured the same to four
    # digits on an A100 and an H200 in all four dtypes. That margin, 6e+14
    # and 1e+06, is what makes the assertion portable.
    #
    # A single Jordan block was the first choice, on the argument that one
    # eigenvector makes no relative tolerance reachable at any maxiter.
    # That argument is wrong. The block is nilpotent, so the Krylov
    # sequence terminates exactly, and whether a solve lands on an exact
    # invariant subspace or trips the breakdown reseed is settled by
    # rounding: in float32 it converges on an H200 and does not on an A100.
    # What the block still shows is the third case here, that the values
    # come back usable whichever way that falls.
    n = 120
    jordan_n = 30
    gapped_n = 60

    def _grcar(self, dtype, xp, bands=3):
        a = numpy.zeros((self.n, self.n), dtype=numpy.dtype(dtype))
        numpy.fill_diagonal(a, 1.0)
        for j in range(1, bands + 1):
            numpy.fill_diagonal(a[:, j:], 1.0)
        numpy.fill_diagonal(a[1:, :], -1.0)
        return xp.asarray(a)

    def _jordan(self, dtype, xp):
        a = numpy.zeros((self.jordan_n, self.jordan_n),
                        dtype=numpy.dtype(dtype))
        numpy.fill_diagonal(a[:, 1:], 1.0)
        return xp.asarray(a)

    @testing.for_dtypes('fdFD')
    def test_maxiter_warns_and_still_returns(self, dtype):
        a = self._grcar(dtype, cupy)
        with pytest.warns(RuntimeWarning, match='stopped at maxiter'):
            w, x = cupyx.scipy.sparse.linalg.eigs(
                a, k=4, which='LR', maxiter=1, rng=11)
        assert w.shape == (4,)
        assert x.shape == (self.n, 4)
        assert bool(cupy.isfinite(w).all())
        assert bool(cupy.isfinite(x).all())

    @testing.for_dtypes('fd')
    def test_the_warning_can_be_promoted_to_scipys_refusal(self, dtype):
        # One filter turns this into the behavior of
        # scipy.sparse.linalg.eigs, which raises ArpackNoConvergence.
        a = self._grcar(dtype, cupy)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with pytest.raises(RuntimeWarning):
                cupyx.scipy.sparse.linalg.eigs(
                    a, k=4, which='LR', maxiter=1, rng=11)

    @pytest.mark.filterwarnings('ignore::RuntimeWarning')
    @testing.for_dtypes('fdFD')
    def test_a_defective_spectrum_returns_usable_values(self, dtype):
        # Whether this one warns is settled by rounding, per the class
        # comment, so only the values are asserted.
        a = self._jordan(dtype, cupy)
        w, x = cupyx.scipy.sparse.linalg.eigs(a, k=3, which='LM', rng=11)
        assert w.shape == (3,)
        assert x.shape == (self.jordan_n, 3)
        assert bool(cupy.isfinite(w).all())
        # The eps ** (1/m) law, as test_nilpotent states it: a defective
        # eigenvalue of multiplicity m splits by eps ** (1/m), and ||A||_2
        # is 1 here, so every Ritz value is inside the unit disk.
        eps = float(numpy.finfo(numpy.dtype(dtype).char.lower()).eps)
        assert float(cupy.abs(w).max()) <= 4 * eps ** (1.0 / self.jordan_n)
        assert float(cupy.abs(w).max()) <= 1.0 + 1e-5

    @testing.for_dtypes('fd')
    def test_a_converged_solve_is_silent(self, dtype):
        # The warning must not fire on the ordinary path, or it is noise.
        a = _gapped_matrix(self.gapped_n, 0.33, dtype, cupy)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            w = cupyx.scipy.sparse.linalg.eigs(
                a, k=4, which='LM', rng=11, return_eigenvectors=False)
        assert w.shape == (4,)


class TestEigsOutputOrder:
    # The order eigs returns pairs in was unasserted before this class:
    # almost every value check in this file sorts first, which is the right
    # thing for those tests and leaves the order itself untested. It is a
    # documented contract, so it gets one.
    #
    # Best-first under the selecting criterion, for every which. 'SM' used to
    # come back descending in magnitude, the reverse of its own metric, since
    # it routes through the automatic shift and the mapping back sorted on
    # -|w|. Nothing caught it, because the tests that read SM values sorted
    # them. scipy promises no order at all, so there is no parity to keep
    # here, only internal consistency.
    n = 40
    k = 4

    @pytest.mark.parametrize('which', ['LM', 'SM', 'LR', 'SR', 'LI', 'SI'])
    @testing.for_dtypes('fdFD')
    def test_values_come_back_best_first(self, which, dtype):
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=self.k, which=which, rng=11, return_eigenvectors=False)
        got = cupy.asnumpy(w)
        key = {'LM': numpy.abs(got), 'SM': numpy.abs(got),
               'LR': got.real, 'SR': got.real,
               'LI': got.imag, 'SI': got.imag}[which]
        if which in ('LM', 'LR', 'LI'):
            key = -key
        # Ties are possible on the imaginary part of a real spectrum, so
        # this asks for sorted and not strictly increasing.
        assert bool(numpy.all(numpy.diff(key) >= -1e-5 * max(
            1.0, float(numpy.abs(key).max()))))

    @testing.for_dtypes('fdFD')
    def test_an_explicit_sigma_orders_by_distance_from_it(self, dtype):
        sigma = 5.5
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=self.k, sigma=sigma, which='LM', rng=11,
            return_eigenvectors=False)
        d = numpy.abs(cupy.asnumpy(w) - sigma)
        assert bool(numpy.all(numpy.diff(d) >= -1e-5))

    @pytest.mark.parametrize('which', ['LM', 'LR', 'SR'])
    @testing.for_dtypes('fdFD')
    def test_sigma_orders_on_the_transformed_spectrum(self, which, dtype):
        # With an explicit sigma the selecting criterion is `which` applied
        # to 1/(w - sigma), so only 'LM' coincides with distance from sigma.
        # The mapping back used to re-sort on |w - sigma| whatever `which`
        # was, which left 'LR' and 'SR' ordered by something they had not
        # been selected by. Only 'LM' was covered, so nothing caught it.
        sigma = 5.5
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=self.k, sigma=sigma, which=which, rng=11,
            return_eigenvectors=False)
        t = 1.0 / (cupy.asnumpy(w) - sigma)
        key = {'LM': -numpy.abs(t), 'LR': -t.real, 'SR': t.real}[which]
        assert bool(numpy.all(numpy.diff(key) >= -1e-5 * max(
            1.0, float(numpy.abs(key).max())))), (which, t)

    @testing.for_dtypes('fdFD')
    def test_each_vector_goes_with_its_own_value(self, dtype):
        # The order is only worth promising if w and x carry the same one, so
        # this checks the pairing on the shift-invert path, where the
        # mapping back rewrites w elementwise and leaves x alone.
        a = _gapped_matrix(self.n, 0.33, dtype, cupy)
        for kwargs in ({'which': 'SM'}, {'sigma': 5.5, 'which': 'LM'}):
            w, x = cupyx.scipy.sparse.linalg.eigs(
                a, k=self.k, rng=11, **kwargs)
            r = cupy.linalg.norm(a @ x - x * w[None, :], axis=0)
            eps = float(numpy.finfo(numpy.dtype(dtype).char.lower()).eps)
            bar = 64 * eps * float(cupy.linalg.norm(a))
            assert bool((r <= bar).all()), (kwargs, cupy.asnumpy(r), bar)


@testing.with_requires('scipy')
class TestEigsThresholdScale:
    # Both thresholds the solve makes a decision on have to scale with A.
    # Neither is allowed an absolute floor: an absolute term turns a relative
    # test into one that stops discriminating as soon as the problem is
    # scaled away from unit norm, and that failure is invisible on the matrix
    # families the rest of the suite uses, which all sit near it.

    @pytest.mark.parametrize('scale', [1.0, 1e-20, 1e-40])
    def test_convergence_threshold_scales_with_a(self, scale):
        # The convergence floor is eps * ||H||_F. Clamping that norm to eps
        # makes the floor an absolute eps**2 instead, so a solve on an A far
        # below unit norm passes its first sweep on roundoff: measured 12.6%
        # relative error on this four-node path at 1e-40 with the clamp, and
        # the clamp is also unnecessary, since a zero norm leaves zero on
        # both sides of the comparison.
        off = numpy.ones(3, dtype='d')
        a = (numpy.diag(off, 1) + numpy.diag(off, -1)) * scale
        v0 = numpy.zeros(4, dtype='d')
        v0[0] = 1.0
        want = 1.6180339887498949 * scale      # 2 cos(pi/5), the 4-path
        w = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(cupy.asarray(a)), k=1, ncv=3,
            v0=cupy.asarray(v0), maxiter=20000, return_eigenvectors=False)
        got = float(numpy.abs(cupy.asnumpy(w)[0]))
        assert abs(got - want) <= 1e-10 * want, (got, want)

    @testing.for_dtypes('fd')
    def test_a_legitimate_small_beta_survives_at_large_n(self, dtype):
        # The breakdown threshold is relative to ||A v_j||, and the constant
        # in front of eps must not grow with n faster than the roundoff does.
        # Uncapped, n * eps reaches 0.125 here in single precision, which is
        # 26 times the beta a correct second Krylov direction has on this
        # matrix, so that direction is thrown away and the subspace reseeded
        # from noise; the solve then runs to maxiter with a residual stuck at
        # 4.8e-03. Double precision at the same n is 2.3e-10 and unaffected,
        # which is what makes the two-precision comparison the discriminator.
        #
        # diag of 1.0 and 1.01 in equal measure: A is nearly the identity, so
        # A v_0 is nearly parallel to v_0 and the residual that is left after
        # projecting it out is about 5e-03 of the column, genuine and small.
        # The spectrum has two distinct values, so the Krylov space exhausts
        # at dimension two and 'LM' has one exact answer, 1.01.
        n = 1 << 20
        d = cupy.where(cupy.arange(n) % 2 == 0, 1.0, 1.01).astype(dtype)
        a = sparse.csr_matrix(
            (d, cupy.arange(n, dtype=numpy.int32),
             cupy.arange(n + 1, dtype=numpy.int32)), shape=(n, n))
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=1, which='LM', ncv=3, rng=5, maxiter=200,
            return_eigenvectors=False)
        got = float(numpy.abs(cupy.asnumpy(w)[0]))
        tol = {'f': 1e-5, 'd': 1e-12}[numpy.dtype(dtype).char]
        assert abs(got - 1.01) <= tol, got


@testing.with_requires('scipy')
class TestEigsOperatorContract:
    # What eigs is allowed to assume about a caller's operator.
    n = 12

    @pytest.mark.parametrize('declared', ['D', 'd'])
    def test_an_operator_may_return_its_argument(self, declared):
        # matvec=lambda v: v is a valid identity operator, and
        # LinearOperator.matvec hands back a reshape of whatever _matvec
        # returned, which is a view on the Arnoldi basis row. The in-place
        # orthogonalization then zeroed V[j] and the solve returned the right
        # eigenVALUE beside a zero eigenvector. Both declared dtypes are
        # covered: a real one takes the real/imaginary split, which allocates
        # on its own, and only the complex one passes the argument straight
        # through.
        op = sparse.linalg.LinearOperator(
            (self.n, self.n), matvec=lambda v: v,
            dtype=numpy.dtype(declared))
        w, x = cupyx.scipy.sparse.linalg.eigs(op, k=1, which='LM', rng=3)
        testing.assert_allclose(cupy.asnumpy(w).real, [1.0],
                                rtol=1e-12, atol=1e-12)
        assert float(numpy.abs(cupy.asnumpy(w).imag).max()) <= 1e-12
        # The eigenvector is the part that used to come back as zero.
        nrm = float(cupy.linalg.norm(x[:, 0]))
        testing.assert_allclose(nrm, 1.0, rtol=1e-6, atol=1e-6)
        r = float(cupy.linalg.norm(x[:, 0] * w[0] - x[:, 0]))
        assert r <= 1e-10, r

    @testing.for_dtypes('fd')
    def test_a_real_operator_keeps_the_imaginary_part(self, dtype):
        # A real operator that casts its argument, as a real
        # splu(...).solve does, would otherwise apply A to the real part
        # alone and zero the imaginary one.
        a = _gapped_matrix(self.n, 0.5, dtype, cupy)
        seen = []

        def mv(v):
            seen.append(v.dtype)
            return a @ v.astype(a.dtype)

        op = sparse.linalg.LinearOperator(
            (self.n, self.n), matvec=mv, dtype=a.dtype)
        v0 = testing.shaped_random((self.n,), cupy, a.dtype, seed=2)
        w_op = cupyx.scipy.sparse.linalg.eigs(
            op, k=3, which='LM', v0=v0, return_eigenvectors=False)
        w_mat = cupyx.scipy.sparse.linalg.eigs(
            sparse.csr_matrix(a), k=3, which='LM', v0=v0,
            return_eigenvectors=False)
        assert seen and all(numpy.dtype(d).kind == 'f' for d in seen)
        tol = {'f': 1e-4, 'd': 1e-9}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(cupy.sort(w_op), cupy.sort(w_mat),
                                rtol=tol, atol=tol)

    @pytest.mark.thread_unsafe
    @testing.for_dtypes('fd')
    def test_restart_truncation_without_pivoted_qr(self, dtype):
        # The rank test in _restart wants a pivoted QR, which numpy does not
        # have, so without scipy it falls back on a plain one. There
        # `diag(R)` is not ordered and the significant entries need not form
        # a prefix, so the kept directions are selected by a mask: a prefix
        # drops an independent trailing direction whenever a dependent one
        # sits in front of it. This drives the fallback on a clustered
        # spectrum with restarts forced by a small ncv.
        mod = sys.modules[cupyx.scipy.sparse.linalg.eigs.__module__]
        monkey = pytest.MonkeyPatch()
        n = 24
        try:
            monkey.setattr(mod, '_scipy_available', False)
            a = _gapped_matrix(n, 0.33, dtype, cupy)
            v0 = testing.shaped_random((n,), cupy, a.dtype, seed=2)
            w = cupyx.scipy.sparse.linalg.eigs(
                sparse.csr_matrix(a), k=4, which='LM', ncv=9, v0=v0,
                maxiter=20000, return_eigenvectors=False)
        finally:
            monkey.undo()
        want = numpy.sort(numpy.abs(numpy.linalg.eigvals(
            cupy.asnumpy(a).astype('complex128'))))[::-1][:4]
        got = numpy.sort(numpy.abs(cupy.asnumpy(w)))[::-1]
        tol = {'f': 1e-4, 'd': 1e-9}[numpy.dtype(dtype).char.lower()]
        testing.assert_allclose(got, want, rtol=tol, atol=tol * want[0])


@testing.with_requires('scipy')
class TestEigsExtremeScale:
    # Every norm the solve takes has to hold the exponent range of its input.
    # A sum-of-squares norm holds only half of it, so a finite, perfectly
    # ordinary vector can come back with a norm of 0 or inf, and both are
    # silent: 0 makes a false breakdown out of a real residual direction and
    # inf poisons the basis. cublas.nrm2 is the scaled BLAS norm, which the
    # shipped eigsh already uses, and TestEigsThresholdScale covers the
    # separate question of whether the THRESHOLDS scale.
    #
    # The scales below are per precision because the failure is about the
    # exponent range: squaring 1e-30 underflows float32 and squaring 1e-200
    # underflows float64, and neither is near the limit of the format itself.
    small = {'f': 1e-30, 'd': 1e-200}
    large = {'f': 1e30, 'd': 1e200}

    @pytest.mark.parametrize('end', ['small', 'large'])
    @testing.for_dtypes('fd')
    def test_an_extreme_operator_scale(self, end, dtype):
        # Scaling the OPERATOR scales the projected matrix with it, so this
        # arm needs the host eigensolve to survive the same range. It did
        # not: with numpy 2.3.5 on OpenBLAS-LAPACK 3.9.0, zgeev handed a
        # complex128 matrix past about 1e+/-120 returns 8.2e-139 for every
        # scale below and 1.8e+138 for every scale above, a fixed pair of
        # saturated values whatever the argument, while the matrix handed to
        # it is right to the last mantissa bit. That is why this test was
        # single precision only. _eigs_core now scales the projected matrix
        # by a power of two before eig and scales the eigenvalues back,
        # which keeps the host solver inside its range whatever A's scale
        # is and costs no rounding at all, so the double arm runs: at
        # 1e+/-200 a sum-of-squares norm overflows outright (double squares
        # overflow past 1.5e+/-154), which is the failure this class exists
        # for.
        char = numpy.dtype(dtype).char
        scale = (self.small if end == 'small' else self.large)[char]
        d = cupy.asarray([1.0, 2.0, 3.0, 4.0], dtype=dtype) * scale
        a = sparse.diags(d).tocsr()
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=1, which='LM', rng=7, maxiter=20000,
            return_eigenvectors=False)
        got = float(numpy.abs(cupy.asnumpy(w)[0]))
        want = 4.0 * scale
        tol = {'f': 1e-4, 'd': 1e-10}[char]
        assert abs(got - want) <= tol * want, (got, want)

    @testing.for_dtypes('fd')
    def test_an_extreme_start_vector_scale(self, dtype):
        # v0 is normalized before anything else happens, so an overflow there
        # zeroes the whole basis and the solve reports a spurious Ritz pair
        # as converged.
        char = numpy.dtype(dtype).char
        a = sparse.diags(
            cupy.asarray([1.0, 2.0, 3.0, 4.0], dtype=dtype)).tocsr()
        v0 = cupy.full((4,), self.large[char], dtype=dtype)
        w = cupyx.scipy.sparse.linalg.eigs(
            a, k=1, which='LM', v0=v0, maxiter=20000,
            return_eigenvectors=False)
        got = float(numpy.abs(cupy.asnumpy(w)[0]))
        tol = {'f': 1e-4, 'd': 1e-10}[char]
        assert abs(got - 4.0) <= tol * 4.0, got


@testing.with_requires('scipy')
class TestEigsReseedResidual:
    # A breakdown reseed is the one place the Arnoldi relation does not hold,
    # so it is the one place the Ritz residual estimate is not a residual.
    # The reseed replaces the residual direction and leaves the coupling it
    # measured behind in H, describing a direction that is no longer in the
    # basis, and the estimate for a pair can then read at roundoff while the
    # true residual sits at that coupling.
    #
    # This matters because it is silent. Every other way this solver can
    # return something other than the k wanted pairs either warns or is
    # documented; this one returned a wrong answer and said nothing.
    n = 1024

    def _rank_one(self, gap):
        # A = (e0 + gap * e1) e0^T. Rank one, so the spectrum is {1, 0...},
        # and A v_0 for v_0 = e0 leaves exactly gap * e1 after projecting out
        # e0: a genuine second Krylov direction whose beta is `gap`.
        rows = cupy.asarray([0, 1], dtype=numpy.int32)
        cols = cupy.asarray([0, 0], dtype=numpy.int32)
        vals = cupy.asarray([1.0, gap], dtype='f')
        a = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(self.n, self.n)).tocsr()
        v0 = cupy.zeros(self.n, dtype='f')
        v0[0] = 1.0
        return a, v0

    def test_a_reseed_cannot_hide_a_bad_residual(self):
        # gap = 5e-5 sits under the breakdown threshold in single precision
        # at this n (1.2e-04) and far above the convergence threshold
        # (1.2e-07), so the direction is reseeded away and the estimate then
        # reports convergence for a pair whose true residual is the gap.
        a, v0 = self._rank_one(5e-5)
        with pytest.warns(RuntimeWarning, match='true residual'):
            w, x = cupyx.scipy.sparse.linalg.eigs(
                a, k=1, which='LM', v0=v0, ncv=3, rng=7, maxiter=200)
        # The values still come back, and they are still the best available.
        testing.assert_allclose(cupy.asnumpy(w).real, [1.0],
                                rtol=1e-4, atol=1e-4)
        # And the warning is not crying wolf: the true residual really is
        # above the threshold the solve applied.
        r = float(cupy.linalg.norm(a @ x[:, 0] - w[0] * x[:, 0]))
        assert r > 1e-6, r

    def test_a_clean_breakdown_does_not_warn(self):
        # The discriminator for the check itself. v0 an exact eigenvector
        # breaks down on the first step too, but there the residual
        # direction really is zero, the estimate is right, and warning here
        # would make the check useless.
        a = sparse.diags(cupy.arange(1, 31).astype('d')).tocsr()
        v0 = cupy.zeros(30, dtype='d')
        v0[29] = 1.0
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            w = cupyx.scipy.sparse.linalg.eigs(
                a, k=1, which='LM', v0=v0, rng=7, maxiter=20000,
                return_eigenvectors=False)
        testing.assert_allclose(cupy.asnumpy(w).real, [30.0],
                                rtol=1e-10, atol=1e-10)
