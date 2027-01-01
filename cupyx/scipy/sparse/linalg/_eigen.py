from __future__ import annotations

import warnings

import numpy
import cupy

from cupy import cublas
from cupy._core import _dtype
from cupy.cuda import device
from cupy_backends.cuda.libs import cublas as _cublas
from cupyx.scipy.linalg import lu_factor, lu_solve
from cupyx.scipy.sparse import _csr
from cupyx.scipy.sparse import identity, issparse
from cupyx.scipy.sparse.linalg import _interface
from cupyx.scipy.sparse.linalg._solve import splu

# Only CuPy's own generators: a NumPy generator would draw the start vector
# on the host, and the global-state sentinel has no counterpart in scipy.
_RNG_TYPES = (cupy.random.Generator, cupy.random.RandomState)


def _resolve_rng(rng):
    if rng is None:
        return cupy.random.default_rng()
    if isinstance(rng, (int, numpy.integer)):
        return cupy.random.default_rng(int(rng))
    if isinstance(rng, _RNG_TYPES):
        return rng
    raise TypeError(
        'rng must be None, an int, or a cupy.random.Generator or '
        'RandomState (actual: {})'.format(type(rng)))


def _default_v0(n, dtype, rs):
    """Random start vector of length ``n`` drawn from the resolved ``rs``."""
    if isinstance(rs, cupy.random.RandomState):
        u = rs.random_sample((n,))
    else:                                   # cupy.random.Generator
        u = rs.random((n,))
    return u.astype(dtype, copy=False)


def eigsh(a, k=6, *, which='LM', v0=None, ncv=None, maxiter=None,
          tol=0, sigma=None, M=None, Minv=None, OPinv=None,
          mode='normal', return_eigenvectors=True, rng=None):
    """
    Find ``k`` eigenvalues and eigenvectors of the real symmetric square
    matrix or complex Hermitian matrix ``A``.

    Solves ``Ax = wx``, the standard eigenvalue problem for ``w`` eigenvalues
    with corresponding eigenvectors ``x``.

    Args:
        a (ndarray, spmatrix or LinearOperator): A symmetric square matrix with
            dimension ``(n, n)``. ``a`` must :class:`cupy.ndarray`,
            :class:`cupyx.scipy.sparse.spmatrix` or
            :class:`cupyx.scipy.sparse.linalg.LinearOperator`.
        k (int): The number of eigenvalues and eigenvectors to compute. Must be
            ``1 <= k < n``.
        which (str): 'LM', 'LA', 'SA' or 'SM'.
            'LM': finds ``k`` largest (in magnitude) eigenvalues.
            'LA': finds ``k`` largest (algebraic) eigenvalues.
            'SA': finds ``k`` smallest (algebraic) eigenvalues.
            'SM': finds ``k`` smallest (in magnitude) eigenvalues, through
            shift-invert about 0 (plain Lanczos does not converge to the
            smallest / interior eigenvalues). The shift is nudged slightly
            below 0, so a singular positive-semidefinite ``a`` (a graph
            Laplacian, say) still factorizes. ``a`` must be a sparse matrix
            or a dense array, or ``OPinv`` must be supplied. Cannot be
            combined with ``sigma``.
            When ``sigma`` is given, ``which`` selects among the transformed
            values ``1 / (w - sigma)``, as in SciPy: 'LM' gives the ``k``
            eigenvalues nearest ``sigma``, 'LA' the ``k`` nearest from
            above, 'SA' the ``k`` nearest from below.

        v0 (ndarray): Starting vector for iteration. If ``None``, a random
            unit vector drawn from ``rng`` is used.
        ncv (int): The number of Lanczos vectors generated. Must be
            ``k < ncv <= n``. If ``None``, default value is used.
        maxiter (int): Maximum number of Lanczos update iterations.
            If ``None``, default value is used.
        tol (float): Relative tolerance for each Ritz residual, with a
            machine-precision floor on the eigenvalue magnitude near zero.
            In shift-invert mode this applies to the transformed problem.
            If ``0``, machine precision is used.
        sigma (float or complex): If not ``None``, find eigenvalues near
            ``sigma`` using shift-invert mode: the Lanczos iteration is run
            on ``(A - sigma * I)^{-1}`` and the values are mapped back by
            ``w = sigma + 1 / w_inv``. ``A`` must then be a sparse matrix or
            a dense array (so that ``A - sigma * I`` can be factorized)
            unless ``OPinv`` is given.
        M (ndarray or spmatrix): Accepted for signature compatibility with
            :func:`scipy.sparse.linalg.eigsh`. The generalized eigenproblem
            is not implemented, so any value other than ``None`` raises
            :class:`NotImplementedError`.
        Minv (ndarray or spmatrix): Accepted for signature compatibility
            with :func:`scipy.sparse.linalg.eigsh`; any value other than
            ``None`` raises :class:`NotImplementedError`.
        OPinv (LinearOperator): Operator applying ``(A - sigma * I)^{-1}``,
            used in shift-invert mode instead of factorizing
            ``A - sigma * I``. Required when ``sigma`` is given and ``A`` is
            not sparse.
        mode (str): Only ``'normal'`` is implemented; ``'buckling'`` and
            ``'cayley'`` raise :class:`NotImplementedError`.
        return_eigenvectors (bool): If ``True``, returns eigenvectors in
            addition to eigenvalues.
        rng (int or generator): Source of the default start vector when
            ``v0`` is ``None``. ``None`` (the default) draws from a fresh
            :func:`cupy.random.default_rng`, so repeated calls start
            differently, as in :func:`scipy.sparse.linalg.eigsh`; pass an
            int for a reproducible start, or a
            :class:`cupy.random.Generator` or
            :class:`cupy.random.RandomState` to use and advance that object.
            Anything else raises :class:`TypeError`; in particular the draw
            never follows :func:`cupy.random.seed`. Ignored when ``v0`` is
            given.

    Returns:
        tuple:
            If ``return_eigenvectors is True``, it returns ``w`` and ``x``
            where ``w`` is eigenvalues and ``x`` is eigenvectors. Otherwise,
            it returns only ``w``.

    Warns:
        RuntimeWarning: If the Ritz convergence criterion is not met when
            the iteration limit is reached or there is no room to restart.
            The current approximations are still returned.

    Raises:
        RuntimeError: If the Lanczos basis loses numerical orthogonality
            beyond repair, so that no correct answer can be produced. This
            replaces silently wrong output (NaN or overflowed Ritz values)
            on such inputs, and is raised from three places: the operator
            norm estimate exceeding what an orthonormal basis can give, a
            restart probe that grows when projected out of the basis, and
            exhaustion of the restart candidate ladder. Degenerate or
            rank-deficient spectra in single precision are the usual
            cause; a smaller ``ncv``, a different ``v0``, or ``float64``
            input is the usual remedy. Note that
            :func:`scipy.sparse.linalg.eigsh` signals its own failure mode
            differently, with ``ArpackNoConvergence``.

    .. seealso:: :func:`scipy.sparse.linalg.eigsh`

    .. note:: When ``a`` is not Hermitian, behavior is undefined: the input
        is not checked, and the result may be silently wrong or the solver
        may raise.

    .. note::
        This function uses the thick-restart Lanczos methods
        (https://sdm.lbl.gov/~kewu/ps/trlan.html).

    .. note::
        In shift-invert mode (``sigma`` is not ``None``, which ``which='SM'``
        also selects), where ``A - sigma * I`` is factorized depends on the
        input type. A sparse ``a`` goes through
        :func:`cupyx.scipy.sparse.linalg.splu`, which LU-decomposes on the
        CPU using `scipy.sparse.linalg.splu` and is therefore not accelerated
        on the GPU. A dense ``a`` is factorized on the GPU with
        :func:`cupyx.scipy.linalg.lu_factor`. The triangular solves that the
        Lanczos iteration performs are done on the GPU in both cases. Pass
        ``OPinv`` to supply your own operator instead.

    .. note::
        Degenerate and tightly clustered spectra exhaust the Krylov space
        early (a lucky breakdown). Those breakdowns are detected and
        repaired, which keeps the result correct but costs extra sweeps:
        healthy problems pay a few percent, while a strongly degenerate
        spectrum (e.g. one with only two distinct eigenvalues) can take
        several times longer than the nominal iteration count suggests.

    """
    if M is not None:
        raise NotImplementedError(
            'M (generalized eigenproblem) is not yet supported')
    if Minv is not None:
        raise NotImplementedError('Minv is not yet supported')
    if mode != 'normal':
        raise NotImplementedError(
            "mode={!r} is not supported; only 'normal' is "
            'implemented'.format(mode))

    n = a.shape[0]
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError('expected square matrix (shape: {})'.format(a.shape))
    # Validate before the shift-invert dispatch, so that a bad dtype, k or
    # which reports against 'a' instead of surfacing from the recursion as
    # an error about OPinv (or, for an int dtype under 'SM', as a ValueError
    # out of numpy.finfo while computing the automatic shift).
    if a.dtype.char not in 'fdFD':
        raise TypeError('unsupprted dtype (actual: {})'.format(a.dtype))
    if k <= 0:
        raise ValueError('k must be greater than 0 (actual: {})'.format(k))
    if k >= n:
        raise ValueError('k must be smaller than n (actual: {})'.format(k))
    if which not in ('LM', 'LA', 'SA', 'SM'):
        raise ValueError('which must be \'LM\', \'LA\', \'SA\' or \'SM\' '
                         '(actual: {})'.format(which))

    if which == 'SM':
        if sigma is not None:
            # SciPy gives which='SM' a different meaning together with
            # sigma (smallest magnitude of the *transformed* values); refuse
            # the combination rather than silently pick one reading.
            raise ValueError("which='SM' cannot be combined with sigma; pass "
                             "sigma alone to find the eigenvalues near it")
        # Smallest magnitude == nearest 0: shift-invert about 0, selecting
        # the largest transformed values. The shift itself is set below,
        # once the operator scale is known.
        sigma = 0
        which = 'LM'
        auto_shift = True
    else:
        auto_shift = False

    if sigma is not None:
        # Shift-invert mode. Run the Lanczos iteration on the operator
        # OPinv = (A - sigma * I)^{-1}: the eigenvalues of A nearest sigma
        # become the largest-magnitude eigenvalues of OPinv, so they are well
        # separated; eigenvectors are shared and eigenvalues map back by
        # w = sigma + 1 / w_inv. `which` applies to the transformed values,
        # as in scipy.sparse.linalg.eigsh.
        if OPinv is None:
            mat = a.A if isinstance(a, _interface.MatrixLinearOperator) else a
            if not (issparse(mat) or isinstance(mat, cupy.ndarray)):
                raise TypeError(
                    "shift-invert mode requires a sparse matrix or a dense "
                    "array 'a' (to factorize A - sigma*I), or an explicit "
                    "OPinv operator for (A - sigma*I)^-1")
            if auto_shift:
                # A shift exactly at 0 makes A - sigma*I singular whenever A
                # is (graph Laplacians, Gram matrices of rank-deficient
                # data) and the factorization fails on the very inputs
                # 'SM' is most used for. Nudge it below 0 by sqrt(eps) on
                # the operator scale: far too small to change which
                # eigenvalues are nearest, large enough to keep the LU
                # away from the singularity.
                vals = mat.data if issparse(mat) else mat
                scale = float(cupy.abs(vals).max()) if vals.size else 0.0
                sigma = -float(numpy.sqrt(numpy.finfo(a.dtype).eps)) * (
                    scale if scale > 0.0 else 1.0)
            if issparse(mat):
                shifted = mat - sigma * identity(n, dtype=a.dtype,
                                                 format='csc')
                solve = splu(shifted.tocsc()).solve
            else:
                lu_piv = lu_factor(mat - sigma * cupy.eye(n, dtype=a.dtype))

                def solve(b, lu_piv=lu_piv):
                    return lu_solve(lu_piv, b)
            OPinv = _interface.LinearOperator(
                (n, n), matvec=solve, dtype=a.dtype)
        elif not isinstance(OPinv, _interface.LinearOperator):
            OPinv = _interface.aslinearoperator(OPinv)
        # (A - sigma*I)^{-1} is nonsingular by construction, so the
        # breakdown-reseed bias would cost a triangular solve and buy
        # nothing: pass bias_op=None.
        ret = _eigsh_impl(OPinv, k, which=which, v0=v0, ncv=ncv,
                          maxiter=maxiter, tol=tol,
                          return_eigenvectors=return_eigenvectors,
                          rng=rng, bias_op=None)
        w_inv, x = ret if return_eigenvectors else (ret, None)
        w = (sigma + 1.0 / w_inv).real.astype(a.dtype.char.lower())
        if return_eigenvectors:
            order = cupy.argsort(w)
            return w[order], x[:, order]
        # Eigenvalues only: SciPy returns which='SM' in descending magnitude
        # and a sigma-mode result ascending (checked on 1.13, 1.16, 1.18).
        if auto_shift:
            order = cupy.argsort(cupy.abs(w))[::-1]
        else:
            order = cupy.argsort(w)
        return w[order]

    # Restart-reseed bias (see _restart_ortho): pull reseeds out of the
    # operator's null space, except for 'SA', where the smallest (possibly
    # zero) eigenvalues are the ones being sought.
    return _eigsh_impl(a, k, which=which, v0=v0, ncv=ncv, maxiter=maxiter,
                       tol=tol, return_eigenvectors=return_eigenvectors,
                       rng=rng, bias_op=a if which != 'SA' else None)


def _eigsh_impl(a, k, *, which, v0, ncv, maxiter, tol,
                return_eigenvectors, rng, bias_op, solver='eigsh'):
    # The thick-restart driver. Callers have already validated their
    # arguments and resolved which operator to iterate on; the shift-invert
    # branch of eigsh enters here directly with OPinv.
    n = a.shape[0]
    if ncv is None:
        ncv = min(max(2 * k, k + 32), n)
    else:
        ncv = min(max(ncv, k + 2), n)
    if maxiter is None:
        maxiter = 10 * n
    if tol == 0:
        tol = numpy.finfo(a.dtype).eps

    alpha = cupy.zeros((ncv,), dtype=a.dtype)
    beta = cupy.zeros((ncv,), dtype=a.dtype.char.lower())
    V = cupy.empty((ncv, n), dtype=a.dtype)

    # Set initial vector
    if v0 is None:
        u = _default_v0(n, a.dtype, _resolve_rng(rng))
        V[0] = u / cublas.nrm2(u)
    else:
        u = v0.copy()          # the driver writes into u; do not mutate v0
        V[0] = u / cublas.nrm2(u)

    # Choose Lanczos implementation, unconditionally use 'fast' for now
    upadte_impl = 'fast'
    if upadte_impl == 'fast':
        lanczos = _lanczos_fast(a, n, ncv)
    else:
        lanczos = _lanczos_asis

    # Lucky-breakdown detection threshold (see _lanczos_checked): decoupling
    # the tridiagonal at beta[i] perturbs the spectrum by at most beta[i], so
    # an O(eps)*||A|| threshold is harmless by construction. (A sqrt(eps)
    # threshold can exceed legitimate small couplings in float32 and corrupt
    # the trailing Ritz values.)
    break_rtol = 64.0 * float(numpy.finfo(a.dtype).eps)
    # Orthogonality tolerance for the sweep-boundary check: far above a
    # healthy basis (~eps*ncv) and far below the failures it catches (O(1)).
    #
    # Scale note: this margin and the two above (64*eps, and the 8x
    # headroom on the norm bound) are n-INDEPENDENT, while the roundoff
    # they discriminate against grows with n -- worst case ~eps*sqrt(n)
    # for a length-n inner product. In float64 the crossover is around
    # n ~ 1e15, unreachable. In float32 the worst-case model crosses
    # sqrt(eps) near n ~ 1e7, though blocked GPU reductions keep the real
    # error far below that bound (degenerate and late-norm-discovery
    # cases were checked at n = 3e7 float32 during review). Every one of
    # these margins fails in a safe direction: too loose degrades to the
    # pre-guard behaviour, which the orthogonality check still backstops,
    # and too tight raises the documented RuntimeError -- neither returns
    # silent garbage. If float32 at n >> 1e7 ever needs support, the
    # explicit form is max(sqrt(eps), c*eps*sqrt(n)).
    ortho_rtol = float(numpy.sqrt(numpy.finfo(a.dtype).eps))
    # True upper bound on ||A|| for the divergence guard (None for a
    # LinearOperator, whose entries are not available).
    norm_bound = _norm_upper_bound(a)
    # Restart-reseed bias (see _restart_ortho): pull reseeds out of the
    # operator's null space -- except for 'SA', where the smallest
    # (possibly zero) eigenvalues are the ones being sought.
    la_shift = (which == 'LA')

    # Lanczos iteration
    anorm, bias_shift, work, a_h, b_h = _lanczos_checked(
        a, lanczos, V, u, alpha, beta, 0, ncv, break_rtol, bias_op,
        la_shift, ortho_rtol=ortho_rtol, norm_bound=norm_bound)

    iter = work
    w, s, converged, bounds, thresholds = _eigsh_solve_ritz(
        a_h, b_h, None, k, which, tol)
    x = V.T @ s

    uu = cupy.empty((k + 1,), dtype=a.dtype)

    while not converged and iter < maxiter and k + 1 < ncv:
        beta_k = beta[-1] * s[-1, :]
        # Setup for thick-restart
        beta[:k] = 0
        alpha[:k] = w
        V[:k] = x.T

        # u -= u.T @ V[:k].conj().T @ V[:k]
        cublas.gemv(_cublas.CUBLAS_OP_C, 1, V[:k].T, u, 0, uu[:k])
        cublas.gemv(_cublas.CUBLAS_OP_N, -1, V[:k].T, uu[:k], 1, u)
        # The deflation above can eat nearly all of u (residual almost inside
        # the locked Ritz span, common in single precision): dividing by the
        # collapsed norm would inject a huge junk vector and wild Ritz values.
        # Reseed with a fresh direction orthogonal to V[:k] instead. (One
        # host float per restart cycle; solve_ritz syncs here anyway.)
        nrm_u = float(cublas.nrm2(u))
        if nrm_u > break_rtol * anorm:
            V[k] = u / nrm_u
        else:
            V[k] = _restart_ortho(V, k, n, V.dtype, bias_op, bias_shift)
            # V[k] is now a fresh direction, not the old residual, so the
            # coupling row beta_k no longer describes it (it is used just
            # below and as the Ritz arrowhead). This branch fires only when
            # the residual collapsed into span(V[:k]), i.e. that span is
            # already numerically invariant, so the true coupling to any
            # direction outside it is at threshold scale. Zero it: T is then
            # exactly block-decoupled -- the same repair _lanczos_checked
            # makes with beta[p] = 0.
            beta_k[...] = 0

        u[...] = a @ V[k]
        cublas.dotc(V[k], u, out=alpha[k])
        u -= alpha[k] * V[k]
        u -= V[:k].T @ beta_k
        # Restart-vector drift (gh-10257): beta_k is the PREDICTED coupling
        # row from the Ritz arrowhead, never measured. Every other vector in
        # the sweep is reorthogonalized against measured overlaps. Measure
        # them here too, one classical Gram-Schmidt pass. alpha[k] absorbs
        # the V[k] component the pass removes, or T stops matching V A V^H.
        cublas.gemv(_cublas.CUBLAS_OP_C, 1, V[:k + 1].T, u, 0, uu)
        cublas.gemv(_cublas.CUBLAS_OP_N, -1, V[:k + 1].T, uu, 1, u)
        alpha[k] += uu[k]
        cublas.nrm2(u, out=beta[k])
        # NaN-proof normalization: beta[k] = ||u||, so the division is finite
        # for beta[k] > 0; an exact zero (restart subspace invariant) yields a
        # zero column, then _lanczos_checked's boundary check (which covers
        # index k) decouples and reseeds it.
        V[k+1] = cupy.where(beta[k] > 0, u / beta[k], u * 0)

        # Lanczos iteration
        anorm, bias_shift, work, a_h, b_h = _lanczos_checked(
            a, lanczos, V, u, alpha, beta, k + 1, ncv, break_rtol, bias_op,
            la_shift, ortho_rtol=ortho_rtol, norm_bound=norm_bound)

        # +1 for the u = a @ V[k] above; equals the former ncv - k when no
        # repair re-sweep ran.
        iter += work + 1
        w, s, converged, bounds, thresholds = _eigsh_solve_ritz(
            a_h, b_h, beta_k, k, which, tol)
        x = V.T @ s

    if not converged:
        if k + 1 >= ncv:
            reason = f'no room to restart with k={k} and ncv={ncv}'
        else:
            reason = f'maxiter={maxiter} reached'
        # Report both quantities for the pair with the largest excess.
        i = numpy.argmax(bounds - thresholds)
        warnings.warn(
            f'{solver} did not converge after {iter} Lanczos steps '
            f'({reason}, tol={tol:g}). '
            f'Estimated Ritz residual {bounds[i]:.6g} '
            f'(threshold {thresholds[i]:.6g}). '
            'Returning the current approximations.',
            RuntimeWarning, stacklevel=3)

    if return_eigenvectors:
        idx = cupy.argsort(w)
        return w[idx], x[:, idx]
    else:
        return cupy.sort(w)


def _lanczos_asis(a, V, u, alpha, beta, i_start, i_end):
    for i in range(i_start, i_end):
        u[...] = a @ V[i]
        cublas.dotc(V[i], u, out=alpha[i])
        u -= u.T @ V[:i+1].conj().T @ V[:i+1]
        cublas.nrm2(u, out=beta[i])
        if i >= i_end - 1:
            break
        V[i+1] = u / beta[i]


def _lanczos_fast(A, n, ncv):
    from cupy_backends.cuda.libs import cusparse as _cusparse
    from cupyx import cusparse

    cublas_handle = device.get_cublas_handle()
    cublas_pointer_mode = _cublas.getPointerMode(cublas_handle)
    if A.dtype.char == 'f':
        dotc = _cublas.sdot
        nrm2 = _cublas.snrm2
        gemv = _cublas.sgemv
    elif A.dtype.char == 'd':
        dotc = _cublas.ddot
        nrm2 = _cublas.dnrm2
        gemv = _cublas.dgemv
    elif A.dtype.char == 'F':
        dotc = _cublas.cdotc
        nrm2 = _cublas.scnrm2
        gemv = _cublas.cgemv
    elif A.dtype.char == 'D':
        dotc = _cublas.zdotc
        nrm2 = _cublas.dznrm2
        gemv = _cublas.zgemv
    else:
        raise TypeError('invalid dtype ({})'.format(A.dtype))

    cusparse_handle = None
    if _csr._is_csr(A) and cusparse.check_availability('spmv'):
        cusparse_handle = device.get_cusparse_handle()
        spmv_op_a = _cusparse.CUSPARSE_OPERATION_NON_TRANSPOSE
        spmv_alpha = numpy.array(1.0, A.dtype)
        spmv_beta = numpy.array(0.0, A.dtype)
        spmv_cuda_dtype = _dtype.to_cuda_dtype(A.dtype)
        spmv_alg = _cusparse.CUSPARSE_MV_ALG_DEFAULT

    v = cupy.empty((n,), dtype=A.dtype)
    uu = cupy.empty((ncv,), dtype=A.dtype)
    one = numpy.array(1.0, dtype=A.dtype)
    zero = numpy.array(0.0, dtype=A.dtype)
    mone = numpy.array(-1.0, dtype=A.dtype)

    outer_A = A

    def aux(A, V, u, alpha, beta, i_start, i_end):
        assert A is outer_A

        # Get ready for spmv if enabled
        if cusparse_handle is not None:
            # Note: I would like to reuse descriptors and working buffer
            # on the next update, but I gave it up because it sometimes
            # caused illegal memory access error.
            spmv_desc_A = cusparse.SpMatDescriptor.create(A)
            spmv_desc_v = cusparse.DnVecDescriptor.create(v)
            spmv_desc_u = cusparse.DnVecDescriptor.create(u)
            buff_size = _cusparse.spMV_bufferSize(
                cusparse_handle, spmv_op_a, spmv_alpha.ctypes.data,
                spmv_desc_A.desc, spmv_desc_v.desc, spmv_beta.ctypes.data,
                spmv_desc_u.desc, spmv_cuda_dtype, spmv_alg)
            spmv_buff = cupy.empty(buff_size, cupy.int8)

        v[...] = V[i_start]
        for i in range(i_start, i_end):
            # Matrix-vector multiplication
            if cusparse_handle is None:
                u[...] = A @ v
            else:
                _cusparse.spMV(
                    cusparse_handle, spmv_op_a, spmv_alpha.ctypes.data,
                    spmv_desc_A.desc, spmv_desc_v.desc,
                    spmv_beta.ctypes.data, spmv_desc_u.desc,
                    spmv_cuda_dtype, spmv_alg, spmv_buff.data.ptr)

            # Call dotc: alpha[i] = v.conj().T @ u
            _cublas.setPointerMode(
                cublas_handle, _cublas.CUBLAS_POINTER_MODE_DEVICE)
            try:
                dotc(cublas_handle, n, v.data.ptr, 1, u.data.ptr, 1,
                     alpha.data.ptr + i * alpha.itemsize)
            finally:
                _cublas.setPointerMode(cublas_handle, cublas_pointer_mode)

            # Orthogonalize: u -= alpha[i] * v + beta[i - 1] * V[i - 1].
            # jb < 0 is the first step of the first sweep, where V[i-1]
            # does not exist; axpy's alpha == 0 quick return used to cover
            # that, and an elementwise kernel has none.
            _kernel_three_term(v, v if i == 0 else V[i - 1],
                               alpha, beta, i, i - 1, u)

            # Reorthogonalize: u -= V @ (V.conj().T @ u)
            gemv(cublas_handle, _cublas.CUBLAS_OP_C,
                 n, i + 1,
                 one.ctypes.data, V.data.ptr, n,
                 u.data.ptr, 1,
                 zero.ctypes.data, uu.data.ptr, 1)
            gemv(cublas_handle, _cublas.CUBLAS_OP_N,
                 n, i + 1,
                 mone.ctypes.data, V.data.ptr, n,
                 uu.data.ptr, 1,
                 one.ctypes.data, u.data.ptr, 1)
            alpha[i] += uu[i]

            # Call nrm2
            _cublas.setPointerMode(
                cublas_handle, _cublas.CUBLAS_POINTER_MODE_DEVICE)
            try:
                nrm2(cublas_handle, n, u.data.ptr, 1,
                     beta.data.ptr + i * beta.itemsize)
            finally:
                _cublas.setPointerMode(cublas_handle, cublas_pointer_mode)

            # Break here as the normalization below touches V[i+1]
            if i >= i_end - 1:
                break

            # Normalize. beta[i] = ||u||, so u/beta[i] stays finite for any
            # beta[i] > 0; the kernel emits 0 instead of dividing when
            # beta[i] == 0 (exact lucky breakdown), so the sweep completes
            # NaN-free and _lanczos_checked repairs it at the sweep boundary.
            _kernel_normalize(u, beta, i, n, v, V)

    return aux


_kernel_three_term = cupy.ElementwiseKernel(
    'T v, T v_prev, raw T alpha, raw S beta, int32 ja, int32 jb', 'T u',
    """
    T t = alpha[ja] * v;
    if (jb >= 0) {
        t += v_prev * (T)beta[jb];
    }
    u -= t;
    """,
    'cupy_eigsh_three_term'
)


_kernel_normalize = cupy.ElementwiseKernel(
    # j and n are int64 so the strided write offset (j+1) * n is computed
    # in 64-bit; an int32 product wraps for n * ncv >= 2**31 (e.g. dim
    # 2**28 with the default ncv) and corrupts memory.
    'T u, raw S beta, int64 j, int64 n', 'T v, raw T V',
    # beta[j] = ||u||, so u/beta[j] is finite whenever beta[j] > 0; on an
    # EXACT lucky breakdown (beta[j] == 0) emit 0 instead of 0/0 = NaN --
    # the zero column is detected and repaired at the sweep boundary
    # (_lanczos_checked), keeping this inner loop free of host syncs.
    'S b = beta[j]; v = (b > (S)0) ? (u / b) : (u * (S)0);'
    ' V[i + (j+1) * n] = v;', 'cupy_eigsh_normalize'
)


# The row-sum estimate of ||T|| is bounded by 3 * ||T|| (a tridiagonal row
# has at most three entries) and ||T|| <= ||A|| for orthonormal V, so a
# healthy estimate can never exceed 3 * ||A||. Compared against a true
# upper bound on ||A||, anything past this factor is therefore PROVABLE
# corruption rather than a tuned threshold -- which matters because a
# legitimate late discovery of ||A|| can be arbitrarily large: an operator
# with wide dynamic range and a v0 orthogonal to its dominant eigenspace
# (what deflation workflows produce) makes the first sweep honestly miss
# ||A|| and a later reseed find it.
_DIVERGE_RTOL = 8.0


# Magnitude of one entry. cupy's own absolute ufunc uses fabsf/fabs for the
# real types and abs() only for complex (cupy/_core/_routines_math.pyx); a
# bare abs() on a float can resolve to the integer overload and truncate.
_ABS_PREAMBLE = '''
__device__ inline float _eigsh_mag(float x) { return fabsf(x); }
__device__ inline double _eigsh_mag(double x) { return fabs(x); }
__device__ inline float _eigsh_mag(complex<float> x) { return abs(x); }
__device__ inline double _eigsh_mag(complex<double> x) { return abs(x); }
'''


# Absolute row sums of a dense matrix. cupy.abs(a).sum(axis=1) allocates |A|
# first, an n^2 temporary (488 MB at n = 8000, float64).
_kernel_abs_sum = cupy.ReductionKernel(
    'T x', 'S y', '_eigsh_mag(x)', 'a + b', 'y = a', '0',
    'cupy_eigsh_abs_sum', preamble=_ABS_PREAMBLE
)


# Absolute sums along the compressed axis of a CSR/CSC matrix, reading data
# and indptr in place. abs(b) @ ones copies the whole matrix (data, indices
# and indptr) through __abs__, and b._with_data(abs(b.data)) still copies
# data; both scale with nnz, this is O(1) extra.
_kernel_abs_axis_sum = cupy.ElementwiseKernel(
    # i indexes out, the only non-raw parameter: one thread per slice.
    'raw T data, raw I indptr', 'S out',
    """
    S s = 0;
    for (I j = indptr[i]; j < indptr[i + 1]; ++j) {
        s += _eigsh_mag(data[j]);
    }
    out = s;
    """,
    'cupy_eigsh_abs_axis_sum', preamble=_ABS_PREAMBLE
)


def _norm_upper_bound(a):
    """Absolute row or column sum of ``a``, an upper bound on ``||a||_2``
    for the Hermitian input eigsh requires.

    For Hermitian ``A`` the max absolute row sum (``||A||_inf``) and the max
    absolute column sum (``||A||_1``) are equal and each bounds ``||A||_2``,
    so whichever one the layout gives for free is a valid bound: CSR is read
    along its rows and CSC along its columns, neither converted. This relies
    on ``a`` being Hermitian. In general only
    ``sqrt(||A||_1 ||A||_inf)`` bounds ``||A||_2``, and neither sum does on
    its own, so a non-Hermitian operator can get a bound below ``||A||_2``
    and trip the divergence guard.

    Returns None when the operator's entries are not available (e.g. a
    LinearOperator), in which case no absolute bound can be formed and the
    caller falls back to checking only for non-finite estimates. Returning
    None for an operator whose entries ARE available disables the guard on
    that input type, which is how cupy/cupy#10257 went unnoticed.
    """
    if isinstance(a, cupy.ndarray):
        # eigsh rejects every dtype outside 'fdFD' before this runs, so
        # .lower() is the matching real type (F -> f, D -> d).
        out = cupy.empty(a.shape[0], dtype=a.dtype.char.lower())
        _kernel_abs_sum(a, out, axis=1)
        return float(out.max())
    fmt = 'csr' if _csr._is_csr(a) else getattr(a, 'format', None)
    if fmt in ('csr', 'csc', 'coo'):
        # COO has no compressed axis to read, so it alone converts.
        b = a if fmt in ('csr', 'csc') else a.tocsr()
        n = b.shape[1] if fmt == 'csc' else b.shape[0]
        out = cupy.empty(n, dtype=b.dtype.char.lower())
        _kernel_abs_axis_sum(b.data, b.indptr, out)
        return float(out.max())
    return None


def _lanczos_checked(a, lanczos, V, u, alpha, beta, i_start, i_end,
                     break_rtol, bias_op=None, la_shift=False,
                     ortho_rtol=None, norm_bound=None):
    """Run a Lanczos sweep; detect and repair lucky breakdowns at the sweep
    boundary.

    beta[i] ~ 0 means A @ v landed in span(V) -- an invariant subspace -- and
    normalizing by it yields NaNs or wrong results on degenerate and
    rank-deficient spectra (gh-6446, gh-7495, gh-8009). The inner loop stays
    free of host syncs: an exact breakdown emits a zero column
    (_kernel_normalize), a near one a finite column, both harmless within the
    sweep. Here, on the host copy of (alpha, beta) the Ritz solve needs
    anyway, positions with beta[i] < break_rtol * ||A||_est are decoupled
    (beta[i] = 0, perturbing the spectrum by at most beta[i]) and V[i+1] is
    reseeded orthogonal to V[:i+1]; the sweep re-runs from there. The range
    starts at i_start - 1, so it also covers the thick restart's own
    V[k+1] = u / beta[k].

    Cost: detection is a few host ops per sweep (2-6% end to end on healthy
    problems, measured); a degenerate spectrum can trigger up to
    O(i_end - i_start) partial re-sweeps, which is why the matvec count is
    returned rather than assumed.

    Returns (||A|| estimate for the driver's guard on V[k], LA reseed shift,
    matvecs performed including re-sweeps, host copies of alpha and beta
    for the Ritz solve).
    """
    n = V.shape[1]
    if ortho_rtol is None:
        ortho_rtol = float(numpy.sqrt(numpy.finfo(
            numpy.dtype(V.dtype).char.lower()).eps))
    start = i_start
    repaired = set()
    # Matvecs actually performed, including repair re-sweeps, so the driver's
    # maxiter still bounds work on degenerate spectra (where a sweep can be
    # re-run up to O(i_end - i_start) times).
    work = 0
    while True:
        work += i_end - start
        lanczos(a, V, u, alpha, beta, start, i_end)
        alpha_np = cupy.asnumpy(alpha)
        beta_np = cupy.asnumpy(beta)
        alpha_h = numpy.abs(alpha_np)
        beta_h = numpy.abs(beta_np)
        # Gershgorin-style row-sum estimate of ||T|| ~ ||A||, built by
        # walking the rows IN ORDER and stopping at the first breakdown:
        # rows past an exhausted subspace hold roundoff junk whose magnitude
        # can dwarf ||A|| -- folding them into the estimate would inflate
        # the threshold and misfire on legitimate large couplings.
        # Vectorized: the running max IS a cumulative maximum, so the whole
        # ordered walk is one numpy pass -- no per-ncv Python loop on the
        # healthy path (which produces no candidates at all).
        m = i_end - 1
        if m == 0:
            # ncv == 1, reachable only at n == 2: no beta[i] has both
            # neighbours in range, so there is nothing to check or repair
            # (position 0 is covered by the driver's own nrm_u guard).
            # Estimate ||A|| from the single row; the cumulative walk below
            # would index an empty array.
            anorm = float(alpha_h[0] + beta_h[0])
            shift = (anorm if (la_shift and float(alpha_np[0].real) <= 0.0)
                     else 0.0)
            return anorm, shift, work, alpha_np, beta_np
        # float64 accumulation: alpha/beta past an exhausted subspace can be
        # huge in float32 (the junk this walk exists to exclude) and the
        # row sums would overflow to inf before we ever get to ignore them.
        rows = alpha_h[:m].astype(numpy.float64) + beta_h[:m]
        rows[1:] += beta_h[:m - 1]
        anorm_run = numpy.maximum.accumulate(rows)
        # Non-strict (<=) so an all-zero block (beta and anorm both 0, e.g.
        # v0 in the null space of a singular A) is still caught and
        # reseeded, not silently left as zero Ritz values.
        # LA reseed shift: bias by (A + anorm*I) ONLY when zero may itself
        # be an LA target, i.e. no positive Rayleigh quotient has been seen
        # (v^H A v <= 0 for every Lanczos vector so far, so A looks negative
        # semidefinite and its null space sits at the TOP of the spectrum).
        # On a positive-semidefinite or indefinite operator the shift would
        # instead let null-space candidates pass _accept and waste Krylov
        # slots on eigenvalue-0 directions that are not targets, while the
        # plain bias correctly annihilates them.
        hits = numpy.flatnonzero(beta_h[:m] <= break_rtol * anorm_run)
        lo = max(i_start - 1, 0)
        p = None
        for i in hits:                       # typically empty
            i = int(i)
            if i >= lo and i not in repaired:
                p = i
                break
        # The absolute test above catches a breakdown only while the
        # residual is still AT the roundoff floor. On a spectrum whose
        # Krylov dimension is far below ncv (e.g. two distinct
        # eigenvalues) the floor itself grows as roundoff is amplified --
        # measured 5e-14 -> 5e-8 over twenty steps -- so after the first
        # couple of repairs no fixed multiple of eps*||A|| fires again,
        # and the basis quietly fills with amplified noise. What does not
        # drift is the invariant the method actually rests on: every
        # stored row must be numerically orthogonal to the rows before
        # it. Verify it directly with one Gram matrix (a single BLAS3
        # call on the ncv x n basis), gated on a cheap host-side trigger
        # so a healthy sweep -- which never produces a coupling far below
        # the operator scale -- pays nothing.
        # Trigger on the ACTIVE range only: the thick restart deliberately
        # sets beta[:k] = 0, so scanning from 0 would fire this check on
        # every restart of a perfectly healthy problem (measured: up to
        # +23% on an FP64-limited card, where the Gram is a float64 GEMM).
        if bool((beta_h[lo:m] <= ortho_rtol * anorm_run[lo:m]).any()):
            Vm = V[:i_end]
            gram = cupy.tril(cupy.abs(Vm @ Vm.conj().T), -1)
            worst = cupy.asnumpy(gram.max(axis=1))
            # Row j lost orthogonality => V[j] was produced by normalizing
            # a collapsed residual at step j-1: that is the breakdown.
            for j in numpy.flatnonzero(worst > ortho_rtol):
                q = int(j) - 1
                if q >= lo and q not in repaired and (p is None or q < p):
                    # Only decouple where decoupling is provably harmless.
                    # The design rests on "beta[q] = 0 perturbs the spectrum
                    # by at most beta[q]", which the `hits` path earns with
                    # an explicit magnitude test. This path does not: q is
                    # inferred from a Gram row, and the textbook cause of
                    # orthogonality loss in Lanczos is Ritz convergence
                    # (Paige), which happens at perfectly ordinary beta. A
                    # large beta[q] here is not a breakdown, and at
                    # q = i_start - 1 it is the thick restart's own residual
                    # norm. Decline the position and keep looking: a later
                    # row may carry a genuinely collapsed coupling
                    # (gh-10257).
                    if beta_h[q] > ortho_rtol * anorm_run[q]:
                        continue
                    p = q
                    break
        # ||A|| estimate and the shift decision must use only the PREFIX up
        # to the breakdown -- rows after it hold roundoff junk (this is the
        # same reason the walk is ordered). Equivalent to the scalar loop,
        # which broke out at p and never looked further.
        end = m - 1 if p is None else p
        anorm = float(anorm_run[end])
        # Fail closed on an estimate that cannot come from an orthonormal
        # basis: with ||T|| <= ||A|| and the row-sum estimate <= 3 ||T||,
        # exceeding 8x a true upper bound on ||A|| is impossible without
        # corruption. A non-finite estimate is corrupt by inspection. When
        # no bound is available (LinearOperator) only the latter applies --
        # a relative test against the first sweep would misfire on the
        # legitimate late-discovery case described at _DIVERGE_RTOL.
        if not numpy.isfinite(anorm):
            raise RuntimeError(
                'eigsh: Lanczos recurrence diverged (the ||A|| estimate is '
                'not finite). The Krylov basis is numerically '
                'rank-deficient; try a smaller ncv, a different v0, or '
                'float64.')
        if norm_bound is not None and anorm > _DIVERGE_RTOL * norm_bound:
            raise RuntimeError(
                'eigsh: Lanczos recurrence diverged (||A|| estimate {:.3e} '
                'exceeds {:.0f}x the operator norm bound {:.3e}, which an '
                'orthonormal basis cannot produce). The Krylov basis is '
                'numerically rank-deficient; try a smaller ncv, a '
                'different v0, or float64.'.format(
                    anorm, _DIVERGE_RTOL, norm_bound))
        shift = (anorm if (la_shift
                           and float(alpha_np[:end + 1].real.max()) <= 0.0)
                 else 0.0)
        if p is None:
            # Hand back the host copies: the Ritz solve needs the same two
            # arrays and would otherwise transfer them a second time.
            return anorm, shift, work, alpha_np, beta_np
        beta[p] = 0
        V[p + 1] = _restart_ortho(V, p + 1, n, V.dtype, bias_op, shift)
        repaired.add(p)
        start = p + 1


def _restart_ortho(V, m, n, dtype, bias_op=None, bias_shift=0.0):
    # Deterministic unit vector orthogonal to V[:m], used to restart the
    # recurrence after a lucky breakdown.
    #
    # INVARIANT: what this returns is numerically orthogonal to V[:m], or it
    # raises. Nothing else may be stored in V.
    #
    # No RNG -- the result depends only on V, keeping eigsh/svds output
    # deterministic. A candidate is accepted only if two classical
    # Gram-Schmidt passes leave a remainder above a sqrt(eps) floor: a
    # transient repair state can hold zero or junk rows, for which CGS is not
    # a projector and a remainder can cancel to noise (or 0/0 = NaN).
    #
    # bias_op (the operator; None for 'SA'): one application annihilates
    # null-space components, which a canonical e_j is mostly made of when the
    # operator has a large null space (svds on a low-rank matrix, gh-8009).
    # bias_shift: bias by (bias_op + shift*I) so zero eigenvalues survive when
    # they are legitimate targets -- 'LA' on a negative-semidefinite operator
    # has the null space at the TOP of the spectrum; 'LM' passes 0.
    #
    # Ladder, first acceptable candidate wins:
    #   1. biased dense probe, varied with m -- a canonical e_j fails when the
    #      null space is coordinate-aligned (bias_op @ e_j is then exactly 0),
    #      and a fixed probe is spanned after its first acceptance;
    #   2. biased canonical walk over the least-represented columns;
    #   3. unbiased canonical walk -- correct once the operator's range is
    #      exhausted, since the null space is then what remains to explore;
    #   4. nothing acceptable -> raise (fail closed).
    Vm = V[:m]
    colnorm = cupy.sum(cupy.abs(Vm) ** 2, axis=0)
    order = [int(j) for j in cupy.asnumpy(cupy.argsort(colnorm)[:4])]
    floor = float(numpy.sqrt(numpy.finfo(
        numpy.dtype(dtype).char.lower()).eps))

    def _accept(cand):
        nrm = float(cupy.linalg.norm(cand))
        if nrm == 0.0:
            return None
        w = cand / nrm
        for _ in range(2):
            w = w - Vm.T @ (Vm.conj() @ w)
        nrm = float(cupy.linalg.norm(w))
        if nrm > 1.0 + floor:
            # Projecting a unit vector out of an orthonormal V[:m] cannot
            # lengthen it. A remainder above 1 therefore proves V is no
            # longer orthonormal, so no reseed drawn from it can restore
            # the invariant -- fail closed instead of amplifying roundoff
            # into the basis (measured remainders of 9-60 immediately
            # before runaway Ritz values).
            raise RuntimeError(
                'eigsh: Lanczos basis lost orthogonality (a unit probe '
                'grew to {:.3e} when projected out of the first {} '
                'rows). The recurrence cannot be restarted safely; try a '
                'smaller ncv, a different v0, or float64.'.format(nrm, m))
        return (w / nrm) if nrm > floor else None

    if bias_op is not None:
        d = cupy.cos((m + 1.0) * 0.7 * cupy.arange(1, n + 1)).astype(dtype)
        d /= cupy.linalg.norm(d)
        w = _accept(bias_op @ d + bias_shift * d)
        if w is not None:
            return w
    e = cupy.zeros((n,), dtype=dtype)
    if bias_op is not None:
        for j in order:
            e[...] = 0
            e[j] = 1
            w = _accept(bias_op @ e + bias_shift * e)
            if w is not None:
                return w
    for j in order:
        e[...] = 0
        e[j] = 1
        w = _accept(e)
        if w is not None:
            return w
    # Fail closed: no candidate cleared the floor, so the invariant above
    # cannot be met. Unreachable from orthonormal rows (the argmin-column
    # remainder is >= sqrt(1 - m/n)); it only fires from a corrupted basis.
    raise RuntimeError(
        'eigsh: Lanczos restart failed -- no direction orthogonal to the '
        'current basis exceeds the {:.1e} floor after {} candidates. The '
        'basis is numerically rank-deficient; try a smaller ncv or a '
        'different v0.'.format(floor, 2 * len(order) + 1))


def _eigsh_solve_ritz(alpha, beta, beta_k, k, which, tol):
    # Note: This is done on the CPU, because there is an issue in
    # cupy.linalg.eigh with CUDA 9.2, which can return NaNs. It will has little
    # impact on performance, since the matrix size processed here is not large.
    # alpha and beta arrive as the host copies _lanczos_checked already made,
    # so the sweep boundary costs one device->host transfer of each, not two.
    t = numpy.diag(alpha)
    t = t + numpy.diag(beta[:-1], k=1)
    t = t + numpy.diag(beta[:-1], k=-1)
    if beta_k is not None:
        beta_k = cupy.asnumpy(beta_k)
        t[k, :k] = beta_k
        t[:k, k] = beta_k
    w, s = numpy.linalg.eigh(t)

    # Pick-up k ritz-values and ritz-vectors
    if which == 'LA':
        idx = numpy.argsort(w)
        wk = w[idx[-k:]]
        sk = s[:, idx[-k:]]
    elif which == 'LM':
        idx = numpy.argsort(numpy.absolute(w))
        wk = w[idx[-k:]]
        sk = s[:, idx[-k:]]

    elif which == 'SA':
        idx = numpy.argsort(w)
        wk = w[idx[:k]]
        sk = s[:, idx[:k]]
    # 'SM' (smallest magnitude) is handled in eigsh() via shift-invert at
    # sigma = 0; plain-Lanczos Ritz selection does not converge to the
    # smallest / interior eigenvalues, so it is intentionally not done here.
    # The Lanczos residual bound for each Ritz pair is |beta[-1] * sk[-1]|.
    # Use the same machine epsilon as the default tol and SciPy's ARPACK.
    floor = numpy.finfo(wk.dtype).eps ** (2.0 / 3.0)
    bounds = numpy.abs(beta[-1] * sk[-1, :])
    thresholds = tol * numpy.maximum(floor, numpy.abs(wk))
    converged = numpy.all(bounds <= thresholds)
    return cupy.array(wk), cupy.array(sk), converged, bounds, thresholds


def svds(a, k=6, *, ncv=None, tol=0, which='LM', v0=None,
         maxiter=None, return_singular_vectors=True, rng=None):
    """Finds the largest ``k`` singular values/vectors for a sparse matrix.

    Args:
        a (ndarray, spmatrix or LinearOperator): A real or complex array with
            dimension ``(m, n)``. ``a`` must :class:`cupy.ndarray`,
            :class:`cupyx.scipy.sparse.spmatrix` or
            :class:`cupyx.scipy.sparse.linalg.LinearOperator`.
        k (int): The number of singular values/vectors to compute. Must be
            ``1 <= k < min(m, n)``.
        ncv (int): The number of Lanczos vectors generated. Must be
            ``k < ncv <= min(m, n)``. If ``None``, default value is used.
        tol (float): Relative tolerance passed to :func:`eigsh` for the
            residuals of the normal equations. If ``0``, machine precision
            is used.
        which (str): Only 'LM' is supported. 'LM': finds ``k`` largest singular
            values.
        v0 (ndarray): Starting vector for iteration, of length
            ``min(a.shape)`` as in :func:`scipy.sparse.linalg.svds`. If
            ``None``, a random vector drawn from ``rng`` is used.
        maxiter (int): Maximum number of Lanczos update iterations.
            If ``None``, default value is used.
        return_singular_vectors (bool): If ``True``, returns singular vectors
            in addition to singular values.
        rng (int or generator): Source of the default start vector when
            ``v0`` is ``None``, and of the orthonormal columns that complete
            the singular vectors of a rank-deficient input. Accepts the same
            values as :func:`eigsh`; ``None`` (the default) draws from a
            fresh :func:`cupy.random.default_rng`, so repeated calls start
            differently; pass an int for a reproducible result.

    Returns:
        tuple:
            If ``return_singular_vectors`` is ``True``, it returns ``u``, ``s``
            and ``vt`` where ``u`` is left singular vectors, ``s`` is singular
            values and ``vt`` is right singular vectors. Otherwise, it returns
            only ``s``.

    Warns:
        RuntimeWarning: If the eigensolver for the normal equations stops
            before convergence. The current approximations are still returned.

    Raises:
        RuntimeError: If the Lanczos basis for the normal equations loses
            numerical orthogonality beyond repair. See the ``Raises`` section
            of :func:`eigsh` for the causes and remedies. Rank-deficient
            inputs in single precision are the usual trigger.

    .. seealso:: :func:`scipy.sparse.linalg.svds`

    .. note::
        This uses the same Lanczos solver as :func:`eigsh` on
        ``a.H @ a`` or ``a @ a.H``.

    """
    if a.ndim != 2:
        raise ValueError('expected 2D (shape: {})'.format(a.shape))
    if a.dtype.char not in 'fdFD':
        raise TypeError('unsupprted dtype (actual: {})'.format(a.dtype))
    m, n = a.shape
    if k <= 0:
        raise ValueError('k must be greater than 0 (actual: {})'.format(k))
    if k >= min(m, n):
        raise ValueError('k must be smaller than min(m, n) (actual: {})'
                         ''.format(k))
    # eigsh accepts 'SM' (shift-invert about 0); on a.H @ a that would hunt
    # the smallest eigenvalues while everything below assumes the largest,
    # so reject anything but 'LM' here instead of returning wrong values.
    if which != 'LM':
        raise ValueError(
            "which must be 'LM' (actual: {})".format(which))

    a = _interface.aslinearoperator(a)
    if m >= n:
        aH, a = a.H, a
    else:
        aH, a = a, a.H

    rs = _resolve_rng(rng)
    # Call the same driver as eigsh so warnings point to the svds caller.
    normal = aH @ a
    result = _eigsh_impl(
        normal, k, which=which, v0=v0, ncv=ncv, maxiter=maxiter, tol=tol,
        return_eigenvectors=return_singular_vectors, rng=rs, bias_op=normal,
        solver='svds (normal equations)')
    w, x = result if return_singular_vectors else (result, None)
    del result  # Do not retain the full basis after filtering x below.

    w = cupy.maximum(w, 0)
    t = w.dtype.char.lower()
    factor = {'f': 1e3, 'd': 1e6}
    cond = factor[t] * numpy.finfo(t).eps
    cutoff = cond * cupy.max(w)
    above_cutoff = (w > cutoff)
    n_large = above_cutoff.sum().item()
    s = cupy.zeros_like(w)
    s[:n_large] = cupy.sqrt(w[above_cutoff])
    if not return_singular_vectors:
        return s

    x = x[:, above_cutoff]
    if m >= n:
        v = x
        u = a @ v / s[:n_large]
    else:
        u = x
        v = a @ u / s[:n_large]
    u = _augmented_orthnormal_cols(u, k - n_large, rs)
    v = _augmented_orthnormal_cols(v, k - n_large, rs)

    return u, s, v.conj().T


def _augmented_orthnormal_cols(x, n_aug, rs):
    if n_aug <= 0:
        return x
    m, n = x.shape
    y = cupy.empty((m, n + n_aug), dtype=x.dtype)
    y[:, :n] = x
    # svds calls this twice (for u and for v) with the same generator, which
    # is advanced across both calls.
    for i in range(n, n + n_aug):
        v = _default_v0(m, x.dtype, rs)
        v -= v @ y[:, :i].conj() @ y[:, :i].T
        y[:, i] = v / cupy.linalg.norm(v)
    return y
