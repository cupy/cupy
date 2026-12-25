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

try:
    import scipy.linalg
    _scipy_available = True
except ImportError:
    _scipy_available = False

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


def _reseed_direction(n, dtype, rs):
    """Fresh direction for a breakdown restart, drawn from the same ``rs``.

    Normal and not uniform like :func:`_default_v0`: a uniform draw is all
    positive and so leans on the all-ones direction, which is the wrong thing
    to hand a basis that is about to orthogonalize against it.

    Always drawn in float64 and cast down, never in the solve's own real
    precision.  A given generator then hands single and double the same
    direction, which is what lets
    ``test_breakdown_count_is_precision_independent`` compare breakdown counts
    across precisions at all: that count is a property of the matrix, ``v0``
    and this generator, and drawing per-precision would make it a property of
    the precision as well.
    """
    u = rs.standard_normal(n, dtype=numpy.float64)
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
                return_eigenvectors, rng, bias_op):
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
    w, s, converged = _eigsh_solve_ritz(a_h, b_h, None, k, which, tol)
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
        w, s, converged = _eigsh_solve_ritz(a_h, b_h, beta_k, k, which, tol)
        x = V.T @ s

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
    converged = numpy.all(bounds <= tol * numpy.maximum(floor, numpy.abs(wk)))
    return cupy.array(wk), cupy.array(sk), converged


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

    Raises:
        RuntimeError: Propagated from :func:`eigsh` when the Lanczos basis
            loses numerical orthogonality beyond repair on ``a.H @ a``;
            see the ``Raises`` section of :func:`eigsh` for the causes and
            remedies. Rank-deficient inputs in single precision are the
            usual trigger.

    .. seealso:: :func:`scipy.sparse.linalg.svds`

    .. note::
        This is a naive implementation using cupyx.scipy.sparse.linalg.eigsh as
        an eigensolver on ``a.H @ a`` or ``a @ a.H``.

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
    if return_singular_vectors:
        w, x = eigsh(aH @ a, k=k, which=which, ncv=ncv, maxiter=maxiter,
                     tol=tol, v0=v0, return_eigenvectors=True, rng=rs)
    else:
        w = eigsh(aH @ a, k=k, which=which, ncv=ncv, maxiter=maxiter, tol=tol,
                  v0=v0, return_eigenvectors=False, rng=rs)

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


# Thick-restart retention beyond the k wanted Ritz vectors.
#
# `nkeep` is `min(k + extra, ncv - 1)`, so 16 saturates it to `ncv - 1` for
# any ncv a caller is likely to pass. That is deliberate but NOT comfortable,
# and the trade-off is measured in both directions:
#
#   Lowering it to 0 (keep exactly the targets) is faster and correct on
#   well-conditioned input: at k = 6 on a magnitude-boundary block matrix
#   and gapped matrices at n = 60 and 120, restarts to convergence fall from
#   19987/2209/8 to 77/14/33 at ncv = 13/20/30, and the full host test grid
#   runs 3.2x faster. But it STAGNATES on strongly non-normal input: Grcar
#   at n = 40 with which='LR' plateaus at a true residual of 1.2e-02 and
#   never converges, confirmed to 1e+06 Arnoldi steps and 71428 restarts,
#   while retention at 16 converges it in 458 steps. Basis orthogonality is
#   clean in both (2.0e-14 against 4.2e-14), so that is not the mechanism:
#   the extra low-residual Ritz vectors carry the progress that the next
#   sweep builds on, and discarding them resets it.
#
#   Keeping it at 16 costs one known hazard: at ncv = 2 * k + 1 exactly
#   (k = 6, the boundary matrix) the solve hits maxiter and returns a WRONG
#   SET -- genuine eigenvalues, not the k largest, with no residual to
#   signal it. Every ncv from 2 * k + 2 up was correct on that matrix. One
#   matrix and one k, so that threshold is not a law.
#
# No fixed value satisfies both regimes, and an ncv-proportional rule does
# not either: nkeep = k + (ncv - k) // 2 fixes the thin-ncv case and still
# fails Grcar 'LR', as does every "guarantee NEW fresh directions" rule
# tested for NEW in (2, 3, 4, 6, 8). The real fix is locking converged Ritz
# pairs, as ARPACK does, which is out of scope here.
_DEFAULT_EXTRA = 16


def _project(Vb, w):
    """``Vb.conj() @ w`` without materializing ``Vb.conj()``.

    ``conj(a * conj(b)) == conj(a) * b`` holds exactly in floating point: the
    only change is a sign bit.  So this is bit-identical to the obvious form
    while avoiding a ``(j+1, n)`` copy every orthogonalization pass, which on
    the host measured 48% of the projection cost.
    """
    return (Vb @ w.conj()).conj()


def _work_dtype(dtype):
    """Promote to the complex type the Arnoldi runs in.

    A real nonsymmetric matrix has complex eigenvectors, so the basis is
    complex throughout.  scipy keeps real arithmetic internally and forms
    complex output only at the end; this costs 2x memory and work against
    that, and is the simpler structure.  float32 maps to complex64 so single
    precision stays single.
    """
    dtype = numpy.dtype(dtype)
    if dtype.char in 'fF':
        return numpy.dtype(numpy.complex64)
    return numpy.dtype(numpy.complex128)


def _metric(w, which):
    # kind='stable' throughout. The default quicksort leaves ties in an
    # arbitrary order, and the descending branches reverse that order as
    # well, so on a degenerate spectrum the documented best-first contract
    # would vary with the numpy build. Stable keeps tied pairs in Ritz-index
    # order on every platform.
    if which == 'LM':
        return numpy.argsort(numpy.abs(w), kind='stable')[::-1]
    if which == 'SM':
        return numpy.argsort(numpy.abs(w), kind='stable')
    if which == 'LR':
        return numpy.argsort(w.real, kind='stable')[::-1]
    if which == 'SR':
        return numpy.argsort(w.real, kind='stable')
    if which == 'LI':
        return numpy.argsort(w.imag, kind='stable')[::-1]
    if which == 'SI':
        return numpy.argsort(w.imag, kind='stable')
    raise ValueError('which must be LM, SM, LR, SR, LI or SI (actual: {})'
                     .format(which))


def _arnoldi(matvec, V, H, j0, m, dtype, stats, break_eps, rs):
    """Extend the Arnoldi factorization from column ``j0`` to ``m``.

    On exit ``V[m]`` holds the residual direction and ``H[m, m-1]`` its norm.
    Orthogonalization is classical Gram-Schmidt run twice.  DGKS was measured
    on the host and saves nothing here: ``A v_j`` already lies mostly inside
    the existing Krylov span by construction, so the second pass is always
    needed and a third never fires.

    The breakdown test is RELATIVE, and relative to the CURRENT Hessenberg
    column, not to any estimate of ``||A||``.  ``beta`` is what is left
    of ``A v_j`` after projecting out the basis, so the roundoff floor on it
    is ``eps * ||A v_j||``: an absolute threshold misses the breakdown
    whenever ``||A v_j|| >> 1`` and ``V[j+1] = w / beta`` then normalizes
    noise into the basis, which produced Ritz values an order of magnitude
    above ``||A||`` on a rank-5 matrix at ``||A|| = 4e+04`` in single
    precision.

    ``||A v_j||`` is the right scale and not a proxy for ``||A||``, because
    the cancellation that sets the floor happens inside the orthogonalization
    of this column alone.  A running max over previous columns was measured
    and is worse: on a matrix with a nine-order spread in column norms it
    scales the threshold for a small column by the largest one, so a
    legitimate small ``beta`` is declared a breakdown and the subspace is
    reseeded away.  That showed up as one spurious breakdown in single and
    none in double on the same matrix (17 against 16); with the current
    column the count is 15 in both, and precision-independence is the signal
    that the threshold is no longer firing on noise.  ``hypot`` of the
    in-basis coefficients and ``beta`` is exactly ``||A v_j||`` and is
    already computed.

    A ``max(col, 1.0)`` guard on that scale was measured and removed.  Below
    unit scale it makes the test absolute again: in single precision on the
    rank-5 matrix of ``test_low_rank_is_scale_invariant`` at
    ``||A|| = 4.0e-05`` it rejected any ``beta`` under nine percent of the
    column norm, costing two digits (2.0e-02 against 7.6e-08) and ten
    spurious restarts, while double precision at the same scale was exact.
    A zero column needs no guard, since ``beta`` is then zero as well.
    """
    for j in range(j0, m):
        w = matvec(V[j])
        if w.dtype != dtype:
            w = w.astype(dtype)
        elif cupy.may_share_memory(w, V):
            # An operator may return its own argument: matvec=lambda v: v is
            # a valid identity, and LinearOperator.matvec passes a reshape of
            # whatever _matvec returned, which is a view. w would then alias
            # V[j] and the in-place orthogonalization below would zero the
            # stored basis vector, leaving a correct Ritz VALUE beside a zero
            # Ritz vector. may_share_memory is the host-side bounds test, not
            # the O(n log n) exact one, so it can copy when nothing really
            # overlaps; that costs one n-vector on a path that just paid for
            # a matvec.
            w = w.copy()
        stats['matvecs'] += 1

        Vb = V[:j + 1]
        hj = None
        for _ in range(2):
            h = _project(Vb, w)
            w -= h @ Vb
            hj = h if hj is None else hj + h
        # _nrm2 and not cupy.linalg.norm: a zero from an underflowed sum of
        # squares makes a false breakdown out of a real residual direction,
        # and an inf from an overflowed one poisons H. See _nrm2.
        beta = _nrm2(w)

        H[:j + 1, j] = hj
        H[j + 1, j] = beta
        # ||A v_j||, the scale beta's roundoff floor is set by.
        col = float(numpy.hypot(_nrm2(hj), beta))
        if beta <= break_eps * col:
            # Invariant subspace found. Restart the residual on a fresh
            # direction orthogonal to the basis so the factorization can keep
            # going. H keeps the measured beta, which is at or below the
            # breakdown threshold and not exactly zero, and V[j + 1] is
            # replaced, so the recorded coupling no longer describes it: the
            # Arnoldi relation then holds to within that beta.
            stats['breakdowns'] += 1
            u = _reseed_direction(V.shape[1], dtype, rs)
            for _ in range(2):
                u -= _project(Vb, u) @ Vb
            nrm = _nrm2(u)
            V[j + 1] = u / nrm
        else:
            V[j + 1] = w / beta
    return V, H


def _restart(H, V, m, k, extra, f_norm, dtype, Hs, S, res_all, order):
    """Thick restart: keep the wanted Ritz vectors plus extras.

    With ``Q = qr(S_keep)``, ``H_r = Q^H H Q`` and ``W = V Q`` we get
    ``A W = W H_r + f b^T`` with ``b^T = e_m^T Q``, so the coupling row lands
    at ``H_r[r, :r] = ||f|| b^T``.  That avoids needing ``trexc``/``trsen``.

    ``Hs``, ``S``, ``res_all`` and ``order`` come in from the caller, which
    has already solved this exact projected problem to test convergence.  H
    does not change between that test and this call, so solving it again
    here would double the host eigensolve on every nonconverged sweep, and
    that solve is the one fixed cost the method carries per restart.
    """
    nkeep = min(k + extra, m - 1)
    idx = order[:k]
    rest = numpy.setdiff1d(order, idx, assume_unique=False)
    if nkeep > k and rest.size:
        pick = rest[numpy.argsort(res_all[rest])[:nkeep - k]]
        idx = numpy.concatenate([idx, pick])

    Q = _orth_retained(S[:, idx])
    r = Q.shape[1]

    Hr = Q.conj().T @ Hs @ Q
    b = Q[m - 1, :]                     # e_m^T Q, NOT conjugated

    Qd = cupy.asarray(Q, dtype=dtype)
    V[:r] = (Qd.T @ V[:m])
    H[:, :] = 0
    H[:r, :r] = cupy.asarray(Hr, dtype=dtype)
    H[r, :r] = cupy.asarray(f_norm * b, dtype=dtype)
    return r


def _nrm2(v):
    """Scaled BLAS 2-norm of a vector.

    ``cupy.linalg.norm`` forms the sum of squares in the working precision
    and so carries only half the exponent range of its argument: in
    complex64 it returns 0 for ``1e-30 * e1`` and inf for ``1e30 * e1``,
    both perfectly ordinary vectors.  ``nrm2`` is the scaled BLAS norm,
    and the one the shipped ``eigsh`` uses.

    The contiguity guard is not decoration.  ``cupy.cublas.nrm2`` passes
    ``incx=1`` whatever the argument's stride is, so a strided vector, such
    as one column of a C-ordered ``(n, k)`` block of Ritz vectors, or
    whatever a caller's operator chose to return, would be read as if it
    were contiguous and the norm would be silently wrong.
    """
    if not v.flags.c_contiguous:
        v = cupy.ascontiguousarray(v)
    return float(cublas.nrm2(v))


def _true_residual_check(matvec, w, x, thresh, ncv, stats):
    """Worst ``||A x_i - w_i x_i||`` against that pair's own threshold.

    Returns ``(ratio, residual, threshold)`` for the worst pair, by ratio,
    so a pair that passed cannot mask one that did not.  Costs one matvec
    per returned pair, once.

    The threshold is the pair's own, widened by ``4 * ncv``.  It has to be
    widened at all because ``thresh`` bounds the Ritz ESTIMATE, which is
    read off the projected matrix, while this is the residual of a Ritz
    vector formed explicitly as ``V s`` and then put through the operator,
    so it carries the rounding of both.

    The factor is measured, not chosen.  Across the test suite the ratio at
    ``ncv`` alone separates into two populations with nothing in between:
    1.07 and 1.3 on solves whose residual is at roundoff, then 9.5, 12.5,
    94 and 727 on solves that deliberately force a breakdown and come back
    with a relative residual near a percent.  Four sits between them, 3x
    above the worst roundoff case and 2.4x below the weakest real one.  That
    second margin is thin, and a matrix that lands between 1.3 and 9.5 would
    be reported either way; the factor is set where the measurements put it,
    which is the best that can be said for it.  The case this check exists
    for sits at 35 with the factor applied, so the detection survives.

    ``ncv == n`` is the common source of the roundoff population: the last
    step exhausts the Krylov space, so the reseed that follows cannot add to
    it and the basis column it writes is amplified roundoff.
    """
    worst = (-1.0, 0.0, 0.0)
    for i in range(w.size):
        xi = x[:, i]
        axi = matvec(xi)
        if axi.dtype != x.dtype:
            axi = axi.astype(x.dtype)
        stats['matvecs'] += 1
        res = _nrm2(axi - complex(w[i]) * xi)
        bar = float(thresh[i]) * 4.0 * max(ncv, 1)
        if bar > 0.0:
            ratio = res / bar
        else:
            ratio = numpy.inf if res > 0.0 else 0.0
        if ratio > worst[0]:
            worst = (ratio, res, bar)
    return worst


def _orth_retained(Skeep):
    """Orthonormal basis for the span of the retained Ritz coefficients.

    Retained Ritz vectors of a clustered spectrum can be numerically
    dependent, so this has to be rank-revealing: the restart relation is
    stated for a basis of their span, and a factorization that is not
    rank-revealing does not give one.

    SciPy's pivoted QR when it is installed, and ``numpy.linalg.svd`` when it
    is not, since numpy has no pivoted QR and ``eigen`` must not take a hard
    SciPy dependency on its main path.  Plain QR was measured here first and
    is wrong: without pivoting ``diag(R)`` is not ordered, and neither a
    prefix nor a mask over it recovers the span.  On the columns
    ``[e1, e1 + delta*e2, (e2 + e3)/sqrt(2)]`` with delta under the cutoff, a
    mask keeps the first and third Q columns, which are e1 and e3, and drops
    the e2 direction that the third column genuinely needs.  Both the
    singular values and the pivoted ``diag(R)`` are nonincreasing, so a
    prefix is correct for both of the factorizations kept here.

    The truncation has never fired in any measurement taken on this code, on
    any matrix.  It is insurance.
    """
    if _scipy_available:
        Q, R, _ = scipy.linalg.qr(Skeep, mode='economic', pivoting=True)
        d = numpy.abs(numpy.diag(R))
    else:
        Q, d, _ = numpy.linalg.svd(Skeep, full_matrices=False)
    tol_rank = max(Skeep.shape) * numpy.finfo(d.dtype).eps
    dmax = float(d.max()) if d.size else 0.0
    r = int(numpy.sum(d > tol_rank * dmax)) if dmax > 0.0 else 1
    return Q[:, :max(r, 1)]


def _ritz_vectors(S, idx, V, ncv, dtype):
    """Rotate the kept Ritz coefficients back onto the Arnoldi basis.

    Skipped entirely when ``return_eigenvectors`` is False.  It is one
    ``(k, ncv) @ (ncv, n)`` product at whichever break ends the loop and not
    per sweep, so the waste was bounded, but it is work whose only consumer
    is a return value the caller said it does not want.
    """
    Sk = cupy.asarray(S[:, idx], dtype=dtype)
    return (Sk.T @ V[:ncv]).T


def _eigs_core(matvec, n, k, which, ncv, tol, maxiter, v0, dtype,
               extra, rng, want_x=True):
    eps = numpy.finfo(numpy.dtype(dtype).type(0).real.dtype).eps
    if tol == 0:
        tol = eps
    # n * eps, CAPPED. The n is the deterministic worst case for the
    # roundoff in a length-n inner product, and uncapped it is unusable at
    # scale: in complex64 it reaches 1.5e-02 at n = 1.3e+05 and 1 at
    # n = 2**23, where every column is declared a breakdown, the whole basis
    # is reseeded from noise and the factorization stops describing A at all.
    # Past some size the linear bound is simply not a credible model of the
    # roundoff, and 1024 is where it is cut: that holds the threshold at
    # 1.2e-04 in single precision and 2.3e-13 in double, still unambiguously
    # at roundoff level.
    #
    # The cap and not a slower growth law. sqrt(n) * eps is the statistical
    # growth of the same sum and was measured instead: at n = 30 it is 5.5
    # eps, and that is too TIGHT to catch a genuine breakdown in single
    # precision, where the roundoff on one column of the 'spread' matrix of
    # TestEigsBreakdownScale lands between 5.5 and 30 eps. The count then
    # splits 14 in single against 15 in double, which is the precision
    # dependence that test exists to refuse. Capping leaves every n below
    # 1024 exactly as measured and changes only the regime where the old rule
    # had no defense. See
    # test_a_legitimate_small_beta_survives_at_large_n, which keeps a genuine
    # Krylov direction whose beta is 4.8e-03 of its column at n = 2**20 in
    # single precision.
    break_eps = eps * min(max(n, 1), 1024)

    V = cupy.zeros((ncv + 1, n), dtype=dtype)
    H = cupy.zeros((ncv + 1, ncv), dtype=dtype)
    stats = {'matvecs': 0, 'restarts': 0, 'breakdowns': 0, 'iters': 0}

    if v0 is None:
        u = _default_v0(n, dtype, rng)
    else:
        u = cupy.asarray(v0, dtype=dtype).ravel()
        if u.size != n:
            raise ValueError('v0 must have length {} (actual: {})'
                             .format(n, u.size))
    # _nrm2: a sum-of-squares norm overflows on a perfectly good v0, and
    # float64 1e200 * ones gives inf, V[0] comes out zero and the whole basis
    # with it.
    u_norm = _nrm2(u)
    if u_norm == 0.0:
        raise ValueError('v0 must be nonzero')
    V[0] = u / u_norm

    r = 0
    stats['iters'] = ncv
    converged = False
    w_k = x_k = None

    while True:
        _arnoldi(matvec, V, H, r, ncv, dtype, stats, break_eps, rng)
        # ||f||, the residual norm, is the last subdiagonal of H. V[ncv] is
        # already normalized, so its norm is 1 and carries no information.
        f_norm = float(abs(cupy.asnumpy(H[ncv, ncv - 1])))

        Hs = cupy.asnumpy(H[:ncv, :ncv])
        # Scaled before the eigensolve and the eigenvalues scaled back,
        # by a POWER OF TWO, which is exact in binary floating point in both
        # directions: what comes back is the spectrum of Hs itself and not
        # the spectrum of a rounded copy of it.
        #
        # Scaling at all is what keeps the host eigensolver away from the
        # ends of the exponent range. numpy 2.3.5 on OpenBLAS-LAPACK 3.9.0
        # answers a complex128 Hs at 1e+/-200 with eigenvalues SATURATED at
        # 8.209520e-139 and 1.819088e+138 whatever the scale of the
        # argument it was handed, which is a wrong spectrum and not a loss
        # of accuracy, and is what restricted TestEigsExtremeScale to
        # float32 before this.
        #
        # Dividing by hmax itself, which this did first, rounds every entry
        # instead, and that backward perturbation of about eps * ||Hs|| is
        # not free on a matrix whose eigenvalues are ill-conditioned: on the
        # complex64 n = 40 Grcar of TestEigsNonNormal, where cond(V) is
        # 2.8e+06, it took the worst 'LR' residual from 0.15 to 1.31 times
        # that test's bound. With a power of two all 16 of that test's
        # dtype-by-which combinations return what they returned before any
        # scaling existed.
        hmax = float(numpy.abs(Hs).max()) if Hs.size else 0.0
        p2 = (float(numpy.ldexp(1.0, int(numpy.frexp(hmax)[1])))
              if hmax > 0.0 else 0.0)
        if p2 > 0.0 and numpy.isfinite(p2):
            w_all, S = numpy.linalg.eig(Hs / p2)
            w_all = w_all * p2
        else:
            # hmax is zero, or subnormal enough that its power of two is
            # not representable. A zero Hs has a zero spectrum regardless.
            w_all, S = numpy.linalg.eig(Hs)
        res_all = f_norm * numpy.abs(S[ncv - 1, :])
        order = _metric(w_all, which)
        idx = order[:k]

        # Per-pair relative residual, as the shipped eigsh has done since
        # cupy/cupy#10486, with the floor carrying ||A|| and sitting outside
        # tol. ARPACK's floor is the dimensionless eps**(2/3) inside tol,
        # which assumes ||A|| is of order one: on a rank-4 matrix at
        # ||A|| = 6.2e+06 that asks a Ritz value at zero for a residual of
        # 8e-27, far under the eps * ||A|| roundoff can deliver, and the
        # solve then restarts until a large-magnitude ghost clears its own
        # loose test and is returned as converged.
        # Frobenius, which is what numpy.linalg.norm gives a 2-D array, and
        # not the spectral norm ||A|| conventionally denotes. It can sit a
        # factor of up to sqrt(ncv) above ||H||_2, about 4.5 at ncv = 20, so
        # the floor is loose by that much for Ritz values near zero. Left
        # loose deliberately: the floor exists to stop the ARPACK failure
        # described above, where too TIGHT a floor is what returns ghosts,
        # and a spectral norm would cost an SVD per sweep beside the eig.
        # eigsh reaches its own estimate differently, by an accumulated
        # row-sum bound, so what the two share is the structure and not the
        # estimator.
        # No floor under this. Clamping it to eps makes the first term an
        # ABSOLUTE eps**2, so on an A scaled far below unit norm the test
        # stops scaling with the problem: at 1e-40 a float64 four-node path
        # passed its first sweep with a 12.6% error in the eigenvalue. A zero
        # norm needs no guard either, since res_all is then zero as well and
        # the comparison holds at zero on both sides.
        # Scaled before the norm, for the reason given for beta: a complex64
        # Hs whose largest entry is 1e-25 has a Frobenius norm of exactly 0
        # once the squares underflow, and the floor this term carries then
        # disappears instead of merely being loose.
        # hmax is the one computed above, for the eigensolve.
        anorm = (float(numpy.linalg.norm(Hs / hmax)) * hmax
                 if hmax > 0.0 else 0.0)
        thresh = numpy.maximum(eps * anorm, tol * numpy.abs(w_all[idx]))
        if numpy.all(res_all[idx] <= thresh):
            w_k = w_all[idx]
            # The Ritz estimate ||f|| * |S[ncv-1, i]| is only a residual for
            # the pair if the Arnoldi relation holds, and a breakdown reseed
            # is exactly where it does not: the reseed replaces the residual
            # direction and leaves the measured coupling behind in H, so the
            # estimate can read at roundoff while the true residual sits at
            # that coupling. On float32 with n = 1024,
            # A = (e0 + 5e-5 * e1) e0^T and v0 = e0, the first step reseeds
            # and every later estimate is zero, so the solve used to return
            # silently at a true residual of 7e-5 against its own threshold
            # of 1.2e-07.
            #
            # So the estimate is checked against the thing it estimates,
            # but only on a solve that actually reseeded, and once. That
            # costs k matvecs and, when return_eigenvectors is False, the
            # one Ritz-vector product that would otherwise be skipped.
            # Iterating instead of stopping was considered and rejected: the
            # stale coupling is structural, not transient, so a further
            # sweep reports convergence again and the only thing spent is
            # the caller's operator.
            need_x = want_x or bool(stats['breakdowns'])
            x_all = (_ritz_vectors(S, idx, V, ncv, dtype) if need_x else None)
            converged = True
            if stats['breakdowns']:
                ratio, res, bar = _true_residual_check(
                    matvec, w_k, x_all, thresh, ncv, stats)
                if ratio > 1.0:
                    converged = False
                    stats['true_res'] = res
                    stats['true_thresh'] = bar
            x_k = x_all if want_x else None
            break
        if stats['iters'] >= maxiter:
            # The pair with the worst residual-to-threshold RATIO, and its
            # own threshold. Reporting the largest absolute residual instead
            # can name a pair that passed: with residuals [0.1, 0.001]
            # against thresholds [1, 1e-06] the largest residual is the one
            # that met its test, and the failure is the other one. A zero
            # threshold cannot be divided by, and a zero residual against it
            # has already passed, so it maps to a ratio of zero.
            safe = numpy.where(thresh > 0.0, thresh, numpy.inf)
            worst = int(numpy.argmax(res_all[idx] / safe))
            stats['res_max'] = float(res_all[idx][worst])
            stats['thresh_at_res_max'] = float(thresh[worst])
            w_k = w_all[idx]
            if want_x:
                x_k = _ritz_vectors(S, idx, V, ncv, dtype)
            break

        r = _restart(H, V, ncv, k, extra, f_norm, dtype, Hs, S, res_all,
                     order)
        V[r] = V[ncv]
        stats['restarts'] += 1
        stats['iters'] += ncv - r

    stats['converged'] = converged
    return w_k, x_k, stats


def _opinv(a, sigma, n, dtype):
    """``(A - sigma I)^{-1}`` as a callable.

    A sparse ``a`` goes through :func:`cupyx.scipy.sparse.linalg.splu`, which
    LU-decomposes on the host via scipy and is therefore not accelerated; the
    triangular solves it feeds do run on the device.  A dense ``a`` is
    factorized on the device with :func:`cupyx.scipy.linalg.lu_factor`.  Both
    are what the shipped ``eigsh`` does for its own ``sigma`` path, so the
    cost model is already upstream.
    """
    if sigma == 0:
        # Skip the shift entirely. Subtracting an explicit zero diagonal
        # would only add stored zeros to the pattern. lu_factor copies its
        # argument unless overwrite_a is set, so handing it `a` is safe.
        shifted = a.tocsc() if issparse(a) else a
    elif issparse(a):
        shifted = (a - sigma * identity(n, dtype=dtype,
                                        format='csr')).tocsc()
    else:
        shifted = a - sigma * cupy.eye(n, dtype=dtype)

    if issparse(shifted):
        try:
            return splu(shifted).solve
        except RuntimeError as exc:
            # Only the exactly-singular factorization becomes the sigma
            # message. splu raises RuntimeError for an absent scipy as well,
            # which moving sigma cannot fix, and rewriting that as 'sigma is
            # an eigenvalue' sends the caller after the wrong thing. SuperLU
            # is the one that says 'singular', so the discriminator is its
            # message and not the type.
            if 'singular' not in str(exc).lower():
                raise
            raise _singular(sigma, exc)

    with warnings.catch_warnings():
        # lu_factor warns on a zero pivot and returns the factors anyway, and
        # the check below is what turns that into the documented error. The
        # warning has to be suppressed for exactly this call: the docstring
        # tells callers to set simplefilter('error', RuntimeWarning) to get
        # scipy's refusal on nonconvergence, and under that setting the
        # warning would abort here before the automatic 'SM' shift could try
        # another one, and would surface as the wrong exception type for an
        # explicit sigma.
        warnings.filterwarnings('ignore', message='Diagonal number',
                                category=RuntimeWarning)
        lu_piv = lu_factor(shifted)
    # cupyx.scipy.linalg.lu_factor only WARNS on an exactly singular matrix
    # and returns the factors anyway, so the documented RuntimeError has to
    # be raised here: otherwise a dense A with sigma at an eigenvalue runs on
    # into triangular solves against a zero pivot and surfaces as a failed
    # projected eigensolve. An exact zero on the diagonal of U is the same
    # condition getrf reports in dev_info, read back with one O(n) copy.
    if not bool((cupy.diagonal(lu_piv[0]) != 0).all()):
        raise _singular(sigma, RuntimeError(
            'lu_factor reported a zero pivot (exactly singular U)'))

    def solve(b):
        return lu_solve(lu_piv, b)
    return solve


def _opinv_applies(matvec, n, dtype):
    """Whether ``(A - sigma I)^{-1}`` stays in range when it is applied.

    A nonzero pivot is not enough.  The resolvent of a defective ``A`` grows
    like ``1 / |sigma| ** m`` in the size ``m`` of the Jordan block, so the
    smallest shift that factorizes is also the one most likely to overflow.
    On the float32 6x6 nilpotent Jordan block the ``eps * scale`` shift
    factorizes with nonzero pivots and then applies at 3.5e+41, past the
    complex64 range, so Arnoldi gets inf and the projected eigensolve
    returns nan.

    Two power-iteration steps from a unit probe: the first measures the
    growth a generic vector sees, the second the direction the Krylov basis
    turns toward once it has one application behind it.  On that Jordan
    block the first step already returns inf at the shift this rejects and
    2.4e+20 at the one it accepts.
    """
    u = cupy.full((n,), 1.0 / numpy.sqrt(n), dtype=dtype)
    for _ in range(2):
        y = matvec(u)
        if not bool(cupy.isfinite(y).all()):
            return False
        nrm = _nrm2(y)
        if nrm == 0.0:
            # Nothing to carry into the next step. A zero start vector is a
            # breakdown, which the reseed path already handles.
            break
        u = y / nrm
    return True


def _is_matrix_operator(a):
    """A ``MatrixLinearOperator``, i.e. an operator that carries its matrix.

    Shift-invert needs the matrix itself, so this unwraps the one operator
    class that still has one.
    """
    return isinstance(a, _interface.MatrixLinearOperator)


class _SingularShift(RuntimeError):
    """``A - sigma I`` is exactly singular.

    A ``RuntimeError`` subclass, so the documented behaviour is unchanged for
    a caller catching ``RuntimeError``; the subclass exists only so the
    automatic ``which='SM'`` shift can tell this failure apart from the other
    reasons a factorization can refuse.
    """


def _singular(sigma, exc):
    return _SingularShift(
        'the shifted matrix A - sigma * I is exactly singular, so sigma={} '
        'is an eigenvalue of A. Move sigma slightly or pass OPinv. '
        '(original: {})'.format(sigma, exc))


def _complex_matvec(op, dtype):
    """``op`` as a callable that takes and returns the work dtype.

    The Arnoldi basis is complex whatever ``A`` is (see ``_work_dtype``), so
    a real ``op`` has to meet a complex argument somewhere.

    A concrete matrix is promoted ONCE here.  Left real, it is converted on
    every single matvec instead, which is O(n**2) on a dense A and O(nnz) on
    a sparse one, per step.  The peak memory is the same either way, since
    the per-call conversion allocates that second copy too; what promotion
    costs is holding it for the whole solve.

    An operator or a bare callable cannot be promoted, and a real one that
    casts its argument, as a real ``splu(...).solve`` does, silently drops
    the imaginary part and applies the wrong operator.  So a real one is
    applied to the real and imaginary parts separately and recombined, which
    is exactly linearity and is also what a complex matvec against a real
    matrix does internally.  That is two calls into the operator for one
    Arnoldi step, and ``stats['matvecs']`` keeps counting A-applications
    rather than calls.  A callable carrying no dtype is handed the complex
    vector and has to accept it; this is documented on ``OPinv``.
    """
    if isinstance(op, _interface.MatrixLinearOperator):
        op = op.A
    if isinstance(op, cupy.ndarray) or issparse(op):
        mat = op.astype(dtype) if op.dtype != dtype else op
        if issparse(mat) and mat.format not in ('csr', 'csc'):
            # COO and DIA have no matvec of their own and convert to CSR
            # inside every multiplication, so leaving the format alone pays
            # that conversion once per Arnoldi step instead of once per
            # solve. test_sparse covers COO.
            mat = mat.tocsr()
        return lambda v: mat @ v

    mv = op.matvec if hasattr(op, 'matvec') else op
    if not callable(mv):
        raise TypeError(
            'OPinv must be a matrix, a LinearOperator or a callable '
            '(actual: {})'.format(type(op).__name__))
    op_dtype = getattr(op, 'dtype', None)
    if op_dtype is None or numpy.dtype(op_dtype).kind == 'c':
        return mv

    def matvec(v):
        # ascontiguousarray: v.real and v.imag are strided views into the
        # interleaved complex buffer, and an operator is entitled to assume
        # a contiguous argument.
        re = cupy.asarray(mv(cupy.ascontiguousarray(v.real)), dtype=dtype)
        im = cupy.asarray(mv(cupy.ascontiguousarray(v.imag)), dtype=dtype)
        return re + 1j * im
    return matvec


def eigs(a, k=6, *, which='LM', v0=None, ncv=None, maxiter=None, tol=0,
         sigma=None, M=None, Minv=None, OPinv=None, OPpart=None,
         return_eigenvectors=True, rng=None):
    """
    Find ``k`` eigenvalues and eigenvectors of the square matrix ``A``.

    Solves ``Ax = wx``, the standard eigenvalue problem for ``w``
    eigenvalues with corresponding eigenvectors ``x``. ``A`` is general:
    it need not be symmetric or Hermitian, so ``w`` and ``x`` are complex
    in general even for a real ``A``.

    Args:
        a (ndarray, spmatrix or LinearOperator): A square matrix with
            dimension ``(n, n)``. ``a`` must be :class:`cupy.ndarray`,
            :class:`cupyx.scipy.sparse.spmatrix` or
            :class:`cupyx.scipy.sparse.linalg.LinearOperator`.
        k (int): The number of eigenvalues and eigenvectors to compute.
            Must be ``1 <= k < n``.
        which (str): 'LM', 'SM', 'LR', 'SR', 'LI' or 'SI'.
            'LM': finds ``k`` largest (in magnitude) eigenvalues.
            'SM': finds ``k`` smallest (in magnitude) eigenvalues, through
            shift-invert about 0 (plain Arnoldi does not converge to the
            smallest / interior eigenvalues). The shift is nudged slightly
            below 0, so a singular ``a`` still factorizes. ``a`` must be a
            sparse matrix or a dense array, or ``OPinv`` must be supplied.
            Cannot be combined with ``sigma``.
            'LR' / 'SR': finds the ``k`` eigenvalues with largest / smallest
            real part.
            'LI' / 'SI': finds the ``k`` eigenvalues with largest / smallest
            imaginary part, signed, as in SciPy.
            When ``sigma`` is given, ``which`` selects among the transformed
            values ``1 / (w - sigma)``, as in SciPy, so 'LM' gives the ``k``
            eigenvalues nearest ``sigma``.

        v0 (ndarray): Starting vector for iteration. If ``None``, a random
            unit vector drawn from ``rng`` is used.
        ncv (int): The number of Arnoldi vectors generated. An explicit
            value is floored at ``2 * k + 1``, ARPACK's recommended minimum,
            and capped at ``n``. If ``None``, ``min(n, max(2 * k + 1, 20))``
            is used. Note that :func:`eigsh` floors an explicit ``ncv`` at
            ``k + 2`` instead, and :func:`scipy.sparse.linalg.eigs` accepts
            any ``ncv > k + 1``, so a thin ``ncv`` that those two honor is
            widened here.
        maxiter (int): Maximum number of Arnoldi update iterations, counted
            in single Arnoldi steps and not in restarts. This follows
            :func:`eigsh` and differs from
            :func:`scipy.sparse.linalg.eigs`, which counts restarts. If
            ``None``, ``10 * n`` is used. The budget is tested once per
            sweep and not inside one, so the count can overrun it by up to
            one sweep: the first sweep is always the full ``ncv`` steps,
            which is what ``maxiter`` below ``ncv`` buys, and a later sweep
            adds ``ncv - r`` steps whether or not they all fit. Use ``ncv``
            to bound the work of a single sweep against an expensive
            operator.
        tol (float): Relative tolerance for each Ritz residual, compared
            against ``tol * |w|`` for that pair with a floor at
            ``eps * ||A||``, so a Ritz value near zero does not ask for a
            residual below what roundoff can deliver. :func:`eigsh` and
            ARPACK instead put a dimensionless ``eps ** (2/3)`` floor
            inside ``tol``. In shift-invert mode this applies to the
            transformed problem. If ``0``, machine precision is used.
        sigma (float or complex): If not ``None``, find eigenvalues near
            ``sigma`` using shift-invert mode: the Arnoldi iteration is run
            on ``(A - sigma * I)^{-1}`` and the values are mapped back by
            ``w = sigma + 1 / w_inv``. Unlike :func:`eigsh` the real part is
            not taken, since the eigenvalues of a general ``A`` are genuinely
            complex. ``A`` must then be a sparse matrix or a dense array (so
            that ``A - sigma * I`` can be factorized) unless ``OPinv`` is
            given.
        M (ndarray or spmatrix): Accepted for signature compatibility with
            :func:`scipy.sparse.linalg.eigs`. The generalized eigenproblem
            is not implemented, so any value other than ``None`` raises
            :class:`NotImplementedError`.
        Minv (ndarray or spmatrix): Accepted for signature compatibility
            with :func:`scipy.sparse.linalg.eigs`; any value other than
            ``None`` raises :class:`NotImplementedError`.
        OPinv (LinearOperator, matrix or callable): Applies
            ``(A - sigma * I)^{-1}``, used in shift-invert mode instead of
            factorizing ``A - sigma * I``. Required when ``sigma`` is given
            and ``A`` is a :class:`~cupyx.scipy.sparse.linalg.LinearOperator`
            that carries no matrix. A matrix or an operator with a real
            dtype is applied to the real and imaginary parts of the
            iteration vector separately, so a real factorization stays
            usable; a bare callable carries no dtype to inspect and must
            therefore accept a complex vector itself.
        OPpart: Accepted for signature compatibility with
            :func:`scipy.sparse.linalg.eigs`; any value other than ``None``
            raises :class:`NotImplementedError`. SciPy offers it to keep a
            real shift-invert iteration in real arithmetic. This function
            works in complex arithmetic throughout, so the real/imaginary
            split has nothing to select.
        return_eigenvectors (bool): If ``True``, returns eigenvectors in
            addition to eigenvalues.
        rng (int or generator): Source of every random draw this function
            makes: the default start vector when ``v0`` is ``None``, and the
            fresh direction a breakdown restart needs, which is why ``v0``
            does not make it unused. ``None`` (the default) draws from a
            fresh :func:`cupy.random.default_rng`, so repeated calls start
            differently, as in :func:`scipy.sparse.linalg.eigs`. Pass an int
            for a reproducible start, or a
            :class:`cupy.random.Generator` or
            :class:`cupy.random.RandomState` to use and advance that object.
            Anything else raises :class:`TypeError`, and in particular the
            draw never follows :func:`cupy.random.seed`.

    Returns:
        tuple:
            If ``return_eigenvectors is True``, it returns ``w`` and ``x``
            where ``w`` is eigenvalues and ``x`` is eigenvectors. Otherwise,
            it returns only ``w``. Both are complex, and both are
            :class:`cupy.ndarray`, even though the projected eigenproblem
            that produces them is solved on the host.

            The pairs come back best-first under the criterion that selected
            them: descending ``|w|`` for ``'LM'`` and ascending for
            ``'SM'``, descending real part for ``'LR'`` and ascending for
            ``'SR'``, likewise on the imaginary part for ``'LI'`` and
            ``'SI'``. With an explicit ``sigma`` that criterion applies to
            the shift-inverted spectrum and not to ``A``, so ``'LM'`` comes
            back by increasing distance from ``sigma`` while the other five
            order on the transformed values. ``x[:, i]`` always goes with
            ``w[i]``. :func:`scipy.sparse.linalg.eigs` promises no order, so
            do not rely on this to match it.

    Raises:
        RuntimeError: If ``sigma`` lands on an eigenvalue of ``A``, so that
            ``A - sigma * I`` is exactly singular and cannot be factorized.
            Placing a shift where the spectrum is believed to be makes this
            an easy mistake, so the underlying factorization error is
            re-raised naming the cause. An explicit ``sigma`` is never
            perturbed to avoid it: moving the caller's shift would answer a
            different question. Only the automatic shift behind
            ``which='SM'``, which the caller never named, is nudged.

    .. seealso:: :func:`scipy.sparse.linalg.eigs`

    .. note::
        This function uses thick-restart Arnoldi, the nonsymmetric
        counterpart of the thick-restart Lanczos that :func:`eigsh` uses.
        Each restart retains the wanted Ritz vectors plus a margin of
        further ones, re-orthonormalizes them by QR, and rebuilds the
        Hessenberg from the rotated basis.

    .. note::
        Reaching ``maxiter`` raises a :class:`RuntimeWarning` carrying the
        largest Ritz residual reached and the threshold it fell short of,
        and the Ritz values are still returned. They may be accurate
        eigenvalues that are not the ``k`` requested ones, with no residual
        large enough to mark them. It is a warning and not an error because
        a defective eigenvalue cannot meet any relative tolerance, so a
        refusal would withhold values that are correct to the
        ``eps ** (1/m)`` splitting law. To get the behavior of
        :func:`scipy.sparse.linalg.eigs`, which raises
        ``ArpackNoConvergence``, promote it with
        ``warnings.simplefilter('error', RuntimeWarning)``. :func:`eigsh`
        does not signal this case at all.

        A second :class:`RuntimeWarning` covers a different stop. A
        breakdown, where the residual direction vanishes into the space
        already spanned, is restarted on a fresh direction, which leaves the
        measured coupling in the projected matrix describing a direction
        that is no longer there. The Ritz residual estimate can then read
        low for a pair whose true residual does not. On a solve that
        reseeded, the estimate is therefore checked once against
        ``||A x - w x||`` itself, and this warning carries both numbers when
        they disagree. It costs ``k`` extra applications of the operator on
        those solves and none on any other.

    .. note::
        ``which='SM'`` on a SINGULAR ``a`` returns the zero eigenvalue to
        full accuracy and the rest of the ``k`` less accurately than usual.
        The shift has to sit off the origin for ``a - sigma * I`` to
        factorize at all, which sends the zero eigenvalue to ``1 / sigma``;
        the transformed spectrum then spans that range and the
        ``eps * ||A||`` floor on the transformed problem grows with it, so
        the pairs that are not nearest the shift are free to move inside the
        floor. On ``diag(0 .. 29)`` with ``k=2`` the zero is exact and the
        pair at ``1.0`` comes back as ``1.0119``. Pass ``sigma`` explicitly,
        further from the origin, to recover those pairs: ``sigma=-1e-08``
        gives ``1.0`` to ``3e-11`` on that matrix. A nonsingular ``a`` is
        unaffected, since its shift stays at the origin.

    .. note::
        A nonsymmetric eigenvalue need not be well conditioned, and no
        iterative method can recover one that is not. On a matrix whose
        eigenvector basis is severely ill conditioned (a Toeplitz
        ``T(1, -2, 0.2)``, say, where the eigenvector matrix
        scales like ``(a / c) ** (j / 2)``) the eigenvalues carry condition
        numbers of order ``1e+15`` at ``n = 400``, and dense LAPACK on the
        host disagrees with the analytic closed form by ``2.4e-01`` on that
        same matrix.
        Such a spectrum is not numerically meaningful in double precision,
        so this function returning nothing useful on one is a property of
        the problem. ``eigsh`` has no analogue of this: a Hermitian
        eigenvalue is always perfectly conditioned.

    .. note::
        Selection on a clustered boundary is the weak point. When the gap
        between the ``k``-th and ``(k + 1)``-th eigenvalue is tiny, the
        values returned are accurate but may not be the ``k`` extremal ones,
        and nothing in the projected problem can detect it: an eigenvalue
        that never entered the Krylov space is not among the Ritz values, so
        the separation between those that are present is genuinely clean.
        ``sigma`` placed near the boundary is the remedy. Convergence of
        ``which='LR'`` on a strongly non-normal matrix is also erratic in
        ``ncv``, so a failure to converge is worth retrying at another
        ``ncv`` before it is read as a property of the matrix.

    .. note::
        In shift-invert mode (``sigma`` is not ``None``, which
        ``which='SM'`` also selects), where ``A - sigma * I`` is factorized
        depends on the input type. A sparse ``a`` goes through
        :func:`cupyx.scipy.sparse.linalg.splu`, which LU-decomposes on the
        CPU using ``scipy.sparse.linalg.splu`` and is therefore not
        accelerated on the GPU. A dense ``a`` is factorized on the GPU with
        :func:`cupyx.scipy.linalg.lu_factor`. The triangular solves that the
        Arnoldi iteration performs are done on the GPU in both cases. Pass
        ``OPinv`` to supply your own operator instead.

    .. warning::
        ``which='LI'`` and ``'SI'`` select on the signed imaginary part, and
        are degenerate wherever the target eigenvalues tie at an imaginary
        part of zero. That covers an entirely real spectrum, where every
        eigenvalue ties, and also a rank-deficient matrix, where the zero
        eigenvalues tie among themselves while the rest of the spectrum is
        complex. Which of the tied values is returned is not specified.

    .. note::
        On real input :func:`scipy.sparse.linalg.eigs` runs ARPACK's real
        nonsymmetric driver, which returns eigenvalues in conjugate pairs
        and so cannot return a set that is not closed under conjugation.
        This function runs in complex arithmetic throughout, so ``'LI'``
        and ``'SI'`` can return one half of a conjugate pair. Casting the
        input to a complex dtype makes SciPy agree.

    """
    if M is not None:
        raise NotImplementedError('M is not supported')
    if Minv is not None:
        raise NotImplementedError('Minv is not supported')
    if OPpart is not None:
        raise NotImplementedError(
            'OPpart is not supported: eigs runs in complex arithmetic')

    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError('expected a square matrix (actual: {})'
                         .format(a.shape))
    n = a.shape[0]
    # Validate before the shift-invert dispatch, so a bad dtype, k or which
    # reports against 'a' instead of surfacing out of the factorization as an
    # error about OPinv. Same order as eigsh.
    if numpy.dtype(a.dtype).char not in 'fdFD':
        raise TypeError('unsupported dtype (actual: {})'.format(a.dtype))
    if k <= 0:
        raise ValueError('k must be greater than 0 (actual: {})'.format(k))
    if k >= n:
        raise ValueError('k must be smaller than n (actual: {})'.format(k))
    if which not in ('LM', 'SM', 'LR', 'SR', 'LI', 'SI'):
        raise ValueError('which must be LM, SM, LR, SR, LI or SI '
                         '(actual: {})'.format(which))

    auto_shift = False
    if which == 'SM':
        if sigma is not None:
            raise ValueError("which='SM' cannot be combined with sigma; pass "
                             "sigma alone to find the eigenvalues near it")
        # scipy and eigsh both reach the smallest magnitude through a shift
        # at the origin, not by iterating on A itself.
        sigma, which, auto_shift = 0.0, 'LM', True

    if OPinv is not None and sigma is None:
        raise ValueError('OPinv requires sigma')

    dtype = _work_dtype(a.dtype)
    if ncv is None:
        ncv = min(n, max(2 * k + 1, 20))
    else:
        # ARPACK's own recommended minimum, and deliberately stricter than
        # both scipy (which accepts any ncv > k + 1) and eigsh (which floors
        # an explicit ncv at k + 2).
        #
        # Chosen deliberately, on ARPACK's recommendation, and not tuned.
        # The 'LI' failure that first motivated it turned out to be a
        # retention artifact: with _DEFAULT_EXTRA at 0 the same matrix is
        # correct at every ncv from k + 2 up.
        #
        # Note what the floor does to the one hazard measured at the
        # shipped retention of 16: it does not merely PERMIT ncv = 2*k + 1,
        # it raises any smaller request to exactly that value, which on the
        # magnitude-boundary matrix at k = 6 is the single ncv that
        # returned a wrong set (every ncv from 2*k + 2 up was correct
        # there). One matrix and one k, so not a law, but the floor points
        # at it and not away from it. See _DEFAULT_EXTRA.
        ncv = min(max(ncv, 2 * k + 1), n)
    if maxiter is None:
        maxiter = 10 * n
    rng = _resolve_rng(rng)

    if sigma is None:
        matvec = _complex_matvec(a, dtype)
    elif OPinv is not None:
        matvec = _complex_matvec(OPinv, dtype)
    else:
        mat = a.A if _is_matrix_operator(a) else a
        if not (isinstance(mat, cupy.ndarray) or issparse(mat)):
            raise TypeError(
                "shift-invert mode requires a sparse matrix or a dense "
                "array 'a' (to factorize A - sigma*I), or an explicit OPinv "
                "operator for (A - sigma*I)^-1")
        acast = mat.astype(dtype) if mat.dtype != dtype else mat
        if auto_shift:
            # The SMALLEST shift that both factorizes and applies in
            # the work dtype, tried in order. Factorizing is not
            # sufficient on its own; see _opinv_applies.
            #
            # A shift at 0 makes A - sigma*I singular whenever A is (graph
            # Laplacians, rank-deficient Gram matrices), which is the very
            # input 'SM' is most used for, so a shift off the origin has to
            # be available. But the nudge is scaled by the largest entry of
            # A, and 'SM' selects by distance from the shift, so a nudge that
            # is large against the smallest eigenvalues selects the wrong
            # ones: on float64 diag([-1, 0.25, 1e8, 2e8]) the sqrt(eps) nudge
            # is -2.98, nearer -1 than 0.25, and k=1 returns -1.
            #
            # Trying the origin first fixes that for a nonsingular A but not
            # for a singular one, where the origin is refused and the nudge
            # is used after all: on diag([0, -1, 0.25, 1e8, 2e8]) the zero
            # eigenvalue maps to 1/2.98 = 0.336 against 1/1.98 = 0.505 for
            # -1, so k=1 still returns -1 and misses the zero it was asked
            # for. Hence eps * scale between the two: it is 4.4e-08 on that
            # matrix, which keeps the zero eigenvalue at 2.3e+07 against 4.0
            # for 0.25 and 1.0 for -1, so the selection and the order are
            # both right. What it does not buy is accuracy for the pairs
            # that are not nearest the shift: a singular A sends its zero
            # eigenvalue to 1 / sigma, so the transformed spectrum spans
            # 1 / (eps * scale) and the eps * ||A|| floor on the transformed
            # problem grows with it. On diag(0 .. 29) with k=2 the zero
            # comes back exactly and the pair at 1.0 comes back as 1.0119,
            # which is inside that floor and so inside tol. An explicit
            # sigma further out recovers it: 3e-11 at -1e-08. Callers who
            # want the non-nearest pairs to full accuracy on a singular
            # matrix should pass sigma themselves. sqrt(eps) * scale stays
            # as the last resort, since a shift this small leaves the
            # shifted matrix conditioned at 1/eps and there are matrices
            # where only the larger one factorizes.
            # .data is the stored entries for CSR, CSC and COO and not for
            # every format: DIA stores a rectangle of diagonals, whose
            # corners fall outside the matrix. With 1e+20 parked in an
            # unused slot of diagonal +1 of dia_matrix(([[0, -1, 2, 3],
            # [1e+20, 0, 0, 0]], [0, 1]), shape=(4, 4)), whose entries are
            # diag(0, -1, 2, 3) and nothing else, max|.data| reads 1e+20
            # against a largest real entry of 3; the shift below then comes
            # out at -2.2e+04 instead of -6.7e-16, which puts -1 nearer the
            # shift than the zero and returns it for k = 1. So the scale has
            # to come from entries that are actually in A.
            if not issparse(mat):
                vals = mat
            elif mat.format in ('csr', 'csc', 'coo'):
                vals = mat.data
            else:
                vals = mat.tocsr().data
            scale = float(abs(vals).max()) if vals.size else 0.0
            scale = scale if scale > 0.0 else 1.0
            base = float(numpy.finfo(numpy.dtype(a.dtype)).eps)
            matvec = None
            refused = None
            overflowed = []
            for trial in (0.0, -base * scale,
                          -float(numpy.sqrt(base)) * scale):
                try:
                    cand = _opinv(acast, complex(trial), n, dtype)
                except _SingularShift as exc:
                    refused = exc
                    continue
                if not _opinv_applies(cand, n, dtype):
                    # Factorized on nonzero pivots and still unusable: see
                    # _opinv_applies. Taking the smallest shift that
                    # factorizes is what makes this reachable, since that is
                    # also the shift with the largest resolvent.
                    overflowed.append(trial)
                    continue
                matvec, sigma = cand, trial
                break
            if matvec is None:
                if overflowed:
                    raise RuntimeError(
                        "no automatic shift for which='SM' both factorizes "
                        'and applies in {}: (A - sigma * I)^-1 overflows at '
                        'sigma={}. Pass sigma or OPinv explicitly.'.format(
                            numpy.dtype(dtype).name,
                            ', '.join('{:.3e}'.format(t)
                                      for t in overflowed)))
                raise refused
        else:
            matvec = _opinv(acast, complex(sigma), n, dtype)

    w, x, stats = _eigs_core(matvec, n, k, which, ncv, tol, maxiter, v0,
                             dtype, _DEFAULT_EXTRA, rng,
                             want_x=return_eigenvectors)

    if sigma is not None:
        # No .real here: a nonsymmetric matrix has complex eigenvalues.
        w = complex(sigma) + 1.0 / w
        # Re-sorted for the AUTOMATIC shift only. _eigs_core returned the
        # pairs best-first under _metric applied to the shift-inverted
        # spectrum, and sigma + 1/w is elementwise, so that order survives
        # the mapping back: for an explicit sigma it is the documented one
        # and must be left alone. Re-sorting it unconditionally, which this
        # function used to do, destroys it for 'LR', 'SR', 'LI' and 'SI',
        # whose selecting criterion is not distance from sigma.
        #
        # The automatic shift is the one case where the order the caller was
        # promised is not the order the transformed problem produces. The
        # caller asked for which='SM' and is owed ascending |w|, while the
        # solve ordered by distance from a sigma that is near zero but not
        # at it, and those differ once an eigenvalue is nearer that sigma
        # than another is to the origin: on diag([0, -1, 0.25, 1e8, 2e8])
        # with k=3 the mapping back preserves [-1, 0, 0.25]. Sorting cannot
        # recover a target the selection omitted, which is what the shift
        # above is for. It only fixes the order of what did come back.
        if auto_shift:
            order_back = numpy.argsort(numpy.abs(w), kind='stable')
            w = w[order_back]
            if x is not None:
                x = x[:, cupy.asarray(order_back)]

    # The projected eigenproblem is solved on the host (numpy.linalg.eig), so
    # `w` is a host array at this point while `x` was formed on the device.
    # Return both on the device: a cupyx function must not hand back a numpy
    # array, and nothing downstream (cupy.isnan(w), cupy.sort(w), w[None, :]
    # against a device x) works if it does.
    w = cupy.asarray(w, dtype=dtype)

    if 'true_res' in stats:
        # Distinct from the maxiter stop below: the convergence test was met
        # and then contradicted by the true residual, so saying the solve
        # ran out of iterations would be wrong twice over.
        warnings.warn(
            'eigs met its convergence test after {} breakdown reseed(s), but '
            'the true residual ||A x - w x|| of {:.3e} exceeds the threshold '
            'for that pair, {:.3e}. A reseed replaces the residual direction '
            'and leaves its coupling in the projected matrix, so the Ritz '
            'estimate can read low; the values returned are the best '
            'available and may not be the k wanted ones'.format(
                stats['breakdowns'], stats['true_res'],
                stats['true_thresh']),
            RuntimeWarning, stacklevel=2)
    elif not stats['converged']:
        # A warning and not an error. Falling short of tol does not mean the
        # answer is unusable: a defective eigenvalue cannot meet any
        # relative tolerance, and what comes back on a Jordan block is still
        # correct to the eps**(1/m) splitting law. Callers who want
        # scipy's refusal get it with
        # warnings.simplefilter('error', RuntimeWarning).
        warnings.warn(
            'eigs stopped at maxiter={} with a worst Ritz residual of '
            '{:.3e} against the convergence threshold for that pair, '
            '{:.3e}; the values returned are the best available and may not '
            'be the k wanted ones'.format(
                maxiter,
                stats.get('res_max', float('nan')),
                stats.get('thresh_at_res_max', float('nan'))),
            RuntimeWarning, stacklevel=2)

    if return_eigenvectors:
        return w, x
    return w
