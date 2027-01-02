from __future__ import annotations

import string
import warnings

import numpy
try:
    import scipy.sparse
    scipy_available = True
except ImportError:
    scipy_available = False

import cupy
import cupyx

from cupy import _core
from cupy._core import _scalar
from cupy._creation import basic
from cupy_backends.cuda.api import driver
from cupy_backends.cuda.api import runtime
from cupyx.scipy.sparse import _base
from cupyx.scipy.sparse import _data as sparse_data
from cupyx.scipy.sparse import _sputils
from cupyx.scipy.sparse import _util

from cupyx.scipy.sparse import _index


class _compressed_sparse_matrix(sparse_data._data_matrix,
                                sparse_data._minmax_mixin,
                                _index.IndexMixin):

    _max_min_reduction_code = r'''
        template<typename T, typename TI> __global__
        void ${func}(T* data, TI* x, TI* y, TI length, T* z) {
            // Get the index of the block
            int tid = blockIdx.x * blockDim.x + threadIdx.x;

            // Calculate the block length
            TI block_length = y[tid] - x[tid];

            // Select initial value based on the block density
            T running_value = 0;
            if (${cond}){
                running_value = data[x[tid]];
            } else {
                running_value = 0;
            }

            // Iterate over the block and update
            for (TI entry = x[tid]; entry < y[tid]; entry++){
                if (data[entry] != data[entry]){
                    // Check for NaN
                    running_value = nan("");
                    break;
                } else {
                    // Check for a value update
                    if (data[entry] ${op} running_value){
                        running_value = data[entry];
                    }
                }
            }

            // Store in the return function
            z[tid] = running_value;
        }'''

    # Class comprehensions can use class attributes only in the first loop.
    _idx_types = ('int', 'long long')

    # Use native 64-bit integers to avoid double's precision limit.
    _minmax_value_types = ('double', 'long long', 'unsigned long long')

    _max_reduction_mod = _core.RawModule(
        code=string.Template(_max_min_reduction_code).substitute(
            func='max_reduction', op='>', cond='block_length == length'),
        name_expressions=[
            f'max_reduction<{v}, {t}>'
            for v in _minmax_value_types
            for t in ('int', 'long long')])

    _max_nonzero_reduction_mod = _core.RawModule(
        code=string.Template(_max_min_reduction_code).substitute(
            func='max_nonzero_reduction', op='>',
            cond='block_length > 0'),
        name_expressions=[
            f'max_nonzero_reduction<{v}, {t}>'
            for v in _minmax_value_types
            for t in ('int', 'long long')])

    _min_reduction_mod = _core.RawModule(
        code=string.Template(_max_min_reduction_code).substitute(
            func='min_reduction', op='<', cond='block_length == length'),
        name_expressions=[
            f'min_reduction<{v}, {t}>'
            for v in _minmax_value_types
            for t in ('int', 'long long')])

    _min_nonzero_reduction_mod = _core.RawModule(
        code=string.Template(_max_min_reduction_code).substitute(
            func='min_nonzero_reduction', op='<',
            cond='block_length > 0'),
        name_expressions=[
            f'min_nonzero_reduction<{v}, {t}>'
            for v in _minmax_value_types
            for t in ('int', 'long long')])

    # For _max_arg_reduction_mod and _min_arg_reduction_mod below, we pick
    # the right template specialization according to input dtypes at runtime.

    _argmax_argmin_code = r'''
        template<typename T1, typename TI> __global__ void
        ${func}_arg_reduction(T1* data, TI* indices, TI* x, TI* y,
                              TI length, long long* z) {
            // Get the index of the block
            int tid = blockIdx.x * blockDim.x + threadIdx.x;

            // Calculate the block length
            TI block_length = y[tid] - x[tid];

            // Select initial value based on the block density
            TI data_index = 0;
            T1 data_value = 0;

            if (block_length == length){
                // Block is dense. Fill the first value
                data_value = data[x[tid]];
                data_index = indices[x[tid]];
            } else if (block_length > 0)  {
                // Block has at least one zero. Assign first occurrence as the
                // starting reference
                data_value = 0;
                for (data_index = 0; data_index < length; data_index++){
                    if (data_index != indices[x[tid] + data_index] ||
                        x[tid] + data_index >= y[tid]){
                        break;
                    }
                }
            } else {
                // Zero valued array
                data_value = 0;
                data_index = 0;
            }

            // Iterate over the section of the sparse matrix
            for (TI entry = x[tid]; entry < y[tid]; entry++){
                if (data[entry] != data[entry]){
                    // Check for NaN
                    data_value = nan("");
                    data_index = 0;
                    break;
                } else {
                    // Check for a value update
                    if (data[entry] ${op} data_value){
                        data_index = indices[entry];
                        data_value = data[entry];
                    }
                }
            }

            // Store in the return function
            z[tid] = data_index;
        }'''

    # T1=data type, TI=index type.
    _value_typenames = (
        'bool', 'signed char', 'short', 'int', 'long long',
        'unsigned char', 'unsigned short', 'unsigned int',
        'unsigned long long', 'float', 'double',
    )
    _arg_reduction_types = [
        f'{{func}}_arg_reduction<{t1}, {ti}>'
        for t1 in _value_typenames
        for ti in ('int', 'long long')
    ]

    _max_arg_reduction_mod = _core.RawModule(
        code=string.Template(_argmax_argmin_code).substitute(
            func='max', op='>'),
        name_expressions=[
            t.format(func='max') for t in _arg_reduction_types])

    _min_arg_reduction_mod = _core.RawModule(
        code=string.Template(_argmax_argmin_code).substitute(
            func='min', op='<'),
        name_expressions=[
            t.format(func='min') for t in _arg_reduction_types])

    # TODO(leofang): rewrite a more load-balanced approach than this naive one?
    _has_sorted_indices_kern = _core.ElementwiseKernel(
        'raw T indptr, raw T indices',
        'bool diff',
        '''
        bool diff_out = true;
        for (T jj = indptr[i]; jj < indptr[i+1] - 1; jj++) {
            if (indices[jj] > indices[jj+1]){
                diff_out = false;
            }
        }
        diff = diff_out;
        ''', 'cupyx_scipy_sparse_has_sorted_indices')

    # TODO(leofang): rewrite a more load-balanced approach than this naive one?
    _has_canonical_format_kern = _core.ElementwiseKernel(
        'raw T indptr, raw T indices',
        'bool diff',
        '''
        bool diff_out = true;
        if (indptr[i] > indptr[i+1]) {
            diff = false;
            return;
        }
        for (T jj = indptr[i]; jj < indptr[i+1] - 1; jj++) {
            if (indices[jj] >= indices[jj+1]) {
                diff_out = false;
            }
        }
        diff = diff_out;
        ''', 'cupyx_scipy_sparse_has_canonical_format')

    @staticmethod
    def _input_is_1d(arg1, shape):
        """Whether the constructor arguments describe a 1-D array."""
        if _base.issparse(arg1) or _base.isdense(arg1):
            input_ndim = arg1.ndim
        elif scipy_available and scipy.sparse.issparse(arg1):
            input_ndim = arg1.ndim
        else:
            input_ndim = None
        if input_ndim is not None:
            # A whole sparse/dense input carries its own dimensionality: it
            # is 1-D only when the data is 1-D *and* no conflicting 2-D shape
            # was given.  A 2-D input with a 1-D shape (or a 1-D input with a
            # 2-D shape) is routed to the 2-D path, which rejects the bad
            # shape (via ``check_shape``) or promotes -- rather than silently
            # reinterpreting the data and corrupting it.
            return input_ndim == 1 and (shape is None or len(shape) == 1)
        if shape is not None:
            return len(shape) == 1
        if isinstance(arg1, tuple):
            if len(arg1) == 1:           # shape tuple ``(N,)``
                return True
            if len(arg1) == 2 and isinstance(arg1[1], tuple):
                return len(arg1[1]) == 1  # ``(data, (col,))``
        return False

    def __init__(self, arg1, shape=None, dtype=None, copy=False,
                 *, maxprint=None):
        from cupyx import cusparse

        if maxprint is not None:
            self.maxprint = maxprint

        if self._input_is_1d(arg1, shape):
            if 1 not in self._allow_nd and isinstance(self, _base.sparray):
                # Only csr_array supports 1-D (matching scipy); other
                # compressed *array* classes (csc_array) reject it.
                raise ValueError(
                    f'{type(self).__name__} does not support 1D input; '
                    'use a 2D shape or coo_array / csr_array')
            elif 1 in self._allow_nd:
                # (A *matrix* class with 1-D input falls through to the 2-D
                # path below, which promotes it to (1, N).)
                # Build the single-row CSR backing.  A same-format sparse
                # input is adopted directly; the canonical ``(data,
                # indices, indptr)`` 3-tuple is built via ``_from_parts``;
                # all other forms route through the 1-D-aware COO path.
                if (_base.issparse(arg1) and arg1.format == self.format
                        and (shape is None
                             or tuple(shape) == tuple(arg1.shape))):
                    # Avoid a needless CSR -> COO -> CSR round-trip.  A
                    # differing (but ndim-compatible) explicit shape is
                    # routed through the COO path below instead, which
                    # bounds-checks the indices against the new shape.
                    result = arg1.copy() if copy else arg1
                    if dtype is not None:
                        result = result.astype(dtype)
                elif isinstance(arg1, tuple) and len(arg1) == 3:
                    # Run the canonical (data, indices, indptr) input
                    # through the full 2-D constructor on the (1, N)
                    # backing, so the 1-D form gets identical validation,
                    # index-dtype selection, and casting (including the
                    # single fused indptr[0]/indptr[-1] D2H sync).  A
                    # 3-tuple is only routed here with an explicit 1-D
                    # shape (the input alone cannot imply 1-D).
                    (n,) = _util.check_shape(shape, allow_nd=self._allow_nd)
                    result = type(self)(arg1, shape=(1, n), dtype=dtype,
                                        copy=copy)
                    result._shape = (n,)
                else:
                    # The COO path already applied ``dtype``.
                    result = self._coo_container(
                        arg1, shape=shape, dtype=dtype, copy=copy).tocsr()
                sparse_data._data_matrix.__init__(self, result.data)
                self.indices = result.indices
                self.indptr = result.indptr
                self._descr = cusparse.MatDescriptor.create()
                self._shape = result._shape
                hcf = getattr(result, '_has_canonical_format', None)
                if hcf is not None:
                    self._has_canonical_format = hcf
                hsi = getattr(result, '_has_sorted_indices', None)
                if hsi is not None:
                    self._has_sorted_indices = hsi
                return

        if shape is not None:
            shape = _util.check_shape(shape)

        if _base.issparse(arg1):
            x = arg1.asformat(self.format)
            data = x.data
            indices = x.indices
            indptr = x.indptr
            # Preserve index dtype from source matrix.
            idx_dtype = indices.dtype

            if arg1.format != self.format:
                # When formats are different, all arrays are already copied
                copy = False

            if shape is None:
                shape = arg1.shape

        elif _util.isshape(arg1):
            # ``isshape`` is a pure type-check; ``check_shape`` raises
            # ``ValueError("'shape' elements cannot be negative")`` on a
            # negative dimension to match scipy's message.
            m, n = _util.check_shape(arg1)
            idx_dtype = _sputils.get_index_dtype(maxval=max(m, n))
            data = basic.zeros(0, dtype if dtype else 'd')
            indices = basic.zeros(0, idx_dtype)
            indptr = basic.zeros(self._swap(m, n)[0] + 1, dtype=idx_dtype)
            # shape and copy argument is ignored
            shape = (m, n)
            copy = False

        elif scipy_available and scipy.sparse.issparse(arg1):
            # Convert scipy.sparse to cupyx.scipy.sparse.
            # Preserve scipy's index dtype (scipy uses
            # get_index_dtype internally).
            x = arg1.asformat(self.format)
            data = cupy.array(x.data)
            idx_dtype = x.indices.dtype
            indices = cupy.array(x.indices, dtype=idx_dtype)
            indptr = cupy.array(x.indptr, dtype=idx_dtype)
            copy = False

            if shape is None:
                shape = arg1.shape

        elif isinstance(arg1, tuple) and len(arg1) == 2:
            # Note: not efficient -- constructs an intermediate COO and
            # converts.  Routes through ``self._coo_container`` (sparse-
            # array aware) so int64 indices are not downcast by
            # ``coo_matrix``'s ``check_contents`` path.
            sp_coo = self._coo_container(
                arg1, shape=shape, dtype=dtype, copy=copy)
            sp_compressed = sp_coo.asformat(self.format)
            data = sp_compressed.data
            indices = sp_compressed.indices
            indptr = sp_compressed.indptr
            idx_dtype = indices.dtype

        elif isinstance(arg1, tuple) and len(arg1) == 3:
            data, indices, indptr = arg1
            if not (_base.isdense(data) and data.ndim == 1 and
                    _base.isdense(indices) and indices.ndim == 1 and
                    _base.isdense(indptr) and indptr.ndim == 1):
                # Names both failure modes: the check rejects host inputs
                # (lists/numpy) as well as wrong-ndim arrays, so "should be
                # 1-D" alone was misleading for a valid-shaped list.
                raise ValueError(
                    'data, indices, and indptr must be 1-D cupy arrays')

            if len(data) != len(indices):
                raise ValueError('indices and data should have the same size')

            # Validate ``indptr[0] == 0`` (scipy parity) and reconcile
            # data/indices length against ``indptr[-1]``, reading both
            # ends in a single D2H transfer so construction syncs only
            # once instead of twice.  Internal construction (via
            # ``_from_parts``) always sizes data/indices exactly to
            # ``indptr[-1]`` with no trailing slack, so the trim/overshoot
            # arms only matter for user-supplied 3-tuples.
            if indptr.size > 0:
                bounds = cupy.stack(
                    (indptr[0], indptr[-1])).get()  # synchronize!
                first = int(bounds[0])
                nnz_live = int(bounds[1])
                if first != 0:
                    raise ValueError(
                        f'index pointer should start with 0 '
                        f'(got {first})')
                if nnz_live > data.size:
                    raise ValueError(
                        f'last index pointer ({nnz_live}) exceeds '
                        f'the size of data/indices ({data.size})')
                if data.size > nnz_live:
                    data = data[:nnz_live]
                    indices = indices[:nnz_live]

            # Choose int32 when all values fit, int64 otherwise.
            # ``_get_index_dtype`` on a sparray instance disables
            # ``check_contents`` and preserves the input dtype; the
            # matrix path falls through to the contents check.  When
            # ``shape`` is None, ``maxval`` is None and the contents
            # check picks the dtype.
            maxval = max(shape) if shape is not None else None
            idx_dtype = self._get_index_dtype(
                (indices, indptr), maxval=maxval, check_contents=True)

        elif _base.isdense(arg1):
            if arg1.ndim > 2:
                raise ValueError('expected dimension <= 2 array or matrix')
            elif arg1.ndim == 0 and isinstance(self, _base.sparray):
                # scipy rejects scalar (0-D) input for sparse arrays;
                # *matrix* classes keep the legacy (1, 1) promotion below.
                # scipy's exception type differs by format: csr_array (and
                # coo_array) reach a TypeError, csc_array raises ValueError
                # ("CSC arrays don't support 0D input").  Mirror that.
                if 1 in self._allow_nd:  # csr_array (supports 1-D)
                    raise TypeError(
                        f'{type(self).__name__} does not support scalar '
                        '(0-D) input; provide a 1-D or 2-D array')
                raise ValueError(
                    f'{type(self).__name__} does not support scalar (0-D) '
                    'input; provide a 2-D array')
            elif arg1.ndim == 1:
                arg1 = arg1[None]
            elif arg1.ndim == 0:
                arg1 = arg1[None, None]
            data, indices, indptr = self._convert_dense(arg1)
            idx_dtype = indices.dtype  # respect what _convert_dense chose
            copy = False
            if shape is None:
                shape = arg1.shape

        else:
            raise ValueError(
                'Unsupported initializer format')

        if dtype is None:
            dtype = data.dtype
        else:
            dtype = numpy.dtype(dtype)

        _sputils.check_data_dtype(dtype)

        data = data.astype(dtype, copy=copy)
        sparse_data._data_matrix.__init__(self, data)

        self.indices = indices.astype(idx_dtype, copy=copy)
        self.indptr = indptr.astype(idx_dtype, copy=copy)

        if shape is None:
            shape = self._swap(
                len(indptr) - 1, int(indices.max()) + 1)  # synchronize!

        major, minor = self._swap(*shape)
        if len(indptr) != major + 1:
            raise ValueError('index pointer size (%d) should be (%d)'
                             % (len(indptr), major + 1))

        self._descr = cusparse.MatDescriptor.create()
        self._shape = shape

    @classmethod
    def _from_parts(cls, data, indices, indptr, shape,
                    has_canonical_format=None,
                    has_sorted_indices=None):
        """Construct from pre-validated arrays without ``check_contents``.

        Internal API for building sparse matrices when the caller has
        already determined the correct index dtype.  ``indices`` and
        ``indptr`` must share an integer dtype and be in bounds for
        ``shape``.  The caller is responsible for the buffer
        invariant ``data.size == indices.size == int(indptr[-1])``;
        cheap shape/dtype checks below catch the easy mistakes
        without a host sync.

        Args:
            has_canonical_format (bool or None): If True or False,
                cache the flag directly to skip the lazy GPU kernel on
                first access.  None leaves the flag unset.  True
                implies ``has_sorted_indices=True``.
            has_sorted_indices (bool or None): Same semantics.
        """
        shape = _util.check_shape(shape, allow_nd=cls._allow_nd)
        if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
            raise ValueError(
                f'data, indices, and indptr must be 1-D, got ndim '
                f'{data.ndim}, {indices.ndim}, {indptr.ndim}')
        if indices.dtype != indptr.dtype:
            raise ValueError(
                f'indices and indptr must have the same dtype, '
                f'got {indices.dtype} and {indptr.dtype}')
        if has_canonical_format is True and has_sorted_indices is False:
            raise ValueError(
                'has_canonical_format=True implies sorted indices, '
                'but has_sorted_indices=False was passed')
        if data.size != indices.size:
            raise ValueError(
                f'data and indices must have the same length, '
                f'got {data.size} and {indices.size}')
        # A 1-D array is stored as a (1, N) row vector, so its major-axis
        # length is 1 (indptr == [0, nnz]).
        shape_2d = (1, shape[-1]) if len(shape) == 1 else shape
        major = shape_2d[cls._major_axis]
        if indptr.size != major + 1:
            raise ValueError(
                f'indptr has length {indptr.size}, '
                f'expected {major + 1} (major axis + 1)')
        # The shared index dtype must address both stored arrays:
        # ``indices`` holds minor-axis positions (< max(shape)) and
        # ``indptr`` holds cumulative counts (<= nnz == data.size).
        # ``prod(shape)`` is deliberately not the bound -- a genuinely
        # sparse matrix has nnz << prod(shape), so ``indptr`` never needs
        # to reach it.  (Can't fold into ``check_shape``: it depends on
        # the array dtype, not just the shape.)
        idx_max = numpy.iinfo(indices.dtype).max
        if max(shape) > idx_max:
            raise ValueError(
                f'shape {shape} too large for index dtype {indices.dtype}')
        if data.size > idx_max:
            raise ValueError(
                f'nnz {data.size} too large for index dtype {indices.dtype}')
        A = cls.__new__(cls)
        sparse_data._data_matrix.__init__(A, data)
        A.indices = indices
        A.indptr = indptr
        from cupyx.cusparse import MatDescriptor
        A._descr = MatDescriptor.create()
        A._shape = shape
        if has_canonical_format is not None:
            A._has_canonical_format = has_canonical_format
            if has_canonical_format:
                A._has_sorted_indices = True
        if has_sorted_indices is not None:
            A._has_sorted_indices = has_sorted_indices
        return A

    def _with_data(self, data, copy=True):
        """Return a matrix with the same sparsity structure but
        different data.  Preserves sort/canonical flags.
        """
        # Read private attrs to skip the property getter's lazy kernel.
        return self.__class__._from_parts(
            data,
            self.indices.copy() if copy else self.indices,
            self.indptr.copy() if copy else self.indptr,
            self.shape,
            has_canonical_format=getattr(
                self, '_has_canonical_format', None),
            has_sorted_indices=getattr(
                self, '_has_sorted_indices', None))

    def _as_2d(self):
        """Return the ``(1, N)`` 2-D backing of a 1-D array (else self).

        A 1-D CSR array stores a single row (``indptr == [0, nnz]``), so
        the backing is built directly from the existing arrays with shape
        :attr:`_shape_as_2d`.
        """
        if self.ndim != 1:
            return self
        return self.__class__._from_parts(
            self.data, self.indices, self.indptr, self._shape_as_2d,
            has_canonical_format=getattr(self, '_has_canonical_format', None),
            has_sorted_indices=getattr(self, '_has_sorted_indices', None))

    def _matmul_1d(self, other):
        """Matmul with at least one 1-D sparse operand.

        Runs on the ``(1, N)`` / ``(N, 1)`` backing with numpy 1-D matmul
        semantics: ``1d @ 1d`` -> 0-D scalar (dot); ``1d @ 2d`` -> ``(N,)``;
        ``2d @ 1d`` -> ``(M,)`` (sparse results are COO, matching scipy).
        """
        self_1d = self.ndim == 1
        other_1d = ((_base.issparse(other) and other.ndim == 1)
                    or (_base.isdense(other) and other.ndim == 1))
        a = self._as_2d() if self_1d else self
        if _base.issparse(other) and other.ndim == 1:
            b = other._as_2d().T   # (K, 1)
        else:
            b = other              # 2-D sparse, or dense (K,) / (K, N)
        result = a @ b
        if self_1d and other_1d:
            # Dot product -> 0-D array (matches cupy dense ``v @ w``).
            if _base.issparse(result):
                result = result.toarray()
            return result.reshape(())
        if _base.issparse(result):
            m, n = result.shape
            return result.reshape((n if m == 1 else m,))
        return result.reshape(-1)

    def _matmul_dense(self, other):
        """Multiply a 2-D CSR/CSC matrix by a dense array."""
        from cupyx import cusparse

        if other.ndim == 0:
            self.sum_duplicates()
            return self._with_data(self.data * other)
        if other.ndim not in (1, 2):
            raise ValueError('could not interpret dimensions')

        is_csc = self.format == 'csc'
        # Use native float16 matmul on CUDA; other dtypes need a fallback.
        result_dtype = cupy.promote_types(self.dtype, other.dtype)
        native_f16 = (
            result_dtype.char == 'e' and not runtime.is_hip
            and cusparse.check_availability(
                'spmv' if other.ndim == 1 else 'spmm'))
        if (_sputils.is_16bit_float(result_dtype)
                and not native_f16 and not (is_csc and runtime.is_hip)):
            # Widen values to reuse native float32 matmul without a CSC-to-CSR
            # conversion.
            return (self.astype(cupy.float32)
                    @ other.astype(cupy.float32)).astype(result_dtype)
        if cusparse._needs_cupy_fallback(result_dtype) and not native_f16:
            return cusparse._cupy_csr_dense_matmul(self.tocsr(), other)

        self.sum_duplicates()
        other = cupy.asfortranarray(other)
        mat = self.T if is_csc else self
        # On HIP, trans=True is buggy as of ROCm 4.2.0.
        hip_legacy_ok = (
            not is_csc or not runtime.is_hip
            or driver.get_build_version() >= 5_00_00000)
        if other.ndim == 1:
            # The legacy API does not support float16.
            if (not native_f16 and cusparse.check_availability('csrmv')
                    and hip_legacy_ok):
                fn = cusparse.csrmv
            elif (cusparse.check_availability('spmv')
                  and not (is_csc and runtime.is_hip)):
                fn = cusparse.spmv
            else:
                raise RuntimeError('no cuSPARSE spmv backend available')
        else:
            # The legacy API does not support float16.
            if (not native_f16 and cusparse.check_availability('csrmm2')
                    and hip_legacy_ok):
                fn = cusparse.csrmm2
            elif cusparse.check_availability('spmm'):
                fn = cusparse.spmm
            else:
                raise RuntimeError('no cuSPARSE spmm backend available')
        return fn(mat, other, transa=is_csc)

    def _apply_2d_inplace(self, op):
        """Run an in-place structural op on the ``(1, N)`` backing of a
        1-D array, then adopt the resulting arrays/flags (keeping the 1-D
        shape).  Lets 1-D reuse the tested 2-D implementations of
        ``eliminate_zeros`` / ``sort_indices`` etc.  ``op`` mutates the
        2-D object passed to it.
        """
        tmp = self._as_2d()
        op(tmp)
        self.data = tmp.data
        self.indices = tmp.indices
        self.indptr = tmp.indptr
        hcf = getattr(tmp, '_has_canonical_format', None)
        if hcf is not None:
            self._has_canonical_format = hcf
        hsi = getattr(tmp, '_has_sorted_indices', None)
        if hsi is not None:
            self._has_sorted_indices = hsi

    def _empty_like(self, shape):
        """Return an empty matrix with the same index dtype."""
        idx = self.indices.dtype
        major = self._swap(*shape)[0]
        return self.__class__._from_parts(
            cupy.empty(0, self.dtype),
            cupy.empty(0, idx),
            cupy.zeros(major + 1, idx),
            shape)

    def _as_csr_type(self, result):
        """Re-wrap a cuSPARSE CSR result in ``self``'s csr_container.

        cuSPARSE's gemm helpers always return a ``csr_matrix``; if
        ``self`` is a sparse-array (csr_array / csc_array) the matmul
        result should be a ``csr_array`` instead.
        """
        target = self._csr_container
        if type(result) is target:
            return result
        if not (_base.issparse(result) and result.format == 'csr'):
            return result
        # Rewrap the kind; ``result`` already has a tight buffer.
        return target._from_parts(
            result.data, result.indices, result.indptr, result.shape,
            has_canonical_format=getattr(
                result, '_has_canonical_format', None),
            has_sorted_indices=getattr(
                result, '_has_sorted_indices', None))

    def _convert_dense(self, x):
        raise NotImplementedError

    def _swap(self, x, y):
        raise NotImplementedError

    def _add_sparse(self, other, alpha, beta):
        raise NotImplementedError

    def _add(self, other, lhs_negative, rhs_negative):
        if cupy.isscalar(other):
            if other == 0:
                if lhs_negative:
                    return -self
                else:
                    return self.copy()
            else:
                raise NotImplementedError(
                    'adding a nonzero scalar to a sparse matrix is not '
                    'supported')
        elif _base.issparse(other):
            if self.ndim != 2 or other.ndim != 2:
                # A 1-D operand is involved: add/subtract on the (1, N)
                # backing (2-D result kept, 1-D squeezed -- and a genuinely
                # 2-D one-row ``self`` stays 2-D; see _run_1d_backing_op).
                return self._run_1d_backing_op(
                    other,
                    lambda a, o: a._add(o, lhs_negative, rhs_negative))
            alpha = -1 if lhs_negative else 1
            beta = -1 if rhs_negative else 1
            return self._add_sparse(other, alpha, beta)
        elif _base.isdense(other):
            if lhs_negative:
                if rhs_negative:
                    return -self.todense() - other
                else:
                    return other - self.todense()
            else:
                if rhs_negative:
                    return self.todense() - other
                else:
                    return self.todense() + other
        else:
            return NotImplemented

    def __add__(self, other):
        return self._add(other, False, False)

    def __radd__(self, other):
        return self._add(other, False, False)

    def __sub__(self, other):
        return self._add(other, False, True)

    def __rsub__(self, other):
        return self._add(other, True, False)

    def _get_intXint(self, row, col):
        major, minor = self._swap(row, col)
        data, indices, _ = _index._get_csr_submatrix_major_axis(
            self.data, self.indices, self.indptr, major, major + 1)
        dtype = data.dtype
        if dtype.kind == 'c':
            res = cupy.zeros((), dtype=dtype)
            _index._compress_getitem_complex_kern(
                data.real, data.imag, indices, minor, res.real, res.imag)
            return res
        if dtype.kind in 'biu' and dtype.itemsize < 4:
            # Widen bool and narrow integers for atomicAdd, then cast back.
            acc_dtype = cupy.int32 if dtype.kind == 'i' else cupy.uint32
            res = cupy.zeros((), dtype=acc_dtype)
            _index._compress_getitem_kern(
                data.astype(acc_dtype), indices, minor, res)
            return res.astype(dtype)
        res = cupy.zeros((), dtype=dtype)
        _index._compress_getitem_kern(data, indices, minor, res)
        return res

    def _get_sliceXslice(self, row, col):
        major, minor = self._swap(row, col)
        copy = major.step in (1, None)
        return self._major_slice(major)._minor_slice(minor, copy=copy)

    def _get_arrayXarray(self, row, col, not_found_val=0):
        # inner indexing
        idx_dtype = self.indices.dtype
        M, N = self._swap(*self.shape)
        major, minor = self._swap(row, col)
        major = major.astype(idx_dtype, copy=False)
        minor = minor.astype(idx_dtype, copy=False)

        val = _index._csr_sample_values(
            M, N, self.indptr, self.indices, self.data,
            major.ravel(), minor.ravel(),
            not_found_val)

        if major.ndim == 1:
            # Sparse arrays return a 1-D ndarray; sparse matrices keep
            # the legacy 2-D shape (matching scipy).
            if isinstance(self, _base.sparray):
                return val
            return cupy.expand_dims(val, 0)
        return self.__class__(val.reshape(major.shape))

    def _get_columnXarray(self, row, col):
        # outer indexing
        major, minor = self._swap(row, col)
        return self._major_index_fancy(major)._minor_index_fancy(minor)

    def _major_index_fancy(self, idx):
        """Index along the major axis where idx is an array of ints.
        """
        _, N = self._swap(*self.shape)
        M = idx.size
        new_shape = self._swap(M, N)
        if self.nnz == 0 or M == 0:
            return self._empty_like(new_shape)

        # Gathering whole major-axis lines preserves each line's index
        # order and per-line uniqueness (repeated ``idx`` entries produce
        # distinct output lines), so the source's sort/canonical state
        # carries over.  Read the raw cached flags to avoid a D2H sync, but
        # reconcile them the way the ``has_canonical_format`` getter does:
        # a disowned sort order (``_has_sorted_indices`` False) invalidates
        # a stale cached canonical flag, so the pair forwarded here is never
        # the illegal ``(True, False)`` that ``_from_parts`` rejects.
        hsi = getattr(self, '_has_sorted_indices', None)
        hcf = getattr(self, '_has_canonical_format', None)
        if hsi is False:
            hcf = False
        return self.__class__._from_parts(
            *_index._csr_row_index(
                self.data, self.indices, self.indptr, idx),
            shape=new_shape,
            has_canonical_format=hcf, has_sorted_indices=hsi)

    _bincount_kernel = r"""
    template<typename I>
    __global__
    void bincount_idx_global(const int  n_idx,
                            const I* __restrict__ idx,
                            int*       __restrict__ col_cnt)
    {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= n_idx) return;
        atomicAdd(col_cnt + idx[k], 1);
    }
    """

    _bincount_mod = _core.RawModule(
        code=_bincount_kernel,
        options=('-std=c++17',),
        name_expressions=[
            f'bincount_idx_global<{t}>' for t in _idx_types
        ],
    )

    _calc_Bp_kernel = r"""
    // __shfl_*_sync requires the mask to equal the active-lane set
    // (__ballot(true)); a hardcoded all-ones mask over-claims lanes and
    // aborts with an HSA exception on the wrong wavefront width.
    // HIP: use __activemask() (== __ballot(true), unsigned long long) so the
    //      contract holds on both wave64 (CDNA) and wave32 (Navi/RDNA).
    // NVRTC: CUDA uses a 32-bit mask.
    #ifdef __HIP_DEVICE_COMPILE__
      #define CUPY_FULL_WARP_MASK __activemask()
    #else
      #define CUPY_FULL_WARP_MASK 0xffffffffu
    #endif

    template<typename I>
    __global__
    void row_kept_count(const int  n_row,
                        const I* __restrict__ Ap,
                        const I* __restrict__ Aj,
                        const int* __restrict__ col_cnt,
                        I*       __restrict__ Bp)
{
    // 1 block = 1 row
    const int row = blockIdx.x;
    if (row >= n_row) return;

    int local = 0;
    for (I p = Ap[row] + threadIdx.x; p < Ap[row + 1]; p += blockDim.x)
        local += col_cnt[Aj[p]];

    // Reduce each warp/wavefront into lane 0 (warpSize: 32 on NVIDIA,
    // 64 on AMD wave64).
    #pragma unroll
    for (int offs = warpSize / 2; offs > 0; offs >>= 1)
        local += __shfl_down_sync(CUPY_FULL_WARP_MASK, local, offs);

    // Stage each warp's partial sum (up to 32 warps).
    static __shared__ int s[32];
    if ((threadIdx.x & (warpSize - 1)) == 0)
        s[threadIdx.x / warpSize] = local;
    __syncthreads();

    // First warp reduces the per-warp sums (mask must match EXEC; the
    // <32 guard the old kernel used aborted with HSA exception on wave64).
    if (threadIdx.x < warpSize) {
        const int n_warps = blockDim.x / warpSize;
        int val = (threadIdx.x < n_warps) ? s[threadIdx.x] : int(0);
        #pragma unroll
        for (int offs = warpSize / 2; offs > 0; offs >>= 1)
            val += __shfl_down_sync(CUPY_FULL_WARP_MASK, val, offs);
        if (threadIdx.x == 0) Bp[row + 1] = I(val);
    }
}
"""

    _calc_Bp_mod = _core.RawModule(
        code=_calc_Bp_kernel,
        options=('-std=c++17',),
        name_expressions=[
            f'row_kept_count<{t}>' for t in _idx_types
        ],
    )

    _fill_B_kernel = r"""
    template<typename T, typename I> __global__ void
    fill_B(const int  n_row,
                        const I* __restrict__ Ap,
                        const I* __restrict__ Aj,
                        const   T* __restrict__ Ax,
                        const int* __restrict__ col_offset,
                        const int* __restrict__ col_order,
                        const I* __restrict__ Bp,
                        I*       __restrict__ Bj,
                        T*       __restrict__ Bx)
    {
        // 1 block = 1 row
        const int row = blockIdx.x;
        if (row >= n_row) return;

        // Atomic write pointer -- use unsigned long long for atomicAdd
        // (CUDA supports atomicAdd on unsigned long long but not long long)
        __shared__ unsigned long long row_ptr;
        if (threadIdx.x == 0)
            row_ptr = static_cast<unsigned long long>(Bp[row]);
        __syncthreads();

        for (I p = Ap[row] +threadIdx.x; p < Ap[row + 1]; p +=blockDim.x)
        {
            I col     = Aj[p];
            int stop  = col_offset[col];
            int start = (col == 0) ? 0 : col_offset[col - 1];
            int cnt   = stop - start;
            if (cnt == 0) continue;

            T v = Ax[p];
            // unique slice for this thread
            unsigned long long my_out = atomicAdd(
                &row_ptr, static_cast<unsigned long long>(cnt));
            for (int k = 0; k < cnt; ++k)
            {
                Bj[my_out + k] = I(col_order[start + k]);
                Bx[my_out + k] = v;
            }
        }
    }
    """

    _fill_B = _core.RawModule(
        code=_fill_B_kernel,
        options=('-std=c++17',),
        name_expressions=[
            f'fill_B<{dt}, {it}>'
            for dt in _value_typenames
            for it in ('int', 'long long')
        ],
    )

    _fill_B_kernel_complex = r"""
    template<typename T, typename I> __global__ void
    fill_B_complex(const int  n_row,
                        const I* __restrict__ Ap,
                        const I* __restrict__ Aj,
                        const   T* __restrict__ Ax,
                        const int* __restrict__ col_offset,
                        const int* __restrict__ col_order,
                        const I* __restrict__ Bp,
                        I*       __restrict__ Bj,
                        T*       __restrict__ Bx)
    {
        // 1 block = 1 row
        const int row = blockIdx.x;
        if (row >= n_row) return;

        __shared__ unsigned long long row_ptr;
        if (threadIdx.x == 0)
            row_ptr = static_cast<unsigned long long>(Bp[row]);
        __syncthreads();

        for (I p = Ap[row] +threadIdx.x; p < Ap[row + 1]; p +=blockDim.x)
        {
            I col     = Aj[p];
            int stop  = col_offset[col];
            int start = (col == 0) ? 0 : col_offset[col - 1];
            int cnt   = stop - start;
            if (cnt == 0) continue;

            T v = Ax[p*2];
            T i = Ax[p*2+1];
            unsigned long long my_out = atomicAdd(
                &row_ptr, static_cast<unsigned long long>(cnt));
            for (int k = 0; k < cnt; ++k)
            {
                Bj[my_out + k] = I(col_order[start + k]);
                Bx[(my_out + k)*2] = v;
                Bx[(my_out + k)*2 + 1] = i;
            }
        }
    }
    """

    _fill_B_complex = _core.RawModule(
        code=_fill_B_kernel_complex,
        options=('-std=c++17',),
        name_expressions=[
            f'fill_B_complex<{dt}, {it}>'
            for dt in ('float', 'double')
            for it in ('int', 'long long')
        ],
    )

    def _minor_index_fancy(self, idx):
        """Index along the minor axis where idx is an array of ints.
        """
        M, N = self._swap(*self.shape)
        n_idx = idx.size
        new_shape = self._swap(M, n_idx)
        if self.nnz == 0 or n_idx == 0:
            return self._empty_like(new_shape)

        # The histogram path uses int32 counters and one block per major-axis
        # entry.  Fall back to sorting if any of these sizes exceeds int32.
        int32_max = numpy.iinfo(numpy.int32).max
        if N > int32_max or n_idx > int32_max or M > int32_max:
            return self._minor_index_fancy_sorted(
                idx, M, n_idx, new_shape)

        idx_dtype = self.indices.dtype
        idx_tname = _scalar.get_typename(idx_dtype)

        # Create buffers
        col_counts = cupy.zeros(N, dtype=cupy.int32)
        Bp = cupy.empty(M + 1, dtype=idx_dtype)
        Bp[0] = 0

        # Count occurrences of each column
        thread_count = 256

        block_count = (n_idx + thread_count - 1) // thread_count

        bincount_ker = self._bincount_mod.get_function(
            f'bincount_idx_global<{idx_tname}>')
        bincount_ker((block_count,),
                     (thread_count,),
                     (n_idx, idx, col_counts))

        # Compute Bp
        calc_Bp_ker = self._calc_Bp_mod.get_function(
            f'row_kept_count<{idx_tname}>')
        calc_Bp_ker((M,),
                    (thread_count,),
                    (M,
                     self.indptr,
                     self.indices,
                     col_counts,
                     Bp)
                    )

        # Compute col_order and col_offset
        col_order = cupy.argsort(idx).astype(cupy.int32)
        col_offset = cupy.cumsum(col_counts, dtype=cupy.int32)

        # Compute Bp
        Bp[1:] = cupy.cumsum(Bp[1:], dtype=idx_dtype)
        nnzB = int(Bp[-1])  # synchronize!

        Bj = cupy.empty(nnzB, dtype=idx_dtype)

        # fill_B uses float32 for 16-bit floats; cast back after copying.
        data = self.data
        if self.dtype.kind == 'c':
            tname = _scalar.get_typename(self.data.real.dtype)
            ker_name = f'fill_B_complex<{tname}, {idx_tname}>'
            fillB = self._fill_B_complex.get_function(ker_name)
        else:
            if _sputils.is_16bit_float(data.dtype):
                data = data.astype(cupy.float32)
            tname = _scalar.get_typename(data.dtype)
            ker_name = f'fill_B<{tname}, {idx_tname}>'
            fillB = self._fill_B.get_function(ker_name)
        Bx = cupy.empty(nnzB, dtype=data.dtype)
        threads = 32
        fillB((M,),
              (threads,),
              (M,
               self.indptr,
               self.indices,
               data,
               col_offset,
               col_order,
               Bp,
               Bj,
               Bx),
              )
        Bx = Bx.astype(self.data.dtype, copy=False)

        return self.__class__._from_parts(
            Bx, Bj, Bp, new_shape)

    def _minor_index_fancy_sorted(self, idx, M, n_idx, new_shape):
        """Use O(nnz + n_idx) space for axes beyond the histogram limits."""
        idx_dtype = self.indices.dtype
        idx = cupy.asarray(idx, dtype=idx_dtype)

        sort_order = cupy.argsort(idx)
        sorted_idx = idx[sort_order]

        lo = cupy.searchsorted(sorted_idx, self.indices, side='left')
        hi = cupy.searchsorted(sorted_idx, self.indices, side='right')
        cnt = (hi - lo).astype(cupy.int64)

        out_src = cupy.repeat(
            cupy.arange(self.nnz, dtype=cupy.int64), cnt)
        total_nnz = out_src.size
        if total_nnz == 0:
            return self._empty_like(new_shape)

        # offset: position within each repeated group (grouped arange)
        cum_cnt = cupy.zeros(self.nnz + 1, dtype=cupy.int64)
        cupy.cumsum(cnt, out=cum_cnt[1:])
        offset = (cupy.arange(total_nnz, dtype=cupy.int64)
                  - cum_cnt[out_src])

        out_minor = sort_order[lo[out_src] + offset]
        out_data = self.data[out_src]

        from cupyx import cusparse as _cusparse_mod
        major_of_each = _cusparse_mod._indptr_to_coo(
            self.indptr, nnz=self.nnz)
        out_major = major_of_each[out_src]

        # Canonical (major, minor) order; out_minor is a position within the
        # selection, so its range is the selection size.
        n_selected = idx.size
        sort_key = _cusparse_mod._argsort_major_minor(
            out_major, out_minor, self.indptr.size - 1, n_selected)
        out_major = out_major[sort_key]
        out_minor = out_minor[sort_key]
        out_data = out_data[sort_key]

        out_idx_dtype = _sputils.get_index_dtype(
            arrays=(self.indices,), maxval=max(M, n_idx))
        out_indptr = _cusparse_mod._build_indptr(
            out_major, M, out_idx_dtype)

        return self.__class__._from_parts(
            out_data, out_minor.astype(out_idx_dtype),
            out_indptr, new_shape,
            has_canonical_format=True,
            has_sorted_indices=True)

    def _major_slice(self, idx, copy=False):
        """Index along the major axis where idx is a slice object.
        """
        M, N = self._swap(*self.shape)
        start, stop, step = idx.indices(M)

        if start == 0 and stop == M and step == 1:
            return self.copy() if copy else self

        M = len(range(start, stop, step))
        new_shape = self._swap(M, N)

        if step == 1:
            if M == 0 or self.nnz == 0:
                return self._empty_like(new_shape)
            data, indices, indptr = \
                _index._get_csr_submatrix_major_axis(
                    self.data, self.indices, self.indptr,
                    start, stop)
            if copy:
                data = data.copy()
                indices = indices.copy()
                # indptr is already a new array (Ap[start:stop+1] -
                # Ap[start]), so no copy needed.
            return self.__class__._from_parts(
                data, indices, indptr, new_shape,
                has_canonical_format=getattr(
                    self, '_has_canonical_format', None),
                has_sorted_indices=getattr(
                    self, '_has_sorted_indices', None))
        rows = cupy.arange(start, stop, step, dtype=self.indptr.dtype)
        return self._major_index_fancy(rows)

    def _minor_slice(self, idx, copy=False):
        """Index along the minor axis where idx is a slice object.
        """
        M, N = self._swap(*self.shape)
        start, stop, step = idx.indices(N)

        if start == 0 and stop == N and step == 1:
            return self.copy() if copy else self

        N = len(range(start, stop, step))
        new_shape = self._swap(M, N)

        if N == 0 or self.nnz == 0:
            return self._empty_like(new_shape)
        if step == 1:
            # Fast path for contiguous minor-axis slicing: mask + cumsum,
            # avoids building the per-column histogram in the fancy path.
            # ``_get_csr_submatrix_minor_axis`` documents that it returns
            # fresh arrays, so the ``copy`` kwarg is satisfied without
            # an explicit ``.copy()`` -- unlike ``_major_slice``, whose
            # helper returns slice views.  Buffer is tight by
            # construction (``Bx.size == int(Bp[-1]) == mask.sum()``),
            # so skip the validation D2H.
            data, indices, indptr = _index._get_csr_submatrix_minor_axis(
                self.data, self.indices, self.indptr, start, stop)
            return self.__class__._from_parts(
                data, indices, indptr, new_shape,
                has_canonical_format=getattr(
                    self, '_has_canonical_format', None),
                has_sorted_indices=getattr(
                    self, '_has_sorted_indices', None))
        cols = cupy.arange(start, stop, step, dtype=self.indices.dtype)
        return self._minor_index_fancy(cols)

    def _set_intXint(self, row, col, x):
        i, j = self._swap(row, col)
        self._set_many(i, j, x)

    def _set_arrayXarray(self, row, col, x):
        i, j = self._swap(row, col)
        self._set_many(i, j, x)

    def _set_arrayXarray_sparse(self, row, col, x):
        # clear entries that will be overwritten
        self._zero_many(*self._swap(row, col))

        M, N = row.shape  # matches col.shape
        broadcast_row = M != 1 and x.shape[0] == 1
        broadcast_col = N != 1 and x.shape[1] == 1
        r, c = x.row, x.col
        x = cupy.asarray(x.data, dtype=self.dtype)
        if broadcast_row:
            r = cupy.repeat(cupy.arange(M), r.size)
            c = cupy.tile(c, M)
            x = cupy.tile(x, M)
        if broadcast_col:
            r = cupy.repeat(r, N)
            c = cupy.tile(cupy.arange(N), c.size)
            x = cupy.repeat(x, N)
        # only assign entries in the new sparsity structure
        i, j = self._swap(row[r, c], col[r, c])
        self._set_many(i, j, x)

    def _prepare_indices(self, i, j):
        M, N = self._swap(*self.shape)

        def check_bounds(indices, bound):
            idx = indices.max()
            if idx >= bound:
                raise IndexError('index (%d) out of range (>= %d)' %
                                 (idx, bound))
            idx = indices.min()
            if idx < -bound:
                raise IndexError('index (%d) out of range (< -%d)' %
                                 (idx, bound))

        i = cupy.array(i, dtype=self.indptr.dtype,
                       copy=True, ndmin=1).ravel()
        j = cupy.array(j, dtype=self.indices.dtype,
                       copy=True, ndmin=1).ravel()
        check_bounds(i, M)
        check_bounds(j, N)
        return i, j, M, N

    def _set_many(self, i, j, x):
        """Sets value at each (i, j) to x
        Here (i,j) index major and minor respectively, and must not contain
        duplicate entries.
        """
        i, j, M, N = self._prepare_indices(i, j)
        x = cupy.array(x, dtype=self.dtype, copy=True, ndmin=1).ravel()

        # Temporary CSR mapping each stored element to its flat offset.
        # Match indices dtype so the -1 sentinel and the offset arithmetic
        # are exact at any nnz.
        idx_dtype = self.indices.dtype
        new_sp = cupyx.scipy.sparse.csr_matrix._from_parts(
            cupy.arange(self.nnz, dtype=idx_dtype),
            self.indices, self.indptr, shape=(M, N))

        offsets = new_sp._get_arrayXarray(
            i, j, not_found_val=-1).astype(idx_dtype).ravel()

        mask = offsets > -1
        self.data[offsets[mask]] = x[mask]

        if mask.all():  # synchronize!
            # only affects existing non-zero cells
            return

        # only insertions remain
        warnings.warn('Changing the sparsity structure of a '
                      '{}_matrix is expensive.'.format(self.format),
                      _base.SparseEfficiencyWarning)
        mask = ~mask
        i = i[mask]
        i[i < 0] += M
        j = j[mask]
        j[j < 0] += N
        self._insert_many(i, j, x[mask])

    def _zero_many(self, i, j):
        """Sets value at each (i, j) to zero, preserving sparsity structure.
        Here (i,j) index major and minor respectively.
        """
        i, j, M, N = self._prepare_indices(i, j)

        # Use indices dtype for exact integer offsets (see _set_many).
        idx_dtype = self.indices.dtype
        new_sp = cupyx.scipy.sparse.csr_matrix._from_parts(
            cupy.arange(self.nnz, dtype=idx_dtype),
            self.indices, self.indptr, shape=(M, N))

        offsets = new_sp._get_arrayXarray(
            i, j, not_found_val=-1).astype(idx_dtype).ravel()

        # only assign zeros to the existing sparsity structure
        self.data[offsets[offsets > -1]] = 0

    def _perform_insert(self, indices_inserts, data_inserts,
                        rows, row_counts, idx_dtype):
        """Insert new elements into current sparse matrix in sorted order"""
        indptr_diff = cupy.diff(self.indptr)
        indptr_diff[rows] += row_counts

        new_indptr = cupy.empty(self.indptr.shape, dtype=idx_dtype)
        new_indptr[0] = idx_dtype(0)
        new_indptr[1:] = indptr_diff

        # Build output arrays
        cupy.cumsum(new_indptr, out=new_indptr)
        out_nnz = int(new_indptr[-1])  # synchronize!

        new_indices = cupy.empty(out_nnz, dtype=idx_dtype)
        new_data = cupy.empty(out_nnz, dtype=self.data.dtype)

        # Build an indexed indptr that contains the offsets for each
        # row but only for in i, j, and x.
        new_indptr_lookup = cupy.zeros(new_indptr.size, dtype=idx_dtype)
        new_indptr_lookup[1:][rows] = row_counts
        cupy.cumsum(new_indptr_lookup, out=new_indptr_lookup)

        _index._insert_many_populate_arrays(
            indices_inserts, data_inserts, new_indptr_lookup,
            self.indptr, self.indices, self.data, new_indptr, new_indices,
            new_data, size=self.indptr.size-1)

        self.indptr = new_indptr
        self.indices = new_indices
        self.data = new_data

    def _insert_many(self, i, j, x):
        """Inserts new nonzero at each (i, j) with value x
        Here (i,j) index major and minor respectively.
        i, j and x must be non-empty, 1d arrays.
        Inserts each major group (e.g. all entries per row) at a time.
        Maintains has_sorted_indices property.
        Modifies i, j, x in place.
        """

        order = cupy.argsort(i)  # stable for duplicates
        i = i.take(order)
        j = j.take(order)
        x = x.take(order)

        # Update index data type

        idx_dtype = _sputils.get_index_dtype(
            (self.indices, self.indptr), maxval=(
                self.nnz + x.size))

        self.indptr = self.indptr.astype(idx_dtype)
        self.indices = self.indices.astype(idx_dtype)
        self.data = self.data.astype(self.dtype)

        indptr_inserts, indices_inserts, data_inserts = \
            _index._select_last_indices(i, j, x, idx_dtype)

        rows, ui_indptr = cupy.unique(indptr_inserts, return_index=True)

        to_add = cupy.empty(ui_indptr.size+1, ui_indptr.dtype)
        to_add[-1] = j.size
        to_add[:-1] = ui_indptr
        ui_indptr = to_add

        # Compute the counts for each row in the insertion array.
        row_counts = cupy.zeros(ui_indptr.size-1, dtype=idx_dtype)
        search_idx = cupy.searchsorted(rows, indptr_inserts)
        cupy.add.at(row_counts, search_idx, 1)

        self._perform_insert(indices_inserts, data_inserts,
                             rows, row_counts, idx_dtype)

    def __get_has_canonical_format(self):
        """Determine whether the matrix has sorted indices and no duplicates.

        Returns
            bool: ``True`` if the above applies, otherwise ``False``.

        .. note::
            :attr:`has_canonical_format` implies :attr:`has_sorted_indices`, so
            if the latter flag is ``False``, so will the former be; if the
            former is found ``True``, the latter flag is also set.

        .. warning::
            Getting this property might synchronize the device.

        """
        # Modified from the SciPy counterpart.

        # In CuPy the implemented conversions do not exactly match those of
        # SciPy's, so it's hard to put this exactly as where it is in SciPy,
        # but this should do the job.
        if self.data.size == 0:
            self._has_canonical_format = True
            self._has_sorted_indices = True
        # check to see if result was cached
        elif not getattr(self, '_has_sorted_indices', True):
            # not sorted => not canonical
            self._has_canonical_format = False
        elif not hasattr(self, '_has_canonical_format'):
            is_canonical = self._has_canonical_format_kern(
                self.indptr, self.indices, size=self.indptr.size-1)
            self._has_canonical_format = bool(
                is_canonical.all())  # synchronize!
            # Canonical implies sorted; mirror the setter so a later
            # ``has_sorted_indices`` access does not re-launch a kernel.
            if self._has_canonical_format:
                self._has_sorted_indices = True
        return self._has_canonical_format

    def __set_has_canonical_format(self, val):
        """Taken from SciPy as is."""
        self._has_canonical_format = bool(val)
        if val:
            self.has_sorted_indices = True

    has_canonical_format = property(fget=__get_has_canonical_format,
                                    fset=__set_has_canonical_format)

    def __get_sorted(self):
        """Determine whether the matrix has sorted indices.

        Returns
            bool:
                ``True`` if the indices of the matrix are in sorted order,
                otherwise ``False``.

        .. warning::
            Getting this property might synchronize the device.

        """
        # Modified from the SciPy counterpart.

        # In CuPy the implemented conversions do not exactly match those of
        # SciPy's, so it's hard to put this exactly as where it is in SciPy,
        # but this should do the job.
        if self.data.size == 0:
            self._has_sorted_indices = True
        # check to see if result was cached
        elif not hasattr(self, '_has_sorted_indices'):
            is_sorted = self._has_sorted_indices_kern(
                self.indptr, self.indices, size=self.indptr.size-1)
            self._has_sorted_indices = bool(is_sorted.all())  # synchronize!
        return self._has_sorted_indices

    def __set_sorted(self, val):
        self._has_sorted_indices = bool(val)

    has_sorted_indices = property(fget=__get_sorted, fset=__set_sorted)

    def _getnnz(self, axis=None):
        """Number of stored values, including explicit zeros.

        Args:
            axis: Not supported.

        Returns:
            int: The number of stored values.
        """
        if axis is None:
            return self.data.size
        raise NotImplementedError(
            'getnnz over an axis is not implemented for '
            f'{self.format.upper()} format')

    def count_nonzero(self, axis=None):
        """Number of non-zero entries.

        Unlike :attr:`nnz`, this counts only true non-zero values
        (explicit zeros are excluded).  Duplicates are summed first.

        Args:
            axis ({-2, -1, 0, 1, ``None``}):
                Count over the whole matrix, or along a logical
                row/col axis.

        Returns:
            int or cupy.ndarray: Scalar count when ``axis=None``,
            otherwise a 1-D ``cupy.ndarray`` of length
            ``shape[1 - axis]``.

        .. warning::
            Synchronizes the device.  ``axis is not None`` reads the
            popcount of the non-zero mask once (one D2H sync) plus
            whatever ``sum_duplicates`` itself syncs.

        .. seealso:: :meth:`scipy.sparse.csr_matrix.count_nonzero`
        """
        # Match scipy: dedup in place, then count.
        self.sum_duplicates()
        if self.ndim == 1:
            # The only axis collapses to a scalar count.
            _sputils.validate_axis_1d(axis)
            return int(cupy.count_nonzero(self.data))
        if axis is None:
            return int(cupy.count_nonzero(self.data))
        if axis < -2 or axis > 1:
            raise ValueError('axis out of bounds')
        if axis < 0:
            axis += 2
        # CSR's _swap is identity; CSC's swaps row/col.
        major_axis, _ = self._swap(axis, 1 - axis)
        major_dim, minor_dim = self._swap(*self.shape)
        mask = self.data != 0
        # mask.sum() == size captures both "all non-zero" and the nnz of
        # the kept set in one D2H read.
        nnz_kept = int(mask.sum())  # synchronize!
        all_kept = nnz_kept == mask.size
        if major_axis == 0:
            # axis-along-major: per-minor-index count -> bincount(indices)
            if nnz_kept == 0:
                return cupy.zeros(minor_dim, dtype=cupy.intp)
            idx = self.indices if all_kept else self.indices[mask]
            return cupy.bincount(
                idx.astype(cupy.int64), minlength=minor_dim)
        # axis-along-minor: per-major-index count
        if all_kept:
            return cupy.diff(self.indptr).astype(cupy.intp)
        if nnz_kept == 0:
            return cupy.zeros(major_dim, dtype=cupy.intp)
        from cupyx.cusparse import _indptr_to_coo
        major = _indptr_to_coo(self.indptr, nnz=self.nnz)
        return cupy.bincount(
            major[mask].astype(cupy.int64), minlength=major_dim)

    def sorted_indices(self):
        """Return a copy of this matrix with sorted indices

        .. warning::
            Calling this function might synchronize the device.
        """
        # Taken from SciPy as is.
        A = self.copy()
        A.sort_indices()
        return A

    def prune(self):
        """Remove empty space after all non-zero elements.

        After direct attribute mutation, ``indices`` and ``data``
        buffers may be longer than the logical entry count
        (``indptr[-1]``).  ``prune`` shrinks them to match.  CuPy's
        own helpers always produce tight buffers, so this is mostly
        useful when a caller manually grew the buffers.

        .. seealso:: :meth:`scipy.sparse.csr_matrix.prune`
        """
        # A 1-D array's single-row backing has major-axis length 1.
        major_dim = self._swap(*self._shape_as_2d)[0]
        if len(self.indptr) != major_dim + 1:
            raise ValueError('index pointer has invalid length')
        nnz = int(self.indptr[-1])  # synchronize!
        if len(self.indices) < nnz:
            raise ValueError('indices array has fewer than nnz elements')
        if len(self.data) < nnz:
            raise ValueError('data array has fewer than nnz elements')
        if len(self.indices) > nnz:
            self.indices = self.indices[:nnz].copy()
        if len(self.data) > nnz:
            self.data = self.data[:nnz].copy()

    def sort_indices(self):
        # Unlike in SciPy, here this is implemented in child classes because
        # each child needs to call its own sort function from cuSPARSE
        raise NotImplementedError

    def sum_duplicates(self):
        """Eliminate duplicate matrix entries by adding them together.

        .. note::
            This is an *in place* operation.

        .. warning::
            Calling this function might synchronize the device.

        .. seealso::
           :meth:`scipy.sparse.csr_matrix.sum_duplicates`,
           :meth:`scipy.sparse.csc_matrix.sum_duplicates`
        """
        if self.has_canonical_format:
            return
        # TODO(leofang): add a kernel for compressed sparse matrices without
        # converting to coo
        coo = self.tocoo()
        coo.sum_duplicates()
        self.__init__(coo.asformat(self.format))
        self.has_canonical_format = True

    #####################
    # Reduce operations #
    #####################

    _sum_reduction_mod = _core.RawModule(
        code=r'''
        #include <cupy/atomics.cuh>
        #include <cupy/complex.cuh>

        #ifdef __HIP_DEVICE_COMPILE__
        #define CUPY_SUM_WARP_MASK __activemask()
        #else
        #define CUPY_SUM_WARP_MASK 0xffffffffu
        #endif

        template<typename T> __device__ T warp_sum(T value) {
            for (int offset = warpSize / 2; offset > 0; offset /= 2) {
                value += __shfl_down_sync(
                    CUPY_SUM_WARP_MASK, value, offset);
            }
            return value;
        }

        template<typename T> __device__ complex<T> warp_sum(complex<T> value) {
            return complex<T>(warp_sum(value.real()), warp_sum(value.imag()));
        }

        template<typename T> __device__ void add_sum(T* out, T value) {
            atomicAdd(out, value);
        }

        template<typename T> __device__ void
        add_sum(complex<T>* out, complex<T> value) {
            atomicAdd(reinterpret_cast<T*>(out), value.real());
            atomicAdd(reinterpret_cast<T*>(out) + 1, value.imag());
        }

        template<typename T, typename I> __global__ void
        segment_sum(const T* data, const I* indptr, ptrdiff_t data_stride,
                    ptrdiff_t indptr_stride, long long n, T* out,
                    long long* tasks, unsigned long long* count) {
            const int lane = threadIdx.x % warpSize;
            const int warps = blockDim.x / warpSize;
            for (long long row = (long long)blockIdx.x * warps
                                 + threadIdx.x / warpSize;
                 row < n; row += (long long)gridDim.x * warps) {
                T value = T(0);
                const long long begin = indptr[row * indptr_stride];
                const long long end = indptr[(row + 1) * indptr_stride];
                if (end - begin > 4096) {
                    // Queue bounded tiles so even one very long segment
                    // can use multiple blocks in the second launch.
                    const long long tiles = (end - begin + 4095) / 4096;
                    unsigned long long first = 0;
                    if (lane == 0) first = atomicAdd(count, tiles);
                    first = __shfl_sync(CUPY_SUM_WARP_MASK, first, 0);
                    for (long long tile = lane; tile < tiles;
                         tile += warpSize) {
                        tasks[2 * (first + tile)] = row;
                        tasks[2 * (first + tile) + 1] = begin + tile * 4096;
                    }
                } else {
                    for (long long j = begin + lane; j < end; j += warpSize) {
                        value += data[j * data_stride];
                    }
                    value = warp_sum(value);
                }
                if (lane == 0) out[row] = value;
            }
        }

        template<typename T, typename I> __global__ void
        segment_sum_tiles(const T* data, const I* indptr,
                          ptrdiff_t data_stride, ptrdiff_t indptr_stride,
                          T* out, const long long* tasks,
                          const unsigned long long* count) {
            extern __shared__ __align__(16) unsigned char storage[];
            T* partial = reinterpret_cast<T*>(storage);
            const int lane = threadIdx.x % warpSize;
            const int warps = blockDim.x / warpSize;
            for (unsigned long long tile = blockIdx.x; tile < *count;
                 tile += gridDim.x) {
                const long long row = tasks[2 * tile];
                const long long begin = tasks[2 * tile + 1];
                const long long end = min(begin + 4096,
                    (long long)indptr[(row + 1) * indptr_stride]);
                T value = T(0);
                for (long long j = begin + threadIdx.x; j < end;
                     j += blockDim.x) {
                    value += data[j * data_stride];
                }
                value = warp_sum(value);
                if (lane == 0) partial[threadIdx.x / warpSize] = value;
                __syncthreads();
                if (threadIdx.x < warpSize) {
                    value = lane < warps ? partial[lane] : T(0);
                    value = warp_sum(value);
                    if (lane == 0) add_sum(out + row, value);
                }
                __syncthreads();
            }
        }
        ''',
        name_expressions=[
            f'{name}<{t}, {i}>'
            for i in _idx_types
            for t in ('float', 'double', 'thrust::complex<float>',
                      'thrust::complex<double>')
            for name in ('segment_sum', 'segment_sum_tiles')])

    def sum(self, axis=None, dtype=None, out=None):
        if self.ndim != 2 or self.dtype.kind == 'b':
            return super().sum(axis=axis, dtype=dtype, out=out)

        axis = _sputils.collapse_2d_axis(axis)
        _sputils.validateaxis(axis)
        if axis is None or axis % 2 != self._swap(1, 0)[0]:
            return super().sum(axis=axis, dtype=dtype, out=out)

        # Sum each stored row (CSR) or column (CSC), without an auxiliary
        # ones vector, sparse descriptors, or duplicate coalescing.
        size = self._swap(*self.shape)[0]
        ret = cupy.empty(size, dtype=self.dtype)
        if size:
            data_type = _scalar.get_typename(self.data.dtype)
            index_type = _scalar.get_typename(self.indptr.dtype)
            # A segment longer than 4096 needs at most twice as many tiles
            # as its length // 4096. No host read of indptr is needed.
            capacity = 2 * (self.nnz // 4096) if self.nnz > 4096 else 0
            tasks = cupy.empty(
                (capacity, 2), dtype=cupy.int64) if capacity else None
            count = cupy.zeros(1, dtype=cupy.uint64) if capacity else None
            kernel = self._sum_reduction_mod.get_function(
                f'segment_sum<{data_type}, {index_type}>')
            args = (self.data, self.indptr,
                    numpy.int64(self.data.strides[0] // self.data.itemsize),
                    numpy.int64(
                        self.indptr.strides[0] // self.indptr.itemsize))
            kernel((min((size + 3) // 4, 65535),), (128,),
                   args + (numpy.int64(size), ret, tasks, count))
            if capacity:
                kernel = self._sum_reduction_mod.get_function(
                    f'segment_sum_tiles<{data_type}, {index_type}>')
                kernel((min(capacity, 1024),), (256,),
                       args + (ret, tasks, count),
                       shared_mem=8 * self.dtype.itemsize)
        if not isinstance(self, _base.sparray):
            ret = ret.reshape(self._swap(size, 1))
        if out is not None:
            if out.shape != ret.shape:
                raise ValueError('dimensions do not match')
            _core.elementwise_copy(ret, out)
            return out
        return ret.astype(dtype, copy=False) if dtype is not None else ret

    def _minor_reduce(self, ufunc, axis, nonzero):
        """Reduce nonzeros with a ufunc over the minor axis when non-empty

        Can be applied to a function of self.data by supplying data parameter.
        Warning: this does not call sum_duplicates()

        Args:
            ufunc (object): Function handle giving the operation to be
                conducted.
            axis (int): Matrix over which the reduction should be
                conducted.

        Returns:
            (cupy.ndarray): Reduce result for nonzeros in each
            major_index.

        """
        out_shape = self.shape[1 - axis]
        # TI (index type) must match self.indptr.dtype for correct
        # int64 indptr.
        idx_dtype = self.indptr.dtype
        tname = _scalar.get_typename(idx_dtype)
        # Use native 64-bit integers to avoid precision loss.
        if self.data.dtype in (cupy.int64, cupy.uint64):
            compute_dtype = self.data.dtype
        else:
            compute_dtype = cupy.dtype(cupy.float64)
        vname = _scalar.get_typename(compute_dtype)
        out = cupy.zeros(out_shape, dtype=compute_dtype)
        if ufunc is cupy.amax:
            if nonzero:
                mod, fname = (self._max_nonzero_reduction_mod,
                              'max_nonzero_reduction')
            else:
                mod, fname = self._max_reduction_mod, 'max_reduction'
        elif ufunc is cupy.amin:
            if nonzero:
                mod, fname = (self._min_nonzero_reduction_mod,
                              'min_nonzero_reduction')
            else:
                mod, fname = self._min_reduction_mod, 'min_reduction'
        else:
            # Only min/max reductions have kernels; guard against a future
            # caller silently getting a min result for another ufunc.
            raise ValueError(f'unsupported reduction ufunc: {ufunc}')
        ker = mod.get_function(f'{fname}<{vname}, {tname}>')
        ker((out_shape,), (1,),
            (self.data.astype(compute_dtype, copy=False),
             self.indptr[:-1], self.indptr[1:],
             idx_dtype.type(self.shape[axis]),
             out))

        return out

    def _arg_minor_reduce(self, ufunc, axis):
        """Reduce nonzeros with a ufunc over the minor axis when non-empty

        Can be applied to a function of self.data by supplying data parameter.
        Warning: this does not call sum_duplicates()

        Args:
            ufunc (object): Function handle giving the operation to be
                conducted.
            axis (int): Maxtrix over which the reduction should be conducted

        Returns:
            (cupy.ndarray): Reduce result for nonzeros in each
            major_index

        """

        out_shape = self.shape[1 - axis]
        out = cupy.zeros(out_shape, dtype=cupy.int64)

        # Perform the calculation
        # TI (index type) must match self.indices.dtype for correct int64
        # column values. indptr slices are cast to match indices dtype.
        idx_dtype = self.indices.dtype
        indptr_x = self.indptr[:len(self.indptr) - 1].astype(idx_dtype,
                                                             copy=False)
        indptr_y = self.indptr[1:].astype(idx_dtype, copy=False)
        # Widen 16-bit floats; the raw kernel requires contiguous data.
        data = self.data
        if data.dtype.kind == 'c':
            raise TypeError(
                'argmax/argmin with axis is not supported for complex dtypes')
        if _sputils.is_16bit_float(data.dtype):
            data = data.astype(cupy.float32)
        data_t = _scalar.get_typename(data.dtype)
        idx_t = _scalar.get_typename(idx_dtype)
        ker_name = f'_arg_reduction<{data_t}, {idx_t}>'

        if ufunc == cupy.argmax:
            ker = self._max_arg_reduction_mod.get_function('max' + ker_name)
        elif ufunc == cupy.argmin:
            ker = self._min_arg_reduction_mod.get_function('min' + ker_name)

        ker((out_shape,), (1,),
            (data, self.indices,
             indptr_x, indptr_y,
             idx_dtype.type(self.shape[axis]),
             out))

        return out
