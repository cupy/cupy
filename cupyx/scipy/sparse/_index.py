"""Indexing mixin for sparse matrix classes.
"""
from __future__ import annotations


import cupy
from cupy import _core

from cupyx.scipy.sparse._base import _spbase
from cupyx.scipy.sparse._base import issparse
from cupyx.scipy.sparse._base import sparray

from cupy.cuda import device
from cupy.cuda import runtime

import numpy

try:
    import scipy.sparse
    scipy_available = True
except ImportError:
    scipy_available = False

_int_scalar_types = (int, numpy.integer, numpy.int_)
_bool_scalar_types = (bool, numpy.bool_)


_compress_getitem_kern = _core.ElementwiseKernel(
    'T d, S ind, S minor', 'raw T answer',
    'if (ind == minor) atomicAdd(&answer[0], d);',
    'cupyx_scipy_sparse_compress_getitem')


_compress_getitem_complex_kern = _core.ElementwiseKernel(
    'T real, T imag, S ind, S minor',
    'raw T answer_real, raw T answer_imag',
    '''
    if (ind == minor) {
    atomicAdd(&answer_real[0], real);
    atomicAdd(&answer_imag[0], imag);
    }
    ''',
    'cupyx_scipy_sparse_compress_getitem_complex')


def _get_csr_submatrix_major_axis(Ax, Aj, Ap, start, stop):
    """Return a submatrix of the input sparse matrix by slicing major axis.

    Args:
        Ax (cupy.ndarray): data array from input sparse matrix
        Aj (cupy.ndarray): indices array from input sparse matrix
        Ap (cupy.ndarray): indptr array from input sparse matrix
        start (int): starting index of major axis
        stop (int): ending index of major axis

    Returns:
        Bx (cupy.ndarray): data array of output sparse matrix
        Bj (cupy.ndarray): indices array of output sparse matrix
        Bp (cupy.ndarray): indptr array of output sparse matrix

    """
    Ap = Ap[start:stop + 1]
    start_offset, stop_offset = int(Ap[0]), int(Ap[-1])  # synchronize!
    Bp = Ap - start_offset
    Bj = Aj[start_offset:stop_offset]
    Bx = Ax[start_offset:stop_offset]

    return Bx, Bj, Bp


_csr_row_index_ker = _core.ElementwiseKernel(
    'I out_rows, raw I rows, '
    'raw I Ap, raw I Aj, raw T Ax, raw I Bp',
    'I Bj, T Bx',
    '''
    const I row = rows[out_rows];

    // Look up starting offset
    const I starting_output_offset = Bp[out_rows];
    const I output_offset = i - starting_output_offset;
    const I starting_input_offset = Ap[row];

    Bj = Aj[starting_input_offset + output_offset];
    Bx = Ax[starting_input_offset + output_offset];
''', 'cupyx_scipy_sparse_csr_row_index_ker')


def _csr_row_index(Ax, Aj, Ap, rows):
    """Populate indices and data arrays from the given row index
    Args:
        Ax (cupy.ndarray): data array from input sparse matrix
        Aj (cupy.ndarray): indices array from input sparse matrix
        Ap (cupy.ndarray): indptr array from input sparse matrix
        rows (cupy.ndarray): index array of rows to populate
    Returns:
        Bx (cupy.ndarray): data array of output sparse matrix
        Bj (cupy.ndarray): indices array of output sparse matrix
        Bp (cupy.ndarray): indptr array for output sparse matrix
    """
    # Ensure rows has the same dtype as Ap/Aj so the kernel type parameter I
    # is consistent across all array arguments.
    rows = rows.astype(Ap.dtype, copy=False)
    row_nnz = cupy.diff(Ap)
    Bp = cupy.empty(rows.size + 1, dtype=Ap.dtype)
    Bp[0] = 0
    cupy.cumsum(row_nnz[rows], out=Bp[1:])
    nnz = int(Bp[-1])  # synchronize!

    out_rows = _csr_indptr_to_coo_rows(nnz, Bp)

    Bj, Bx = _csr_row_index_ker(out_rows, rows, Ap, Aj, Ax, Bp)
    return Bx, Bj, Bp


def _get_csr_submatrix_minor_axis(Ax, Aj, Ap, start, stop):
    """Return a submatrix of the input sparse matrix by slicing minor axis.

    Args:
        Ax (cupy.ndarray): data array from input sparse matrix
        Aj (cupy.ndarray): indices array from input sparse matrix
        Ap (cupy.ndarray): indptr array from input sparse matrix
        start (int): starting index of minor axis
        stop (int): ending index of minor axis

    Returns:
        Bx (cupy.ndarray): data array of output sparse matrix
        Bj (cupy.ndarray): indices array of output sparse matrix
        Bp (cupy.ndarray): indptr array of output sparse matrix

    The three returned arrays share no memory with the inputs:
    boolean masking (``Aj[mask]``, ``Ax[mask]``) and fancy indexing
    (``mask_sum[Ap]``) both allocate.  Callers may treat the results
    as independent buffers; ``_minor_slice`` relies on this contract
    to satisfy ``copy=True`` without an explicit ``.copy()``.
    """
    mask = (start <= Aj) & (Aj < stop)
    mask_sum = cupy.empty(Aj.size + 1, dtype=Ap.dtype)
    mask_sum[0] = 0
    mask_sum[1:] = mask
    cupy.cumsum(mask_sum, out=mask_sum)
    Bp = mask_sum[Ap]
    Bj = Aj[mask] - start
    Bx = Ax[mask]
    return Bx, Bj, Bp


def _csr_indptr_to_coo_rows(nnz, Bp):
    if Bp.dtype == cupy.int64:
        # TODO(eriknw): cuSPARSE--remove when xcsr2coo supports int64
        from cupyx.cusparse import _indptr_to_coo
        return _indptr_to_coo(Bp, nnz=nnz)

    from cupy_backends.cuda.libs import cusparse

    out_rows = cupy.empty(nnz, dtype=numpy.int32)

    # Build a COO row array from output CSR indptr.
    # Calling backend cusparse API directly to avoid
    # constructing a whole COO object.
    handle = device.get_cusparse_handle()
    if runtime.is_hip and nnz == 0:
        raise ValueError('hipSPARSE currently cannot handle '
                         'sparse matrices with null ptrs')
    cusparse.xcsr2coo(
        handle, Bp.data.ptr, nnz, Bp.size-1, out_rows.data.ptr,
        cusparse.CUSPARSE_INDEX_BASE_ZERO)

    return out_rows


def _select_last_indices(i, j, x, idx_dtype):
    """Find the unique indices for each row and keep only the last"""
    i = cupy.asarray(i, dtype=idx_dtype)
    j = cupy.asarray(j, dtype=idx_dtype)

    stacked = cupy.stack([j, i])
    order = cupy.lexsort(stacked).astype(idx_dtype)

    indptr_inserts = i[order]
    indices_inserts = j[order]
    data_inserts = x[order]

    mask = cupy.ones(indptr_inserts.size, dtype='bool')
    _unique_mask_kern(indptr_inserts, indices_inserts, order, mask,
                      size=indptr_inserts.size-1)

    return indptr_inserts[mask], indices_inserts[mask], data_inserts[mask]


_insert_many_populate_arrays = _core.ElementwiseKernel(
    '''raw I insert_indices, raw T insert_values, raw I insertion_indptr,
        raw I Ap, raw I Aj, raw T Ax, raw I Bp''',
    'raw I Bj, raw T Bx', '''

        const I input_row_start = Ap[i];
        const I input_row_end = Ap[i+1];
        const I input_count = input_row_end - input_row_start;

        const I insert_row_start = insertion_indptr[i];
        const I insert_row_end = insertion_indptr[i+1];
        const I insert_count = insert_row_end - insert_row_start;

        I input_offset = 0;
        I insert_offset = 0;

        I output_n = Bp[i];

        I cur_existing_index = -1;
        T cur_existing_value = -1;

        I cur_insert_index = -1;
        T cur_insert_value = -1;

        if(input_offset < input_count) {
            cur_existing_index = Aj[input_row_start+input_offset];
            cur_existing_value = Ax[input_row_start+input_offset];
        }

        if(insert_offset < insert_count) {
            cur_insert_index = insert_indices[insert_row_start+insert_offset];
            cur_insert_value = insert_values[insert_row_start+insert_offset];
        }


        for(I jj = 0; jj < input_count + insert_count; jj++) {

            // if we have both available, use the lowest one.
            if(input_offset < input_count &&
               insert_offset < insert_count) {

                if(cur_existing_index < cur_insert_index) {
                    Bj[output_n] = cur_existing_index;
                    Bx[output_n] = cur_existing_value;

                    ++input_offset;

                    if(input_offset < input_count) {
                        cur_existing_index = Aj[input_row_start+input_offset];
                        cur_existing_value = Ax[input_row_start+input_offset];
                    }


                } else {
                    Bj[output_n] = cur_insert_index;
                    Bx[output_n] = cur_insert_value;

                    ++insert_offset;
                    if(insert_offset < insert_count) {
                        cur_insert_index =
                            insert_indices[insert_row_start+insert_offset];
                        cur_insert_value =
                            insert_values[insert_row_start+insert_offset];
                    }
                }

            } else if(input_offset < input_count) {
                Bj[output_n] = cur_existing_index;
                Bx[output_n] = cur_existing_value;

                ++input_offset;
                if(input_offset < input_count) {
                    cur_existing_index = Aj[input_row_start+input_offset];
                    cur_existing_value = Ax[input_row_start+input_offset];
                }

            } else {
                    Bj[output_n] = cur_insert_index;
                    Bx[output_n] = cur_insert_value;

                    ++insert_offset;
                    if(insert_offset < insert_count) {
                        cur_insert_index =
                            insert_indices[insert_row_start+insert_offset];
                        cur_insert_value =
                            insert_values[insert_row_start+insert_offset];
                    }
            }

            output_n++;
        }
    ''', 'cupyx_scipy_sparse_csr_copy_existing_indices_kern', no_return=True)


# Create a filter mask based on the lowest value of order
_unique_mask_kern = _core.ElementwiseKernel(
    '''raw I rows, raw I cols, raw I order''',
    '''raw bool mask''',
    """
    I cur_row = rows[i];
    I next_row = rows[i+1];

    I cur_col = cols[i];
    I next_col = cols[i+1];

    I cur_order = order[i];
    I next_order = order[i+1];

    if(cur_row == next_row && cur_col == next_col) {
        if(cur_order < next_order)
            mask[i] = false;
        else
            mask[i+1] = false;
    }
    """,
    'cupyx_scipy_sparse_unique_mask_kern',
    no_return=True
)


def _csr_sample_values(n_row, n_col,
                       Ap, Aj, Ax,
                       Bi, Bj, not_found_val=0):
    """Populate data array for a set of rows and columns
    Args
        n_row : total number of rows in input array
        n_col : total number of columns in input array
        Ap : indptr array for input sparse matrix
        Aj : indices array for input sparse matrix
        Ax : data array for input sparse matrix
        Bi : array of rows to extract from input sparse matrix
        Bj : array of columns to extract from input sparse matrix
    Returns
        Bx : data array for output sparse matrix
    """

    return _csr_sample_values_kern(n_row, n_col,
                                   Ap, Aj, Ax,
                                   Bi, Bj,
                                   not_found_val,
                                   size=Bi.size)


_csr_sample_values_kern = _core.ElementwiseKernel(
    '''I n_row, I n_col, raw I Ap, raw I Aj, raw T Ax,
    raw I Bi, raw I Bj, I not_found_val''',
    'raw T Bx', '''
    const I row = Bi[i];
    const I col = Bj[i];
    const I j = row < 0 ? row + n_row : row;
    const I k = col < 0 ? col + n_col : col;
    const I row_start = Ap[j];
    const I row_end   = Ap[j+1];
    T x = 0;
    bool val_found = false;
    for(I jj = row_start; jj < row_end; jj++) {
        if (Aj[jj] == k) {
            x += Ax[jj];
            val_found = true;
        }
    }
    Bx[i] = val_found ? x : not_found_val;
''', 'cupyx_scipy_sparse_csr_sample_values_kern')


class IndexMixin:
    """
    This class provides common dispatching and validation logic for indexing.
    """

    def __getitem__(self, key):
        if self.ndim == 1:
            return self._getitem_1d(key)

        row, col = self._parse_indices(key)
        result = self._getitem_2d(row, col)
        # For sparse *arrays*, an integer index reduces that axis: exactly
        # one integer -> 1-D, both integers -> scalar (already handled by
        # _get_intXint).  Matrices keep the legacy 2-D result.  scipy
        # returns a 1-D COO array for the reduced result; route through COO
        # (the only format that supports a 1-D shape -- CSC's reshape would
        # otherwise raise).
        if isinstance(self, sparray) and issparse(result):
            row_int = isinstance(row, _int_scalar_types)
            col_int = isinstance(col, _int_scalar_types)
            if row_int != col_int:
                length = result.shape[1] if row_int else result.shape[0]
                result = result.tocoo().reshape((length,))
        return result

    def _normalize_1d_key(self, key):
        """Split a 1-D index key into its real axis and new-axis counts.

        Returns ``(real_key, none_before, none_after)``: ``real_key`` is
        the single index applied to the one real axis (a full slice when
        the key is only ``None`` / ``Ellipsis``), and ``none_before`` /
        ``none_after`` count the ``None`` (new-axis) entries positioned
        before/after that real axis.  Follows numpy semantics -- an
        ``Ellipsis`` expands to the real axis, and a key with no explicit
        index appends the axis at the end.  Raises ``IndexError`` for more
        than one ``Ellipsis`` or more than one real index (matching
        numpy/scipy), so it is shared by ``__getitem__`` and
        ``__setitem__``.
        """
        if not isinstance(key, tuple):
            key = (key,)
        if sum(k is Ellipsis for k in key) > 1:
            raise IndexError(
                "an index can only have a single ellipsis ('...')")
        reals = [k for k in key if k is not None and k is not Ellipsis]
        if len(reals) > 1:
            raise IndexError(
                'too many indices for array: array is 1-dimensional, '
                f'but {len(reals)} were indexed')
        has_real = len(reals) == 1
        none_before = none_after = 0
        placed = False
        for k in key:
            if k is None:
                if placed:
                    none_after += 1
                else:
                    none_before += 1
            elif k is Ellipsis:
                # Ellipsis marks the real axis only when no explicit index
                # does (there it stands for a full slice).
                if not has_real:
                    placed = True
            else:
                placed = True
        return (reals[0] if has_real else slice(None)), none_before, none_after

    def _getitem_1d_axis(self, key):
        """Index the single real axis of a 1-D array via its (1, N) backing.

        A slice / 1-D array key yields a 1-D result whose format is
        preserved (matching scipy); an integer key yields a 0-D scalar; a
        2-D integer array key gathers into a same-shaped 2-D result
        (matching numpy/scipy).
        """
        backing = self._as_2d()
        row, col = backing._parse_indices((0, key))
        if isinstance(col, cupy.ndarray) and col.ndim == 2:
            flat = backing._getitem_2d(0, col.ravel())
            return self._squeeze_to_1d(flat).reshape(col.shape)
        result = backing._getitem_2d(row, col)
        if issparse(result):
            return self._squeeze_to_1d(result)
        return result

    def _getitem_1d(self, key):
        """Index a 1-D array.

        Delegates the real axis to :meth:`_getitem_1d_axis`, then re-adds
        any ``None`` (new-axis) entries.  An integer real key collapses the
        axis to a scalar that each new axis wraps back up, staying in the
        source format (matching scipy); a surviving real axis promoted by a
        new axis becomes 2-D COO (the only 1-D->2-D sparse promotion, also
        matching scipy).  cupy sparse is at most 2-D, so keys implying more
        dimensions raise ``IndexError``.
        """
        real_key, none_before, none_after = self._normalize_1d_key(key)
        base = self._getitem_1d_axis(real_key)

        if none_before == 0 and none_after == 0:
            return base

        if not issparse(base):
            # Integer key collapsed the real axis to a scalar.
            n_axes = none_before + none_after
            if n_axes == 1:
                return type(self)(cupy.atleast_1d(base))
            if n_axes == 2:
                return type(self)(cupy.atleast_2d(base))
            raise IndexError(
                'Indexing that leads to more than 2 dimensions is not '
                'supported')

        if base.ndim != 1 or none_before + none_after > 1:
            raise IndexError(
                'Indexing that leads to more than 2 dimensions is not '
                'supported')
        n = base.shape[0]
        return base.reshape((1, n) if none_before else (n, 1))

    def _getitem_2d(self, row, col):
        # Dispatch to specialized methods.
        if isinstance(row, _int_scalar_types):
            if isinstance(col, _int_scalar_types):
                return self._get_intXint(row, col)
            elif isinstance(col, slice):
                return self._get_intXslice(row, col)
            elif col.ndim == 1:
                return self._get_intXarray(row, col)
            raise IndexError('index results in >2 dimensions')
        elif isinstance(row, slice):
            if isinstance(col, _int_scalar_types):
                return self._get_sliceXint(row, col)
            elif isinstance(col, slice):
                if row == slice(None) and row == col:
                    return self.copy()
                return self._get_sliceXslice(row, col)
            elif col.ndim == 1:
                return self._get_sliceXarray(row, col)
            raise IndexError('index results in >2 dimensions')
        elif row.ndim == 1:
            if isinstance(col, _int_scalar_types):
                return self._get_arrayXint(row, col)
            elif isinstance(col, slice):
                return self._get_arrayXslice(row, col)
        else:  # row.ndim == 2
            if isinstance(col, _int_scalar_types):
                return self._get_arrayXint(row, col)
            elif isinstance(col, slice):
                raise IndexError('index results in >2 dimensions')
            elif row.shape[1] == 1 and (col.ndim == 1 or col.shape[0] == 1):
                # special case for outer indexing
                return self._get_columnXarray(row[:, 0], col.ravel())

        # The only remaining case is inner (fancy) indexing
        try:
            row, col = cupy.broadcast_arrays(row, col)
        except ValueError as e:
            # Match scipy 1.17: shape-mismatch on fancy indexing
            # raises IndexError, not ValueError.
            raise IndexError(
                f'shape mismatch: indexing arrays could not be '
                f'broadcast together with shapes {row.shape} '
                f'{col.shape}'
            ) from e
        if row.shape != col.shape:
            raise IndexError('number of row and column indices differ')
        if row.size == 0:
            return self.__class__(cupy.atleast_2d(row).shape, dtype=self.dtype)
        return self._get_arrayXarray(row, col)

    def __setitem__(self, key, x):
        if self.ndim == 1:
            # Assign on the (1, N) backing (column axis), then adopt the
            # mutated arrays back onto this 1-D array.  ``None`` new-axis
            # entries are size-1 broadcast axes that do not change which
            # elements are addressed, so the shared key normalizer reduces
            # the key to its real axis (also rejecting too-many-indices and
            # multi-ellipsis keys, matching __getitem__ and numpy/scipy).
            # A 1-D sparse RHS is promoted to its (1, N) backing so the 2-D
            # assignment code (which reads x.shape[1]) sees a 2-D operand.
            real_key, _, _ = self._normalize_1d_key(key)
            if issparse(x) and x.ndim == 1:
                x = x._as_2d()
            self._apply_2d_inplace(lambda m: m.__setitem__((0, real_key), x))
            return
        row, col = self._parse_indices(key)

        if isinstance(row, _int_scalar_types) and\
                isinstance(col, _int_scalar_types):
            # A 1x1 sparse RHS (scipy/cupy sparse) is a valid scalar
            # source -- densify it before checking size.
            if issparse(x):
                x = cupy.asarray(x.toarray(), dtype=self.dtype)
            else:
                x = cupy.asarray(x, dtype=self.dtype)
            if x.size != 1:
                raise ValueError('Trying to assign a sequence to an item')
            self._set_intXint(row, col, x.flat[0])
            return

        if isinstance(row, slice):
            row = cupy.arange(*row.indices(self.shape[0]))[:, None]
        else:
            row = cupy.atleast_1d(row)

        if isinstance(col, slice):
            col = cupy.arange(*col.indices(self.shape[1]))[None, :]
            if row.ndim == 1:
                row = row[:, None]
        else:
            col = cupy.atleast_1d(col)

        i, j = cupy.broadcast_arrays(row, col)
        if i.shape != j.shape:
            raise IndexError('number of row and column indices differ')

        if issparse(x):
            if i.ndim == 1:
                # Inner indexing, so treat them like row vectors.
                i = i[None]
                j = j[None]
            broadcast_row = x.shape[0] == 1 and i.shape[0] != 1
            broadcast_col = x.shape[1] == 1 and i.shape[1] != 1
            if not ((broadcast_row or x.shape[0] == i.shape[0]) and
                    (broadcast_col or x.shape[1] == i.shape[1])):
                raise ValueError('shape mismatch in assignment')
            if x.size == 0:
                return
            x = x.tocoo(copy=True)
            x.sum_duplicates()
            self._set_arrayXarray_sparse(i, j, x)
        else:
            # Make x and i into the same shape
            x = cupy.asarray(x, dtype=self.dtype)
            x, _ = cupy.broadcast_arrays(x, i)
            if x.size == 0:
                return
            x = x.reshape(i.shape)
            self._set_arrayXarray(i, j, x)

    def _is_scalar(self, index):
        if isinstance(index, (cupy.ndarray, numpy.ndarray)) and \
                index.ndim == 0 and index.size == 1:
            return True
        return False

    def _parse_indices(self, key):
        M, N = self.shape
        row, col = _unpack_index(key, self.shape)

        if self._is_scalar(row):
            row = row.item()  # synchronize!
        if self._is_scalar(col):
            col = col.item()  # synchronize!

        # Scipy calls sputils.isintlike() rather than
        # isinstance(x, _int_scalar_types). Comparing directly to int
        # here to minimize the impact of nested exception catching

        if isinstance(row, _int_scalar_types):
            row = _normalize_index(row, M, 'row')
        elif not isinstance(row, slice):
            row = self._asindices(row, M)

        if isinstance(col, _int_scalar_types):
            col = _normalize_index(col, N, 'column')
        elif not isinstance(col, slice):
            col = self._asindices(col, N)

        return row, col

    def _asindices(self, idx, length):
        """Convert `idx` to a valid index for an axis with a given length.
        Subclasses that need special validation can override this method.

        idx is assumed to be at least a 1-dimensional array-like, but can
        have no more than 2 dimensions.
        """
        try:
            x = cupy.asarray(idx, dtype=self.indices.dtype)
        except (ValueError, TypeError, MemoryError):
            raise IndexError('invalid index')

        if x.ndim not in (1, 2):
            raise IndexError('Index dimension must be <= 2')

        return x % length

    def _get_intXint(self, row, col):
        raise NotImplementedError()

    def _get_intXarray(self, row, col):
        raise NotImplementedError()

    def _get_intXslice(self, row, col):
        raise NotImplementedError()

    def _get_sliceXint(self, row, col):
        raise NotImplementedError()

    def _get_sliceXslice(self, row, col):
        raise NotImplementedError()

    def _get_sliceXarray(self, row, col):
        raise NotImplementedError()

    def _get_arrayXint(self, row, col):
        raise NotImplementedError()

    def _get_arrayXslice(self, row, col):
        raise NotImplementedError()

    def _get_columnXarray(self, row, col):
        raise NotImplementedError()

    def _get_arrayXarray(self, row, col):
        raise NotImplementedError()

    def _set_intXint(self, row, col, x):
        raise NotImplementedError()

    def _set_arrayXarray(self, row, col, x):
        raise NotImplementedError()

    def _set_arrayXarray_sparse(self, row, col, x):
        # Fall back to densifying x
        x = cupy.asarray(x.toarray(), dtype=self.dtype)
        x, _ = cupy.broadcast_arrays(x, row)
        self._set_arrayXarray(row, col, x)


def _try_is_scipy_sparse(index):
    """True for any scipy.sparse object (matrix or array)."""
    if scipy_available:
        return scipy.sparse.issparse(index)
    return False


def _check_mask_shape(mask, shape):
    if mask is None:
        return
    assert mask.dtype == numpy.bool_
    if mask.shape != shape:
        raise IndexError(
            f"boolean array index has incorrect length: "
            f"{mask.shape} instead of {shape}"
        )


def _unpack_index(index, shape):
    """ Parse index. Always return a tuple of the form (row, col).
    Valid type for row/col is integer, slice, or array of integers.

    Returns:
          resulting row & col indices : single integer, slice, or
          array of integers. If row & column indices are supplied
          explicitly, they are used as the major/minor indices.
          If only one index is supplied, the minor index is
          assumed to be all (e.g., [maj, :]).
    """
    # First, check if indexing with single boolean matrix.
    if ((isinstance(index, (_spbase, cupy.ndarray,
                            numpy.ndarray))
         or _try_is_scipy_sparse(index))
            and index.ndim == 2 and index.dtype.kind == 'b'):
        _check_mask_shape(index, shape)
        return index.nonzero()

    # Parse any ellipses.
    index = _eliminate_ellipsis(index)

    # Next, parse the tuple or object
    if isinstance(index, tuple):
        if len(index) == 2:
            row, col = index
        elif len(index) == 1:
            row, col = index[0], slice(None)
        elif len(index) == 0:
            row, col = slice(None), slice(None)
        else:
            raise IndexError('invalid number of indices')
    else:
        idx = _compatible_boolean_index(index, shape)
        if idx is None:
            row, col = index, slice(None)
        elif idx.ndim < 2:
            idx = _boolean_index_to_array(idx)
            return idx, slice(None)
        elif idx.ndim == 2:
            return idx.nonzero()
    # Next, check for validity and transform the index as needed.
    if issparse(row) or issparse(col):
        # Supporting sparse boolean indexing with both row and col does
        # not work because spmatrix.ndim is always 2.
        raise IndexError(
            'Indexing with sparse matrices is not supported '
            'except boolean indexing where matrix and index '
            'are equal shapes.')
    bool_row = _compatible_boolean_index(row, (shape[0],))
    bool_col = _compatible_boolean_index(col, (shape[1],))
    if bool_row is not None:
        row = _boolean_index_to_array(bool_row)
    if bool_col is not None:
        col = _boolean_index_to_array(bool_col)
    return row, col


def _eliminate_ellipsis(index):
    """Process indices with Ellipsis. Returns modified index."""
    if index is Ellipsis:
        return (slice(None), slice(None))

    if not isinstance(index, tuple):
        return index

    # Find first ellipsis.
    for j, v in enumerate(index):
        if v is Ellipsis:
            first_ellipsis = j
            break
    else:
        return index

    # Try to expand it using shortcuts for common cases
    if len(index) == 1:
        return (slice(None), slice(None))
    if len(index) == 2:
        if first_ellipsis == 0:
            if index[1] is Ellipsis:
                return (slice(None), slice(None))
            return (slice(None), index[1])
        return (index[0], slice(None))

    # Expand it using a general-purpose algorithm
    tail = []
    for v in index[first_ellipsis+1:]:
        if v is not Ellipsis:
            tail.append(v)
    nd = first_ellipsis + len(tail)
    nslice = max(0, 2 - nd)
    return index[:first_ellipsis] + (slice(None),) * nslice + tuple(tail,)


def _normalize_index(x, dim, name):
    if x < -dim or x >= dim:
        raise IndexError('{} ({}) out of range'.format(name, x))
    if x < 0:
        x += dim
    return x


def _first_element_bool(idx, max_dim=2):
    """Returns True if first element of the incompatible
    array type is boolean.
    """
    if max_dim < 1:
        return None
    try:
        first = idx[0] if len(idx) > 0 else None
    except TypeError:
        return None
    if isinstance(first, _bool_scalar_types):
        return True
    return _first_element_bool(first, max_dim-1)


def _compatible_boolean_index(idx, shape=None):
    """Returns a boolean index array that can be converted to
    integer array. Returns None if no such array exists.
    """
    result = None
    # presence of attribute `ndim` indicates a compatible array type.
    if hasattr(idx, 'ndim'):
        if idx.dtype.kind == 'b':
            result = idx
    # non-ndarray bool collection should be converted to ndarray
    elif _first_element_bool(idx):
        result = cupy.asarray(idx, dtype='bool')

    if result is not None and shape is not None:
        expected = shape if (len(shape) == 2 and result.ndim == 2) \
            else (shape[0],)
        _check_mask_shape(result, expected)
    return result


def _boolean_index_to_array(idx):
    if idx.ndim > 1:
        raise IndexError('invalid index shape')
    idx = cupy.array(idx, dtype=idx.dtype)
    return cupy.where(idx)[0]
