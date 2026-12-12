cimport cython  # NOQA

from . cimport _scalar

import numpy
import warnings

from libc.stddef cimport size_t
from libc.stdint cimport uint32_t, uint64_t

from cupy.backends.backend.api cimport runtime
from cupy.exceptions import ComplexWarning

cdef extern from "cupy/dsfloat_types.h":
    uint64_t dsfloat64_from_double_bits(double x) noexcept nogil
    double dsfloat64_to_double_bits(
        uint32_t hi_bits, uint32_t lo_bits) noexcept nogil
    void dsfloat64_from_double_batch(
        const double* src, uint32_t* dst, size_t n) noexcept nogil
    void dsfloat64_to_double_batch(
        const uint32_t* packed, double* dst, size_t n) noexcept nogil

# Ascend-only dependency: the aclnn dtype mapping lives in the Ascend backend
# extension, which is not built for CUDA/HIP.  `IF` (compile-time) keeps the
# cimport out of those builds; it is only referenced by the ELSE branch of
# `to_cuda_dtype()` below, which is Ascend-only as well.
IF CUPY_CANN_VERSION > 0:
    from cupy.backends.ascend.api.acl_utils cimport numpy_dtype_to_acl_dtype

cdef str all_type_chars = '?bhilqBHILQefdFD'
cdef bytes all_type_chars_b = all_type_chars.encode()
# for c in '?bhilqBHILQefdFD':
#    print('#', c, '...', np.dtype(c).name)
# ? ... bool
# b ... int8
# h ... int16
# i ... int32
# l ... int64  (int32 in windows)
# q ... int64
# B ... uint8
# H ... uint16
# I ... uint32
# L ... uint64  (uint32 in windows)
# Q ... uint64
# e ... float16
# f ... float32
# d ... float64
# F ... complex64
# D ... complex128

cdef dict _dtype_dict = {}
cdef _dtype = numpy.dtype


# -----------------------------------------------------------------------------
# dsfloat64 / dscomplex128
#
# 这两个 dtype 没有单字母 typecode，也不扩展 NumPy 内置 typenum：底层用结构化
# f32/void dtype 承载分量，靠 metadata 识别全名。派发层必须 name-first 路由，
# 不能按 dtype.char 落入现有的 uint/float64 promote 表。
# -----------------------------------------------------------------------------
cdef dict _DSFLOAT_DTYPES = {}


cdef void _init_dsfloat_dtypes():
    _DSFLOAT_DTYPES['dsfloat64'] = _dtype(
        [('hi', '<f4'), ('lo', '<f4')],
        metadata={'dsdtype': 'dsfloat64', 'lanes': 2})
    _DSFLOAT_DTYPES['dscomplex128'] = _dtype(
        [('re_hi', '<f4'), ('re_lo', '<f4'),
         ('im_hi', '<f4'), ('im_lo', '<f4')],
        metadata={'dsdtype': 'dscomplex128', 'lanes': 4})


_init_dsfloat_dtypes()

dsfloat64 = _DSFLOAT_DTYPES['dsfloat64']
dscomplex128 = _DSFLOAT_DTYPES['dscomplex128']


cpdef object resolve_dsdtype(str name):
    """Resolve a full dsfloat dtype name; return None for ordinary dtypes."""
    if name is None:
        return None
    return _DSFLOAT_DTYPES.get(name)


cpdef object get_dsdtype_name(dtype):
    """Return 'dsfloat64'/'dscomplex128' for dsfloat dtypes, else None."""
    cdef object meta = getattr(dtype, 'metadata', None)
    if meta is None:
        return None
    return meta.get('dsdtype')


cdef bint check_supported_dtype(cnp.dtype dtype, bint error) except -1:
    """ Returns true on success but otherwise raises an error. """

    if dtype.byteorder == b">":
        if not error:
            return False
        raise ValueError(
            f'Unsupported dtype {dtype} with big-endian byte-order')

    if get_dsdtype_name(dtype) is not None:
        return True

    if dtype.type in all_type_chars_b:
        return True  # fast-path, these are always OK
    elif dtype.type_num == cnp.NPY_VOID and (
            not cnp.PyDataType_HASSUBARRAY(dtype) and dtype.itemsize != 0):
        # Support structured dtypes and void (not subarray here specifically).
        # We don't really need to know anything about the dtype, but cannot
        # do references (copying back to CPU would be wrong).
        # Of course... the user may not be able to _do_ anything with it!
        if dtype.flags & (
                _scalar.NPY_ITEM_REFCOUNT | _scalar.NPY_ITEM_IS_POINTER):
            # Note, NumPy may (currently) flag this if a dtype has "holes"
            # such as `np.ones(10, dtype="i,O,i")[["f0", "f1"]]`.
            raise ValueError(
                f"Unsupported dtype {dtype} because it contains references "
                "which cannot be supported by CuPy.\n"
                "This may happen even if a dtype only contains basic types "
                "if the original array contained e.g. object dtype.")

        # We can represents the underlying bytes in CuPy, although it is very
        # possible that the included fields will not be usable in the end.
        # I.e. an error may be raised when launching a kernel with this.
        return True

    try:
        _scalar.get_typename(dtype)  # allow if we know a C typename.
        return True
    except (ValueError, KeyError):
        if not error:
            return False
        else:
            raise ValueError(f'Unsupported dtype {dtype}') from None


cdef _init_dtype_dict():
    for i in (int, float, bool, complex, None):
        dtype = _dtype(i)
        _dtype_dict[i] = (dtype, dtype.itemsize)
    for i in all_type_chars:
        dtype = _dtype(i)
        item = (dtype, dtype.itemsize)
        _dtype_dict[i] = item
        _dtype_dict[dtype.type] = item
    for i in {str(_dtype(i)) for i in all_type_chars}:
        dtype = _dtype(i)
        _dtype_dict[i] = (dtype, dtype.itemsize)
    for name, dtype in _DSFLOAT_DTYPES.items():
        item = (dtype, dtype.itemsize)
        _dtype_dict[name] = item
        _dtype_dict[dtype] = item


_init_dtype_dict()


@cython.profile(False)
cpdef get_dtype(t):
    ret = _dtype_dict.get(t, None)
    if ret is None:
        return _dtype(t)
    return ret[0]


@cython.profile(False)
cpdef tuple get_dtype_with_itemsize(t, bint check_support):
    # check_support for clarity, mainly array creation has to check.
    ret = _dtype_dict.get(t, None)
    if ret is not None:
        # Simple dtype request by user, always valid.
        return ret

    t = _dtype(t)
    if check_support:
        check_supported_dtype(t, error=True)
    return t, t.itemsize


cpdef object double_array_to_dsfloat64(
        object src, object dsfloat_dtype=None, str order='C'):
    """Convert a host float64 array into dsfloat64 (hi, lo) bits."""
    cdef object dst_dtype = dsfloat64 if dsfloat_dtype is None else dsfloat_dtype
    cdef object src_flat = numpy.ravel(
        numpy.asarray(src, dtype=numpy.float64), order=order)
    cdef Py_ssize_t n = src_flat.size
    # numpy.ravel() of a structured dtype's field makes a copy, so write the
    # raw uint32 lanes directly and attach the dsfloat64 dtype afterwards.
    cdef object raw = numpy.empty(2 * n, dtype=numpy.uint32)
    cdef double[::1] s = src_flat
    cdef uint32_t[::1] lanes = raw

    if n > 0:
        dsfloat64_from_double_batch(&s[0], &lanes[0], n)
    return raw.view(dtype=dst_dtype).reshape(numpy.shape(src), order=order)


cpdef object dsfloat64_array_to_double(
        object src, object out=None, str order='C'):
    """Convert a host dsfloat64 (hi, lo) array into native float64."""
    cdef object src_arr = (
        numpy.asfortranarray(src) if order == 'F'
        else numpy.ascontiguousarray(src))
    cdef object raw = src_arr.ravel(order='A').view(numpy.uint32)
    cdef object dst = (
        numpy.empty(numpy.shape(src), dtype=numpy.float64, order=order)
        if out is None else out)
    cdef object dst_flat = numpy.ravel(dst, order=order)
    cdef uint32_t[::1] lanes = raw
    cdef double[::1] d = dst_flat
    cdef Py_ssize_t n = d.shape[0]

    if n > 0:
        dsfloat64_to_double_batch(&lanes[0], &d[0], n)
    return dst


cpdef object complex_array_to_dscomplex128(
        object src, object dscomplex_dtype=None, str order='C'):
    """Convert a host complex128 array into dscomplex128 AoS bits.

    dscomplex128 stores (re_hi, re_lo, im_hi, im_lo) float32 lanes; each pair
    is produced by the same double -> dsfloat64 bridge as the real dtype.
    """
    cdef object dst_dtype = (
        dscomplex128 if dscomplex_dtype is None else dscomplex_dtype)
    cdef object src_flat = numpy.ravel(
        numpy.asarray(src, dtype=numpy.complex128), order=order)
    # complex128 memory layout is two interleaved float64 (re, im).
    cdef object src_real = src_flat.view(numpy.float64)
    cdef Py_ssize_t n = src_flat.size
    # Raw uint32 lanes (4 per element), structured dtype attached afterwards.
    cdef object raw = numpy.empty(4 * n, dtype=numpy.uint32)
    cdef double[::1] s = src_real
    cdef uint32_t[::1] lanes = raw
    cdef uint64_t bits
    cdef uint32_t hi_bits, lo_bits
    cdef Py_ssize_t i

    with nogil:
        for i in range(n):
            # re pair -> lanes[4i], lanes[4i+1]; im pair -> lanes[4i+2..3]
            bits = dsfloat64_from_double_bits(s[2 * i])
            lo_bits = <uint32_t>bits           # low word  = hi lane
            hi_bits = <uint32_t>(bits >> 32)   # high word = lo lane
            lanes[4 * i] = lo_bits
            lanes[4 * i + 1] = hi_bits
            bits = dsfloat64_from_double_bits(s[2 * i + 1])
            lo_bits = <uint32_t>bits
            hi_bits = <uint32_t>(bits >> 32)
            lanes[4 * i + 2] = lo_bits
            lanes[4 * i + 3] = hi_bits
    return raw.view(dtype=dst_dtype).reshape(numpy.shape(src), order=order)


cpdef object dscomplex128_array_to_complex(
        object src, object out=None, str order='C'):
    """Convert a host dscomplex128 (re_hi, re_lo, im_hi, im_lo) array into
    native complex128."""
    cdef object src_arr = (
        numpy.asfortranarray(src) if order == 'F'
        else numpy.ascontiguousarray(src))
    cdef object raw = src_arr.ravel(order='A').view(numpy.uint32)
    cdef object dst = (
        numpy.empty(numpy.shape(src), dtype=numpy.complex128, order=order)
        if out is None else out)
    cdef object dst_real = numpy.ravel(dst, order=order).view(numpy.float64)
    cdef uint32_t[::1] lanes = raw
    cdef double[::1] d = dst_real
    cdef Py_ssize_t n = d.shape[0] // 2
    cdef Py_ssize_t i

    with nogil:
        for i in range(n):
            d[2 * i] = dsfloat64_to_double_bits(lanes[4 * i], lanes[4 * i + 1])
            d[2 * i + 1] = dsfloat64_to_double_bits(
                lanes[4 * i + 2], lanes[4 * i + 3])
    return dst


cpdef int to_cuda_dtype(dtype, bint is_half_allowed=False) except -1:
    IF CUPY_CANN_VERSION <= 0:
        cdef str dtype_char
        try:
            dtype_char = dtype.char
        except AttributeError:
            dtype_char = dtype

        if dtype_char == 'e' and is_half_allowed:
            return runtime.CUDA_R_16F
        elif dtype_char == 'f':
            return runtime.CUDA_R_32F
        elif dtype_char == 'd':
            return runtime.CUDA_R_64F
        elif dtype_char == 'F':
            return runtime.CUDA_C_32F
        elif dtype_char == 'D':
            return runtime.CUDA_C_64F
        elif dtype_char is not dtype and dtype.name == "bfloat16":
            # TODO(seberg): Better way to map this, doesn't support chars
            # due to ml_dtypes using 'E' (for now 2025-01)
            return runtime.CUDA_R_16BF
        elif dtype_char == 'E' and is_half_allowed:
            # complex32, not supported in NumPy
            return runtime.CUDA_C_16F
        else:
            raise TypeError('dtype is not supported: {}'.format(dtype))

    ELSE:
        return numpy_dtype_to_acl_dtype(dtype, is_half_allowed)

cdef _numpy_can_cast = numpy.can_cast


cpdef void _raise_if_invalid_cast(
    from_dt, to_dt, str casting, argname="array data"
) except *:
    """Raise an error if a cast is not valid.  Also checks whether the cast
    goes from complex to real and warns if it does.

    The error raised can be customized by giving `obj`.  May pass a (lambda)
    function to avoid string construction on success.
    This function exists mainly to build a similar error everywhere.

    """
    if from_dt is to_dt:
        return

    to_dt = get_dtype(to_dt)  # may still be a type not a dtype instance

    if casting == "same_kind" and from_dt.kind == to_dt.kind:
        # same-kind is the most common casting used and for NumPy dtypes.
        return
    if _numpy_can_cast(from_dt, to_dt, casting):
        if casting == "unsafe" and from_dt.kind == "c" and to_dt.kind in "iuf":
            # Complex warning, we are dropping the imagine part:
            warnings.warn(
                'Casting complex values to real discards the imaginary part',
                ComplexWarning)

        return

    # Casting is not possible, raise the error
    if not isinstance(argname, str):
        argname = argname()
    raise TypeError(
        f'Cannot cast {argname} from {from_dt!r} to {to_dt!r} '
        f'according to the rule \'{casting}\'')


cdef dict dtype_format = {
    intern("?"): intern("?"),
    intern("b"): intern("b"),
    intern("h"): intern("h"),
    intern("i"): intern("i"),
    intern("l"): intern("l"),
    intern("q"): intern("q"),
    intern("B"): intern("B"),
    intern("H"): intern("H"),
    intern("I"): intern("I"),
    intern("L"): intern("L"),
    intern("Q"): intern("Q"),
    intern("e"): intern("e"),
    intern("f"): intern("f"),
    intern("d"): intern("d"),
    intern("F"): intern("Zf"),
    intern("D"): intern("Zd"),
}


@cython.profile(False)
cdef void populate_format(Py_buffer* buf, str dtype) except*:
    buf.format = dtype_format[dtype]


def _make_aligned_dtype(
        dtype, *, int alignment=-1, bint recurse=True):
    # Internal version that also return the final alignment for recursion.
    cdef Py_ssize_t final_alignment = 1
    cdef Py_ssize_t itemsize = 0
    cdef Py_ssize_t curr_offset = 0
    cdef Py_ssize_t min_offset = 0  # offset before additional padding
    cdef cnp.dtype descr = cnp.dtype(dtype, align=True)

    if alignment != -1 and (alignment <= 0 or alignment.bit_count() != 1):
        raise ValueError("Reasonable alignments must be >0 and a power of 2.")

    if descr.type_num != cnp.NPY_VOID or (<object>descr).fields is None:
        # Allow this when `alignment=` is passed, we try to add the metadata
        dtype_info = descr  # unchanged for now
        final_alignment = _scalar.get_cuda_alignment(descr)
        curr_offset = descr.itemsize  # asserts itemsize multiple of alignment
    else:
        names = []
        offsets = []
        subdtypes = []

        for name, (subdtype, offset, *_) in (<object>descr).fields.items():
            # The fields tuple can contain a 4th title, we ignore it.
            # (A title is an alternative field name...)
            if offset < min_offset:
                raise ValueError(
                    "make_aligned_dtype() only supports well behaved "
                    "in-order fields as it ignores field offsets.")

            # Keep track of field offset to reject non-ordered inputs.
            min_offset = offset + subdtype.itemsize

            subalignment = None
            if subdtype.metadata:
                subalignment = subdtype.metadata.get("__cuda_alignment__")

            if subalignment is not None:
                # __cuda_alignment__ is defined and overrides everything else.
                pass
            elif subdtype.num != cnp.NPY_VOID or subdtype.fields is None:
                subalignment = _scalar.get_cuda_alignment(subdtype)
            elif not recurse:
                # Must assume the alignment of the subdtype makes sense.
                subalignment = subdtype.alignment
            else:
                subdtype, subalignment = _make_aligned_dtype(
                    subdtype, recurse=recurse)

            if curr_offset % subalignment != 0:
                curr_offset += subalignment - (curr_offset % subalignment)

            final_alignment = max(final_alignment, subalignment)

            names.append(name)
            subdtypes.append(subdtype)
            offsets.append(curr_offset)
            curr_offset += subdtype.itemsize

        dtype_info = dict(names=names, offsets=offsets, formats=subdtypes,
                          itemsize=itemsize)

    metadata = {}
    if alignment != -1:
        if alignment >= final_alignment:
            final_alignment = alignment
            metadata = {"metadata": {"__cuda_alignment__": alignment}}
        else:
            raise ValueError(
                f"make_aligned_dtype(): given alignment={alignment} "
                f"smaller than minimum alignment {final_alignment}"
            )

    itemsize = (
        (curr_offset + final_alignment - 1) // final_alignment
        * final_alignment)

    if descr.type_num != cnp.NPY_VOID:
        if descr.itemsize != itemsize:
            raise ValueError(
                "Alignment larger than itemsize for non-structured dtype.")
    else:
        if descr.itemsize > itemsize:
            raise ValueError(
                "Input descriptor had larger itemsize than inferred.")
        dtype_info["itemsize"] = itemsize

    # Create a new dtype enforcing the newly computed offsets.
    return cnp.dtype(dtype_info, align=True, **metadata), final_alignment


def make_aligned_dtype(
        dtype, *, int alignment=-1, bint recurse=True):
    """Create a new structured dtype from a NumPy dtype or dtype-like with
    sufficient alignment for GPU use.

    Args:
        dtype: Data type specifier compatible with NumPy.
        alignment: Desired alignment of the resulting dtype. The dtype
            will be padded to ensure this alignment for CuPy.

            .. note::
                When the requested alignment is smaller than the minimal
                inferred one an error will be raised.
                When it is larger, CuPy will attach this alignment as
                metadata to the structured dtype. This is used for structured
                dtypes in the kernel and when nesting.

                Note that metadata may be lost in many operations.

        recurse: Whether to recurse into nested structures, defaults to True.
            When ``False``, the nested struct is assumed to be already
            sufficiently aligned.

    Returns:
        numpy.dtype: A dtype object with the desired alignment.


    Notes:
        By default this function recurses into nested structures as if
        `alignment=-1` is passed for these.  You can nest a dtype with
        larger alignment by creating it with ``make_aligned_dtype()``.

        NumPy promotion (e.g. in concatenate) may "canonicalize" the dtype
        and drop the struct layout and CuPy alignment metadata.
    """
    cdef cnp.dtype descr = cnp.dtype(dtype, align=True)
    if descr.type_num != cnp.NPY_VOID or (<object>descr).fields is None:
        raise ValueError(
            "make_aligned_dtype() only supports structured dtypes.")

    return _make_aligned_dtype(
        dtype, alignment=alignment, recurse=recurse)[0]


cdef dict _num_to_str_and_descr = {}


@cython.profile(False)
cdef tuple get_str_and_descr(dtype):
    """Get the `.str` and `.descr` for use in the cuda array interface.

    Unfortunately, NumPy is rather slow about this, so we rely on always
    native byte-order and just fast-path all normal types via the type number.

    NOTE: This function assumes only native byte-order inputs are possible.
    """
    res = _num_to_str_and_descr.get(dtype.num)

    if res is not None:
        return res

    res = (dtype.str, dtype.descr)
    if dtype.isbuiltin:
        # `isbuiltin` is a bit weird, but if not zero, we should be able to
        # cache (In practice, it should give what we want here)
        _num_to_str_and_descr[dtype.num] = res

    return res
