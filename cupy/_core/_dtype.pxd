from cpython cimport Py_buffer

cimport numpy as cnp

cdef str all_type_chars
cdef bytes all_type_chars_b

cdef bint check_supported_dtype(cnp.dtype dtype, bint error) except -1
cpdef get_dtype(t)
cpdef tuple get_dtype_with_itemsize(t, bint check_support)
cpdef object resolve_dsdtype(str name)
cpdef object get_dsdtype_name(dtype)
cpdef object double_array_to_dsfloat64(object src, object dsfloat_dtype=*, str order=*)
cpdef object dsfloat64_array_to_double(object src, object out=*, str order=*)
cpdef object complex_array_to_dscomplex128(object src, object dscomplex_dtype=*, str order=*)
cpdef object dscomplex128_array_to_complex(object src, object out=*, str order=*)
cpdef int to_cuda_dtype(dtype, bint is_half_allowed=*) except -1

cpdef void _raise_if_invalid_cast(
    from_dt,
    to_dt,
    str casting,
    argname=*
) except *

cdef void populate_format(Py_buffer* buf, str dtype) except*

cdef tuple get_str_and_descr(dtype)

cdef inline normalize_dtype(dtype):
    """Given an existing NumPy dtype normalize it for cupy.

    Right now, this is a small helper to ensure little-endian.
    Use this when converting from NumPy/CPU arrays where cupy helps the
    user by byte-swapping automatically.
    """
    return dtype.newbyteorder("<")
