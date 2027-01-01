# distutils: language = c++

"""Thin wrapper of Thrust implementations for CuPy API."""

from libc.stdint cimport intptr_t
from libcpp cimport vector

from cupy.cuda cimport common
from cupy.cuda cimport memory
from cupy.cuda cimport stream


###############################################################################
# Memory Management
###############################################################################

# Before attempting to refactor this part, read the discussion in #3212 first.

cdef class _MemoryManager:
    cdef:
        dict memory

    def __init__(self):
        self.memory = dict()


# MemoryError is caught explicitly so `noexcept` does not print an
# "Exception ignored in: cupy_malloc" trace to stderr.  The C++ allocator
# (cupy_thrust.cu) checks for NULL and throws std::bad_alloc so thrust
# unwinds cleanly; the externs below use `except +` to convert that into
# a Python MemoryError visible to the caller.  Any other (unexpected)
# Python exception is left to noexcept to surface for diagnosis.
# See cupy/cupy#9894.
cdef public char* cupy_malloc(void *m, size_t size) noexcept with gil:
    if size == 0:
        return <char *>0
    cdef _MemoryManager mm = <_MemoryManager>m
    try:
        mem = memory.alloc(size)
    except MemoryError:
        return <char *>0
    mm.memory[mem.ptr] = mem
    return <char *>mem.ptr


cdef public int cupy_free(void *m, char* ptr) except -1 with gil:
    if ptr == <char *>0:
        return 0
    cdef _MemoryManager mm = <_MemoryManager>m
    del mm.memory[<size_t>ptr]
    return 0


###############################################################################
# Extern
###############################################################################

cdef extern from 'cupy_thrust.h' nogil:
    # `except +` propagates std::bad_alloc thrown by the C++ allocator
    # (when cupy_malloc returns NULL) as a Python MemoryError instead of
    # letting thrust silently operate on garbage memory.  See cupy/cupy#9894.
    void thrust_sort(int, void *, size_t *, const vector.vector[ptrdiff_t]&,
                     intptr_t, void *, bint) except +
    size_t thrust_unique(int, void *, size_t, intptr_t, void *) except +
    void thrust_lexsort(
        int, size_t *, void *, size_t, size_t, intptr_t, void *) except +
    void thrust_argsort(
        int, size_t *, void *, void *,
        const vector.vector[ptrdiff_t]&, intptr_t, void *, bint) except +

    # Build-time version
    int THRUST_VERSION


###############################################################################
# Python interface
###############################################################################


available = True


def get_build_version():
    return THRUST_VERSION


cpdef sort(dtype, intptr_t data_start, intptr_t keys_start,
           const vector.vector[ptrdiff_t]& shape, bint descending=False):
    cdef void* _data_start = <void*>data_start
    cdef size_t* _keys_start = <size_t*>keys_start
    cdef intptr_t _strm = stream.get_current_stream_ptr()
    cdef _MemoryManager mem_obj = _MemoryManager()
    cdef void* mem = <void*>mem_obj

    cdef int dtype_id
    try:
        dtype_id = common._get_dtype_id(dtype)
    except ValueError:
        raise NotImplementedError('Sorting arrays with dtype \'{}\' is not '
                                  'supported'.format(dtype))
    if dtype_id == 8 and not common._is_fp16_supported():
        raise RuntimeError('either the GPU or the CUDA Toolkit does not '
                           'support fp16')

    with nogil:
        thrust_sort(
            dtype_id, _data_start, _keys_start, shape, _strm, mem, descending)


cpdef size_t unique(dtype, intptr_t data_start, size_t size) except? -1:
    """Compact sorted integers in place and return the number of values."""
    cdef int dtype_id = common._get_dtype_id(dtype)
    cdef intptr_t _strm = stream.get_current_stream_ptr()
    cdef _MemoryManager mem_obj = _MemoryManager()
    with nogil:
        return thrust_unique(
            dtype_id, <void*>data_start, size, _strm, <void*>mem_obj)


cpdef lexsort(dtype, intptr_t idx_start, intptr_t keys_start,
              size_t k, size_t n):
    cdef size_t* idx_ptr = <size_t*>idx_start
    cdef void* keys_ptr = <void*>keys_start
    cdef intptr_t _strm = stream.get_current_stream_ptr()
    cdef _MemoryManager mem_obj = _MemoryManager()
    cdef void* mem = <void*>mem_obj

    cdef int dtype_id
    try:
        dtype_id = common._get_dtype_id(dtype)
    except ValueError:
        raise TypeError('Sorting keys with dtype \'{}\' is not '
                        'supported'.format(dtype))
    if dtype_id == 8 and not common._is_fp16_supported():
        raise RuntimeError('either the GPU or the CUDA Toolkit does not '
                           'support fp16')

    with nogil:
        thrust_lexsort(dtype_id, idx_ptr, keys_ptr, k, n, _strm, mem)


cpdef argsort(dtype, intptr_t idx_start, intptr_t data_start,
              intptr_t keys_start,
              const vector.vector[ptrdiff_t]& shape, bint descending=False):
    cdef size_t*_idx_start = <size_t*>idx_start
    cdef void* _data_start = <void*>data_start
    cdef size_t* _keys_start = <size_t*>keys_start
    cdef intptr_t _strm = stream.get_current_stream_ptr()
    cdef _MemoryManager mem_obj = _MemoryManager()
    cdef void* mem = <void *>mem_obj

    cdef int dtype_id
    try:
        dtype_id = common._get_dtype_id(dtype)
    except ValueError:
        raise NotImplementedError('Sorting arrays with dtype \'{}\' is not '
                                  'supported'.format(dtype))
    if dtype_id == 8 and not common._is_fp16_supported():
        raise RuntimeError('either the GPU or the CUDA Toolkit does not '
                           'support fp16')
    with nogil:
        thrust_argsort(
            dtype_id, _idx_start, _data_start, _keys_start, shape, _strm,
            mem, descending)
