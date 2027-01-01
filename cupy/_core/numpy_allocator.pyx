# distutils: language = c++

cimport cython

from libc cimport errno
from libc cimport stdlib
from libc.stdint cimport uintptr_t
from libc.string cimport memset, memcpy


IF UNAME_SYSNAME == "Windows":
    cdef extern from "stdlib.h" nogil:
        void * _aligned_malloc(size_t size, size_t alignment)
        void * _aligned_realloc(
            void * memblock, size_t size, size_t alignment)
        void _aligned_free(void * memblock)

    cdef inline void * _aligned_alloc(
            size_t alignment, size_t size) noexcept nogil:
        return _aligned_malloc(size, alignment)

    cdef inline void aligned_free(void * ptr) noexcept nogil:
        _aligned_free(ptr)
ELSE:
    cdef extern from * nogil:
        void * aligned_alloc(size_t alignment, size_t size)

    @cython.cdivision(True)
    cdef inline void * _aligned_alloc(
            size_t alignment, size_t size) noexcept nogil:
        # C11 aligned_alloc requires size to be a multiple of alignment.
        cdef size_t rem
        if size == 0:
            return aligned_alloc(alignment, alignment)
        if size > (<size_t>-1) - (alignment - 1):
            errno.errno = errno.ENOMEM
            return NULL
        rem = size % alignment
        if rem != 0:
            size += alignment - rem
        return aligned_alloc(alignment, size)

    cdef inline void aligned_free(void * ptr) noexcept nogil:
        stdlib.free(ptr)


# CuPy mempool requirement, see ALLOCATION_UNIT_SIZE in cupy/cuda/memory.pyx
cdef const size_t ALIGNMENT = 512


@cython.cdivision(True)
cdef public void* _calloc(size_t nmemb, size_t size) noexcept nogil:
    errno.errno = 0
    if size != 0 and nmemb > (<size_t>-1) // size:
        errno.errno = errno.ENOMEM
        return NULL
    cdef size_t total = nmemb * size
    cdef void* buf = _aligned_alloc(ALIGNMENT, total)
    if buf and errno.errno == 0 and total > 0:
        buf = memset(buf, 0, total)

    return buf


cdef public void* _malloc(size_t size) noexcept nogil:
    errno.errno = 0
    return _aligned_alloc(ALIGNMENT, size)


@cython.cdivision(True)
cdef public void* _realloc(void *ptr, size_t size) noexcept nogil:
    errno.errno = 0
    IF UNAME_SYSNAME == "Windows":
        return _aligned_realloc(ptr, size, ALIGNMENT)
    ELSE:
        if ptr == NULL:
            return _malloc(size)
        cdef void* buf = stdlib.realloc(ptr, size)
        cdef void* tmp

        if buf and errno.errno == 0 and (<uintptr_t>buf) % ALIGNMENT != 0:
            tmp = buf
            errno.errno = 0
            buf = _aligned_alloc(ALIGNMENT, size)
            if buf and errno.errno == 0:
                if size > 0:
                    buf = memcpy(buf, tmp, size)
                stdlib.free(tmp)
            else:
                if buf != NULL:
                    aligned_free(buf)
                    buf = NULL
                if tmp != ptr:
                    stdlib.free(tmp)

        return buf


cdef public void _free(void* ptr) noexcept nogil:
    aligned_free(ptr)
