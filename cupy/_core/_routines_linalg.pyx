import math
import os
import warnings

import cython
import numpy

import cupy
from cupy import _util
from cupy._core._kernel import ElementwiseKernel
from cupy._core._reduction import ReductionKernel
from cupy._core._ufuncs import elementwise_copy
from cupy._warnings import warn_external

from libc.limits cimport INT_MAX
from libcpp.atomic cimport atomic, memory_order_relaxed
from libc.stdint cimport INT64_MIN, int64_t, intptr_t

from cupy._core cimport _accelerator
from cupy._core cimport internal
from cupy._core._carray cimport shape_t
from cupy._core._dtype cimport to_cuda_dtype
from cupy._core._scalar cimport get_typename
from cupy._core.core cimport _internal_ascontiguousarray
from cupy._core.core cimport _ndarray_init
from cupy._core.core cimport _ndarray_base
from cupy._core cimport _memory_range
from cupy._core cimport _routines_manipulation as _manipulation
from cupy._core cimport _routines_math as _math
from cupy.cuda cimport device
from cupy_backends.cuda.api cimport runtime


cdef extern from '../../cupy_backends/cupy_complex.h':
    ctypedef struct cuComplex 'cuComplex':
        float x, y

    ctypedef struct cuDoubleComplex 'cuDoubleComplex':
        double x, y


cdef list compute_types = [COMPUTE_TYPE_TBD,  # bfloat16
                           COMPUTE_TYPE_TBD,  # float16
                           COMPUTE_TYPE_TBD,  # float32
                           COMPUTE_TYPE_TBD,  # float64
                           COMPUTE_TYPE_TBD,  # int8
                           COMPUTE_TYPE_TBD]  # int32
cdef dict compute_type_str = {
    0: 'COMPUTE_TYPE_TBD',
    1: 'COMPUTE_TYPE_DEFAULT',
    2: 'COMPUTE_TYPE_PEDANTIC',
    3: 'COMPUTE_TYPE_FP16',
    4: 'COMPUTE_TYPE_FP32',
    5: 'COMPUTE_TYPE_FP64',
    6: 'COMPUTE_TYPE_BF16',
    7: 'COMPUTE_TYPE_TF32',
}


cpdef int to_compute_type_index(dtype) except -1:
    # Normalize once: callers pass dtype instances and scalar types
    # (e.g. numpy.int8), and only the former have `.name`.
    dtype = numpy.dtype(dtype)
    cdef str dtype_char = dtype.char
    if dtype_char == 'e':
        return 1
    elif dtype_char in 'fF':
        return 2
    elif dtype_char in 'dD':
        return 3
    elif dtype.name == "bfloat16":
        return 0
    elif dtype_char == 'b':
        return 4
    elif dtype.name == "int32":
        return 5
    else:
        raise TypeError('dtype is not supported: {}'.format(dtype))


cpdef set_compute_type(dtype, compute_type):
    global compute_types
    if numpy.dtype(dtype).name in ('int8', 'int32') and compute_type not in (
            COMPUTE_TYPE_TBD, COMPUTE_TYPE_DEFAULT):
        raise ValueError(
            'Only COMPUTE_TYPE_DEFAULT is supported for integer dtypes '
            '(got {} for dtype {!r})'.format(
                compute_type_to_str(compute_type), dtype))
    if compute_type in (COMPUTE_TYPE_TBD, COMPUTE_TYPE_DEFAULT,
                        COMPUTE_TYPE_PEDANTIC, COMPUTE_TYPE_FP16,
                        COMPUTE_TYPE_FP32, COMPUTE_TYPE_FP64):
        compute_types[to_compute_type_index(dtype)] = compute_type
    elif compute_type in (COMPUTE_TYPE_BF16, COMPUTE_TYPE_TF32):
        if int(device.get_compute_capability()) >= 80:
            compute_types[to_compute_type_index(dtype)] = compute_type
        else:
            warnings.warn('COMPUTE_TYPE_BF16 and COMPUTE_TYPE_TF32 are only '
                          'available on GPUs with compute capability 8.0 or '
                          'higher. COMPUTE_TYPE_DEFAULT will be used instead.')
            compute_types[to_compute_type_index(dtype)] = COMPUTE_TYPE_DEFAULT
    else:
        raise ValueError('Unknown compute type: {}'.format(compute_type))


cpdef compute_type_to_str(compute_type):
    if compute_type in compute_type_str:
        return compute_type_str[compute_type]
    else:
        return compute_type


def _tensordot_core_int_kernel_impl(config, dtype, code, name):
    # This code is based in the GEMM implementation from MAGMA
    # (http://icl.cs.utk.edu/magma/)
    code = '''
typedef INDEX_TYPE index_t;

#define fetch(arr, col, m, n, bound) arr[min(n*col + m, bound)]

template<typename T>
__device__ void _tensordot_core_int_kernel_impl(
        index_t M, index_t N, index_t K,
        const T* A,
        const T* B,
        T * C)
{
    int idx = threadIdx.x;
    int idy = threadIdx.y;

    int idt = DIM_X * idy + idx;

    int idxA = idt % DIM_XA;
    int idyA = idt / DIM_XA;

    int idxB = idt % DIM_XB;
    int idyB = idt / DIM_XB;

    index_t blx = blockIdx.x;
    index_t bly = blockIdx.y;

    __shared__ T sA[BLK_K][BLK_M + 1];
    __shared__ T sB[BLK_N][BLK_K + 1];

    // registers for the innermost loop
    T rC[THR_N][THR_M];
    T rA[THR_M];
    T rB[THR_N];

    T ra[BLK_K / DIM_YA][BLK_M / DIM_XA];
    T rb[BLK_N / DIM_YB][BLK_K / DIM_XB];

    const T* offs_dA = A + blx * BLK_M       + idyA * M + idxA;
    index_t boundA = (M * (K - 1) + M) - (blx * BLK_M + idyA * M + idxA) - 1;
    const T* offs_dB = B + bly * BLK_N * K + idyB * K + idxB;
    index_t boundB = (
        K * (N - 1) + K) - (bly * BLK_N * K + idyB * K + idxB) - 1;

    int m, n, k;
    index_t kk;

    #pragma unroll
    for (n = 0; n < THR_N; n++) {
        #pragma unroll
        for (m = 0 ; m < THR_M; m++) {
            rC[n][m] = 0;
        }
    }

    // blockwise transpose to transpose load
    #pragma unroll
    for (n = 0; n < BLK_K; n += DIM_YA) {
        #pragma unroll
        for (m = 0; m < BLK_M; m += DIM_XA) {
            sA[n + idyA][m + idxA] = fetch(offs_dA, M, m, n, boundA);
        }
    }
    // blockwise transpose to transpose load
    #pragma unroll
    for (n = 0; n < BLK_N; n += DIM_YB) {
        #pragma unroll
        for (m = 0; m < BLK_K; m += DIM_XB) {
            sB[n + idyB][m + idxB] = fetch(offs_dB, K, m, n, boundB);
        }
    }
    __syncthreads();

    for (kk = 0; kk < K - BLK_K; kk += BLK_K)
    {
        offs_dA += BLK_K * M;
        boundA -= BLK_K * M;
        offs_dB += BLK_K;
        boundB -= BLK_K;

        #pragma unroll
        for (n = 0; n < BLK_K / DIM_YA; n++) {
            #pragma unroll
            for (m = 0; m < BLK_M / DIM_XA; m++) {
                ra[n][m] = fetch(offs_dA, M, m * DIM_XA, n * DIM_YA, boundA);
            }
        }

        #pragma unroll
        for (n = 0; n < BLK_N / DIM_YB; n++) {
            #pragma unroll
            for (m = 0; m < BLK_K / DIM_XB; m++) {
                rb[n][m] = fetch(offs_dB, K, m * DIM_XB, n * DIM_YB, boundB);
            }
        }

        // multiply
        #pragma unroll
        for (k = 0; k < BLK_K; k++)
        {
            #pragma unroll
            for (m = 0; m < THR_M; m++) {
                rA[m] = sA[k][m * DIM_X + idx];
            }

            #pragma unroll
            for (n = 0; n < THR_N; n++) {
                rB[n] = sB[n * DIM_Y + idy][k];
            }

            // HIP is strange...
            #ifdef __HIP_DEVICE_COMPILE__
            __syncthreads();
            #endif

            #pragma unroll
            for (n = 0; n < THR_N; n++) {
                #pragma unroll
                for (m = 0; m < THR_M; m++) {
                    rC[n][m] += rA[m] * rB[n];
                }
            }
        }
        __syncthreads();

        // store A regs->smem
        #pragma unroll
        for (n = 0; n < BLK_K / DIM_YA; n++)
        {
            #pragma unroll
            for (m = 0; m < BLK_M / DIM_XA; m++)
            {
                sA[n * DIM_YA + idyA][m * DIM_XA + idxA] = ra[n][m];
            }
        }

        #pragma unroll
        for (n = 0; n < BLK_N / DIM_YB; n++)
        {
            #pragma unroll
            for (m = 0; m < BLK_K / DIM_XB; m++)
            {
                sB[n * DIM_YB + idyB][m * DIM_XB + idxB] = rb[n][m];
            }
        }
        __syncthreads();
    }

    // Multiply last full (BLK_K) or partial block of columns of A and
    // rows of B.
    // It's okay that m,n exceed matrix bounds as all work is in registers
    // or shared memory, and out-of-bounds rC[n][m] will not be saved later.

    kk = K - kk;
    #pragma unroll
    for (k = 0; k < kk; k++)
    {
        #pragma unroll
        for (m = 0; m < THR_M; m++) {
            rA[m] = sA[k][m * DIM_X + idx];
        }

        #pragma unroll
        for (n = 0; n < THR_N; n++) {
            rB[n] = sB[n * DIM_Y + idy][k];
        }

        // HIP is strange...
        #ifdef __HIP_DEVICE_COMPILE__
        __syncthreads();
        #endif

        #pragma unroll
        for (n = 0; n < THR_N; n++) {
            #pragma unroll
            for (m = 0; m < THR_M; m++) {
                rC[n][m] += rA[m] * rB[n];
            }
        }
    }

    #pragma unroll
    for (n = 0; n < THR_N; n++) {
        index_t coord_dCn = bly * BLK_N + n * DIM_Y + idy;
        #pragma unroll
        for (m = 0; m < THR_M; m++) {
            index_t coord_dCm = blx * BLK_M + m * DIM_X + idx;
            if (coord_dCm < M && coord_dCn < N) {
                C[coord_dCn * M + coord_dCm] = rC[n][m];
            }
        }
    }
}
''' + code
    for k, v in config:
        code = '#define ' + k + ' ' + str(v) + '\n' + code
    name_expressions = [f'{name}<bool>',
                        f'{name}<signed char>',
                        f'{name}<unsigned char>',
                        f'{name}<short>',
                        f'{name}<unsigned short>',
                        f'{name}<int>',
                        f'{name}<unsigned int>',
                        f'{name}<long>',
                        f'{name}<unsigned long>',
                        f'{name}<long long>',
                        f'{name}<unsigned long long>']
    mod = cupy.RawModule(code=code, name_expressions=name_expressions)
    ker = mod.get_function(name + '<' + get_typename(dtype) + '>')
    return ker


@cupy._util.memoize(for_each_device=True)
def _tensordot_core_int_kernel(config, dtype):
    code = '''
template<typename T>
__global__ void _tensordot_core_int_kernel(
        index_t M, index_t N, index_t K,
        const T* A,
        const T* B,
        T * C)
{
    _tensordot_core_int_kernel_impl(M, N, K, A, B, C);
}
'''
    name = '_tensordot_core_int_kernel'
    return _tensordot_core_int_kernel_impl(config, dtype, code, name)


@cupy._util.memoize(for_each_device=True)
def _tensordot_core_int_batched_kernel(config, dtype):
    code = '''
template<typename T>
__global__ void _tensordot_core_int_batched_kernel(
        index_t M, index_t N, index_t K,
        const T* A[], const T* B[],
        T* C[])
{
    int batchid = blockIdx.z;
    _tensordot_core_int_kernel_impl(
        M, N, K, A[batchid], B[batchid], C[batchid]
    );
}
'''
    name = '_tensordot_core_int_batched_kernel'
    return _tensordot_core_int_kernel_impl(config, dtype, code, name)


@cupy._util.memoize(for_each_device=True)
def _tensordot_core_int_strided_batched_kernel(config, dtype):
    code = '''
template<typename T>
__global__ void _tensordot_core_int_strided_batched_kernel(
        index_t M, index_t N, index_t K,
        const T* A, long long strideA,
        const T* B, long long strideB,
        T * C, long long strideC, long long batch_offset)
{
    long long batchid = blockIdx.z + batch_offset;
    _tensordot_core_int_kernel_impl(
        M, N, K,
        &A[batchid * strideA],
        &B[batchid * strideB],
        &C[batchid * strideC]
    );
}
'''
    name = '_tensordot_core_int_strided_batched_kernel'
    return _tensordot_core_int_kernel_impl(config, dtype, code, name)


cdef tuple _integral_tensordot_core_config(
        Py_ssize_t m, Py_ssize_t n, Py_ssize_t k):
    # TODO(leofang): autotune the tuning parameters here? See the discussion
    # in this thread: https://groups.google.com/a/icl.utk.edu/g/magma-user/c/igc66uduTfI  # NOQA
    dim_x=16
    dim_y=16
    blk_m=128
    blk_n=128
    blk_k=2
    dim_xa=128
    dim_ya=2
    dim_xb=2
    dim_yb=128

    cdef Py_ssize_t limit = 2**31 - 1
    cdef Py_ssize_t padded_m, padded_n, padded_k
    index_type = 'long long'
    if m <= limit and n <= limit and k <= limit:
        # While the precise bounds differ, roughly speaking, the kernel
        # pads all dims, and all indices must fit after padding:
        padded_m = ((m - 1) // blk_m + 1) * blk_m
        padded_n = ((n - 1) // blk_n + 1) * blk_n
        padded_k = ((k - 1) // blk_k + 1) * blk_k
        if (padded_m * padded_k <= limit
                and padded_n * padded_k <= limit
                and padded_m * padded_n <= limit):
            index_type = 'int'

    config = (('DIM_X', dim_x), ('DIM_Y', dim_y),
              ('BLK_M', blk_m), ('BLK_N', blk_n), ('BLK_K', blk_k),
              ('DIM_XA', dim_xa), ('DIM_YA', dim_ya),
              ('DIM_XB', dim_xb), ('DIM_YB', dim_yb),
              ('THR_M', blk_m // dim_x), ('THR_N', blk_n // dim_y),
              ('INDEX_TYPE', index_type))
    return config, dim_x, dim_y, blk_m, blk_n


cdef _ndarray_base _integral_tensordot_core(
        _ndarray_base a, _ndarray_base b, _ndarray_base out, Py_ssize_t m,
        Py_ssize_t n, Py_ssize_t k, str dtype, const shape_t& ret_shape):

    config, dim_x, dim_y, blk_m, blk_n = _integral_tensordot_core_config(
        m, n, k)
    kern = _tensordot_core_int_kernel(config, dtype)
    args = (m, n, k, a, b, out)
    grid = (int(math.ceil(m / blk_m)), int(math.ceil(n / blk_n)), 1)
    block = (dim_x, dim_y, 1)
    kern(grid, block, args=args)
    return out


cdef struct OpLayout:
    # A planned copy's metadata describes its dense C-order storage.
    Py_ssize_t ld, dense_ld, core_size
    int core_ndim
    int64_t outer_stride
    size_t alignment
    bint transpose, copy


cdef struct _MatmulLayout:
    # Dimensions and operations are in cuBLAS operand order. Keeping this
    # metadata in C avoids manufacturing array views to convey it.
    Py_ssize_t m, n, k, batch_count
    bint use_batched_pointers
    OpLayout a, b, c


cdef _ndarray_base _integral_tensordot_core_batched(
        _ndarray_base a, _ndarray_base b, _ndarray_base out, str dtype,
        const _MatmulLayout& layout, const shape_t& batch_shape):
    # The helper guarantees dense C-order cores; the launcher consumes its
    # dimensions and batch steps without reshaping vectors or batch axes.
    assert not layout.a.transpose and not layout.b.transpose
    cdef Py_ssize_t m = layout.m, n = layout.n, k = layout.k
    cdef Py_ssize_t batch_count = layout.batch_count
    cdef Py_ssize_t pointer_offset

    config, dim_x, dim_y, blk_m, blk_n = _integral_tensordot_core_config(
        m, n, k)
    block = (dim_x, dim_y, 1)
    if layout.use_batched_pointers:
        kern = _tensordot_core_int_batched_kernel(config, dtype)
        matPtrA = _matmul_matrix_ptrs(
            a, batch_shape=batch_shape, core_ndim=layout.a.core_ndim)
        matPtrB = _matmul_matrix_ptrs(
            b, batch_shape=batch_shape, core_ndim=layout.b.core_ndim)
        matPtrOut = _matmul_matrix_ptrs(
            out, batch_shape=batch_shape, core_ndim=layout.c.core_ndim)
    else:
        kern = _tensordot_core_int_strided_batched_kernel(config, dtype)
    max_batch_count = 65000
    for i in range(0, batch_count, max_batch_count):
        ibatch = min(max_batch_count, batch_count - i)
        if layout.use_batched_pointers:
            pointer_offset = i * sizeof(size_t)
            args = (
                m, n, k, matPtrA.data + pointer_offset,
                matPtrB.data + pointer_offset, matPtrOut.data + pointer_offset)
        else:
            # Advance by the calculated batch step without slicing or
            # collapsing the original arrays' leading dimensions.
            args = (
                m, n, k, a, layout.a.outer_stride, b, layout.b.outer_stride,
                out, layout.c.outer_stride, numpy.int64(i))
        grid = (int(math.ceil(m / blk_m)), int(math.ceil(n / blk_n)), ibatch)
        kern(grid, block, args=args)
    return out


cdef _tensordot_core_mul_sum = ReductionKernel(
    'S x, T y', 'U out',
    'static_cast<U>(x) * static_cast<U>(y)',
    'a + b', 'out = a', '0', '_tensordot_core_mul_sum')


cpdef get_compute_type(dtype):
    global compute_types
    cdef int index = to_compute_type_index(dtype)
    if compute_types[index] == COMPUTE_TYPE_TBD:
        compute_type = COMPUTE_TYPE_DEFAULT
        dtype_char = numpy.dtype(dtype).char
        if dtype_char in 'fF' and int(os.getenv('CUPY_TF32', '0')) > 0:
            compute_type = COMPUTE_TYPE_TF32
        set_compute_type(dtype, compute_type)
    return compute_types[index]


@cython.profile(False)
cpdef inline tuple _mat_to_cublas_contiguous(
        _ndarray_base a, Py_ssize_t trans):
    assert a.ndim == 2
    if a._f_contiguous:
        # builtin max function is not used for Cython 0.23
        lda = a._strides[1] // a.itemsize
        if lda < a._shape[0]:
            lda = a._shape[0]
        return a, trans, lda
    if not a._c_contiguous:
        a = a.copy()
    return a, 1 - trans, a._strides[0] // a.itemsize


cpdef _ndarray_base dot(
        _ndarray_base a, _ndarray_base b, _ndarray_base out=None):
    cdef Py_ssize_t a_ndim, b_ndim, a_axis, b_axis, n, m, k
    cdef bint input_a_is_vec, input_b_is_vec
    cdef shape_t ret_shape, shape

    a_ndim = a._shape.size()
    b_ndim = b._shape.size()

    if out is not None:
        if numpy.result_type(a.dtype, b.dtype) != out.dtype:
            raise ValueError('Not supported dtype combination.')
        if not out._c_contiguous:
            raise ValueError('Output array must be C-contiguous')

    if a_ndim == 0 or b_ndim == 0:
        return _math._multiply(a, b, out=out)

    if a_ndim >=2 and b_ndim > 2:
        # Deprecated CuPy 14.3 (NumPy 2.6).
        warn_external(
            "dot() with a.ndim >= 2 and b.ndim > 2 is deprecated as it "
            "places leading dimensions of b in the middle of the result. "
            "Use `cupy.tensordot(a, b, axes=[-1, -2])` instead.",
            DeprecationWarning)

    input_a_is_vec = a_ndim == 1
    input_b_is_vec = b_ndim == 1
    if input_a_is_vec:
        shape.clear()
        shape.push_back(1)
        shape.push_back(a.size)
        a = _manipulation._reshape(a, shape)
        a_ndim = 2
    if input_b_is_vec:
        shape.clear()
        shape.push_back(b.size)
        shape.push_back(1)
        b = _manipulation._reshape(b, shape)
        b_ndim = 2

    a_axis = a_ndim - 1
    b_axis = b_ndim - 2

    if a._shape[a_axis] != b._shape[b_axis]:
        raise ValueError('Axis dimension mismatch')

    if a_axis:
        a = _manipulation.rollaxis(a, a_axis, 0)
    if b_axis:
        b = _manipulation.rollaxis(b, b_axis, 0)

    k = a._shape[0]
    if k != 0:
        m = b.size // k
        n = a.size // k
    else:
        # When k==0, the function must return a matrix filled with zero
        # like NumPy.
        m = 0
        n = 0

    if not input_a_is_vec:
        ret_shape.insert(ret_shape.end(), a._shape.begin() + 1, a._shape.end())
    if not input_b_is_vec:
        ret_shape.insert(ret_shape.end(), b._shape.begin() + 1, b._shape.end())
    if out is not None:
        # TODO(kataoka): Make the condition strict
        if k != 0 and out.size != n * m:
            raise ValueError('Output array has an invalid size')

    return tensordot_core(a, b, out, n, m, k, ret_shape)


cpdef _ndarray_base tensordot_core(
        _ndarray_base a, _ndarray_base b, _ndarray_base out, Py_ssize_t n,
        Py_ssize_t m, Py_ssize_t k, const shape_t& ret_shape):
    from cupy_backends.cuda.libs import cublas

    # out, if specified, must be C-contiguous and have correct shape.
    cdef shape_t shape
    cdef Py_ssize_t transa, transb, lda, ldb
    cdef intptr_t handle
    cdef _ndarray_base copy_to_out = None
    cdef dtype = a.dtype
    cdef int compute_capability = int(device.get_compute_capability())
    cdef int c_cuda_dtype

    if dtype != b.dtype:
        dtype = numpy.promote_types(dtype, b.dtype)
    if not a.size or not b.size:
        if out is None:
            out = _ndarray_init(cupy.ndarray, ret_shape, dtype, None)
        out.fill(0)
        return out

    if out is not None:
        assert out.flags.c_contiguous and out.dtype == dtype
    cdef int ace
    if m == 1 and n == 1:
        if out is None:
            out = _ndarray_init(cupy.ndarray, ret_shape, dtype, None)
        c = _manipulation._reshape(out, ())
        for ace in _accelerator._routine_accelerators:
            # fast path using CUB or cuTENSOR
            if ace in (_accelerator.ACCELERATOR_CUB,
                       _accelerator.ACCELERATOR_CUTENSOR):
                (a.ravel() * b.ravel()).sum(out=c)
                break
        else:
            _tensordot_core_mul_sum(a.ravel(), b.ravel(), out=c)
        return out

    a = a.astype(dtype, order='K', casting=None, subok=None, copy=False)
    b = b.astype(dtype, order='K', casting=None, subok=None, copy=False)
    # It copies the operands if needed
    if a._shape.size() != 2 or a._shape[0] != k or a._shape[1] != n:
        shape.clear()
        shape.push_back(k)
        shape.push_back(n)
        a = _manipulation._reshape(a, shape)
    if b._shape.size() != 2 or b._shape[0] != k or b._shape[1] != m:
        shape.clear()
        shape.push_back(k)
        shape.push_back(m)
        b = _manipulation._reshape(b, shape)

    # Be careful that cuBLAS uses the FORTRAN-order matrix representation.
    # Matrix-Matrix product A^T * B
    # c is C-contiguous while cuBLAS assumes F-contiguous inputs, so we
    # compute C^T = B^T * A here.
    a, transa, lda = _mat_to_cublas_contiguous(a, 0)
    b, transb, ldb = _mat_to_cublas_contiguous(b, 1)

    if out is None:
        out = c = _ndarray_init(cupy.ndarray, ret_shape, dtype, None)
    elif (
        _memory_range.may_share_bounds(out, a)
        or _memory_range.may_share_bounds(out, b)
    ):
        copy_to_out = c = _ndarray_init(cupy.ndarray, ret_shape, dtype, None)
    else:
        c = out

    if c._shape.size() != 2 or c._shape[0] != n or c._shape[1] != m:
        c = c.view()
        c.shape = (n, m)

    # int8 uses cublasGemmEx with int32 accumulation (IMMA Tensor Cores on
    # sm_75+). CUBLAS_COMPUTE_32I needs sm_61+ and IMMA needs k, lda and ldb
    # aligned to 4; otherwise fall through to the integer kernel below.
    if (
        dtype.char == 'b'
        and not runtime._is_hip_environment
        and compute_capability >= 61
        and k % 4 == 0 and lda % 4 == 0 and ldb % 4 == 0
    ):
        c_int32 = _ndarray_init(cupy.ndarray, (n, m), numpy.int32, None)
        try:
            tensordot_core_v11(
                transb, transa, m, n, k, b, ldb, a, lda, c_int32, m)
        except cublas.CUBLASError as exc:
            warnings.warn(
                'cublasGemmEx int8 path failed ({}); falling back to '
                'CUDA integer kernel.'.format(exc),
                _util.PerformanceWarning)
        else:
            # int32 -> int8 wraps mod 256, matching NumPy's matmul semantics.
            elementwise_copy(c_int32, c)
            if copy_to_out is not None:
                elementwise_copy(copy_to_out, out)
            return out

    if dtype.kind in 'biu':
        if transa:
            a = a.T
            a = _internal_ascontiguousarray(a)
        if transb:
            b = _internal_ascontiguousarray(b)
        _integral_tensordot_core(b, a, c, m, n, k, dtype.char, ret_shape)
        if copy_to_out is not None:
            elementwise_copy(copy_to_out, out)
        return out

    if (
        not runtime._is_hip_environment and
        compute_capability >= 50
    ):
        tensordot_core_v11(transb, transa, m, n, k, b, ldb, a, lda, c, m)
        if copy_to_out is not None:
            elementwise_copy(copy_to_out, out)
        return out

    handle = device.get_cublas_handle()

    c_cuda_dtype = to_cuda_dtype(dtype, is_half_allowed=True)

    if c_cuda_dtype in {runtime.CUDA_R_16BF, runtime.CUDA_R_16F}:
        coef_dtype = 'f'
    else:
        coef_dtype = dtype
    one = numpy.array(1.0, dtype=coef_dtype)
    zero = numpy.array(0.0, dtype=coef_dtype)

    if c_cuda_dtype in {runtime.CUDA_R_16BF, runtime.CUDA_R_16F}:
        use_tensor_core = (not runtime._is_hip_environment and
                           compute_capability >= 70
                           ) or runtime._is_hip_environment
        if use_tensor_core:
            can_opt_in_tensorcore = not runtime._is_hip_environment

            if can_opt_in_tensorcore:
                cublas.setMathMode(handle, cublas.CUBLAS_TENSOR_OP_MATH)
                algo = cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP
            else:
                algo = cublas.CUBLAS_GEMM_DEFAULT

            cublas.gemmEx(
                handle, <int>transb, <int> transa, <int>m, <int>n, <int>k,
                one.ctypes.data, b.data.ptr, c_cuda_dtype, <int>ldb,
                a.data.ptr, c_cuda_dtype, <int>lda, zero.ctypes.data,
                c.data.ptr, c_cuda_dtype, <int>m, runtime.CUDA_R_32F,
                algo)

            if can_opt_in_tensorcore:
                cublas.setMathMode(handle, cublas.CUBLAS_DEFAULT_MATH)
        else:
            cublas.sgemmEx(
                handle, <int>transb, <int> transa, <int>m, <int>n, <int>k,
                one.ctypes.data, b.data.ptr, c_cuda_dtype, <int>ldb,
                a.data.ptr, c_cuda_dtype, <int>lda, zero.ctypes.data,
                c.data.ptr, c_cuda_dtype, <int>m)
    elif c_cuda_dtype == runtime.CUDA_R_32F:
        cublas.sgemmEx(
            handle, <int>transb, <int> transa, <int>m, <int>n, <int>k,
            one.ctypes.data, b.data.ptr, runtime.CUDA_R_32F, <int>ldb,
            a.data.ptr, runtime.CUDA_R_32F, <int>lda, zero.ctypes.data,
            c.data.ptr, runtime.CUDA_R_32F, <int>m)
    elif c_cuda_dtype == runtime.CUDA_R_64F:
        cublas.dgemm(
            handle, <int>transb, <int>transa, <int>m, <int>n, <int>k,
            one.ctypes.data, b.data.ptr, <int>ldb, a.data.ptr, <int>lda,
            zero.ctypes.data, c.data.ptr, <int>m)
    elif c_cuda_dtype == runtime.CUDA_C_32F:
        cublas.cgemm(
            handle, <int>transb, <int>transa, <int>m, <int>n, <int>k,
            one.ctypes.data, b.data.ptr, <int>ldb, a.data.ptr, <int>lda,
            zero.ctypes.data, c.data.ptr, <int>m)
    elif c_cuda_dtype == runtime.CUDA_C_64F:
        cublas.zgemm(
            handle, <int>transb, <int>transa, <int>m, <int>n, <int>k,
            one.ctypes.data, b.data.ptr, <int>ldb, a.data.ptr, <int>lda,
            zero.ctypes.data, c.data.ptr, <int>m)
    else:
        raise ValueError('Invalid dtype: %s' % str(dtype))
    if copy_to_out is not None:
        elementwise_copy(copy_to_out, out)
    return out


cpdef _ndarray_base tensordot_core_v11(
        Py_ssize_t transa, Py_ssize_t transb, Py_ssize_t m, Py_ssize_t n,
        Py_ssize_t k, _ndarray_base a, Py_ssize_t lda, _ndarray_base b,
        Py_ssize_t ldb, _ndarray_base c, Py_ssize_t ldc):
    from cupy_backends.cuda.libs import cublas

    cdef float one_f, zero_f
    cdef double one_d, zero_d
    cdef cuComplex one_F, zero_F
    cdef cuDoubleComplex one_D, zero_D
    cdef int one_i, zero_i
    cdef size_t one_ptr, zero_ptr

    cdef int a_cuda_dtype = to_cuda_dtype(a.dtype, is_half_allowed=True)
    cdef int b_cuda_dtype = to_cuda_dtype(b.dtype, is_half_allowed=True)
    cdef int c_cuda_dtype = to_cuda_dtype(c.dtype, is_half_allowed=True)

    cdef int compute_capability = int(device.get_compute_capability())
    cdef int compute_type = get_compute_type(c.dtype)
    cdef int cublas_compute_type = -1

    if (c_cuda_dtype in {
            runtime.CUDA_R_16F, runtime.CUDA_R_16BF, runtime.CUDA_R_32F,
            runtime.CUDA_C_32F}):
        if compute_type == COMPUTE_TYPE_PEDANTIC:
            cublas_compute_type = cublas.CUBLAS_COMPUTE_32F_PEDANTIC
        elif compute_type == COMPUTE_TYPE_TF32 and c_cuda_dtype in {
                runtime.CUDA_R_32F, runtime.CUDA_C_32F}:
            cublas_compute_type = cublas.CUBLAS_COMPUTE_32F_FAST_TF32
        else:
            cublas_compute_type = cublas.CUBLAS_COMPUTE_32F
    elif c_cuda_dtype in {runtime.CUDA_R_64F, runtime.CUDA_C_64F}:
        if compute_type == COMPUTE_TYPE_PEDANTIC:
            cublas_compute_type = cublas.CUBLAS_COMPUTE_64F_PEDANTIC
        else:
            cublas_compute_type = cublas.CUBLAS_COMPUTE_64F
    elif a.dtype.char == 'b':
        cublas_compute_type = cublas.CUBLAS_COMPUTE_32I
    else:
        raise ValueError('Invalid dtype: {}'.format(c.dtype))

    cdef int algo = cublas.CUBLAS_GEMM_DEFAULT
    if ((compute_capability >= 80) or
            (compute_capability >= 70 and c.dtype == 'e') or
            (compute_capability >= 70 and a.dtype.char == 'b')):
        algo = cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP

    if cublas_compute_type in (cublas.CUBLAS_COMPUTE_32F,
                               cublas.CUBLAS_COMPUTE_32F_PEDANTIC,
                               cublas.CUBLAS_COMPUTE_32F_FAST_TF32):
        if c_cuda_dtype not in {runtime.CUDA_C_32F, runtime.CUDA_C_64F}:
            one_f = 1
            zero_f = 0
            one_ptr = <size_t>&one_f
            zero_ptr = <size_t>&zero_f
        else:
            one_F = cuComplex(1, 0)
            zero_F = cuComplex(0, 0)
            one_ptr = <size_t>&one_F
            zero_ptr = <size_t>&zero_F
    elif cublas_compute_type in (cublas.CUBLAS_COMPUTE_64F,
                                 cublas.CUBLAS_COMPUTE_64F_PEDANTIC):
        if c_cuda_dtype not in {runtime.CUDA_C_32F, runtime.CUDA_C_64F}:
            one_d = 1
            zero_d = 0
            one_ptr = <size_t>&one_d
            zero_ptr = <size_t>&zero_d
        else:
            one_D = cuDoubleComplex(1, 0)
            zero_D = cuDoubleComplex(0, 0)
            one_ptr = <size_t>&one_D
            zero_ptr = <size_t>&zero_D
    elif cublas_compute_type == cublas.CUBLAS_COMPUTE_32I:
        one_i = 1
        zero_i = 0
        one_ptr = <size_t>&one_i
        zero_ptr = <size_t>&zero_i
    else:
        raise ValueError('Invalid cublas compute type: {}'
                         .format(cublas_compute_type))

    cdef intptr_t handle = device.get_cublas_handle()
    cublas.gemmEx(
        handle, <int>transa, <int>transb, <int>m, <int>n, <int>k, one_ptr,
        a.data.ptr, a_cuda_dtype, <int>lda, b.data.ptr, b_cuda_dtype, <int>ldb,
        zero_ptr, c.data.ptr, c_cuda_dtype, <int>ldc, cublas_compute_type,
        algo)


cdef int _matmul_op_layout(
        _ndarray_base arr, int core_ndim, Py_ssize_t core_size,
        Py_ssize_t dense_ld, Py_ssize_t batch_count, bint use_cublas,
        OpLayout *op_layout) except -1:
    """Select the core layout, batch step, and matrix-start alignment."""
    op_layout[0] = OpLayout(
        ld=dense_ld, dense_ld=dense_ld, core_size=core_size,
        core_ndim=core_ndim, outer_stride=core_size, alignment=1,
        transpose=False, copy=True)
    if arr is None:
        return 0

    cdef Py_ssize_t nd, itemsize
    cdef Py_ssize_t rows, cols, row_stride, col_stride, ld
    cdef Py_ssize_t min_ld, major_size, stride
    cdef bint transposed, compatible = True
    if arr._c_contiguous:
        op_layout.copy = False
        _batched_matmul_layout(
            arr, op_layout=op_layout, batch_count=batch_count)
        return 0

    nd, itemsize = arr._shape.size(), arr.itemsize
    cols, col_stride = arr._shape[nd - 1], arr._strides[nd - 1]
    if core_ndim == 1:
        op_layout.copy = cols != 1 and col_stride != itemsize
    else:
        rows, row_stride = arr._shape[nd - 2], arr._strides[nd - 2]
        if cols == 1 or col_stride == itemsize:
            min_ld, major_size, stride = cols, rows, row_stride
            transposed = False
        elif use_cublas and (rows == 1 or row_stride == itemsize):
            min_ld, major_size, stride = rows, cols, col_stride
            transposed = True
        else:
            compatible = False

        if compatible:
            ld = 0
            if major_size == 1:
                ld = min_ld  # The stride is unused.
            elif stride % itemsize == 0:
                ld = stride // itemsize
            # TODO(seberg): should be allowed via 64bit API
            if (min_ld <= ld <= INT_MAX
                    and (use_cublas or ld == min_ld)):
                op_layout.ld = ld
                op_layout.transpose = transposed
                op_layout.copy = False

    _batched_matmul_layout(
        arr, op_layout=op_layout, batch_count=batch_count)
    return 0


cdef int _batched_matmul_layout(
        _ndarray_base arr, OpLayout *op_layout,
        Py_ssize_t batch_count) except -1:
    """Find the batch step and the byte alignment of every matrix start."""
    cdef Py_ssize_t i, stride, step = 0, count = 1
    cdef size_t alignment
    cdef bint collapsible
    if op_layout.copy or arr._c_contiguous:
        if arr.size == op_layout.core_size:
            op_layout.outer_stride = 0  # A single matrix can broadcast.
        elif arr.size == batch_count * op_layout.core_size:
            op_layout.outer_stride = op_layout.core_size
        else:
            op_layout.outer_stride = INT64_MIN  # Partial broadcasting.
        if op_layout.copy:
            return 0
        alignment = arr.data.ptr
        if arr.size > op_layout.core_size:
            alignment |= <size_t>(op_layout.core_size * arr.itemsize)
    else:
        alignment = arr.data.ptr
        collapsible = (arr.size == op_layout.core_size
                       or arr.size == batch_count * op_layout.core_size)
        for i in range(arr._shape.size() - op_layout.core_ndim - 1, -1, -1):
            if arr._shape[i] <= 1:
                continue
            stride = arr._strides[i]
            alignment |= <size_t>stride
            if count == 1:
                step = stride
            elif stride != step * count:
                # Keep scanning: pointers still need every stride's alignment.
                collapsible = False
            count *= arr._shape[i]
        op_layout.outer_stride = (
            step // arr.itemsize if collapsible else INT64_MIN)
    # The lowest set bit is the common power-of-two alignment.
    op_layout.alignment = alignment & (~alignment + 1)
    return 0


cdef _ndarray_base _matmul_copy_if_needed(
        _ndarray_base arr, Py_ssize_t alignment, Py_ssize_t batch_count,
        OpLayout *op_layout):
    """Copy an input if its core layout or matrix starts are incompatible."""
    if not op_layout.copy and op_layout.alignment >= <size_t>alignment:
        return arr

    # After copying, the input array is always aligned for cublas as the
    # alignment "fits" `k` and the core size is `k * m` or `k * n`.
    arr = arr.copy(order='C')
    op_layout.ld = op_layout.dense_ld
    op_layout.transpose = False
    op_layout.copy = False
    _batched_matmul_layout(
        arr, op_layout=op_layout, batch_count=batch_count)
    return arr


cdef _ndarray_base _prepare_matmul_output(
        _ndarray_base out, dtype, const shape_t& out_shape,
        Py_ssize_t alignment, Py_ssize_t batch_count, OpLayout *op_layout):
    """Reuse out or allocate storage with aligned batch starts."""
    if not op_layout.copy and op_layout.alignment >= <size_t>alignment:
        return out

    cdef Py_ssize_t padding = 1
    cdef Py_ssize_t inner_padded
    cdef shape_t padded_shape
    cdef _ndarray_base storage
    if alignment != 1:
        padding = alignment // <Py_ssize_t>dtype.itemsize
    inner_padded = (op_layout.core_size + padding - 1) & ~(padding - 1)
    if inner_padded == op_layout.core_size:
        out = _ndarray_init(
            cupy.ndarray, out_shape, dtype=dtype, obj=None)
    else:
        padded_shape = out_shape
        padded_shape.resize(out_shape.size() - op_layout.core_ndim)
        padded_shape.push_back(inner_padded)
        storage = _ndarray_init(
            cupy.ndarray, padded_shape, dtype=dtype, obj=None)
        out = _manipulation._reshape(
            storage[..., :op_layout.core_size], out_shape, copy=False)

    op_layout.ld = op_layout.dense_ld
    op_layout.transpose = False
    op_layout.copy = False
    _batched_matmul_layout(
        out, op_layout=op_layout, batch_count=batch_count)
    return out


# The loaded cuBLAS version is process-wide; allow concurrent first calls.
cdef atomic[int] _cublas_version


cdef int _cublas_workarounds(_MatmulLayout *layout) except -1:
    """Select pointer batching for affected cuBLAS strided GEMM kernels."""
    if layout.batch_count <= 1:
        return 0
    cdef bint negative_stride = (
        layout.a.outer_stride < 0 or layout.b.outer_stride < 0
        or layout.c.outer_stride < 0)
    if runtime._is_hip_environment:
        layout.use_batched_pointers = negative_stride
        return 0
    cdef bint broadcast = (
        layout.a.outer_stride == 0 or layout.b.outer_stride == 0)
    if not negative_stride and not broadcast:
        return 0

    cdef int version = _cublas_version.load(memory_order_relaxed)
    if version == 0:
        # Keep cuBLAS loading lazy; subsequent calls only read a C integer.
        from cupy_backends.cuda.libs import cublas
        version = cublas.getVersion(device.get_cublas_handle())
        _cublas_version.store(version, memory_order_relaxed)
    if negative_stride and version < 120800:
        # Reproduced on Turing through cuBLAS 12.6.4 (CUDA 12.6 Update 3);
        # works with cuBLAS 12.8.3 (CUDA 12.8). Remove once cuBLAS <12.8
        # is no longer supported.
        layout.use_batched_pointers = True
    elif (broadcast and 130100 <= version < 130601
            and device.get_compute_capability() in ('120', '121')):
        # NVIDIA issues 6040940, 5996751: introduced in cuBLAS 13.1.0
        # (CUDA 13.0 Update 2), fixed in the separate cuBLAS 13.6.1 patch
        # for CUDA 13.3 Update 1. Remove once the affected cuBLAS versions
        # are no longer supported. Capability is cached per device.
        layout.use_batched_pointers = True
    return 0


cdef tuple _prepare_batched_matmul_operands(
        _ndarray_base a, _ndarray_base b, _ndarray_base out,
        dtype, int cuda_dtype, bint use_cublas,
        _MatmulLayout *layout, shape_t& batch_shape):
    """Validate shapes and prepare operands without normalizing their views.

    Check core layouts first, then batch steps, then the selected API's
    alignment requirements. Return the original or necessarily copied
    operands in cuBLAS order and a logical output array; vectors and
    broadcasting are represented by metadata, not new array views.
    """
    cdef int a_ndim = <int>a._shape.size(), b_ndim = <int>b._shape.size()
    cdef bint a_vector = a_ndim == 1
    cdef bint b_vector = b_ndim == 1
    cdef bint has_vector = a_vector or b_vector
    cdef Py_ssize_t m, n, k, kb  # contraction sizes.
    cdef Py_ssize_t i, a_sh, b_sh, c_sh
    cdef shape_t out_shape
    cdef _ndarray_base c
    cdef int max_ndim = max(a_ndim, b_ndim)
    cdef int batch_ndim = max_ndim - 2

    assert max_ndim > 2
    out_shape.reserve(max_ndim - has_vector)

    k = a._shape.back()
    if a_vector:
        assert not b_vector  # cannot both be vectors here!
        m = 1
        n = b._shape.back()
        kb = b._shape[b_ndim - 2]
        for i in range(b_ndim - 2):
            out_shape.push_back(b._shape[i])
        out_shape.push_back(n)
    elif b_vector:
        m = a._shape[a_ndim - 2]
        n = 1
        kb = b._shape.back()
        for i in range(a_ndim - 2):
            out_shape.push_back(a._shape[i])
        out_shape.push_back(m)
    else:
        m = a._shape[a_ndim - 2]
        n = b._shape.back()
        kb = b._shape[b_ndim - 2]

        for i in range(-batch_ndim, 0):
            a_sh = 1 if a_ndim + i - 2 < 0 else a._shape[a_ndim + i - 2]
            b_sh = 1 if b_ndim + i - 2 < 0 else b._shape[b_ndim + i - 2]

            if a_sh == b_sh:
                c_sh = a_sh
            elif a_sh == 1:
                c_sh = b_sh
            elif b_sh == 1:
                c_sh = a_sh
            else:
                raise ValueError(
                    'operands could not be broadcast together with '
                    'remapped shapes')
            out_shape.push_back(c_sh)

        out_shape.push_back(m)
        out_shape.push_back(n)

    if k != kb:
        raise ValueError(f'shapes {a.shape} and {b.shape} not aligned')

    if out is not None and not internal.vector_equal(out._shape, out_shape):
        raise ValueError('Output array has an invalid size')

    # Empty products need shape validation, but no layout checks or copies.
    if a.size == 0 or b.size == 0:
        c = out if out is not None else _ndarray_init(
            cupy.ndarray, out_shape, dtype=dtype, obj=None)
        return a, b, c

    # Fix dtypes before checking layout/strides of the operands.
    if a.dtype != dtype:
        a = a.astype(dtype, order='C')
    if b.dtype != dtype:
        b = b.astype(dtype, order='C')

    batch_shape = out_shape
    batch_shape.resize(batch_ndim)
    layout.batch_count = internal.prod(batch_shape)
    if out is not None and out.dtype != dtype:
        out = None

    _matmul_op_layout(
        a, core_ndim=1 if a_vector else 2, core_size=m * k, dense_ld=k,
        batch_count=layout.batch_count, use_cublas=use_cublas,
        op_layout=&layout.a)
    _matmul_op_layout(
        b, core_ndim=1 if b_vector else 2, core_size=k * n, dense_ld=n,
        batch_count=layout.batch_count, use_cublas=use_cublas,
        op_layout=&layout.b)
    _matmul_op_layout(
        out, core_ndim=1 if has_vector else 2, core_size=m * n, dense_ld=n,
        batch_count=layout.batch_count, use_cublas=use_cublas,
        op_layout=&layout.c)

    layout.use_batched_pointers = (
        layout.a.outer_stride == INT64_MIN
        or layout.b.outer_stride == INT64_MIN
        or layout.c.outer_stride == INT64_MIN)
    if use_cublas and not layout.use_batched_pointers:
        _cublas_workarounds(layout)

    # Alignment is checked only after core layout and dispatch are settled.
    # Pointer-batched FP16/BF16 requires every matrix start to be aligned;
    # the strided API does not document this additional k-dependent rule.
    cdef Py_ssize_t alignment = 1
    if (layout.use_batched_pointers
            and cuda_dtype in (runtime.CUDA_R_16F, runtime.CUDA_R_16BF)):
        # https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmbatchedex
        alignment = 16 if k % 8 == 0 else (4 if k % 2 == 0 else 2)

    # A/B cores contain k, so an ordinary C-order copy meets the alignment.
    a = _matmul_copy_if_needed(
        a, alignment=alignment, batch_count=layout.batch_count,
        op_layout=&layout.a)
    b = _matmul_copy_if_needed(
        b, alignment=alignment, batch_count=layout.batch_count,
        op_layout=&layout.b)
    if not layout.c.copy and (
            _memory_range.may_share_bounds(out, a)
            or _memory_range.may_share_bounds(out, b)):
        layout.c.copy = True
    # NOTE(seberg): Currently we don't do out self-overlap detection. cublas
    # mentions this requirement, but we don't ensure it here either way.
    c = _prepare_matmul_output(
        out, dtype=dtype, out_shape=out_shape, alignment=alignment,
        batch_count=layout.batch_count, op_layout=&layout.c)

    # cuBLAS has no transpose flag for C. An F-order output computes
    # C = A B; a C-order output computes C.T = B.T A.T instead.
    if layout.c.transpose:
        layout.a.transpose = not layout.a.transpose
        layout.b.transpose = not layout.b.transpose
    else:
        a, b = b, a
        m, n = n, m
        layout.a, layout.b = layout.b, layout.a

    layout.m, layout.n, layout.k = m, n, k
    return a, b, c


cdef _mat_ptrs_kernel = ElementwiseKernel(
    'T base', 'uint64 out',
    'out = reinterpret_cast<unsigned long long>(&base);', 'cupy_mat_ptrs')


cpdef _ndarray_base _mat_ptrs(_ndarray_base a):
    """Creates an array of pointers to matrices
    Args:
        a: A batch of matrices on GPU.
           shape: (A, B, C) -> A ptrs to mat of size (B, C)
           shape: (A_1, ..., A_N, B, C) -> A_1*...*A_N ptrs to mat of
                  size (B, C)
    Returns:
        GPU array of pointers to matrices.
    """
    cdef int ndim = <int>(a._shape.size())
    assert ndim > 2
    cdef shape_t batch_shape = a._shape
    batch_shape.resize(ndim - 2)
    return _matmul_matrix_ptrs(a, batch_shape=batch_shape, core_ndim=2)


cdef _ndarray_base _matmul_matrix_ptrs(
        _ndarray_base arr, const shape_t& batch_shape, int core_ndim):
    """Enumerate matrix starts using the kernel's broadcast indexing."""
    cdef _ndarray_base ptrs = _ndarray_init(
        cupy.ndarray, batch_shape, dtype=numpy.uintp, obj=None)
    # Callers return early for empty cores, so these indices always exist.
    base = arr[..., 0] if core_ndim == 1 else arr[..., 0, 0]
    _mat_ptrs_kernel(base, ptrs)
    return ptrs


cpdef _ndarray_base matmul(
        _ndarray_base a, _ndarray_base b, _ndarray_base out=None):
    """Matrix product of two arrays.

    Returns the matrix product of two arrays and is the implementation of
    the `@` operator introduced in Python 3.5 following PEP465.

    The main difference against cupy.dot are the handling of arrays with more
    than 2 dimensions. For more information see :func:`numpy.matmul`.

    Args:
        a (cupy.ndarray): The left argument.
        b (cupy.ndarray): The right argument.
        out (cupy.ndarray): Output array.

    Returns:
        cupy.ndarray: Output array.

    .. seealso:: :func:`numpy.matmul`

    """
    from cupy_backends.cuda.libs import cublas

    cdef _MatmulLayout mml
    cdef shape_t batch_shape
    cdef int orig_a_ndim, orig_b_ndim, ndim
    cdef _ndarray_base ap, bp, cp, c
    cdef intptr_t handle

    orig_a_ndim = <int>(a._shape.size())
    orig_b_ndim = <int>(b._shape.size())
    if orig_a_ndim == 0 or orig_b_ndim == 0:
        raise ValueError('Scalar operands are not allowed, use \'*\' instead')

    ret_dtype = numpy.promote_types(a.dtype, b.dtype)
    ndim = max(orig_a_ndim, orig_b_ndim)
    if ndim <= 2:
        if out is None:
            return dot(a, b, out)
        if out._c_contiguous and ret_dtype == out.dtype:
            return dot(a, b, out)
        c = _ndarray_init(cupy.ndarray, out._shape, dtype=ret_dtype, obj=None)
        dot(a, b, c)
        elementwise_copy(c, out)
        return out

    dtype = ret_dtype

    cdef int cuda_dtype = -1
    cdef int compute_dtype = -1
    coef_dtype = dtype
    if dtype.kind not in 'biu':
        cuda_dtype = to_cuda_dtype(dtype, is_half_allowed=True)
        compute_dtype = cuda_dtype
        if (cuda_dtype == runtime.CUDA_R_16F
                or cuda_dtype == runtime.CUDA_R_16BF):
            if (runtime._is_hip_environment
                    or int(device.get_compute_capability()) < (
                        80 if cuda_dtype == runtime.CUDA_R_16BF else 70)):
                dtype = numpy.dtype('f')
                cuda_dtype = runtime.CUDA_R_32F
                compute_dtype = cuda_dtype
            else:
                compute_dtype = cublas.CUBLAS_COMPUTE_32F
            coef_dtype = numpy.dtype('f')

    a, b, c = _prepare_batched_matmul_operands(
        a, b, out, dtype=dtype, cuda_dtype=cuda_dtype,
        use_cublas=cuda_dtype != -1, layout=&mml,
        batch_shape=batch_shape)

    if out is None:
        # If out was not passed in `c` (the computation) may have a different
        # dtype for float16/bfloat16 depending on the code path.
        if c.dtype == ret_dtype:
            out = c
        else:
            out = _ndarray_init(
                cupy.ndarray, c._shape, dtype=ret_dtype, obj=None)

    if a.size == 0 or b.size == 0:
        out.fill(0)
        return out

    if cuda_dtype == -1:
        _integral_tensordot_core_batched(
            a, b, c, dtype=dtype.char, layout=mml, batch_shape=batch_shape)
    else:
        handle = device.get_cublas_handle()

        one = numpy.array(1, dtype=coef_dtype)
        zero = numpy.array(0, dtype=coef_dtype)
        if not mml.use_batched_pointers:
            if cuda_dtype == runtime.CUDA_C_32F:
                # Ex API rejects negative batch strides on some old hardware.
                cublas.cgemmStridedBatched(
                    handle,
                    mml.a.transpose, mml.b.transpose,
                    mml.m, mml.n, mml.k, one.ctypes.data,
                    a.data.ptr, mml.a.ld, mml.a.outer_stride,
                    b.data.ptr, mml.b.ld, mml.b.outer_stride,
                    zero.ctypes.data,
                    c.data.ptr, mml.c.ld, mml.c.outer_stride,
                    mml.batch_count)
            elif (cuda_dtype in (runtime.CUDA_R_16F, runtime.CUDA_R_16BF)
                    or dtype.char in 'fdD'):
                cublas.gemmStridedBatchedEx(
                    handle,
                    mml.a.transpose, mml.b.transpose,
                    mml.m, mml.n, mml.k, one.ctypes.data,
                    a.data.ptr, cuda_dtype, mml.a.ld, mml.a.outer_stride,
                    b.data.ptr, cuda_dtype, mml.b.ld, mml.b.outer_stride,
                    zero.ctypes.data,
                    c.data.ptr, cuda_dtype, mml.c.ld, mml.c.outer_stride,
                    mml.batch_count, compute_dtype,
                    cublas.CUBLAS_GEMM_DEFAULT)
            else:
                raise TypeError(dtype, a.dtype, b.dtype)
        else:
            ap = _matmul_matrix_ptrs(
                a, batch_shape=batch_shape, core_ndim=mml.a.core_ndim)
            bp = _matmul_matrix_ptrs(
                b, batch_shape=batch_shape, core_ndim=mml.b.core_ndim)
            cp = _matmul_matrix_ptrs(
                c, batch_shape=batch_shape, core_ndim=mml.c.core_ndim)
            if (cuda_dtype == runtime.CUDA_R_16F
                    or cuda_dtype == runtime.CUDA_R_16BF):
                cublas.gemmBatchedEx(
                    handle,
                    mml.a.transpose, mml.b.transpose,
                    mml.m, mml.n, mml.k, one.ctypes.data,
                    ap.data.ptr, cuda_dtype, mml.a.ld,
                    bp.data.ptr, cuda_dtype, mml.b.ld,
                    zero.ctypes.data,
                    cp.data.ptr, cuda_dtype, mml.c.ld,
                    mml.batch_count, compute_dtype,
                    cublas.CUBLAS_GEMM_DEFAULT)
            elif cuda_dtype == runtime.CUDA_R_32F:
                cublas.sgemmBatched(
                    handle,
                    mml.a.transpose, mml.b.transpose,
                    mml.m, mml.n, mml.k, one.ctypes.data,
                    ap.data.ptr, mml.a.ld,
                    bp.data.ptr, mml.b.ld,
                    zero.ctypes.data, cp.data.ptr, mml.c.ld,
                    mml.batch_count)
            elif cuda_dtype == runtime.CUDA_R_64F:
                cublas.dgemmBatched(
                    handle,
                    mml.a.transpose, mml.b.transpose,
                    mml.m, mml.n, mml.k, one.ctypes.data,
                    ap.data.ptr, mml.a.ld,
                    bp.data.ptr, mml.b.ld,
                    zero.ctypes.data, cp.data.ptr, mml.c.ld,
                    mml.batch_count)
            elif cuda_dtype == runtime.CUDA_C_32F:
                cublas.cgemmBatched(
                    handle,
                    mml.a.transpose, mml.b.transpose,
                    mml.m, mml.n, mml.k, one.ctypes.data,
                    ap.data.ptr, mml.a.ld,
                    bp.data.ptr, mml.b.ld,
                    zero.ctypes.data, cp.data.ptr, mml.c.ld,
                    mml.batch_count)
            elif cuda_dtype == runtime.CUDA_C_64F:
                cublas.zgemmBatched(
                    handle,
                    mml.a.transpose, mml.b.transpose,
                    mml.m, mml.n, mml.k, one.ctypes.data,
                    ap.data.ptr, mml.a.ld,
                    bp.data.ptr, mml.b.ld,
                    zero.ctypes.data, cp.data.ptr, mml.c.ld,
                    mml.batch_count)
            else:
                raise TypeError(dtype, a.dtype, b.dtype)

    if out is not c:
        elementwise_copy(c, out)
    return out
