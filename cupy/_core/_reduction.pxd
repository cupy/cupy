from cupy._core._carray cimport shape_t
from cupy._core cimport _kernel
from cupy._core._kernel cimport KernelArguments
from cupy._core.core cimport _ndarray_base
from cupy.cuda cimport function


cdef Py_ssize_t _block_size


cpdef tuple _get_axis(object axis, Py_ssize_t ndim)

cpdef shape_t _get_out_shape(
    const shape_t& shape, tuple reduce_axis, tuple out_axis,
    bint keepdims) except *


cdef class _AbstractReductionKernel:

    cdef:
        readonly str name
        public str identity
        readonly tuple in_params
        readonly tuple out_params
        readonly tuple _params
        readonly str __name__
        readonly dict _cached_codes

    cpdef _ndarray_base _call(
        self, KernelArguments kargs, shape_t& in_shape, axis, dtype,
        bint keepdims, bint reduce_dims, int device_id,
        stream, bint try_use_cub=*, bint try_use_cuda_compute=*,
        bint sort_reduce_axis=*, bint cuda_compute_only=*, initial=*)

    cdef bint _launch(
        self, out_block_num, block_size, block_stride,
        in_args, out_args, in_shape, out_shape, types,
        map_expr, reduce_expr, post_map_expr, reduce_type,
        stream, params, list extra_args, str input_code,
        str output_code) except -1

    cdef tuple _get_expressions_and_types(
        self, KernelArguments kargs, dtype)

    cdef _create_out_args(
        self, KernelArguments kargs, tuple out_types,
        shape_t& shape)

    cdef function.Function _get_function(
        self,
        tuple params, tuple arginfos, _kernel._TypeMap types,
        str map_expr, str reduce_expr, str post_map_expr, str reduce_type,
        Py_ssize_t block_size, str input_code, str output_code)


cdef class ReductionKernel(_AbstractReductionKernel):

    cdef:
        readonly int nin
        readonly int nout
        readonly int nargs
        readonly tuple params
        readonly str reduce_expr
        readonly str map_expr
        readonly str post_map_expr
        readonly object options
        readonly bint reduce_dims
        readonly object reduce_type
        readonly str preamble


cdef shape_t _set_permuted_args(
    list args, tuple axis_permutes, const shape_t& shape,
    tuple params) except *

cdef tuple _get_shape_and_strides(KernelArguments kargs)

cdef _optimizer_copy_arg(a)

cpdef create_reduction_func(
    name, ops, routine=*, identity=*, preamble=*, sort_reduce_axis=*,
    compute_opkind=*)
