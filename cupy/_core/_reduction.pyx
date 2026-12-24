from cpython cimport sequence

from cupy._core cimport _carray
from cupy._core cimport _accelerator
from cupy._core._carray cimport shape_t
from cupy._core cimport _cub_reduction
from cupy._core cimport _cuda_compute_reduction
from cupy._core._dtype cimport get_dtype
from cupy._core cimport _kernel
from cupy._core._kernel cimport _get_arginfos
from cupy._core._kernel cimport _reduce_dims
from cupy._core._kernel cimport ParameterInfo, _ArgInfo
from cupy._core cimport _optimize_config
from cupy._core cimport _routines_manipulation as _manipulation
from cupy._core cimport _scalar
from cupy._core._scalar import get_typename as _get_typename
from cupy._core.core cimport _convert_from_cupy_like
from cupy._core.core cimport _create_ndarray_from_shape_strides
from cupy._core.core cimport compile_with_cache
from cupy._core.core cimport _ndarray_base
from cupy._core.core cimport _is_plain_value
from cupy._core cimport internal
from cupy.cuda cimport device
from cupy.cuda cimport function
from cupy.cuda cimport memory
from cupy_backends.cuda.api cimport runtime

import math
import string
import warnings

import numpy

import cupy
from cupy._core._kernel import _get_param_info
from cupy._core._kernel import _decide_params_type
from cupy._core._ufuncs import elementwise_copy
from cupy.cuda import compiler
from cupy import _util


cpdef str _create_reduction_function_code(
        name, block_size, reduce_type, params, arginfos, identity,
        pre_map_expr, reduce_expr, post_map_expr,
        _kernel._TypeMap type_map, input_expr, output_expr, preamble, options):

    type_decls = set()
    params = _kernel._get_kernel_params(params, arginfos, type_decls)
    type_preamble = type_map.get_typedef_code(type_decls)

    # A (incomplete) list of internal variables:
    # _J            : the index of an element in the array
    # _block_size   : the number of threads in a block; should be power of 2
    # _block_stride : the number of elements being processed by a block; should
    #                 be power of 2 and <= _block_size

    module_code = string.Template('''
${type_decls}${type_preamble}
${preamble}
#define REDUCE(a, b) (${reduce_expr})
#define POST_MAP(a) (${post_map_expr})
#define _REDUCE(_offset) if (_tid < _offset) { \
  _type_reduce _a = _sdata[_tid], _b = _sdata[(_tid + _offset)]; \
  _sdata[_tid] = REDUCE(_a, _b); \
}

typedef ${reduce_type} _type_reduce;
#ifndef CUPY_SPLIT_STAGE
#define CUPY_SPLIT_STAGE 0
#endif
// Split ("two-stage") variant for reductions with few outputs and a long
// reduction axis (e.g. column sums of a tall C-ordered matrix): stage 1
// reduces chunks of _J_chunk reduction indices per blockIdx.y into
// _type_reduce partials, stage 2 combines the partials and applies POST_MAP.
extern "C" __global__ void ${name}(${params}
#if CUPY_SPLIT_STAGE == 1
    , _type_reduce* _partial, long long _J_chunk
#elif CUPY_SPLIT_STAGE == 2
    , const _type_reduce* _partial, long long _n_split
#endif
    ) {
#if CUPY_SPLIT_STAGE == 2
  for (ptrdiff_t _i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
       _i < _out_ind.size(); _i += (ptrdiff_t)gridDim.x * blockDim.x) {
    _type_reduce _s = _partial[_i];
    for (long long _k = 1; _k < _n_split; ++_k) {
      _type_reduce _a = _partial[_k * _out_ind.size() + _i];
      _s = REDUCE(_s, _a);
    }
    _out_ind.set(_i);
    ${output_expr}
    POST_MAP(_s);
  }
#else
  __shared__ char _sdata_raw[${block_size} * sizeof(_type_reduce)];
  _type_reduce *_sdata = reinterpret_cast<_type_reduce*>(_sdata_raw);
  unsigned int _tid = threadIdx.x;

  IndexT _J_offset = _tid >> __popc(_block_stride - 1); // _tid / _block_stride
#if CUPY_SPLIT_STAGE == 1
  static_assert(sizeof(_type_reduce) <= 32,
                "split reduction assumes sizeof(_type_reduce) <= 32");
  const long long _J_lo = (long long)blockIdx.y * _J_chunk;
  _J_offset += (IndexT)_J_lo;
  const ptrdiff_t _j_end_chunk =
      (ptrdiff_t)(_J_lo + _J_chunk) * _out_ind.size();
  const ptrdiff_t _j_end =
      _j_end_chunk < _in_ind.size() ? _j_end_chunk : _in_ind.size();
#else
  const ptrdiff_t _j_end = _in_ind.size();
#endif
  ptrdiff_t _j_offset = (ptrdiff_t)_J_offset * _out_ind.size();
  IndexT _J_stride = ${block_size} >> __popc(_block_stride - 1);
  ptrdiff_t _j_stride = (ptrdiff_t)_J_stride * _out_ind.size();

  for (ptrdiff_t _i_base = (ptrdiff_t)blockIdx.x * _block_stride;
       _i_base < _out_ind.size();
       _i_base += (ptrdiff_t)gridDim.x * _block_stride) {
    _type_reduce _s = _type_reduce(${identity});
    ptrdiff_t _i =
        _i_base + (_tid & (_block_stride - 1));  // _tid % _block_stride
    IndexT _J = _J_offset;
    for (ptrdiff_t _j = _i + _j_offset; _j < _j_end;
         _j += _j_stride, _J += _J_stride) {
      _in_ind.set(_j);
      ${input_expr}
      _type_reduce _a = static_cast<_type_reduce>(${pre_map_expr});
      _s = REDUCE(_s, _a);
    }
    _sdata[_tid] = _s;
    __syncthreads();
    for (unsigned int _block = ${block_size} / 2;
         _block >= _block_stride; _block >>= 1) {
      if (_tid < _block) {
        _REDUCE(_block);
      }
      __syncthreads();
    }
    if (_tid < _block_stride) {
      _s = _sdata[_tid];
    }
    if (_tid < _block_stride && _i < _out_ind.size()) {
#if CUPY_SPLIT_STAGE == 1
      _partial[(ptrdiff_t)blockIdx.y * _out_ind.size() + _i] = _s;
#else
      _out_ind.set(static_cast<ptrdiff_t>(_i));
      ${output_expr}
      POST_MAP(_s);
#endif
    }
  }
#endif  // CUPY_SPLIT_STAGE == 2
}''').substitute(
        name=name,
        block_size=block_size,
        reduce_type=reduce_type,
        params=params,
        type_decls=_scalar.format_type_decls(type_decls),
        identity=identity,
        reduce_expr=reduce_expr,
        pre_map_expr=pre_map_expr,
        post_map_expr=post_map_expr,
        type_preamble=type_preamble,
        input_expr=input_expr,
        output_expr=output_expr,
        preamble=preamble)
    return module_code


cpdef function.Function _create_reduction_function_from_code(
        name, code, options):
    module = compile_with_cache(code, options)
    return module.get_function(name)


cpdef function.Function _create_reduction_function(
        name, block_size, reduce_type, params, arginfos, identity,
        pre_map_expr, reduce_expr, post_map_expr,
        _kernel._TypeMap type_map, input_expr, output_expr, preamble, options):
    code = _create_reduction_function_code(
        name, block_size, reduce_type, params, arginfos, identity,
        pre_map_expr, reduce_expr, post_map_expr, type_map, input_expr,
        output_expr, preamble, options
    )
    return _create_reduction_function_from_code(name, code, options)


cpdef tuple _get_axis(object axis, Py_ssize_t ndim):
    cdef Py_ssize_t dim
    if axis is None:
        return (tuple(range(ndim)), ())
    elif sequence.PySequence_Check(axis):
        axis = tuple(axis)
    else:
        axis = axis,

    reduce_axis = tuple(sorted(
        [internal._normalize_axis_index(dim, ndim) for dim in axis]))
    out_axis = tuple([dim for dim in range(ndim) if dim not in reduce_axis])
    if len(reduce_axis) + len(out_axis) != ndim:
        raise ValueError("duplicate value in 'axis'")
    return reduce_axis, out_axis


cpdef shape_t _get_out_shape(
        const shape_t& shape, tuple reduce_axis, tuple out_axis,
        bint keepdims) except *:
    cdef shape_t out_shape
    if keepdims:
        out_shape = shape
        for i in reduce_axis:
            out_shape[i] = 1
    else:
        out_shape.reserve(len(out_axis))
        for i in out_axis:
            out_shape.push_back(shape[i])
    return out_shape


cdef shape_t _set_permuted_args(
        list args, tuple axis_permutes, const shape_t& shape,
        tuple params) except *:
    # This function updates `args`
    cdef ParameterInfo p
    cdef Py_ssize_t i, s
    cdef bint need_permutation = False
    cdef shape_t out_shape
    for i, s in enumerate(axis_permutes):
        if i != s:
            need_permutation = True
            break
    if need_permutation:
        for p in params:
            if p.raw:
                raise NotImplementedError('Illegal conditions')
        for i, a in enumerate(args):
            if isinstance(a, _ndarray_base):
                args[i] = _manipulation._transpose(a, axis_permutes)
        out_shape.reserve(len(axis_permutes))
        for i in axis_permutes:
            out_shape.push_back(shape[i])
        return out_shape
    else:
        return shape


cdef Py_ssize_t _get_contiguous_size(
        list args, tuple params, list out_shape, Py_ssize_t ndim) except -1:
    '''
    get contiguous size in the *output* axis (not *reduce* axis!)
    '''
    cdef int i, j
    cdef ParameterInfo p
    cdef Py_ssize_t contiguous_size, tmp_contiguous_size, itemsize
    out_ndim = len(out_shape)
    contiguous_size = 1
    for i, a in enumerate(args):
        if not isinstance(a, _ndarray_base):
            continue
        p = params[i]
        if p.raw:
            continue
        tmp_contiguous_size = 1
        itemsize = a.dtype.itemsize
        for j in range(out_ndim):
            if a._strides[ndim-j-1] != tmp_contiguous_size * itemsize:
                break
            tmp_contiguous_size *= out_shape[out_ndim-j-1]
        contiguous_size = max(contiguous_size, tmp_contiguous_size)
    return contiguous_size


# Split reductions (see the kernel template): used when the single-pass
# kernel would launch fewer than ``_split_min_blocks`` blocks.
cdef tuple _split_stage_options = (
    (), ('-DCUPY_SPLIT_STAGE=1',), ('-DCUPY_SPLIT_STAGE=2',))
cdef Py_ssize_t _split_min_blocks = 64
cdef Py_ssize_t _split_target_blocks = 1024
cdef Py_ssize_t _split_min_size = 1 << 16
cdef Py_ssize_t _split_min_items = 8  # per thread and chunk
cdef Py_ssize_t _split_max_partials = 1 << 18  # x 32 bytes = 8 MiB

cdef Py_ssize_t _default_block_size = (
    256 if runtime._is_hip_environment else 512)
cdef Py_ssize_t _min_block_size_log = 5
cdef Py_ssize_t _max_block_size_log = (
    8 if runtime._is_hip_environment else 9)


cpdef (Py_ssize_t, Py_ssize_t, Py_ssize_t) _get_block_specs(  # NOQA
        Py_ssize_t in_size, Py_ssize_t out_size,
        Py_ssize_t contiguous_size,
        Py_ssize_t block_size) except*:
    cdef Py_ssize_t reduce_block_size, block_stride, out_block_num
    if block_size == -1:
        block_size = _default_block_size

    reduce_block_size = max(1, in_size // out_size)
    contiguous_size = min(contiguous_size, 32)
    block_stride = max(contiguous_size, block_size // reduce_block_size)
    block_stride = internal.clp2(block_stride // 2 + 1)  # floor
    out_block_num = (out_size + block_stride - 1) // block_stride

    return block_size, block_stride, out_block_num


cdef tuple _sort_axis(tuple axis, tuple strides):
    # Sorts axis in the decreasing order of absolute values of strides.
    return tuple(sorted(axis, key=lambda i: -abs(strides[i])))


cdef tuple _get_shape_and_strides(KernelArguments kargs):
    cdef list shape_and_strides = []
    # TODO(seberg): Nicer to not go via .args or integrate use ArgInfos?
    for x in kargs.args:
        if isinstance(x, _ndarray_base):
            shape_and_strides.append(x.shape)
            shape_and_strides.append(x.strides)
        else:
            shape_and_strides.append(None)
            shape_and_strides.append(None)
    return tuple(shape_and_strides)


cdef _optimizer_copy_arg(a):
    if isinstance(a, _ndarray_base):
        x = _create_ndarray_from_shape_strides(
            cupy.ndarray, a._shape, a._strides, a.dtype, None)
        assert a.data.device_id == x.data.device_id
        elementwise_copy(a, x)
        return x
    return a


cdef class _AbstractReductionKernel:

    def __init__(
            self, str name, str identity, str in_params, str out_params):
        assert name is not None
        assert identity is not None
        assert in_params is not None
        assert out_params is not None

        in_params_ = _get_param_info(in_params, True)
        out_params_ = _get_param_info(out_params, False)
        params = (
            in_params_
            + out_params_
            + _get_param_info('CIndexer _in_ind, CIndexer _out_ind', False)
            + _get_param_info('int32 _block_stride', True))

        self.name = name
        self.identity = identity
        self.in_params = in_params_
        self.out_params = out_params_
        self._params = params
        # This is for profiling mechanisms to auto infer a name
        self.__name__ = name
        self._cached_codes = {}

    cpdef _ndarray_base _call(
            self,
            KernelArguments kargs, shape_t& in_shape,
            axis, dtype,
            bint keepdims, bint reduce_dims, int device_id,
            stream, bint try_use_cub=False, bint try_use_cuda_compute=False,
            bint sort_reduce_axis=True, bint cuda_compute_only=False):
        cdef tuple reduce_axis, out_axis, axis_permutes
        cdef tuple params, opt_params
        cdef tuple shape_and_strides
        cdef Py_ssize_t contiguous_size = -1
        cdef Py_ssize_t block_size, block_stride, out_block_num = 0
        cdef shape_t out_shape
        cdef _ndarray_base ret
        cdef bint cub_success, cuda_compute_success

        if dtype is not None:
            dtype = get_dtype(dtype).type

        (
            map_expr, reduce_expr, post_map_expr,
            in_types, out_types, reduce_type,
            type_map,
        ) = self._get_expressions_and_types(kargs, dtype)

        reduce_axis, out_axis = _get_axis(axis, in_shape.size())

        # When there is only one input array, sort the axes in such a way that
        # contiguous (C or F) axes can be squashed in _reduce_dims() later.
        # TODO(niboshi): Support (out_axis) > 1
        if (kargs.nin == 1
                and len(out_axis) <= 1
                and not kargs.get_in(0)._c_contiguous):
            strides = kargs.get_in(0).strides
            if sort_reduce_axis:
                reduce_axis = _sort_axis(reduce_axis, strides)
            out_axis = _sort_axis(out_axis, strides)

        out_shape = _get_out_shape(in_shape, reduce_axis, out_axis, keepdims)
        self._create_out_args(kargs, out_types, out_shape)
        ret = kargs.get_out(0)  # result(), always one argument
        if ret.size == 0:
            return ret

        if self.identity == '' and internal.is_in(in_shape, 0):
            raise ValueError(('zero-size array to reduction operation'
                              ' %s which has no identity') % self.name)

        if internal.prod(in_shape) / internal.prod(out_shape) > 0x7fffffff:
            index_type = ('IndexT', 'int64')
        else:
            index_type = ('IndexT', 'int32')
        type_map = _kernel._TypeMap(type_map._pairs + (index_type,))

        kargs.finalize_scalars(in_types)

        optimize_context = _optimize_config.get_current_context()
        key = ()
        if optimize_context is not None:
            # Calculate a key unique to the reduction setting.
            shape_and_strides = _get_shape_and_strides(kargs)
            key = (self.name, shape_and_strides,
                   in_types, out_types, reduce_type, device_id)

        in_args = kargs.in_args
        out_args = kargs.out_args
        for accelerator in _accelerator._reduction_accelerators:
            if (try_use_cuda_compute
                    and accelerator == _accelerator.ACCELERATOR_CUDA_COMPUTE):
                cuda_compute_success = (
                    _cuda_compute_reduction
                    ._try_to_call_cuda_compute_reduction(
                        self, in_args, out_args, stream,
                        map_expr, reduce_expr, post_map_expr, reduce_type,
                        type_map, reduce_axis, out_axis, ret))
                if cuda_compute_success:
                    return ret
            if try_use_cub and accelerator == _accelerator.ACCELERATOR_CUB:
                # TODO(seberg): pass kargs instead of in_args, out_args.
                cub_success = _cub_reduction._try_to_call_cub_reduction(
                    self, in_args, out_args, in_shape, stream,
                    optimize_context, key, map_expr, reduce_expr,
                    post_map_expr, reduce_type, type_map, reduce_axis,
                    out_axis, out_shape, ret)
                if cub_success:
                    return ret

        if cuda_compute_only:
            # when true, don't fall back to the generic kernel: return None so
            # the caller can try the next accelerator
            return None

        axis_permutes = reduce_axis + out_axis
        in_shape = _set_permuted_args(
            in_args, axis_permutes, in_shape, self.in_params)

        if reduce_dims:
            # TODO(seberg): Would be nice to move _reduce_dims logic to later.
            in_shape = _reduce_dims(in_args, self.in_params, in_shape)
            out_shape = _reduce_dims(out_args, self.out_params, out_shape)

        params = self._params

        # Calculate the reduction block dimensions.
        if optimize_context is None:
            # Calculate manually
            contiguous_size = _get_contiguous_size(
                in_args, self.in_params, out_shape, in_shape.size())
            block_size, block_stride, out_block_num = _get_block_specs(
                internal.prod(in_shape),
                internal.prod(out_shape),
                contiguous_size, -1)
        else:
            # Optimize dynamically
            key = ('simple_reduction',) + key
            opt_params = optimize_context.get_params(key)
            if opt_params is None:
                opt_params = self._get_optimized_params(
                    optimize_context.config, in_args, out_args,
                    in_shape, out_shape, type_map, map_expr, reduce_expr,
                    post_map_expr, reduce_type, stream)
                optimize_context.set_params(key, opt_params)
            block_size, block_stride, out_block_num = opt_params

        # Launch the kernel
        self._launch(
            out_block_num,
            block_size,
            block_stride,
            in_args, out_args,
            in_shape, out_shape,
            type_map,
            map_expr, reduce_expr, post_map_expr, reduce_type,
            stream, params)

        return ret

    def _get_optimized_params(
            self, optimize_config, in_args, out_args, in_shape, out_shape,
            type_map, map_expr, reduce_expr, post_map_expr, reduce_type,
            stream):
        out_size = internal.prod(out_shape)
        in_args = [_optimizer_copy_arg(a) for a in in_args]
        out_args = [_optimizer_copy_arg(a) for a in out_args]

        contiguous_size = _get_contiguous_size(
            in_args, self.in_params, out_shape, len(in_shape))
        block_size, block_stride, default_out_block_num = _get_block_specs(
            internal.prod(in_shape),
            internal.prod(out_shape),
            contiguous_size, -1)
        default_block_size_log = math.floor(math.log2(block_size))
        default_block_stride_log = math.floor(math.log2(block_stride))

        def target_func(block_size, block_stride, out_block_num):
            self._launch(
                out_block_num, block_size, block_stride, in_args, out_args,
                in_shape, out_shape, type_map, map_expr, reduce_expr,
                post_map_expr, reduce_type, stream, self._params)

        def suggest_func(trial):
            block_size_log = trial.suggest_int(
                'block_size_log', _min_block_size_log, _max_block_size_log)
            block_size = 2 ** block_size_log
            block_stride_log = trial.suggest_int(
                'block_stride_log', 0, block_size_log)
            block_stride = 2 ** block_stride_log
            max_out_block_num = (out_size + block_stride - 1) // block_stride
            out_block_num = trial.suggest_int(
                'out_block_num', 1, max_out_block_num)

            trial.set_user_attr('block_size', block_size)
            trial.set_user_attr('block_stride', block_stride)
            return block_size, block_stride, out_block_num

        optimize_impl = optimize_config.optimize_impl
        best = optimize_impl(
            optimize_config, target_func, suggest_func,
            default_best={
                'block_size_log': default_block_size_log,
                'block_stride_log': default_block_stride_log,
                'out_block_num': default_out_block_num,
            }
        )
        return (
            best.user_attrs['block_size'],
            best.user_attrs['block_stride'],
            best.params['out_block_num'])

    cdef inline bint _launch(
            self, out_block_num, block_size, block_stride,
            in_args, out_args, in_shape, out_shape, type_map,
            map_expr, reduce_expr, post_map_expr, reduce_type,
            stream, params) except -1:
        cdef function.Function func

        inout_args = (
            in_args
            + out_args
            + [
                _carray._indexer_init(in_shape),
                _carray._indexer_init(out_shape),
                # block_stride is passed as the last argument.
                _scalar.CScalar.from_int32(block_stride),
            ])

        cdef tuple arginfos = _get_arginfos(inout_args)
        cdef Py_ssize_t in_size, out_size, n_reduce, n_split, j_chunk
        cdef Py_ssize_t threads_per_out
        cdef memory.MemoryPointer partial

        if _split_min_blocks > 0 and out_block_num < _split_min_blocks:
            # Few output blocks (e.g. column reduction of a tall C-ordered
            # matrix): the single-pass kernel would occupy only a handful
            # of SMs. Split the reduction axis over gridDim.y.
            in_size = internal.prod(in_shape)
            out_size = internal.prod(out_shape)
            n_reduce = in_size // out_size if out_size else 0
            threads_per_out = block_size // block_stride
            if (in_size >= _split_min_size
                    and n_reduce >= 2 * threads_per_out * _split_min_items):
                n_split = min(
                    (_split_target_blocks + out_block_num - 1)
                    // out_block_num,
                    n_reduce // (threads_per_out * _split_min_items),
                    _split_max_partials // out_size, 65535)
                if n_split >= 2:
                    j_chunk = (n_reduce + n_split - 1) // n_split
                    n_split = (n_reduce + j_chunk - 1) // j_chunk
                    partial = memory.alloc(n_split * out_size * 32)
                    func = self._get_function(
                        params, arginfos, type_map, map_expr, reduce_expr,
                        post_map_expr, reduce_type, block_size, 1)
                    func(
                        (out_block_num, n_split, 1), (block_size, 1, 1),
                        inout_args + [partial,
                                      _scalar.CScalar(j_chunk)],
                        0, stream)
                    func = self._get_function(
                        params, arginfos, type_map, map_expr, reduce_expr,
                        post_map_expr, reduce_type, block_size, 2)
                    func.linear_launch(
                        out_size,
                        inout_args + [partial,
                                      _scalar.CScalar(n_split)],
                        0, 256, stream)
                    return 0

        # Retrieve the kernel function
        func = self._get_function(
            params,
            arginfos,
            type_map,
            map_expr, reduce_expr, post_map_expr, reduce_type,
            block_size)

        # Launch the kernel
        func.linear_launch(
            out_block_num * block_size, inout_args, 0, block_size, stream)

    cdef tuple _get_expressions_and_types(
            self, KernelArguments kargs, dtype):
        raise NotImplementedError()

    cdef _create_out_args(
            self, KernelArguments kargs, tuple out_types,
            const shape_t& shape):
        raise NotImplementedError()

    cdef function.Function _get_function(
            self,
            tuple params, tuple arginfos, _kernel._TypeMap type_map,
            str map_expr, str reduce_expr, str post_map_expr, str reduce_type,
            Py_ssize_t block_size, int split_stage=0):
        raise NotImplementedError()

    @property
    def cached_codes(self):
        """Returns a dict that has input types as keys and codes values.

        This property method is for debugging purpose.
        The return value is not guaranteed to keep backward compatibility.
        """
        if len(self._cached_codes) == 0:
            warnings.warn(
                'No codes are cached because compilation is deferred until '
                'the first function call or CUB is enabled.')
        return dict(self._cached_codes.items())

    @property
    def cached_code(self):
        """Returns `next(iter(self.cached_codes.values()))`.

        This property method is for debugging purpose.
        The return value is not guaranteed to keep backward compatibility.
        """
        codes = self._cached_codes
        if len(codes) > 1:
            warnings.warn(
                'The input types of the kernel could not be inferred. '
                'Please use `.cached_codes` instead.')
        return next(iter(codes.values()))


# -----------------------------------------------------------------------------
# create_reduction_func
# -----------------------------------------------------------------------------

cpdef _SimpleReductionKernel create_reduction_func(
        name, ops, routine=None, identity=None, preamble='',
        sort_reduce_axis=True, compute_opkind=None):
    ops = _kernel._Ops.from_tuples(ops, routine)
    return _SimpleReductionKernel(
        name, ops, identity, preamble, sort_reduce_axis, compute_opkind)


cdef class _SimpleReductionKernel(_AbstractReductionKernel):

    cdef:
        readonly _kernel._Ops _ops
        readonly str preamble
        readonly int nin
        readonly int nout
        readonly str _input_expr
        readonly str _output_expr
        readonly dict _routine_cache
        readonly bint _sort_reduce_axis
        readonly object compute_opkind

    def __init__(
            self, name, _kernel._Ops ops, identity, preamble,
            sort_reduce_axis=True, compute_opkind=None):
        super().__init__(
            name,
            '' if identity is None else str(identity),
            'T in0',
            'T out0',
        )
        self._ops = ops
        self.preamble = preamble
        self.nin = 1
        self.nout = 1
        self._input_expr = 'const type_in0_raw in0 = _raw_in0[_in_ind.get()];'
        self._output_expr = 'type_out0_raw &out0 = _raw_out0[_out_ind.get()];'
        self._routine_cache = {}
        self.compute_opkind = compute_opkind
        self._sort_reduce_axis = sort_reduce_axis

    def __call__(self, object a, axis=None, dtype=None, _ndarray_base out=None,
                 bint keepdims=False, bint cuda_compute_only=False):
        cdef shape_t in_shape
        if (not _is_plain_value(a) and
                hasattr(a, '__cupy_override_reduction_kernel__')):
            return a.__cupy_override_reduction_kernel__(
                self, axis, dtype, out, keepdims)

        cdef _ndarray_base arr = _convert_from_cupy_like(
            a, error="Argument 'a'")
        cdef KernelArguments kargs
        cdef int dev_id = device.get_device_id()

        kargs = KernelArguments.create(
            1, 1, (arr,), out, None, True, dev_id, self.name)

        reduce_dims = True
        in_shape = arr._shape
        return self._call(
            kargs, in_shape, axis, dtype, keepdims, reduce_dims, dev_id,
            None, try_use_cub=not cuda_compute_only,
            try_use_cuda_compute=True,
            sort_reduce_axis=self._sort_reduce_axis,
            cuda_compute_only=cuda_compute_only)

    cdef tuple _get_expressions_and_types(
            self, KernelArguments kargs, dtype):
        cdef _kernel._Op op

        op = self._ops.guess_routine(
            self.name, self._routine_cache, kargs.in_args, dtype, self._ops)
        map_expr, reduce_expr, post_map_expr, reduce_type = op.routine

        if reduce_type is None:
            reduce_type = _get_typename(op.out_types[0])

        if kargs.get_out(0) is not None:
            out_type = kargs.get_out(0).dtype.type
        else:
            out_type = op.out_types[0]

        # TODO(seberg): Why this check here? The only thing that I see might
        # to allow optimized (cub) routines. But not sure we should care for
        # C2R?  The user should avoid the warning anyway.
        # We guessed a routine that requires a C2R casting for the input
        if (kargs.get_in(0).dtype.kind == 'c'
                and numpy.dtype(op.in_types[0]).kind == 'f'):
            warnings.warn(
                'Casting complex values to real discards the imaginary part',
                cupy.exceptions.ComplexWarning)
            kargs.set_in(0, kargs.get_in(0).real)

        type_map = _kernel._TypeMap((
            ('type_in0_raw', kargs.get_in(0).dtype.type),
            ('type_out0_raw', out_type),
        ))

        return (
            map_expr, reduce_expr, post_map_expr,
            op.in_types, op.out_types, reduce_type,
            type_map)

    cdef _create_out_args(
            self, KernelArguments kargs, tuple out_types,
            const shape_t& shape):
        kargs.create_out_args_with_types(out_types, 'unsafe', shape)

    cdef function.Function _get_function(
            self,
            tuple params, tuple arginfos, _kernel._TypeMap type_map,
            str map_expr, str reduce_expr, str post_map_expr, str reduce_type,
            Py_ssize_t block_size, int split_stage=0):

        in_types = []
        for x in arginfos:
            if x.type is cupy.ndarray:
                in_types.append(cupy.dtype(x.dtype).char)
        in_types = tuple(in_types)
        if split_stage == 0 and in_types not in self._cached_codes:
            code = _SimpleReductionKernel_get_cached_function_code(
                map_expr, reduce_expr, post_map_expr, reduce_type,
                params, arginfos, type_map,
                self.name, block_size, self.identity,
                self._input_expr, self._output_expr, self.preamble, ())
            self._cached_codes[in_types] = code

        return _SimpleReductionKernel_get_cached_function(
            map_expr, reduce_expr, post_map_expr, reduce_type,
            params, arginfos, type_map,
            self.name, block_size, self.identity,
            self._input_expr, self._output_expr, self.preamble,
            _split_stage_options[split_stage])


@_util.memoize()
def _SimpleReductionKernel_get_cached_function_code(
        map_expr, reduce_expr, post_map_expr, reduce_type,
        params, arginfos, _kernel._TypeMap type_map,
        name, block_size, identity, input_expr, output_expr, preamble,
        options):
    return _create_reduction_function_code(
        name, block_size, reduce_type, params, arginfos, identity,
        map_expr, reduce_expr, post_map_expr,
        type_map, input_expr, output_expr, preamble, options)


@_util.memoize(for_each_device=True)
def _SimpleReductionKernel_get_cached_function(
        map_expr, reduce_expr, post_map_expr, reduce_type,
        params, arginfos, _kernel._TypeMap type_map,
        name, block_size, identity, input_expr, output_expr, preamble,
        options):
    return _create_reduction_function(
        name, block_size, reduce_type, params, arginfos, identity,
        map_expr, reduce_expr, post_map_expr,
        type_map, input_expr, output_expr, preamble, options)


# -----------------------------------------------------------------------------
# ReductionKernel
# -----------------------------------------------------------------------------


cdef class ReductionKernel(_AbstractReductionKernel):

    """User-defined reduction kernel.

    This class can be used to define a reduction kernel with or without
    broadcasting.

    The kernel is compiled at an invocation of the
    :meth:`~ReductionKernel.__call__` method, which is cached for each device.
    The compiled binary is also cached into a file under the
    ``$HOME/.cupy/kernel_cache/`` directory with a hashed file name. The cached
    binary is reused by other processes.

    Args:
        in_params (str): Input argument list.
        out_params (str): Output argument list.
        map_expr (str): Mapping expression for input values.
        reduce_expr (str): Reduction expression.
        post_map_expr (str): Mapping expression for reduced values.
        identity (str): Identity value for starting the reduction.
        name (str): Name of the kernel function. It should be set for
            readability of the performance profiling.
        reduce_type (str): Type of values to be used for reduction. This type
            is used to store the special variables ``a``.
        reduce_dims (bool): If ``True``, input arrays are reshaped without copy
            to smaller dimensions for efficiency.
        preamble (str): Fragment of the CUDA-C/C++ code that is inserted at the
            top of the cu file.
        options (tuple of str): Additional compilation options.

    """

    def __init__(self, str in_params, str out_params,
                 map_expr, reduce_expr, post_map_expr,
                 identity, name='reduce_kernel', reduce_type=None,
                 reduce_dims=True, preamble='', options=()):
        if not compiler.is_valid_kernel_name(name):
            raise ValueError(
                'Invalid kernel name: "%s"' % name)

        super().__init__(
            name,
            '' if identity is None else str(identity),
            in_params,
            out_params,
        )
        self.nin = internal.safe_int_len(self.in_params)
        self.nout = internal.safe_int_len(self.out_params)
        self.nargs = self.nin + self.nout
        self.reduce_expr = reduce_expr
        self.map_expr = map_expr
        self.post_map_expr = post_map_expr
        self.options = options
        self.reduce_dims = reduce_dims
        if reduce_type is None:
            self.reduce_type = self.out_params[0].ctype
        else:
            self.reduce_type = reduce_type
        self.preamble = preamble

    def __call__(self, *args, **kwargs):
        """Compiles and invokes the reduction kernel.

        The compilation runs only if the kernel is not cached. Note that the
        kernels with different argument dtypes, ndims, or axis are not
        compatible. It means that single ReductionKernel object may be compiled
        into multiple kernel binaries.

        Args:
            args: Arguments of the kernel.
            out (cupy.ndarray): The output array. This can only be specified if
                ``args`` does not contain the output array.
            axis (int or tuple of ints): Axis or axes along which the
                reduction is performed.
            keepdims (bool): If ``True``, the specified axes are remained as
                axes of length one.
            stream (cupy.cuda.Stream, optional): The CUDA stream to launch the
                kernel on. If not given, the current stream will be used.

        Returns:
            Arrays are returned according to the ``out_params`` argument of the
            ``__init__`` method.

        """
        cdef shape_t broad_shape

        out = kwargs.pop('out', None)
        axis = kwargs.pop('axis', None)
        keepdims = kwargs.pop('keepdims', False)
        stream = kwargs.pop('stream', None)
        if kwargs:
            raise TypeError('Wrong arguments %s' % kwargs)

        n_args = len(args)
        if n_args != self.nin and n_args != self.nargs:
            raise TypeError('Wrong number of arguments for %s' % self.name)

        out_args = list(args[self.nin:])
        if out is not None:
            if self.nout != 1:
                raise NotImplementedError('')
            if len(out_args) != 0:
                raise ValueError("cannot specify 'out' as both "
                                 "a positional and keyword argument")
            out_args = [out]

        # _preprocess args allows weak NEP 50 scalars, this isn't needed for
        # reductions (but also does not matter).
        dev_id = device.get_device_id()
        kargs = KernelArguments.create(
            self.nin, self.nout, args, out, None, False, dev_id, self.name)

        kargs.find_and_apply_shape(
            self._params, broad_shape, shape_fixed=False,
            include_outputs=False)

        # ReductionKernel not yet supported by the cuda.compute accelerator
        return self._call(
            kargs, broad_shape, axis, None,
            keepdims, self.reduce_dims, dev_id, stream,
            try_use_cub=True, try_use_cuda_compute=False,
            sort_reduce_axis=True)

    cdef tuple _get_expressions_and_types(
            self, KernelArguments kargs, dtype):

        # Find parameter types after extracting dtypes.
        in_ndarray_types, out_ndarray_types = kargs.get_ndarray_dtypes()
        in_types, out_types, type_map = _decide_params_type(
            self.in_params, self.out_params,
            in_ndarray_types, out_ndarray_types)
        return (
            self.map_expr, self.reduce_expr, self.post_map_expr,
            in_types, out_types, self.reduce_type,
            type_map)

    cdef _create_out_args(
            self, KernelArguments kargs, tuple out_types,
            const shape_t& shape):
        kargs.create_out_args_with_params(
            out_types, self.out_params, False, shape)

    cdef function.Function _get_function(
            self,
            tuple params, tuple arginfos, _kernel._TypeMap type_map,
            str map_expr, str reduce_expr, str post_map_expr, str reduce_type,
            Py_ssize_t block_size, int split_stage=0):

        in_types = []
        for x in arginfos:
            if x.type is cupy.ndarray:
                in_types.append(cupy.dtype(x.dtype).char)
        in_types = tuple(in_types)
        if split_stage == 0 and in_types not in self._cached_codes:
            code =_ReductionKernel_get_cached_function_code(
                self.nin, self.nout, params, arginfos, type_map,
                self.name, block_size, reduce_type, self.identity,
                map_expr, reduce_expr, post_map_expr,
                self.preamble, self.options)
            self._cached_codes[in_types] = code
        return _ReductionKernel_get_cached_function(
            self.nin, self.nout, params, arginfos, type_map,
            self.name, block_size, reduce_type, self.identity,
            map_expr, reduce_expr, post_map_expr,
            self.preamble, self.options + _split_stage_options[split_stage])


@_util.memoize()
def _ReductionKernel_get_cached_function_code(
        nin, nout, params, arginfos, _kernel._TypeMap type_map,
        name, block_size, reduce_type, identity, map_expr, reduce_expr,
        post_map_expr, preamble, options):
    cdef ParameterInfo p
    cdef _ArgInfo arginfo
    in_arrays = [
        p for p, arginfo in zip(params[:nin], arginfos[:nin])
        if not p.raw and arginfo.is_ndarray()]
    out_arrays = [
        p for p, arginfo in zip(params[nin:nin+nout], arginfos[nin:nin+nout])
        if not p.raw and arginfo.is_ndarray()]
    input_expr = '\n'.join(
        [(('const {0} {1}' if p.is_const else '{0}& {1}') +
          ' = _raw_{1}[_in_ind.get()];').format(p.ctype, p.name)
         for p in in_arrays])
    output_expr = '\n'.join(
        ['{0} &{1} = _raw_{1}[_out_ind.get()];'.format(p.ctype, p.name)
         for p in out_arrays if not p.is_const])

    return _create_reduction_function_code(
        name, block_size, reduce_type, params, arginfos, identity,
        map_expr, reduce_expr, post_map_expr,
        type_map, input_expr, output_expr, preamble, options)


@_util.memoize(for_each_device=True)
def _ReductionKernel_get_cached_function(
        nin, nout, params, arginfos, _kernel._TypeMap type_map,
        name, block_size, reduce_type, identity, map_expr, reduce_expr,
        post_map_expr, preamble, options):
    code = _ReductionKernel_get_cached_function_code(
        nin, nout, params, arginfos, type_map,
        name, block_size, reduce_type, identity, map_expr, reduce_expr,
        post_map_expr, preamble, options)
    return _create_reduction_function_from_code(name, code, options)
