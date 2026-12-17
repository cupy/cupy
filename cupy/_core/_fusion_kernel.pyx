import itertools
import string

from libcpp cimport vector

from cupy._core cimport _accelerator
from cupy._core cimport _carray
from cupy._core.core cimport _ndarray_init
from cupy._core.core cimport compile_with_cache
from cupy._core.core cimport _ndarray_base
from cupy._core cimport internal
from cupy._core cimport _routines_manipulation as _manipulation
from cupy_backends.cuda.api cimport driver
from cupy_backends.cuda.api cimport runtime

import cupy as _cupy
from cupy._core import _dtype
from cupy._core import _scalar
from cupy import _util
from cupy._core import _codeblock
from cupy._core._cub_reduction import _CUB_REDUCE_SIZE_THRESHOLD
from cupy._core import _fusion_op
from cupy._core._fusion_variable import _TraceVariable
from cupy._core._fusion_variable import _TraceScalar
from cupy._core._fusion_variable import _TraceArray


cdef Py_ssize_t _default_block_size = (
    256 if runtime._is_hip_environment else 512)


@_util.memoize(for_each_device=True)
def _get_device_limits():
    attributes = _cupy.cuda.Device().attributes
    return (attributes['MultiProcessorCount'],
            not runtime._is_hip_environment
            and bool(attributes.get('CooperativeLaunch', 0)))


@_util.memoize(for_each_device=True)
def _cuda_compile(preamble, name, cuda_params, cuda_body, use_grid_sync):
    template = (
        '${preamble}\n\n'
        'extern "C" __global__ void ${name}(${cuda_params}) ${cuda_body}\n'
    )

    if use_grid_sync:
        template = '#include <cooperative_groups.h>\n\n' + template

    code = string.Template(template).substitute(
        preamble=preamble,
        name=name,
        cuda_params=cuda_params,
        cuda_body=cuda_body)

    # (For contributors) We can view the whole generated CUDA code
    # by uncommenting the following line.
    # print(code)

    module = compile_with_cache(
        code, (), arch=None, prepend_cupy_headers=True,
        backend='nvrtc', translate_cucomplex=False,
        enable_cooperative_groups=use_grid_sync)
    return module.get_function(name)


cdef class FusedKernel:
    cdef:
        readonly object shape_constraints

        readonly str _name
        readonly list _params
        readonly int _return_size
        readonly str _submodule_code
        readonly str _cuda_body
        readonly dict _cuda_params_memo
        readonly tuple _mapped_reduction
        readonly list _block_strides
        readonly bint _use_grid_sync

        readonly list _reduction_in_array
        readonly list _reduction_out_array
        readonly list _stages
        readonly vector.vector[bint] _is_base
        readonly list _dtypes
        readonly vector.vector[Py_ssize_t] _input_index
        readonly vector.vector[Py_ssize_t] _view_of
        readonly vector.vector[Py_ssize_t] _out_params

    def __init__(self, name, trace_result):
        op_list = trace_result.op_list
        params = trace_result.params
        return_size = trace_result.return_size
        self.shape_constraints = trace_result.shape_constraints

        self._name = name
        self._params = sorted(params, key=lambda x: x.serial_number)
        self._cuda_params_memo = {}
        self._mapped_reduction = _fusion_op._build_mapped_reduction(
            name, trace_result)

        type_decls = set()

        # Generate the device functions.
        submodule_code = '\n\n'.join(set(itertools.chain.from_iterable([
            op.emit_preamble_codes() for op in op_list]))) + '\n\n'
        submodule_code += '\n\n'.join(itertools.chain.from_iterable([
            op.emit_submodule_codes(type_decls) for op in op_list]))

        # Generate the function body of a __global__ function.
        codes = []

        self._use_grid_sync = len(op_list) > 1

        if self._use_grid_sync:
            codes.append('namespace _cg = cooperative_groups;')
            codes.append('_cg::grid_group _grid = _cg::this_grid();')

        for i, op in enumerate(op_list):
            if i > 0:
                codes.append('_cg::sync(_grid);')
            codes.append(op.emit_code(type_decls))

        # Insert parameter/type specific headers
        submodule_code = (
            _scalar.format_type_decls(type_decls) + submodule_code)

        self._submodule_code = submodule_code
        self._cuda_body = str(_codeblock.CodeBlock('', codes))

        # Check the format of the return value.
        if return_size == 'none':
            self._return_size = -1
            self._out_params.resize(0)
        elif return_size == 'single':
            self._return_size = -2
            self._out_params.resize(1)
        else:
            assert isinstance(return_size, int)
            assert return_size >= 0
            self._return_size = return_size
            self._out_params.resize(return_size)

        for p in self._params:
            assert isinstance(p, _TraceVariable)

        # Analyse the relationship between variables.

        array_dict = {}
        self._reduction_in_array = []
        self._reduction_out_array = []
        self._dtypes = []

        for i, p in enumerate(self._params):
            view_of = -1
            input_index = -1
            if p.input_index is not None:
                input_index = p.input_index
            if isinstance(p, _TraceArray):
                if p._view_of is not None:
                    view_of = array_dict[p._view_of.key()]
                if p.is_output:
                    self._out_params[p.output_index] = i
            array_dict[p.key()] = i
            self._is_base.push_back(p.is_base)
            self._dtypes.append(_dtype.get_dtype(p.dtype))
            self._input_index.push_back(input_index)
            self._view_of.push_back(view_of)

        self._block_strides = []
        self._stages = []

        for op in op_list:
            if isinstance(op, _fusion_op._ReductionTraceOp):
                self._reduction_in_array.append(
                    array_dict[op.in_params.item().key()])
                self._reduction_out_array.append(
                    array_dict[op.out_params.item().key()])
                self._block_strides.append(
                    'int {}'.format(op.block_stride_name))
                # The tracer has rotated the reduction axes to the front.
                self._stages.append((
                    'reduction', op.reduce_func,
                    array_dict[op.in_params.item().key()],
                    array_dict[op.out_params.item().key()],
                    tuple(range(len(op.axis)))))
            else:
                output = next(iter(op.out_params))
                self._stages.append((
                    'elementwise', str(op.emit_code(type_decls)),
                    array_dict[output.key()]))

    cdef bint _should_split_reductions(
            self, list arrays, list block_strides,
            Py_ssize_t block_size, Py_ssize_t multiprocessors,
            bint cooperative_launch):
        if self._use_grid_sync and not cooperative_launch:
            return True
        for i in range(len(self._reduction_in_array)):
            source = arrays[self._reduction_in_array[i]]
            result = arrays[self._reduction_out_array[i]]
            # An output group is owned by one block in the fused reducer.
            # Large reductions with fewer groups than SMs cannot use the
            # whole device. The ordinary reducer can split the input and use
            # its parallel library implementation instead.
            if (source.size > block_size * multiprocessors
                    and result.size < block_strides[i] * multiprocessors):
                return True
        return False

    cdef _execute_stages(self, tuple args, list arrays, list block_strides):
        # Keep original ranks here: reductions use the axes rotated by the
        # tracer, before _reduce_dims collapses contiguous dimensions.
        cuda_params = self._get_cuda_params(arrays)
        kernel_args = self._get_inout_args(args, arrays) + block_strides
        preamble = self._get_typedefs(args) + self._submodule_code
        for index, stage in enumerate(self._stages):
            if stage[0] == 'reduction':
                source, result = arrays[stage[2]], arrays[stage[3]]
                stage[1](source, axis=stage[4], dtype=result.dtype, out=result)
            else:
                size = arrays[stage[2]].size
                if size == 0:
                    continue
                kernel = _cuda_compile(
                    preamble, '{}_stage_{}'.format(self._name, index),
                    cuda_params, '{\n' + stage[1] + '\n}', False)
                kernel.linear_launch(size, kernel_args, 0, 256)

    def get_shapes_of_kernel_params(self, tuple args):
        """Returns the shapes of parameters passed to kern.linear_launch.
        """
        cdef list kernel_param_shapes = []
        cdef int axis
        cdef list shape

        for param in self._params:
            shape = []
            if isinstance(param, _TraceArray):
                ashape = param.ashape
                for axis in range(len(ashape)):
                    dim = ashape[axis]
                    if not isinstance(dim, int):
                        dim = args[dim.input_index].shape[dim.axis]
                    shape.append(dim)
            kernel_param_shapes.append(tuple(shape))
        return kernel_param_shapes

    cdef list _get_ndarray_list(self, tuple args, list shapes):
        """Get the list of ndarray corresponding to ``self._params``.
        """
        cdef list ndarray_list = []
        cdef list params = self._params
        cdef int i, axis
        for i in range(len(params)):
            param = params[i]
            shape = shapes[i]
            if self._input_index[i] >= 0:
                array = args[<Py_ssize_t>self._input_index[i]]
            elif isinstance(param, _TraceScalar):
                array = None
            elif self._is_base[i]:
                array = _ndarray_init(
                    _cupy.ndarray, shape, self._dtypes[i], None)
            else:
                view_of = ndarray_list[<Py_ssize_t>self._view_of[i]]
                if param.is_broadcast:
                    array = _manipulation.broadcast_to(view_of, shape)
                elif param.slice_key is not None:
                    array = view_of[param.slice_key]
                elif param.rotate_axis is not None:
                    axis_permutes = list(param.rotate_axis)
                    for axis in range(param.ndim):
                        if axis not in param.rotate_axis:
                            axis_permutes.append(axis)
                    axis_permutes = tuple(axis_permutes)
                    array = _manipulation._transpose(view_of, axis_permutes)
                else:
                    assert False
            # For debug
            # if isinstance(array, ndarray) and param.rotate_axis is None:
            #     assert array.shape == shape, (array.shape, shape)
            ndarray_list.append(array)

        return ndarray_list

    cdef object _get_return_value(self, list ndarray_list):
        """Get the return value of ``self.execute``.
        """
        cdef int i

        if self._return_size == -1:
            return None

        if self._return_size == -2:
            return ndarray_list[<Py_ssize_t>self._out_params[0]]

        return tuple([
            ndarray_list[<Py_ssize_t>self._out_params[i]]
            for i in range(self._return_size)
        ])

    cdef tuple _get_kernel_size(self, list ndarray_list):
        """Calculate the number of contiguous blocks in non-reduction axes
        of input arrays, and set them to ``self._contiguous_size``.
        """
        cdef _ndarray_base in_array, out_array
        cdef Py_ssize_t block_size, block_stride, contiguous_size
        cdef Py_ssize_t axis

        cdef list block_strides = []

        if len(self._reduction_in_array) == 0:
            return [], 256, 0

        block_size = _default_block_size
        for i in range(len(self._reduction_in_array)):
            in_array = ndarray_list[self._reduction_in_array[i]]
            out_array = ndarray_list[self._reduction_out_array[i]]

            # TODO(asi1024): Fix block strides for performance.
            contiguous_size = 1
            itemsize = in_array.dtype.itemsize
            for axis in range(out_array.ndim):
                if in_array.strides[-axis-1] != contiguous_size * itemsize:
                    break
                contiguous_size *= in_array.shape[-axis-1]
            contiguous_size = min(contiguous_size, 32)

            reduce_block_size = max(1, in_array.size // max(1, out_array.size))
            block_stride = max(
                contiguous_size, block_size // reduce_block_size)
            block_stride = internal.clp2(block_stride // 2 + 1)  # floor
            block_strides.append(block_stride)

        shared_mem = block_size * 32  # max bytesize of reduce_ctype.
        return block_strides, block_size, shared_mem

    cdef void _reduce_dims(self, list ndarray_list):
        """Collapse contiguous dimensions of the kernel's array arguments."""
        cdef list params = self._params
        cdef _ndarray_base array
        cdef int i

        for i in range(len(params)):
            param = params[i]
            if param.ndim <= 1:
                continue
            array = ndarray_list[i]
            ndarray_list[i] = array.reduced_view()

    cdef list _get_inout_args(self, tuple args, list ndarray_list):
        """Get the arguments passed to ``kern.linear_launch``.
        """
        cdef list params = []
        cdef list indexers = []
        cdef _carray.Indexer indexer

        for i in range(len(self._params)):
            array = ndarray_list[i]
            if isinstance(array, _ndarray_base):
                indexer = _carray.Indexer.__new__(_carray.Indexer)
                indexer.init(array._shape)
                indexers.append(indexer)
                params.append(array)
            elif self._input_index[i] >= 0:
                obj = args[<Py_ssize_t>self._input_index[i]]
                params.append(obj)

        return params + indexers

    cdef str _get_cuda_params(self, list ndarray_list):
        """Get a string of parameters of CUDA main function code.
        """
        cdef int i
        cdef _ndarray_base array
        layouts = []
        for a in ndarray_list:
            if isinstance(a, _ndarray_base):
                array = a
                layouts.append((array.ndim, array._c_contiguous,
                                array._index_32_bits))
        key = tuple(layouts)

        if key in self._cuda_params_memo:
            return self._cuda_params_memo[key]

        cuda_params = []
        indexers = []

        for i in range(len(self._params)):
            a = self._params[i]
            if isinstance(a, _TraceArray):
                array = ndarray_list[i]
                ndim = array.ndim
                c_contiguous = 'true' if array._c_contiguous else 'false'
                index_32_bits = 'true' if array._index_32_bits else 'false'
                cuda_params.append(a.format(
                    'CArray<${type}, ${ndim}, ${cont}, ${ind32}> ${var}',
                    ndim=ndim, cont=c_contiguous, ind32=index_32_bits))
                indexers.append(
                    a.format('CIndexer<${ndim}> ${indexer}', ndim=ndim))
            elif isinstance(a, _TraceScalar):
                if a.const_value is None:
                    cuda_params.append(a.format('${type} ${var}'))
            else:
                raise TypeError('Unknown type {}.'.format(type(a)))

        ret = cuda_params + indexers + self._block_strides
        ret = ', '.join(ret)
        self._cuda_params_memo[key] = ret
        return ret

    def _get_typedefs(self, tuple args):
        index_type = 'int'
        for array in args:
            if isinstance(array, _cupy.ndarray) and array.size > 0x7fffffff:
                index_type = 'long long'
        return f'typedef {index_type} IndexT;\n'

    def execute(self, tuple args, list shapes):
        cdef _ndarray_base source
        cdef Py_ssize_t axis
        multiprocessors, cooperative_launch = _get_device_limits()
        if (self._mapped_reduction is not None
                and _accelerator.ACCELERATOR_CUB
                in _accelerator._reduction_accelerators):
            reducer, input_index, axis = self._mapped_reduction
            source = args[input_index]
            if source._shape[axis] >= _CUB_REDUCE_SIZE_THRESHOLD:
                if source.ndim == 1:
                    # Inline the map once the full reduction needs staging.
                    if (source._c_contiguous
                            and source.size > _default_block_size
                            * multiprocessors):
                        return reducer(source, axis=axis)
                elif ((axis == 1 and source._c_contiguous)
                      or (axis == 0 and source._f_contiguous)
                      or not (source._c_contiguous or source._f_contiguous)):
                    # ReductionKernel uses its stride-aware kernel for views
                    # that are ineligible for CUB's block reducer.
                    return reducer(source, axis=axis)
        ndarray_list = self._get_ndarray_list(args, shapes)
        ret = self._get_return_value(ndarray_list)
        block_strides, block_size, shared_mem = (
            self._get_kernel_size(ndarray_list))
        if self._should_split_reductions(
                ndarray_list, block_strides, block_size,
                multiprocessors, cooperative_launch):
            self._execute_stages(args, ndarray_list, block_strides)
            return ret
        self._reduce_dims(ndarray_list)
        inout_args = self._get_inout_args(args, ndarray_list)
        cuda_params = self._get_cuda_params(ndarray_list)
        typedef = self._get_typedefs(args)
        kern = _cuda_compile(
            typedef + self._submodule_code,
            self._name, cuda_params, self._cuda_body, self._use_grid_sync)

        block_strides, block_size, shared_mem = (
            self._get_kernel_size(ndarray_list))

        # TODO(asi1024): Optimize kernel size parameter.
        if not runtime._is_hip_environment:
            kern_size = (
                driver.occupancyMaxActiveBlocksPerMultiprocessor(
                    kern.ptr, block_size, shared_mem)
                * block_size * multiprocessors)
        else:
            # HIP's occupancy query can be unreliable. Use the actual device
            # width instead of assuming a fixed number of blocks.
            kern_size = block_size * multiprocessors

        # Occupancy is a residency limit, not a reason to launch empty work
        # across the whole device for a small input.
        max_size = 0
        for array in ndarray_list:
            if isinstance(array, _ndarray_base):
                max_size = max(max_size, array.size)
        work_blocks = max(1, (max_size + block_size - 1) // block_size)
        kern_size = min(kern_size, work_blocks * block_size)

        kargs = inout_args + block_strides
        kern.linear_launch(
            kern_size, kargs, shared_mem, block_size,
            enable_cooperative_groups=self._use_grid_sync)
        return ret
