import string
import warnings

import numpy

import cupy
from cupy import _util

cimport cython  # NOQA

from libcpp cimport vector
from cupy.xpu cimport device
from cupy.xpu cimport memory
from cupy.xpu cimport function
from cupy.xpu cimport stream as stream_module
from cupy._core cimport _carray
from cupy._core cimport _scalar
from cupy._core._dtype cimport (
    get_dtype, get_dsdtype_name, resolve_dsdtype, _raise_if_invalid_cast)
from cupy._core._memory_range cimport may_share_bounds
from cupy._core._scalar import get_typename as _get_typename
from cupy._core cimport core
from cupy._core._routines_creation cimport _convert_from_cupy_like
from cupy._core._routines_creation cimport _ndarray_init
from cupy._core cimport _routines_creation as _creation
from cupy._core.core cimport _ndarray_base
from cupy._core cimport internal
from cupy.backends.backend.api cimport runtime
from cupy.backends.ascend.api.acl_utils cimport launch_general_func
from cupy.backends.ascend.api.acl_utils cimport (
    dsfloat_bool_out_op, dsfloat_ops_available, dsfloat_route_opname,
    has_dsfloat_io)
from cupy._core._ascend import cpu_fallback as _cpu_f64
# ASCEND: unsigned int and narrow int, bool cast
_UINT_PROMOTE_CHARS = frozenset('BHILQbh?')
_UINT_PROMOTE_EXEMPT = frozenset({
    'ascend_copy', 'ascend_cast', 'cupy_copy', 'cupy_cast',
    'ascend_astype', 'cupy_astype'
})
cdef inline size_t _get_stream(stream) except *:
    if stream is None:
        return stream_module.get_current_stream_ptr()
    else:
        return stream.ptr


cdef inline bint _contains_zero(const shape_t& v) except? -1:
    for i in range(v.size()):
        if v[i] == 0:
            return True
    return False

@_util.memoize(for_each_device=True)
def _get_warpsize():
    device_id = runtime.getDevice()
    # TODO: ASCEND not compatible,  return 32 typical for NV gpu
    #return runtime.getDeviceProperties(device_id)['warpSize']
    return 32

# ROCm 7+ requires a 64-bit mask type for __shfl_*_sync / __any_sync.
# Not applicable on Ascend (no warp shuffles): keep the CUDA-style 32-bit
# full-lane mask, required by the shared `_routines_*` modules which cimport
# `_full_mask_hex`.
_is_hip_7_plus = False


@_util.memoize(for_each_device=True)
def _full_mask():
    return 0xffffffff


cpdef str _full_mask_hex():
    return hex(_full_mask())


@cython.profile(False)
cpdef inline _check_peer_access(_ndarray_base arr, int device_id):
    if arr.data.device_id == device_id:
        return

    msg = (
        f'The device where the array resides ({arr.data.device_id}) is '
        f'different from the current device ({device_id}).'
    )

    cdef bint peer_access = device._enable_peer_access(
        device_id, arr.data.device_id)
    if not peer_access:
        raise ValueError(
            f'{msg} Peer access is unavailable between these devices.')
    warnings.warn(
        f'{msg} Peer access has been activated automatically.',
        _util.PerformanceWarning)


cdef inline _preprocess_arg(int dev_id, arg):
    s = _convert_from_cupy_like(arg, error=False)
    if s is not None:
        _check_peer_access(<_ndarray_base>s, dev_id)
    elif hasattr(arg, '__cupy_get_ndarray__'):
        s = arg.__cupy_get_ndarray__()
        _check_peer_access(<_ndarray_base>s, dev_id)
    else:  # scalars or invalid args
        s = _scalar.CScalar(arg)

    return s


cdef list _preprocess_args(int dev_id, args):
    """Preprocesses arguments for kernel invocation

    - Checks device compatibility for ndarrays
    - Wraps Python/NumPy scalars into CScalars for easier processing.
    """
    cdef list ret = []
    for arg in args:
        p_arg = _preprocess_arg(dev_id, arg)
        ret.append(p_arg)
    return ret


cdef list _preprocess_optional_args(int dev_id, args):
    """Preprocesses arguments for kernel invocation

    - Checks device compatibility for ndarrays
    - Converts Python/NumPy scalars:
      - If use_c_scalar is True, into CScalars.
      - If use_c_scalar is False, into NumPy scalars.
    """
    cdef list ret = []
    for arg in args:
        if arg is None:
            ret.append(None)
        else:
            ret.append(_preprocess_arg(dev_id, arg))
    return ret

cdef class _ArgInfo:
    # Holds metadata of an argument.
    # This class is immutable and used as a part of hash keys.

    def __init__(self, *args):
        arg_kind, typ, dtype, ndim, c_contiguous, index_32_bits = args
        self._init(arg_kind, typ, dtype, ndim, c_contiguous, index_32_bits)

    cdef _ArgInfo _init(
            self,
            _ArgKind arg_kind,
            type typ,
            object dtype,
            int ndim,
            bint c_contiguous,
            bint index_32_bits):
        self.arg_kind = arg_kind
        self.type = typ
        self.dtype = dtype
        self.ndim = ndim
        self.c_contiguous = c_contiguous
        self.index_32_bits = index_32_bits

    @staticmethod
    cdef _ArgInfo from_arg(object arg):
        typ = type(arg)
        if issubclass(typ, _ndarray_base):
            return _ArgInfo.from_ndarray(arg)
        if typ is _scalar.CScalar:
            return _ArgInfo.from_scalar(arg)
        if typ is _carray.Indexer:
            return _ArgInfo.from_indexer(arg)
        if typ is memory.MemoryPointer:
            return _ArgInfo.from_memptr(arg)
        IF CUPY_CANN_VERSION <= 0:
            if typ is texture.TextureObject:
                return _ArgInfo.from_texture(arg)
        assert False, typ

    @staticmethod
    cdef _ArgInfo from_ndarray(_ndarray_base arg):
        cdef _ArgInfo ret = _ArgInfo.__new__(_ArgInfo)
        ret._init(
            ARG_KIND_NDARRAY,
            type(arg),
            arg.dtype,
            arg._shape.size(),
            arg._c_contiguous,
            arg._index_32_bits)
        return ret

    @staticmethod
    cdef _ArgInfo from_scalar(_scalar.CScalar arg):
        cdef _ArgInfo ret = _ArgInfo.__new__(_ArgInfo)
        dtype = arg.descr
        ret._init(ARG_KIND_SCALAR, _scalar.CScalar, dtype, 0, True, True)
        return ret

    @staticmethod
    cdef _ArgInfo from_indexer(_carray.Indexer arg):
        cdef _ArgInfo ret = _ArgInfo.__new__(_ArgInfo)
        ret._init(
            ARG_KIND_INDEXER, _carray.Indexer, None, arg.ndim, True,
            arg._index_32_bits)
        return ret

    @staticmethod
    cdef _ArgInfo from_memptr(memory.MemoryPointer arg):
        cdef _ArgInfo ret = _ArgInfo.__new__(_ArgInfo)
        ret._init(
            ARG_KIND_POINTER, memory.MemoryPointer, None, 0, True, True)
        return ret

    IF CUPY_CANN_VERSION <= 0:
        @staticmethod
        cdef _ArgInfo from_texture(texture.TextureObject arg):
            cdef _ArgInfo ret = _ArgInfo.__new__(_ArgInfo)
            ret._init(
                ARG_KIND_TEXTURE, texture.TextureObject, None, 0, True, True)
            return ret

    def __hash__(self):
        return hash((self.arg_kind, self.type, self.dtype, self.ndim,
                     self.c_contiguous, self.index_32_bits))

    def __eq__(self, other):
        cdef _ArgInfo oth
        if not isinstance(other, _ArgInfo):
            return False
        oth = other
        return (
            self.arg_kind == oth.arg_kind
            and self.type is oth.type
            and self.dtype == oth.dtype
            and self.ndim == oth.ndim
            and self.c_contiguous == oth.c_contiguous
            and self.index_32_bits == oth.index_32_bits)

    def __repr__(self):
        return '<_ArgInfo({})>'.format(
            ' '.join([
                'arg_kind={!r}'.format(self.arg_kind),
                'type={!r}'.format(self.type),
                'dtype={!r}'.format(self.dtype),
                'ndim={!r}'.format(self.ndim),
                'c_contiguous={!r}'.format(self.c_contiguous),
                'index_32_bits={!r}'.format(self.index_32_bits),
            ]))

    cdef _ArgInfo as_ndarray_with_ndim(self, int ndim):
        # Returns an ndarray _ArgInfo with altered ndim.
        # If ndim is the same, self is returned untouched.
        assert self.arg_kind == ARG_KIND_NDARRAY
        if self.ndim == ndim:
            return self
        return _ArgInfo(
            ARG_KIND_NDARRAY, self.dtype, self.dtype, ndim, False, False)

    cdef bint is_ndarray(self) noexcept:
        return self.arg_kind == ARG_KIND_NDARRAY

    cdef bint is_scalar(self) noexcept:
        return self.arg_kind == ARG_KIND_SCALAR

    cdef str get_c_type(self, type_decls=None):
        # Returns the C type representation.
        if self.arg_kind == ARG_KIND_NDARRAY:
            name = _get_typename(self.dtype, type_decls)
            name = 'CArray<%s, %d, %d, %d>' % (
                name, self.ndim,
                self.c_contiguous, self.index_32_bits)
            return name
        if self.arg_kind == ARG_KIND_SCALAR:
            return _get_typename(self.dtype, type_decls)
        if self.arg_kind == ARG_KIND_INDEXER:
            return 'CIndexer<%d, %d>' % (self.ndim, self.index_32_bits)
        IF CUPY_CANN_VERSION <= 0:
            if self.arg_kind == ARG_KIND_TEXTURE:
                return 'cudaTextureObject_t'
        assert False

    cdef str get_param_c_type(self, ParameterInfo p, type_decls=None):
        # Returns the C type representation in the global function's
        # parameter list.
        cdef str ctyp = self.get_c_type(type_decls)
        if p.is_const:
            return 'const ' + ctyp
        return ctyp

    cdef str get_c_var_name(self, ParameterInfo p):
        if self.arg_kind in (ARG_KIND_NDARRAY, ARG_KIND_POINTER) and not p.raw:
            return '_raw_' + p.name
        return p.name


cdef tuple _get_arginfos(list args):
    return tuple([_ArgInfo.from_arg(a) for a in args])


cdef str _get_kernel_params(tuple params, tuple arginfos, type_decls=None):
    cdef ParameterInfo p
    cdef _ArgInfo arginfo
    cdef lst = []
    assert len(params) == len(arginfos)

    for i in range(len(params)):
        p = params[i]
        arginfo = arginfos[i]
        arg = arginfo.get_param_c_type(p, type_decls)
        lst.append('{} {}'.format(arg, arginfo.get_c_var_name(p)))

    return ', '.join(lst)


cdef shape_t _reduce_dims(list args, tuple params,
                          const shape_t& shape) except *:
    """ Remove contiguous stride to optimize CUDA kernel."""
    cdef _ndarray_base arr

    if shape.size() <= 1 or len(args) == 0:
        return shape

    if len(args) == 1:  # fast path for reduction
        a = args[0]
        if (<ParameterInfo>params[0]).raw or not isinstance(a, _ndarray_base):
            return shape
        arr = a
        arr = arr.reduced_view()
        if arr is a:
            return shape
        else:
            args[0] = arr
            return arr._shape
    return _reduced_view_core(args, params, shape)


cdef shape_t _reduced_view_core(
        list args, tuple params, const shape_t& shape) except *:
    cdef int i, ax, last_ax, ndim
    cdef Py_ssize_t total_size
    cdef shape_t vecshape, newshape, newstrides
    cdef vector.vector[int] array_indexes, axes
    cdef vector.vector[int] strides_indexes
    cdef ParameterInfo p
    cdef _ndarray_base arr

    ndim = shape.size()
    array_indexes.reserve(len(args))
    strides_indexes.reserve(len(args))
    for i in range(len(args)):
        p = params[i]
        if p.raw:
            continue
        a = args[i]
        if isinstance(a, _ndarray_base):
            array_indexes.push_back(i)
            arr = a
            if not arr._c_contiguous:
                if ndim == 2:  # short cut
                    return shape
                strides_indexes.push_back(i)

    if array_indexes.size() == 0:
        return shape

    if strides_indexes.size() == 0:
        # The input arrays are all c_contiguous
        i = array_indexes[0]
        arr = args[i]
        total_size = arr.size
        newshape.assign(<Py_ssize_t>1, total_size)
        newstrides.resize(1)
        for i in array_indexes:
            arr = args[i]
            newstrides[0] = arr.dtype.itemsize
            # TODO(niboshi): Confirm update_x_contiguity flags
            args[i] = arr._view(
                type(arr), newshape, newstrides, False, True, arr)
        return newshape

    axes.reserve(ndim)
    vecshape.reserve(ndim)
    for ax in range(ndim):
        vecshape.push_back(shape[ax])
    last_ax = -1
    for ax in range(ndim):
        if vecshape[ax] == 1:
            continue
        if last_ax < 0:
            last_ax = ax
            continue
        for i in strides_indexes:
            arr = args[i]
            if arr._strides[ax] * vecshape[ax] != arr._strides[last_ax]:
                axes.push_back(last_ax)
                break
        else:
            vecshape[ax] *= vecshape[last_ax]
        last_ax = ax
    if last_ax >= 0:
        axes.push_back(last_ax)
    if <int>axes.size() == ndim:
        return shape

    newshape.reserve(axes.size())
    newstrides.reserve(axes.size())
    for ax in axes:
        newshape.push_back(vecshape[ax])
    for i in array_indexes:
        arr = args[i]
        newstrides.clear()
        for ax in axes:
            newstrides.push_back(arr._strides[ax])
        # TODO(niboshi): Confirm update_x_contiguity flags
        args[i] = arr._view(type(arr), newshape, newstrides, False, True, arr)
    return newshape


cdef class ParameterInfo:

    def __init__(self, str param, bint is_const):
        # Upstream 14.3 introduced core-dimension annotations in the param
        # signature (e.g. ``T(n, m) x``).  The Ascend ElementwiseKernel has no
        # core-dim support (see the merge notes), so the annotation is dropped
        # and the parameter degrades to the plain type.
        if '(' in param:
            # `raw T(n, m) x` -> `raw T x`
            param = (param.split('(')[0].rstrip() + ' '
                     + param[param.rindex(')') + 1:].strip())
        self.name = None
        self.dtype = None
        self.ctype = None
        self.raw = False
        self.is_const = is_const
        s = tuple([i for i in param.split() if len(i) != 0])
        if len(s) < 2:
            raise Exception('Syntax error: %s' % param)

        t, self.name = s[-2:]
        if t == 'CIndexer':
            pass
        elif len(t) == 1:
            self.ctype = t
        else:
            dtype = get_dtype(t)
            self.dtype = dtype
            self.ctype = _get_typename(self.dtype)

        for i in s[:-2]:
            if i == 'raw':
                self.raw = True
            elif i == '_non_const':
                self.is_const = False
            else:
                raise Exception('Unknown keyword "%s"' % i)

    def __hash__(self):
        return hash((
            self.name, self.dtype, self.ctype, self.raw, self.is_const))

    def __eq__(self, other):
        cdef ParameterInfo oth
        if not isinstance(other, ParameterInfo):
            return False
        oth = other
        return (
            self.name == oth.name
            and self.dtype == oth.dtype
            and self.ctype == oth.ctype
            and self.raw == oth.raw
            and self.is_const == oth.is_const)

    def __repr__(self):
        return '<ParameterInfo({})>'.format(
            ' '.join([
                'name={!r}'.format(self.name),
                'dtype={!r}'.format(self.dtype),
                'ctype={!r}'.format(self.ctype),
                'raw={!r}'.format(self.raw),
                'is_const={!r}'.format(self.is_const),
            ]))


def _tokenize_params(s):
    # Tokenizes a params string, taking into account that "," is used to
    # separate different params but also to separate different dimensions in
    # the signature for params with core_ndim > 0 (e.g. T(n, m)).
    if not s.strip():
        return []
    depth = 0
    chunks = []
    chunk = ''
    for c in s:
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif depth == 0 and c == ',':
            chunks.append(chunk)
            chunk = ''
            continue
        if depth < 0:
            raise ValueError
        chunk += c
    if depth != 0:
        raise ValueError
    chunks.append(chunk)
    return chunks


@_util.memoize()
def _get_param_info(str s, is_const):
    if len(s) == 0:
        return ()
    return tuple([ParameterInfo(i, is_const) for i in _tokenize_params(s)])


@_util.memoize()
def _decide_params_type(in_params, out_params, in_args_dtype, out_args_dtype):
    return _decide_params_type_core(in_params, out_params, in_args_dtype,
                                    out_args_dtype)


cdef class _TypeMap:

    def __init__(self, pairs):
        self._pairs = pairs

    def __hash__(self):
        return hash(self._pairs)

    def __eq__(self, other):
        if not isinstance(other, _TypeMap):
            return False
        return self._pairs == (<_TypeMap>other)._pairs

    def __str__(self):
        return '<_TypeMap {}>'.format(self._pairs)

    cdef str get_typedef_code(self, type_decls=None):
        # Returns a code fragment of typedef statements used as preamble.
        return ''.join([
            'typedef %s %s;\n' % (_get_typename(ctype2, type_decls), ctype1)
            for ctype1, ctype2 in self._pairs])


cdef tuple _decide_params_type_core(
        tuple in_params, tuple out_params, tuple in_args_dtype,
        tuple out_args_dtype):
    type_dict = {}
    if out_args_dtype:
        assert len(out_params) == len(out_args_dtype)
        for p, a in zip(out_params, out_args_dtype):
            if a is None:
                raise TypeError('Output arguments must be cupy.ndarray')
            if p.dtype is not None:
                if get_dtype(a) != get_dtype(p.dtype):
                    raise TypeError(
                        'Type is mismatched. %s %s %s' % (p.name, a, p.dtype))
            elif p.ctype in type_dict:
                t = type_dict[p.ctype]
                if get_dtype(t) != get_dtype(a):
                    raise TypeError(
                        'Type is mismatched. %s %s %s %s' % (
                            p.name, a, t, p.ctype))
            else:
                type_dict[p.ctype] = a

    assert len(in_params) == len(in_args_dtype)
    unknown_ctype = []  # TODO(leofang): remove this as it's unused?
    for p, a in zip(in_params, in_args_dtype):
        if a is None:
            if p.dtype is None:
                unknown_ctype.append(p.ctype)
        else:
            if p.dtype is not None:
                if numpy.dtype(a) != numpy.dtype(p.dtype):
                    raise TypeError(
                        'Type is mismatched. %s %s %s' % (p.name, a, p.dtype))
            elif p.ctype in type_dict:
                t = type_dict[p.ctype]
                if numpy.dtype(t) != numpy.dtype(a):
                    raise TypeError(
                        'Type is mismatched. %s %s %s %s' % (
                            p.name, a, t, p.ctype))
            else:
                type_dict[p.ctype] = a

    in_types = tuple([type_dict[p.ctype] if p.dtype is None else p.dtype
                      for p in in_params])
    out_types = tuple([type_dict[p.ctype] if p.dtype is None else p.dtype
                       for p in out_params])
    type_map = _TypeMap(tuple(sorted(type_dict.items())))
    return in_types, out_types, type_map


cdef list _broadcast(list args, tuple params, bint use_size, shape_t& shape):
    # `shape` is an output argument
    cdef Py_ssize_t i
    cdef ParameterInfo p
    cdef bint any_nonraw_array = False

    # Collect non-raw arrays
    value = []
    for i, a in enumerate(args):
        p = params[i]
        if not p.raw and isinstance(a, _ndarray_base):
            # Non-raw array
            any_nonraw_array = True
            value.append(a)
        else:
            value.append(None)

    if use_size:
        if any_nonraw_array:
            raise ValueError('Specified \'size\' can be used only '
                             'if all of the ndarray are \'raw\'.')
    else:
        if not any_nonraw_array:
            raise ValueError('Loop size is undecided.')

    # Perform broadcast.
    # Note that arrays in `value` are replaced with broadcasted ones.
    internal._broadcast_core(value, shape)

    # Restore raw arrays and scalars from the original list.
    for i, a in enumerate(value):
        if a is None:
            value[i] = args[i]
    return value


cdef _numpy_can_cast = numpy.can_cast
cdef _numpy_result_type = numpy.result_type

cdef list _get_out_args_from_optionals(
    subtype, list out_args, tuple out_types, const shape_t& out_shape, casting,
    obj
):
    cdef _ndarray_base arr

    while len(out_args) < len(out_types):
        out_args.append(None)

    for i, a in enumerate(out_args):
        if a is None:
            out_args[i] = _ndarray_init(
                subtype, out_shape, out_types[i], obj)
            continue

        if not isinstance(a, _ndarray_base):
            raise TypeError(
                'Output arguments type must be cupy.ndarray')
        arr = a
        if not internal.vector_equal(arr._shape, out_shape):
            raise ValueError('Out shape is mismatched')
        out_type = get_dtype(out_types[i])

        _raise_if_invalid_cast(out_type, arr.dtype, casting, "output operand")
    return out_args


cdef _copy_in_args_if_needed(list in_args, list out_args):
    # `in_args` is an input and output argument
    cdef _ndarray_base inp, out
    for i in range(len(in_args)):
        a = in_args[i]
        if isinstance(a, _ndarray_base):
            inp = a
            for out in out_args:
                if inp is not out and may_share_bounds(inp, out):
                    in_args[i] = inp.copy()
                    break


cdef list _get_out_args_with_params(
        list out_args, tuple out_types, const shape_t& out_shape,
        tuple out_params, bint is_size_specified):
    cdef ParameterInfo p
    cdef _ndarray_base arr
    if not out_args:
        for p in out_params:
            if p.raw and not is_size_specified:
                raise ValueError('Output array size is Undecided')
        return [_ndarray_init(
            cupy.ndarray, out_shape, t, None) for t in out_types]

    for i, p in enumerate(out_params):
        a = out_args[i]
        if not isinstance(a, _ndarray_base):
            raise TypeError(
                'Output arguments type must be cupy.ndarray')
        arr = a
        if not p.raw and not internal.vector_equal(arr._shape, out_shape):
            raise ValueError('Out shape is mismatched')
    return out_args



cdef inline int _get_kind_score(kind) except -1:
    if issubclass(kind, numpy.bool_):
        return 0
    if issubclass(kind, (numpy.integer, int)):
        return 1
    if issubclass(kind, (numpy.inexact, float, complex)):
        return 2
    # unknown type, assume higher score
    return 3


cdef inline bint _check_should_use_weak_scalar(
    tuple in_types, tuple weaks
) except? -1:
    """The promotion strategy of finding the first matching loop is not
    equipped to deal with correct promotion when mixing weak scalars and
    arrays/strong types.
    To fix this we (also NumPy when it uses this strategy) check if the scalars
    have a higher kind and do not use them if they do.

    This prevents e.g. `uint8(1) + 0.` from picking a float64 loop.
    """
    cdef int kind, max_array_kind, max_scalar_kind
    cdef bint all_scalars_or_arrays

    if weaks is None:
        # equivalent to (False,)*len(in_types)
        return False

    max_array_kind = -1
    max_scalar_kind = -1
    for in_t, w_t in zip(in_types, weaks):
        if w_t:
            kind = _get_kind_score(w_t)
            max_scalar_kind = max(max_scalar_kind, kind)
        else:
            kind = _get_kind_score(in_t.type)  # kind score uses scalar type
            max_array_kind = max(max_array_kind, kind)

    all_scalars_or_arrays = max_scalar_kind == -1 or max_array_kind == -1

    return not all_scalars_or_arrays and max_array_kind >= max_scalar_kind


cdef class ufunc:
    """Universal function (simplifed for ascend), 
    remove: cutensor, fusion, reduce func, modified function.Function(kernel)
    Attributes:
        ~ufunc.name (str): The name of the universal function.
        ~ufunc.nin (int): Number of input arguments.
        ~ufunc.nout (int): Number of output arguments.
        ~ufunc.nargs (int): Number of all arguments.
    """
    cdef:
        readonly Py_ssize_t nin
        readonly Py_ssize_t nout
        readonly Py_ssize_t nargs
        readonly object name # such as "cupy_add"
        readonly _Ops _ops  # normal routines
        # routines based on explicitly given output dtype
        readonly _Ops _out_ops # CIndexer
        readonly object _preamble # string, prefix for kernel source
        readonly object _loop_prep # string, code insert at the beginning of loop
        readonly object _default_casting # default to 'same_kind'
        readonly object _cutensor_op # cutensor only, ignore
        readonly int _cutensor_alpha
        readonly int _cutensor_gamma
        readonly str _scatter_op # inplace op
        readonly tuple _params # in + out + other
        readonly tuple _params_with_where # mask condition, op element only if True
        readonly dict _routine_cache # what is the difference between _kernel_memo
        readonly dict _kernel_memo # cache dict of key->kernel
        readonly object _doc
        public object __doc__
        readonly object __name__

    def __init__(
            self, name, nin, nout, _Ops ops, preamble='', loop_prep='', doc='',
            default_casting=None, *, _Ops out_ops=None, cutensor_op=None,
            scatter_op=None):
        self.name = name
        self.__name__ = name
        self.nin = nin
        self.nout = nout
        self.nargs = nin + nout
        self._ops = ops
        self._out_ops = out_ops
        self._preamble = preamble
        self._loop_prep = loop_prep
        self._doc = doc
        self.__doc__ = doc
        if default_casting is None:
            self._default_casting = 'same_kind'
        else:
            self._default_casting = default_casting
        self._scatter_op = scatter_op

        _in_params = tuple(
            ParameterInfo('T in%d' % i, True)
            for i in range(nin))
        _out_params = tuple(
            ParameterInfo('T out%d' % i, False)
            for i in range(nout))
        _other_params = (
            ParameterInfo('CIndexer _ind', False),)
        self._params = _in_params + _out_params + _other_params
        self._params_with_where = (
            _in_params + (ParameterInfo('T _where', False),)
            + _out_params + _other_params)
        self._routine_cache = {}
        self._kernel_memo = {}

    def __repr__(self):
        return '<ufunc \'%s\'>' % self.name

    @property
    def types(self):
        """A list of type signatures.

        Each type signature is represented by type character codes of inputs
        and outputs separated by '->'.

        """
        types = []
        for op in self._ops.ops:
            in_str = ''.join([<str>get_dtype(t).char for t in op.in_types])
            out_str = ''.join([<str>get_dtype(t).char for t in op.out_types])
            types.append('%s->%s' % (in_str, out_str))
        return types

    def __call__(self, *args, **kwargs):
        """Applies the universal function to arguments elementwise.

        Args:
            args: Input arguments. Each of them can be a :class:`cupy.ndarray`
                object or a scalar. The output arguments can be omitted or be
                specified by the ``out`` argument.
            out (cupy.ndarray): Output array. It outputs to new arrays
                default.
            dtype: Data type specifier.

        Returns:
            Output array or a tuple of output arrays.

        """

        cdef list broad_values
        cdef tuple core_in_dtypes, core_out_dtypes
        cdef shape_t shape
        cdef str _dsroute
        cdef str _dsdtype_name
        cdef object _dsdtype_obj
        cdef object _dsout
        cdef object _dsarg

        out = kwargs.pop('out', None)
        where = kwargs.pop('_where', None)
        cdef bint has_where = where is not None
        dtype = kwargs.pop('dtype', None)
        # Note default behavior of casting is 'same_kind' on numpy>=1.10
        casting = kwargs.pop('casting', self._default_casting)
        if dtype is not None:
            dtype = get_dtype(dtype)
        if kwargs:
            raise TypeError('Wrong arguments %s' % kwargs)

        n_args = len(args)
        if not (self.nin <= n_args <= self.nargs):
            # TODO(kataoka): Fix error message for nout >= 2 (e.g. divmod)
            raise TypeError(
                'Wrong number of arguments for {!r}. '
                'It must be either {} or {} (with outputs), '
                'but given {}.'.format(
                    self.name, self.nin, self.nargs, n_args))

        # parse inputs (positional) and outputs (positional or keyword)
        in_args = args[:self.nin]
        out_args = args[self.nin:]

        if out is not None:
            if out_args:
                raise ValueError('Cannot specify \'out\' as both '
                                 'a positional and keyword argument')
            if isinstance(out, tuple):
                if len(out) != self.nout:
                    raise ValueError(
                        "The 'out' tuple must have exactly one entry per "
                        "ufunc output")
                out_args = out
            else:
                if 1 != self.nout:
                    raise ValueError("'out' must be a tuple of arrays")
                out_args = out,

        dev_id = device.get_device_id()
        in_args = _preprocess_args(dev_id, in_args)
        out_args = _preprocess_optional_args(dev_id, out_args)
        given_out_args = [o for o in out_args if o is not None]

        # TODO(kataoka): Typecheck `in_args` w.r.t. `casting` (before
        # broadcast).
        if has_where:
            where_args = _preprocess_args(dev_id, (where,))
            x = where_args[0]
            if isinstance(x, _ndarray_base):
                # NumPy seems using casting=safe here
                if x.dtype != bool:
                    raise TypeError(
                        f'Cannot cast array data from {x.dtype!r} to '
                        f'{get_dtype(bool)!r} according to the rule \'safe\'')
            else:
                # NumPy does not seem raising TypeError, so just `bool()`.
                # CuPy does not have to support `where=object()` etc. and
                # `_preprocess_args` rejects it anyway.
                where_args[0] = _scalar.CScalar(bool(x.value))
        else:
            where_args = []

        # ASCEND: all-scalar math ufunc such as `cupy.add(2, 3)` has no
        # ndarray operand -- aclnn cannot serve a pure-scalar call (the
        # narrow channel rejects two scalars + out; the general channel has
        # no tensor to attach them to). Compute on the host with the numpy
        # counterpart instead and wrap the result as a 0-d array -- the CUDA
        # path allocates a 0-d out and runs a kernel with scalar params, so
        # the return type is a 0-d cupy.ndarray either way. Python scalars
        # are passed to numpy as python scalars again so NEP50 weak promotion
        # picks the same dtype the CUDA loop selection would.
        if (in_args and not has_where and self.nout == 1
                and not any(isinstance(x, _ndarray_base) for x in in_args)
                and not given_out_args):
            fname = self.name[len('cupy_'):] if self.name.startswith(
                'cupy_') else self.name
            numpy_ufunc = getattr(numpy, fname, None)
            if not callable(numpy_ufunc):
                raise NotImplementedError(
                    f'{self.name}: all-scalar ufunc call has no host '
                    f'fallback (numpy.{fname} not found)')
            np_args = []
            for x in in_args:
                weak_t = x.weak_t if isinstance(x, _scalar.CScalar) else False
                if weak_t:
                    # weak scalar (originally a python int/float/complex):
                    # restore the python scalar so numpy applies its weak
                    # promotion rules instead of treating np.int64 as strong
                    np_args.append(weak_t(x.value))
                elif isinstance(x, _scalar.CScalar):
                    np_args.append(x.to_numpy_scalar())
                else:
                    np_args.append(x)
            np_kwargs = {} # not all numpy ufunc support `casting`
            if dtype is not None:
                np_kwargs['dtype'] = dtype
            import inspect
            try:
                sig = inspect.signature(numpy_ufunc)
                if 'casting' in sig.parameters:
                    np_kwargs['casting'] = casting
            except (ValueError, TypeError):
                pass
            result = numpy_ufunc(*np_args, **np_kwargs)
            if given_out_args:
                given_out_args[0][...] = result
                return given_out_args[0]
            return cupy.asarray(result)

        # _copy_in_args_if_needed updates in_args
        _copy_in_args_if_needed(in_args, given_out_args)
        _copy_in_args_if_needed(where_args, given_out_args)
        broad_values = in_args + where_args + given_out_args
        # _broadcast updates output shape
        internal._broadcast_core(broad_values, shape)

        # dsfloat dtypes have no single-letter loop and must be routed before
        # ufunc loop resolution.  Until the custom op so is loaded this fails
        # loudly instead of silently demoting to float32.
        if has_dsfloat_io(in_args, given_out_args):
            _dsroute = dsfloat_route_opname(self.name, in_args, given_out_args)
            if _dsroute is None:
                raise NotImplementedError(
                    f'{self.name}: no dsfloat64/dscomplex128 route registered')
            if not dsfloat_ops_available():
                raise NotImplementedError(
                    f'{_dsroute}: custom dsfloat64 ops so is not loaded; set '
                    'CUPY_ASCEND_DSFLOAT64_OPS=1 and '
                    'CUPY_ASCEND_DSFLOAT64_OPS_SO to enable')
            if self.nout != 1:
                raise NotImplementedError(
                    f'{self.name}: multi-output dsfloat ufuncs are not routed yet')
            _dsdtype_name = None
            for _dsarg in list(in_args) + list(given_out_args):
                if isinstance(_dsarg, cupy.ndarray):
                    _dsdtype_name = get_dsdtype_name(_dsarg.dtype)
                    if _dsdtype_name is not None:
                        break
            _dsdtype_obj = resolve_dsdtype(_dsdtype_name)
            if _dsdtype_obj is None:
                raise NotImplementedError(
                    f'{self.name}: cannot resolve dsfloat output dtype')
            runtime._ensure_context()
            if dsfloat_bool_out_op(_dsroute):
                # Bool ufuncs write one uint8 per logical element into the
                # first N bytes of the ACL_FLOAT AoS scratch buffer.  Run into
                # a dsfloat64 temporary, then cast those mask bytes to bool.
                _ds_scratch = cupy.empty(tuple(shape), dtype=_dsdtype_obj)
                launch_general_func(
                    _dsroute, list(in_args), [_ds_scratch], [], {},
                    _get_stream(None))
                _mask = _ds_scratch.reshape(-1).view(numpy.uint8)[:_ds_scratch.size]
                _boolview = _mask.reshape(tuple(shape)).view(cupy.bool_)
                if given_out_args:
                    cupy.copyto(given_out_args[0], _boolview)
                    return given_out_args[0]
                return _boolview
            if given_out_args:
                _dsout = given_out_args[0]
            else:
                _dsout = cupy.empty(tuple(shape), dtype=_dsdtype_obj)
            launch_general_func(
                _dsroute, list(in_args), [_dsout], [], {},
                _get_stream(None))
            return _dsout

        op = self._ops.guess_routine(
            self.name, self._routine_cache, in_args, dtype,
            self._out_ops)

        # Determine a template object from which we initialize the output when
        # inputs have subclass instances
        def issubclass1(cls, classinfo):
            return issubclass(cls, classinfo) and cls is not classinfo
        subtype = cupy.ndarray
        template = None
        for in_arg in in_args:
            in_arg_type = type(in_arg)
            if issubclass1(in_arg_type, cupy.ndarray):
                subtype = in_arg_type
                template = in_arg
                break

        core_in_dtypes, core_out_dtypes = op.resolve_dtypes(in_args, out_args)

        out_args = _get_out_args_from_optionals(
            subtype, out_args, core_out_dtypes, shape, casting, template)
        # inout_args may have included given outputs for broadcasting, replace:
        broad_values[len(in_args) + has_where:] = out_args

        if self.nout == 1:
            ret = out_args[0]
        else:
            ret = tuple(out_args)

        if _contains_zero(shape):
            return ret

        # ASCEND NOTE: code below has been significantly modified for ASCEND
        inout_args = []
        for i, t in enumerate(core_in_dtypes):
            x = broad_values[i]
            if isinstance(x, _ndarray_base):
                s = x
            elif isinstance(x, _scalar.CScalar):
                # CScalar refactor drops use_c_scalar=False code path
                if x.descr is not None and x.descr.type != 'c':
                    s = _scalar.CScalar.from_numpy_scalar_with_dtype(
                        x.to_numpy_scalar(), t)
                else:
                    s = x
            elif isinstance(x, numpy.generic):
                # M-D1: 标量按 loop dtype 物化（host 侧 cast）——aclScalar 的 dtype
                # 与 tensor/out 一致，ascend 内核内部不再做隐式 cast。
                # 与 CUDA 路径语义一致（_gpu/_kernel.pyx:1374-1379）。
                # 见 docs/ascend/dtype_promotion.md §2 问题 1 / §3.1。
                s = _scalar.CScalar(x, t)
            else:
                # accept python int/float/bool and numpy.scalar
                s = _scalar.CScalar(x)
            inout_args.append(s)
        if has_where:
            x = broad_values[self.nin]
            #inout_args.append(x)
            # TODO: not sure adding `where` to kwargs is a proper treatment
            kwargs["where"] = x
        # ASCEND: passing ins and outs in diff list
        # out_args = [] if out_args is None
        # inout_args.extend(out_args)
        # indexer_shape = _reduce_dims(inout_args.extend(out_args), self._params, shape)
        # indexer = _carray._indexer_init(indexer_shape)
        # TODO: ASCEND does not support indexer yet. indexer is CUDA only?
        # inout_args.append(indexer)
        # the rest of positional args (needed by the f64-cpu host path below)
        pos_args = list(args[(self.nin + self.nout):])

        # NOTE: 曾有一个 isfinite/isnan 族 + f64 -> host 的特判块，但因前缀
        # 笔误（self.name 是 'cupy_*'，集合是 'ascend_*'）从未生效。这些
        # bool-out 算子已列入 acl_utils 的 _BOOL_PROMOTE_EXEMPT_OPS（豁免
        # promote/demote 拦截，且 aclnnIsFinite 等原生收 DOUBLE），设备
        # 原生直发即可，无需在此路由到 host。

        # ASCEND: cupy_nextafter has no corresponding aclnn op
        if self.name == "cupy_nextafter":
            _cpu_f64.run_elementwise_host(self.name, inout_args, out_args,
                kwargs, dtype, casting, pos_args)
            return ret

        runtime._ensure_context()
        s = _get_stream(None)

        # ASCEND: float64/complex128 CPU fallback（CUPY_ASCEND_FLOAT64_MODE=cpu）：
        # NPU 无 float64 吞吐，cpu 模式下整 op 拦截，D2H -> NumPy（真 f64 精度）
        # -> H2D。拦截发生在 acl_utils 的 float32 降档层之前，两模式互斥。
        # 仅 create_ufunc 产物可回退（numpy 有同名 ufunc）；此处的 self 均为
        # ufunc（自定义 ElementwiseKernel 走下方 __call__ 的独立派发口）。
        if _cpu_f64.has_f64_io(inout_args, out_args):
            _cpu_f64.run_elementwise_host(
                self.name, inout_args, out_args, kwargs)
            return ret

        # ASCEND: aclnnIsFinite/aclnnIsInf does not accept complex
        # ascend_i0 not registered, which is deprecated from arrayapi
        if (self.name in ('cupy_isfinite', 'cupy_isinf')  \
            and inout_args and isinstance(inout_args[0], _ndarray_base) \
            and inout_args[0].dtype.kind == 'c') \
            or self.name == "cupy_i0":
            _cpu_f64.run_elementwise_host(self.name, inout_args, out_args, kwargs)
            return ret

        # ASCEND: aclnn ops does not support unsigned integer
        _needs_uint_promote = False
        if self.name not in _UINT_PROMOTE_EXEMPT:
            for _x in inout_args:
                if isinstance(_x, _ndarray_base) and _x.dtype.char in _UINT_PROMOTE_CHARS:
                    _needs_uint_promote = True
                    break
        if _needs_uint_promote:
            _type_list = []
            for _x in inout_args:
                if isinstance(_x, _ndarray_base):
                    _type_list.append(_x.dtype)
                elif isinstance(_x, _scalar.CScalar):
                    _type_list.append(_x.get_numpy_type())
            if _type_list:
                _result_dt = numpy.result_type(*_type_list)
                # if result_type gives complex/float, cast uint to result dtype directly
                _new_args = list(inout_args)
                for _i in range(len(inout_args)):
                    _x = _new_args[_i]
                    if isinstance(_x, _ndarray_base) and _x.dtype.char in _UINT_PROMOTE_CHARS:
                        _new_args[_i] = _x.astype(_result_dt)

        launch_general_func(self.name, list(inout_args), list(out_args), pos_args, kwargs, s)

        return ret

    cdef str _get_name_with_type(self, tuple arginfos, bint has_where):
        cdef str name = self.name
        if has_where:
            name += '_where'
        cdef _ArgInfo arginfo
        inout_type_words = []
        for arginfo in arginfos:
            dtype = numpy.dtype(arginfo.dtype).name  # TODO: better scheme!
            if arginfo.is_ndarray():
                inout_type_words.append(dtype)
            elif arginfo.is_scalar():
                inout_type_words.append(dtype.rstrip('0123456789'))
        return '{}__{}'.format(name, '_'.join(inout_type_words))
    
    """
    #  ASCEND does not need this func
    cdef function.Function _get_ufunc_kernel(
            self, tuple in_dtypes, tuple out_dtypes,
            int dev_id, _Op op, tuple arginfos, bint has_where):
        cdef function.Function kern
        key = (dev_id, op, arginfos, has_where)
        kern = self._kernel_memo.get(key, None)
        if kern is None:
            name = self._get_name_with_type(arginfos, has_where)
            params = self._params_with_where if has_where else self._params
            kern = _get_ufunc_kernel(
                in_dtypes, out_dtypes, op.routine, arginfos, has_where,
                params, name, self._preamble, self._loop_prep)
            kern = self._kernel_memo.setdefault(key, kern)
        return kern
    """
    def outer(self, A, B, **kwargs):
        """Apply the ufunc operation to all pairs of elements in A and B.

        .. seealso::
           :meth:`numpy.ufunc.outer`

        """
        A = _creation.array(A)
        B = _creation.array(B)
        ndim_a = A.ndim
        ndim_b = B.ndim
        A = A.reshape(A.shape + (1,) * ndim_b)
        B = B.reshape((1,) * ndim_a + B.shape)
        return self(A, B, **kwargs)

    def at(self, a, indices, b=None):
        """Apply in place operation on the operand ``a`` for elements
        specified by ``indices``.

        .. seealso::
           :meth:`numpy.ufunc.at`
        """
        if self._scatter_op is not None:
            a._scatter_op(indices, b, self._scatter_op)
        else:
            raise NotImplementedError(f'`{self.name}.at` is not supported yet')

    def reduce(self, array, axis=0, dtype=None, out=None, keepdims=False):
        """Reduce ``array`` applying ufunc.

        .. seealso::
           :meth:`numpy.ufunc.reduce`

        ASCEND: dispatched onto the registered aclnn reductions through the
        ndarray methods instead of a compiled CUDA reduction kernel. Only the
        ufuncs whose reduction has a registered aclnn counterpart are mapped.
        """
        if self.name == 'cupy_add':
            return array.sum(axis, dtype, out, keepdims)
        if self.name == 'cupy_multiply':
            return array.prod(axis, dtype, out, keepdims)
        if self.name == 'cupy_maximum':
            return array.max(axis, out=out, keepdims=keepdims)
        if self.name == 'cupy_minimum':
            return array.min(axis, out=out, keepdims=keepdims)
        raise NotImplementedError(f'`{self.name}.reduce` is not supported yet')

    def accumulate(self, array, axis=0, dtype=None, out=None):
        """Accumulate ``array`` applying ufunc.

        .. seealso::
           :meth:`numpy.ufunc.accumulate`

        ASCEND: mapped onto the registered aclnn cumsum/cumprod.
        """
        if self.name == 'cupy_add':
            return array.cumsum(axis, dtype, out)
        if self.name == 'cupy_multiply':
            return array.cumprod(axis, dtype, out)
        raise NotImplementedError(
            f'`{self.name}.accumulate` is not supported yet')

    def reduceat(self, array, indices, axis=0, dtype=None, out=None):
        """Reduce ``array`` applying ufunc with indices.

        .. seealso::
           :meth:`numpy.ufunc.reduceat`
        """
        if self.name == 'cupy_add':
            return array._add_reduceat(indices, axis, dtype, out)
        raise NotImplementedError(
            f'`{self.name}.reduceat` is not supported yet')

def _ufunc_doc_signature_formatter(ufunc, name):
    # Based on implementation in NumPy (numpy/_core/_internal.py)

    # input arguments are simple
    if ufunc.nin == 1:
        in_args = 'x'
    else:
        in_args = ', '.join(f'x{i+1}' for i in range(ufunc.nin))

    # output arguments are both keyword or positional
    if ufunc.nout == 0:
        out_args = ', /, out=()'
    elif ufunc.nout == 1:
        out_args = ', /, out=None'
    else:
        out_args = '[, {positional}], / [, out={default}]'.format(
            positional=', '.join(
                'out{}'.format(i+1) for i in range(ufunc.nout)),
            default=repr((None,)*ufunc.nout)
        )

    # keyword only args depend on whether this is a gufunc
    kwargs = (
        f", casting='{ufunc._default_casting}'"
        ", dtype=None"
    )

    # join all the parts together
    return r'{name}({in_args}{out_args}, \*{kwargs})'.format(
        name=name,
        in_args=in_args,
        out_args=out_args,
        kwargs=kwargs
    )


cdef class _Op:
    # dtypes are coded as single char, routine is callable?
    def __init__(
            self, tuple in_types, tuple out_types, object routine,
            object error_func, object resolution_func):
        if error_func is None:
            assert routine is not None
        else:
            assert callable(error_func)
        self.in_types = in_types
        self.out_types = out_types
        self.nin = len(in_types)
        self.nout = len(out_types)
        self.routine = routine
        self.error_func = error_func

        # Resolution func is typically None (non parametric dtypes) but can
        # implement more complex logic.
        # NOTE(seberg): Unlike NumPy, we currently have a more "raw"
        # resolution function which is passed the original dtypes rather than
        # preprocessed ones.
        # NumPy normally already casts input dtypes to the loop types and we
        # skip this. Because (a) it is a bit tricky and (b) it is actually in
        # the way for structured. Maybe NumPy will allow this in the future...
        self._resolution_func = resolution_func
        self._in_dtypes = tuple([get_dtype(t) for t in in_types])
        self._out_dtypes = tuple([get_dtype(t) for t in out_types])

    @staticmethod
    cdef _Op _from_type_and_routine_or_error_func(
            typ, object routine, object error_func, object resolution_func):
        # TODO(niboshi): Write type mapping specification.
        if isinstance(typ, str):
            types = typ.split('->')
            if len(types) == 1:
                in_types = out_types = tuple(types)
            else:
                in_types, out_types = map(tuple, types)
        elif isinstance(typ, list):
            # E.g. bfloat16 can't be represented well via character.
            in_types, out_types = typ
        else:
            raise TypeError("Expected string or list for typ identifier.")

        in_types = tuple([get_dtype(t) for t in in_types])
        out_types = tuple([get_dtype(t) for t in out_types])
        return _Op(in_types, out_types, routine, error_func, resolution_func)

    @staticmethod
    cdef _Op from_type_and_routine(typ, routine, resolution_func):
        return _Op._from_type_and_routine_or_error_func(
            typ, routine, None, resolution_func)

    @staticmethod
    cdef _Op from_type_and_error_func(typ, error_func):
        return _Op._from_type_and_routine_or_error_func(
            typ, None, error_func, None)

    cdef check_valid(self):
        if self.error_func is not None:
            self.error_func()

    cpdef tuple resolve_dtypes(self, list in_args, list out_args):
        # In most cases, this just returns the typical dtypes matching the
        # the dtype kind (or DType class, as of now represented by the scalar).
        # For parametric DTypes, more complex handling may be necessary and
        # can be implemented by providing the resolver function.
        if self._resolution_func is None:
            return self._in_dtypes, self._out_dtypes

        in_dtypes = [None if arg is None else arg.dtype for arg in in_args]
        out_dtypes = [None if arg is None else arg.dtype for arg in out_args]
        return self._resolution_func(self, tuple(in_dtypes), tuple(out_dtypes))

    def __repr__(self):
        # Just for debugging purposes.
        return (f"cupy._core._kernel._Op({self.in_types}, {self.out_types}, "
                f"routine={self.routine}, error_func={self.error_func})")

cdef class _Ops:

    def __init__(self, tuple ops, promote_types=None):
        assert len(ops) > 0
        nin = ops[0].nin
        nout = ops[0].nout
        for op in ops:
            if op.nin != nin or op.nout != nout:
                raise ValueError(f"invalid op {op}, wrong nin or nout.")
        self.ops = ops
        self.nin = nin
        self.nout = nout
        self.promote_types = promote_types

    @staticmethod
    cdef _Ops from_tuples(object ops, routine, object promote_types=None):
        ops_ = []
        for t in ops:
            resolution_func = None
            if isinstance(t, tuple):
                typ, rt, *res_func = t
                if res_func:
                    resolution_func, = res_func

                if rt is None:
                    rt = routine
                elif isinstance(rt, tuple):
                    rt = tuple([r1 or r2 for r1, r2 in zip(rt, routine)])
                elif not isinstance(rt, (str, list)):
                    if not callable(rt):
                        raise ValueError(
                            f"invalid op {t}, expected callable {rt}")
                    assert callable(rt)
                    assert resolution_func is None  # can't error and resolve
                    ops_.append(_Op.from_type_and_error_func(typ, rt))
                    continue
            else:
                if not isinstance(t, (str, list)):
                    raise ValueError(
                        f"invalid op {t}, expected string or list")
                typ, rt = t, routine

            ops_.append(_Op.from_type_and_routine(typ, rt, resolution_func))
        return _Ops(tuple(ops_), promote_types=promote_types)

    cpdef _Op guess_routine(
            self, str name, dict cache, list in_args, dtype, _Ops out_ops):
        cdef _Ops ops_
        cdef tuple weaks, in_types
        cdef list weaks_l, in_types_l
        cdef bint any_weak = False

        if dtype is None:
            weaks_l = []
            in_types_l = []
            for a in in_args:
                if type(a) is _scalar.CScalar:
                    t = (<_scalar.CScalar>a).descr
                    weak_t = (<_scalar.CScalar>a).weak_t
                    if weak_t is not False:
                        any_weak = True
                elif isinstance(a, _ndarray_base):
                    t = (<_ndarray_base>a).dtype
                    weak_t = False
                else:
                    raise RuntimeError(f"Need array or CScalar got {type(a)}")

                in_types_l.append(t)
                weaks_l.append(weak_t)

            in_types = tuple(in_types_l)
            weaks = tuple(weaks_l) if any_weak else None

            if not _check_should_use_weak_scalar(in_types, weaks):
                weaks = (False,) * len(in_args)

            op = cache.get((in_types, weaks), ())
            if op is ():
                op = self._guess_routine_from_in_types(in_types, weaks)
                cache[(in_types, weaks)] = op
        else:
            op = cache.get(dtype, ())
            if op is ():
                ops_ = out_ops or self
                op = ops_._guess_routine_from_dtype(dtype)
                cache[dtype] = op

        if op is not None:
            # raise TypeError if the type combination is disallowed
            (<_Op>op).check_valid()
            return op

        if dtype is None:
            dtype = in_types
        raise TypeError('Wrong type (%s) of arguments for %s' %
                        (dtype, name))

    cpdef _Op _guess_routine_from_in_types(
            self, tuple in_types, tuple weaks=None,
            object can_cast=_numpy_can_cast
    ):
        cdef _Op op
        cdef tuple op_types
        cdef int i

        if self.promote_types is not None:
            # NOTE(seberg): This works fine, but should maybe be considered
            # in flux. NumPy needs more (but mostly for loop registration).
            in_types, weaks = self.promote_types(in_types, weaks)

        for op in self.ops:
            op_types = op.in_types
            for i in range(self.nin):
                it = in_types[i]
                ot = op_types[i]
                weak_t = weaks[i] if weaks is not None else False

                if not can_cast(it, ot):
                    if not weak_t:
                        break

                    # If `result_type` doesn't return `ot` then the weak
                    # scalar caused promotion and operand cannot be used.
                    try:
                        if _numpy_result_type(weak_t(0), ot) != ot:
                            break
                    except TypeError:
                        break
            else:
                return op
        return None

    cpdef _Op _guess_routine_from_dtype(self, object dtype):
        cdef _Op op
        cdef tuple op_types
        for op in self.ops:
            op_types = op.out_types
            for t in op_types:
                if t != dtype:
                    break
            else:
                return op
        return None

cpdef create_ufunc(name, ops, routine=None, preamble='', doc='',
                   default_casting=None, loop_prep='', out_ops=None,
                   cutensor_op=None, scatter_op=None,
                   promote_types=None):
    ops_ = _Ops.from_tuples(ops, routine, promote_types)
    _out_ops = None if out_ops is None else _Ops.from_tuples(
        out_ops, routine, promote_types)
    return ufunc(
        name, ops_.nin, ops_.nout, ops_, preamble,
        loop_prep, doc, default_casting=default_casting, out_ops=_out_ops,
        cutensor_op=cutensor_op, scatter_op=scatter_op)


cdef class ElementwiseKernel:
    """User-defined elementwise kernel.

    This class can be used to define an elementwise kernel with or without
    broadcasting.

    The kernel is compiled at an invocation of the
    :meth:`~ElementwiseKernel.__call__` method,
    which is cached for each device.
    The compiled binary is also cached into a file under the
    ``$HOME/.cupy/kernel_cache/`` directory with a hashed file name. The cached
    binary is reused by other processes.

    Args:
        in_params (str): Input argument list.
        out_params (str): Output argument list.
        operation (str): The body in the loop written in CUDA-C/C++.
        name (str): Name of the kernel function. It should be set for
            readability of the performance profiling.
        reduce_dims (bool): If ``False``, the shapes of array arguments are
            kept within the kernel invocation. The shapes are reduced
            (i.e., the arrays are reshaped without copy to the minimum
            dimension) by default. It may make the kernel fast by reducing the
            index calculations.
        options (tuple): Compile options passed to NVRTC. For details, see
            https://docs.nvidia.com/cuda/nvrtc/index.html#group__options.
        preamble (str): Fragment of the CUDA-C/C++ code that is inserted at the
            top of the cu file.
        no_return (bool): If ``True``, __call__ returns ``None``.
        return_tuple (bool): If ``True``, __call__ always returns tuple of
            array even if single value is returned.
        loop_prep (str): Fragment of the CUDA-C/C++ code that is inserted at
            the top of the kernel function definition and above the ``for``
            loop.
        after_loop (str): Fragment of the CUDA-C/C++ code that is inserted at
            the bottom of the kernel function definition.

    """

    cdef:
        readonly tuple in_params
        readonly tuple out_params
        readonly Py_ssize_t nin
        readonly Py_ssize_t nout
        readonly Py_ssize_t nargs
        readonly tuple params
        readonly object operation
        readonly str name
        readonly str __name__
        readonly bint reduce_dims
        readonly object preamble
        readonly bint no_return
        readonly bint return_tuple
        readonly dict kwargs
        readonly dict _params_type_memo
        readonly dict _elementwise_kernel_memo
        readonly dict _cached_codes

    def __init__(self, in_params, out_params, operation,
                 name='kernel', reduce_dims=True, preamble='',
                 no_return=False, return_tuple=False, **kwargs):
        #if not compiler.is_valid_kernel_name(name):
        #    raise ValueError(
        #        'Invalid kernel name: "%s"' % name)

        self.in_params = _get_param_info(in_params, True)
        self.out_params = _get_param_info(out_params, False)
        self.nin = len(self.in_params)
        self.nout = len(self.out_params)
        self.nargs = self.nin + self.nout
        param_rest = _get_param_info('CIndexer _ind', False)
        self.params = self.in_params + self.out_params + param_rest
        self.operation = operation
        self.name = name
        self.reduce_dims = reduce_dims
        self.preamble = preamble
        self.no_return = no_return
        self.return_tuple = return_tuple
        self.kwargs = kwargs
        self._params_type_memo = {}
        self._cached_codes = {}
        names = [p.name for p in self.in_params + self.out_params]
        if 'i' in names:
            raise ValueError('Can not use \'i\' as a parameter name')
        self._elementwise_kernel_memo = {}
        # This is for profiling mechanisms to auto infer a name
        self.__name__ = name

    def __call__(self, *args, **kwargs):
        """Compiles and invokes the elementwise kernel.

        The compilation runs only if the kernel is not cached. Note that the
        kernels with different argument dtypes or dimensions are not
        compatible. It means that single ElementwiseKernel object may be
        compiled into multiple kernel binaries.

        Args:
            args: Arguments of the kernel.
            size (int): Range size of the indices.  By default, the range size
                is automatically determined from the result of broadcasting.
                This parameter must be specified if and only if all ndarrays
                are `raw` and the range size cannot be determined
                automatically.
            block_size (int): Number of threads per block. By default, the
                value is set to 128.

        Returns:
            If ``no_return`` has not set, arrays are returned according to the
            ``out_params`` argument of the ``__init__`` method.
            If ``no_return`` has set, ``None`` is returned.

        """
        cdef function.Function kern
        cdef Py_ssize_t size, i
        cdef list in_args, out_args
        cdef tuple in_types, out_types
        cdef shape_t shape

        size = kwargs.pop('size', -1)
        stream = kwargs.pop('stream', None)
        #block_size = kwargs.pop('block_size', 128)
        #if len(kwargs):
        #    raise TypeError('Wrong arguments %s' % kwargs)
        #if block_size <= 0:
        #    raise ValueError('block_size must be greater than zero')
        n_args = len(args)
        if n_args != self.nin and n_args != self.nargs:
            raise TypeError(
                'Wrong number of arguments for {!r}. '
                'It must be either {} or {} (with outputs), '
                'but given {}.'.format(
                    self.name, self.nin, self.nargs, n_args))
        for arg in args:
            if hasattr(arg, '__cupy_override_elementwise_kernel__'):
                return arg.__cupy_override_elementwise_kernel__(
                    self, *args, **kwargs)
        dev_id = device.get_device_id()
        arg_list = _preprocess_args(dev_id, args)

        out_args = arg_list[self.nin:]
        # _broadcast updates shape
        in_args = _broadcast(
            arg_list, self.params, size != -1, shape)[:self.nin]

        in_ndarray_types = []
        for a in in_args:
            if isinstance(a, _ndarray_base):
                t = a.dtype.type
            else:
                t = None
            in_ndarray_types.append(t)
        in_ndarray_types = tuple(in_ndarray_types)
        out_ndarray_types = tuple([a.dtype.type for a in out_args])

        in_types, out_types, type_map = self._decide_params_type(
            in_ndarray_types, out_ndarray_types)

        is_size_specified = False
        if size != -1:
            shape.assign(1, size)
            is_size_specified = True

        out_args = _get_out_args_with_params(
            out_args, out_types, shape, self.out_params, is_size_specified)
        if self.no_return:
            ret = None
        elif not self.return_tuple and self.nout == 1:
            ret = out_args[0]
        else:
            ret = tuple(out_args)

        if _contains_zero(shape):
            return ret

        for i, x in enumerate(in_args):
            if type(x) is _scalar.CScalar:
                (<_scalar.CScalar>x).apply_dtype(in_types[i])

        inout_args = in_args + out_args

        if self.reduce_dims:
            shape = _reduce_dims(inout_args, self.params, shape)
        #indexer = _carray._indexer_init(shape)  # ASCEND: not understund
        #inout_args.append(indexer)

        runtime._ensure_context()
        s = _get_stream(None)
        pos_args = list(args[(self.nin + self.nout):]) # the rest of positional args
        # NOTE (review P1 / D3): there is deliberately no "op is not registered ->
        # raise" check here, nor in `ElementwiseKernel.__init__`. On Ascend the
        # CUDA body above is never compiled: the kernel is dispatched purely by
        # name (cupy_xxx -> ascend_xxx), and `import cupy` builds a couple of
        # dozen module-level kernels whose ops are intentionally still unported
        # (only reachable from CUDA-only paths), so a raise at construction time
        # would make `import cupy` fail. The explicit failure is raised once, for
        # every dispatch path, inside the dispatcher itself -- see
        # `launch_elementwise_func` / `launch_reduction_op` -> `_no_ascend_impl_msg()` in
        # cupy/backends/ascend/api/acl_utils.pyx.

        # ASCEND: 自定义 ElementwiseKernel（CUDA body）不能在 host 执行，
        # CPU mode: 对于知识等价op走aclnn(double原生支持, 且在豁免列表中)
        # CPU mode: 其余的响亮报错并提示改用 float32 降档。
        if _cpu_f64.has_f64_io(in_args, out_args):
            if self.name == 'cupy_fill':
                # cupy_fill = ElementwiseKernel('T x', 'T y', 'y = x')
                # can be done by aclnnInplaceFillScalar
                launch_general_func('ascend_fill', list(in_args), list(out_args), [], {}, s)
                return ret
            raise NotImplementedError(
                f'{self.name}: 自定义 elementwise kernel 无 host 实现，'
                f'cpu 模式（CUPY_ASCEND_FLOAT64_MODE=cpu）不可用；'
                f'可改用 CUPY_ASCEND_FLOAT64_MODE=float32 降档计算')
        launch_general_func(self.name, list(in_args), list(out_args), pos_args, kwargs, s)

        #arginfos = _get_arginfos(inout_args)
        #kern = self._get_elementwise_kernel(dev_id, arginfos, type_map)
        #kern.linear_launch(indexer.size, inout_args, shared_mem=0,
        #                   block_max_size=block_size, stream=stream)
        return ret

    cpdef tuple _decide_params_type(
            self, tuple in_args_dtype, tuple out_args_dtype):
        key = (in_args_dtype, out_args_dtype)
        ret = self._params_type_memo.get(key, None)
        if ret is not None:
            return ret
        ret = _decide_params_type_core(
            self.in_params, self.out_params, in_args_dtype, out_args_dtype)
        self._params_type_memo[key] = ret
        return ret
