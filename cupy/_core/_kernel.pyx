import ast
import linecache
import string
import warnings

import numpy

import cupy
from cupy.cuda import compiler
from cupy import _util

cimport cython  # NOQA
cimport cpython

from libcpp cimport vector

from cupy.cuda cimport device
from cupy.cuda cimport function
from cupy.cuda cimport memory
from cupy.cuda cimport texture
from cupy._core cimport _accelerator
from cupy._core cimport _carray
from cupy._core cimport _scalar
from cupy._core._dtype cimport get_dtype, _raise_if_invalid_cast
from cupy._core._memory_range cimport may_share_bounds
from cupy._core._scalar import get_typename as _get_typename
from cupy._core cimport core
from cupy._core.core cimport _convert_from_cupy_like
from cupy._core.core cimport _ndarray_init
from cupy._core.core cimport compile_with_cache
from cupy._core.core cimport _ndarray_base
from cupy._core cimport internal
from cupy_backends.cuda.api cimport runtime
from cupy_backends.cuda.api import driver as _driver

try:
    from cupy_backends.cuda.libs import _cutensor as cuda_cutensor
except ImportError:
    cuda_cutensor = None

from cupy._core import _fusion_thread_local


cdef inline bint _contains_zero(const shape_t& v) except? -1:
    for i in range(v.size()):
        if v[i] == 0:
            return True
    return False


@_util.memoize(for_each_device=True)
def _get_warpsize():
    device_id = runtime.getDevice()
    return runtime.getDeviceProperties(device_id)['warpSize']


# ROCm 7+ requires a 64-bit mask type for __shfl_*_sync / __any_sync.
_is_hip_7_plus = (runtime._is_hip_environment
                  and _driver.get_build_version() >= 7_00_00000)


# Full-lane mask: warp-size-dependent on HIP, always 32-bit on CUDA.
# Computed lazily (per device) so that importing CuPy does not require a
# functional ROCm/CUDA runtime.
@_util.memoize(for_each_device=True)
def _full_mask():
    if runtime._is_hip_environment:
        return (1 << _get_warpsize()) - 1
    return 0xffffffff


# On HIP the mask *type* must be 64-bit (ROCm 7+ enforces via static_assert),
# so the C literal is suffixed with 'ULL'.
cpdef str _full_mask_hex():
    cdef str s = hex(_full_mask())
    if runtime._is_hip_environment:
        return s + 'ULL'
    return s


cdef str _get_simple_elementwise_kernel_code(
        tuple params_, tuple arginfos, str operation, str name,
        _TypeMap type_map, str preamble, str loop_prep='', str after_loop=''):
    type_decls = set()
    params = _get_kernel_params(params_, arginfos, type_decls)
    typedef_preamble = type_map.get_typedef_code(type_decls)

    # No loop unrolling due to avoid 64-bit division
    module_code = string.Template('''
    ${type_decls}${typedef_preamble}
    ${preamble}
    extern "C" __global__ void ${name}(${params}) {
      ${loop_prep};
      #pragma unroll 1
      CUPY_FOR(i, _ind.size()) {
        _ind.set(i);
        ${operation};
      }
      ${after_loop};
    }
    ''').substitute(
        typedef_preamble=typedef_preamble,
        params=params,
        type_decls=_scalar.format_type_decls(type_decls),
        operation=operation,
        name=name,
        preamble=preamble,
        loop_prep=loop_prep,
        after_loop=after_loop)
    return module_code


cdef function.Function _get_simple_elementwise_kernel_from_code(
        str name, str code, tuple options=()):
    module = compile_with_cache(code, options)
    return module.get_function(name)


cdef function.Function _get_simple_elementwise_kernel(
        tuple params, tuple arginfos, str operation, str name,
        _TypeMap type_map, str preamble, str loop_prep='', str after_loop='',
        tuple options=()):
    code = _get_simple_elementwise_kernel_code(
        params, arginfos, operation, name, type_map, preamble, loop_prep,
        after_loop
    )
    return _get_simple_elementwise_kernel_from_code(name, code, options)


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
    elif isinstance(arg, texture.TextureObject):
        s = arg
    else:  # scalars or invalid args
        s = _scalar.CScalar(arg)

    return s


cdef class _ArgInfo:
    # Holds metadata of an argument.
    # This class is immutable and used as a part of hash keys.

    def __init__(self, *args, core_ndim=0):
        arg_kind, typ, dtype, ndim, c_contiguous, index_32_bits = args
        self._init(
            arg_kind, typ, dtype, ndim, c_contiguous, index_32_bits, core_ndim)

    cdef _ArgInfo _init(
            self,
            _ArgKind arg_kind,
            type typ,
            object dtype,
            int ndim,
            bint c_contiguous,
            bint index_32_bits,
            int core_ndim=0):
        self.arg_kind = arg_kind
        self.type = typ
        self.dtype = dtype
        self.ndim = ndim
        self.c_contiguous = c_contiguous
        self.index_32_bits = index_32_bits
        self.core_ndim = core_ndim

    @staticmethod
    cdef _ArgInfo from_arg(object arg, int core_ndim=0):
        typ = type(arg)
        if issubclass(typ, _ndarray_base):
            return _ArgInfo.from_ndarray(arg, core_ndim)
        if typ is _scalar.CScalar:
            return _ArgInfo.from_scalar(arg)
        if typ is _carray.Indexer:
            return _ArgInfo.from_indexer(arg)
        if typ is memory.MemoryPointer:
            return _ArgInfo.from_memptr(arg)
        if typ is texture.TextureObject:
            return _ArgInfo.from_texture(arg)
        assert False, typ

    @staticmethod
    cdef _ArgInfo from_ndarray(_ndarray_base arg, int core_ndim=0):
        cdef _ArgInfo ret = _ArgInfo.__new__(_ArgInfo)
        ret._init(
            ARG_KIND_NDARRAY,
            type(arg),
            arg.dtype,
            <int>(arg._shape.size()),
            arg._c_contiguous,
            arg._index_32_bits,
            core_ndim)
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

    @staticmethod
    cdef _ArgInfo from_texture(texture.TextureObject arg):
        cdef _ArgInfo ret = _ArgInfo.__new__(_ArgInfo)
        ret._init(
            ARG_KIND_TEXTURE, texture.TextureObject, None, 0, True, True)
        return ret

    def __hash__(self):
        return hash((self.arg_kind, self.type, self.dtype, self.ndim,
                     self.c_contiguous, self.index_32_bits, self.core_ndim))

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
            and self.index_32_bits == oth.index_32_bits
            and self.core_ndim == oth.core_ndim)

    def __repr__(self):
        return '<_ArgInfo({})>'.format(
            ' '.join([
                'arg_kind={!r}'.format(self.arg_kind),
                'type={!r}'.format(self.type),
                'dtype={!r}'.format(self.dtype),
                'ndim={!r}'.format(self.ndim),
                'c_contiguous={!r}'.format(self.c_contiguous),
                'index_32_bits={!r}'.format(self.index_32_bits),
                'core_ndim={!r}'.format(self.core_ndim),
            ]))

    cdef _ArgInfo as_ndarray_with_ndim(self, int ndim):
        # Returns an ndarray _ArgInfo with altered ndim.
        # If ndim is the same, self is returned untouched.
        assert self.arg_kind == ARG_KIND_NDARRAY
        if self.ndim == ndim:
            return self
        return _ArgInfo(
            ARG_KIND_NDARRAY, self.dtype, self.dtype, ndim, False, False,
            core_ndim=self.core_ndim)

    cdef bint is_ndarray(self) noexcept:
        return self.arg_kind == ARG_KIND_NDARRAY

    cdef bint is_scalar(self) noexcept:
        return self.arg_kind == ARG_KIND_SCALAR

    cdef str get_c_type(self, type_decls=None):
        # Returns the C type representation.
        if self.arg_kind == ARG_KIND_NDARRAY:
            name = _get_typename(self.dtype, type_decls)
            name = 'CArray<%s, %d, %d, %d, %d>' % (
                name, self.ndim,
                self.c_contiguous, self.index_32_bits, self.core_ndim)
            return name
        if self.arg_kind == ARG_KIND_SCALAR:
            return _get_typename(self.dtype, type_decls)
        if self.arg_kind == ARG_KIND_INDEXER:
            return 'CIndexer<%d, %d>' % (self.ndim, self.index_32_bits)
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


cdef tuple _get_arginfos(list args, object core_ndims = None):
    if core_ndims is None:
        return tuple([_ArgInfo.from_arg(a) for a in args])
    return tuple(
        [_ArgInfo.from_arg(a, core_ndim=core_ndim)
         for a, core_ndim in zip(args, core_ndims)]
    )


cdef tuple _get_contiguous_ufunc_args(list args, Py_ssize_t nargs):
    cdef _ndarray_base arr
    cdef _ArgInfo arginfo
    cdef _carray.CArray carr
    cdef _carray.Indexer indexer
    cdef shape_t flat_shape, flat_strides
    cdef Py_ssize_t i, size = -1
    cdef list arginfos, launch_args

    ndarray_type = cupy.ndarray
    for i in range(nargs):
        arg = args[i]
        if isinstance(arg, _ndarray_base):
            arr = arg
            if type(arg) is not ndarray_type or not arr._c_contiguous:
                return None
            # All ndarray operands have the validated broadcast shape.
            size = arr.size
    if size < 0:
        return None

    arginfos = []
    launch_args = []
    flat_shape.assign(1, size)
    flat_strides.resize(1)
    for i in range(nargs):
        arg = args[i]
        if isinstance(arg, _ndarray_base):
            arr = arg
            arginfo = _ArgInfo.from_ndarray(arr)
            # Match the metadata of the reduced view without creating it.
            arginfo.ndim = 1
            flat_strides[0] = arr.dtype.itemsize
            carr = _carray.CArray.__new__(_carray.CArray)
            carr.init(<void*>arr.data.ptr, arr.size, flat_shape, flat_strides)
            launch_args.append(carr)
        else:
            arginfo = _ArgInfo.from_arg(arg)
            launch_args.append(arg)
        arginfos.append(arginfo)

    indexer = _carray._indexer_init(flat_shape)
    launch_args.append(indexer)
    arginfos.append(_ArgInfo.from_indexer(indexer))
    return indexer, tuple(arginfos), launch_args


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

    ndim = <int>(shape.size())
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


def _parse_param_info(t):
    # Parses param info string, separating out core shape info if present.
    shape_start_idx = t.find('(')
    if shape_start_idx == -1:
        return (t, None)
    shape_end_idx = t.rfind(')')
    if shape_end_idx != len(t) - 1:
        raise Exception('Syntax error: %s' % t)
    type_ = t[:shape_start_idx]
    dims_str = t[shape_start_idx+1:-1].strip()
    if not dims_str:
        return (type_, ())

    dims = tuple(d.replace(' ', '') for d in dims_str.split(','))
    if '' in dims:
        raise Exception('Syntax error: %s' % t)
    return (type_, dims)


cdef class ParameterInfo:

    def __init__(self, str param, bint is_const):
        self.name = None
        self.dtype = None
        self.ctype = None
        self.core_shape = None
        self.core_ndim = 0
        self.raw = False
        self.is_const = is_const

        parts = param.rsplit(maxsplit=1)
        if len(parts) < 2:
            raise Exception('Syntax error: %s' % param)
        param_info, self.name = parts
        info, core_shape = _parse_param_info(param_info)
        s = tuple([i for i in info.split() if len(i) != 0])
        t = s[-1]

        if t == 'CIndexer':
            if core_shape is not None:
                raise Exception('Syntax error: %s' % param)
        else:
            self.core_shape = () if core_shape is None else core_shape
            self.core_ndim = internal.safe_int_len(self.core_shape)
            if len(t) == 1:
                self.ctype = t
            else:
                dtype = get_dtype(t)
                self.dtype = dtype
                self.ctype = _get_typename(self.dtype)

        for i in s[:-1]:
            if i == 'raw':
                if self.core_ndim > 0:
                    raise Exception(
                        'Raw parameter "%s" specifies core dimensions' %param
                    )
                self.raw = True
            elif i == '_non_const':
                self.is_const = False
            else:
                raise Exception('Unknown keyword "%s"' % i)

    def __hash__(self):
        return hash((
            self.name, self.dtype, self.ctype, self.core_shape, self.raw,
            self.is_const))

    def __eq__(self, other):
        cdef ParameterInfo oth
        if not isinstance(other, ParameterInfo):
            return False
        oth = other
        return (
            self.name == oth.name
            and self.dtype == oth.dtype
            and self.ctype == oth.ctype
            and self.core_shape == oth.core_shape
            and self.raw == oth.raw
            and self.is_const == oth.is_const)

    def __repr__(self):
        return '<ParameterInfo({})>'.format(
            ' '.join([
                'name={!r}'.format(self.name),
                'dtype={!r}'.format(self.dtype),
                'ctype={!r}'.format(self.ctype),
                'core_shape={!r}'.format(self.core_shape),
                'raw={!r}'.format(self.raw),
                'is_const={!r}'.format(self.is_const),
            ]))


@cython.final
@cython.no_gc
cdef class KernelArguments:
    # A kernels friendly helper to organize preparation of input and
    # output arguments.
    @staticmethod
    cdef KernelArguments create(
            Py_ssize_t nin, Py_ssize_t nout, tuple args, out,
            where, bint is_ufunc, int dev_id, str name):
        cdef Py_ssize_t i, len_args = len(args), nargs = nin + nout
        cdef KernelArguments self = KernelArguments.__new__(KernelArguments)
        self.nin = nin
        self.nout = nout
        self.is_ufunc = is_ufunc
        # Args is a list containing inputs, [where], outputs, and indexer.
        self.has_where = where is not None
        self.args = [None] * (nin + nout + self.has_where + 1)  # +1 indexer

        # Check number of arguments. NumPy allows weird partial output tuples
        # in ufuncs, so this checks takes that into account.
        if not is_ufunc:
            if len_args != self.nin and len_args != nargs:
                raise TypeError(
                    'Wrong number of arguments for {!r}. '
                    'It must be either {} or {} (with outputs), '
                    'but given {}.'.format(
                        name, self.nin, nargs, len_args))
        else:
            if len_args < self.nin or len_args > nargs:
                raise TypeError(
                    'Wrong number of arguments for {!r}. '
                    'It must be between {} and {} (with outputs), '
                    'but given {}.'.format(
                        name, self.nin, nargs, len_args))

        for i in range(nin):
            self.set_in(i, args[i])

        for i in range(nin, len_args):
            self.set_out(i - nin, args[i])

        if self.has_where:
            self.set_where(where)

        # Deal with outputs if provided via the `out=` kwarg.
        if out is not None:
            if len_args > self.nin:
                raise ValueError('Cannot specify \'out\' as both '
                                 'a positional and keyword argument')
            if isinstance(out, tuple):
                if len(out) != self.nout:
                    raise ValueError(
                        "The 'out' tuple must have exactly one entry per "
                        "ufunc output")
                for i in range(len(<tuple>out)):
                    self.set_out(i, (<tuple>out)[i])
            else:
                if 1 != self.nout:
                    raise ValueError("'out' must be a tuple of arrays")
                self.set_out(0, out)

        # TODO(seberg): It may be nice to move the check for
        # __cupy_override_elementwise_kernel__ here. But if we find one the
        # returned `self` would be invalid (or something else).
        self._preprocess_args(dev_id)

        if self.is_ufunc:
            # TODO(seberg): Should ElementwiseKernel do this?
            self._copy_in_args_if_needed()

        return self

    cdef _copy_in_args_if_needed(self):
        cdef _ndarray_base inp, outp
        for i in range(self.nin + self.has_where):
            a = self.args[i]
            if isinstance(a, _ndarray_base):
                inp = a
                for j in range(self.nout):
                    outp = self.get_out(j)
                    if outp is None:
                        # NOTE(seberg): Repeatedly skipping should be OK,
                        # but may not be best for many inputs.
                        continue
                    if inp is not outp and may_share_bounds(inp, outp):
                        self.args[i] = inp.copy()
                        break

    cdef _preprocess_args(self, dev_id):
        for i in range(self.nin):
            self.set_in(i, _preprocess_arg(dev_id, self.get_in(i)))

        for i in range(self.nout):
            arg = self.get_out(i)
            if arg is None:
                continue
            self.set_out(i, _preprocess_arg(dev_id, arg))

        # Where needs a bit of special handling (could be moved to later)
        if not self.has_where:
            return

        x = _preprocess_arg(dev_id, self.get_where())
        if isinstance(x, _ndarray_base):
            self.set_where(x)
            # NumPy seems using casting=safe here
            if x.dtype != bool:
                raise TypeError(
                    f'Cannot cast array data from {x.dtype!r} to '
                    f'{get_dtype(bool)!r} according to the rule \'safe\'')
        else:
            # NumPy does not seem raising TypeError, so just `bool()`.
            # CuPy does not have to support `where=object()` etc. and
            # `_preprocess_args` rejects it anyway.
            self.set_where(_scalar.CScalar(bool(x.value)))

    cdef find_and_apply_shape(
            self, tuple params, shape_t& shape, bint shape_fixed,
            bint include_outputs=True):
        """
        Find the broadcast shape of the arguments and adjust it into `shape`.
        Then broadcast all inputs+where to the new shape. Output arguments
        are checked later, since reductions find a different shape.
        If `shape_fixed=True` then the shape will NOT be broadcast.
        Reduction outputs do not participate in finding the input shape.

        `params` is either the ParameterInfo tuple or None. If None, we assume
        all parameters are non-raw arrays.
        """
        assert shape.size() == 0 or shape_fixed
        cdef Py_ssize_t i, j, nargs = self.nin + self.has_where
        cdef bint shape_discovered = shape_fixed

        # Broadcast non-raw arrays.
        if include_outputs:
            nargs += self.nout
        for i in range(nargs):
            a = self.args[i]
            if not isinstance(a, _ndarray_base):
                continue
            if params is not None and (<ParameterInfo>params[i]).raw:
                # Ignore raw arrays params (assume no raw if params is None)
                continue

            if shape_fixed:
                # User passed size is fixed and cannot be broadcast.
                raise ValueError('Specified \'size\' can be used only '
                                 'if all of the ndarray are \'raw\'.')

            shape_discovered = True
            # Update shape and raise an error if broadcast fails:
            if not internal._broadcast_shape(
                        shape, (<_ndarray_base>a)._shape):
                internal._raise_broadcast_error(
                    [self.args[j]
                     if params is None or not (<ParameterInfo>params[j]).raw
                     else None for j in range(nargs)
                     if self.args[j] is not None])

        if not self.is_ufunc and not shape_discovered:
            # Custom kernels need a non-raw array or an explicit size.
            # Ufuncs also accept scalar-only inputs.
            raise ValueError('Loop size is undecided.')

        # TODO(seberg): It would be cool to defer this to CArray creation.
        # Update the array shapes if needed replacing the original ones.
        for i in range(self.nin + self.has_where):
            a = self.args[i]
            if not isinstance(a, _ndarray_base):
                continue
            if params is not None and (<ParameterInfo>params[i]).raw:
                # Ignore raw arrays params (assume no raw if params is None)
                continue

            self.args[i] = internal._broadcast_to_unchecked(
                    <_ndarray_base>a, shape)

    cdef find_and_apply_shape_gu(self, tuple params, shape_t& shape):
        cdef Py_ssize_t i
        cdef ParameterInfo p

        # Collect batch shapes from inputs and outputs.
        batch_shapes = []
        for i in range(self.nin + self.nout):
            a = self.args[i]
            p = params[i]
            if p.raw or not isinstance(a, _ndarray_base):
                continue
            if a.ndim < p.core_ndim:
                raise ValueError(
                    f'Argument {p.name} has insufficient dimensions.')
            batch_shapes.append(
                a.shape[:-p.core_ndim] if p.core_ndim > 0 else a.shape)

        batch_shape = numpy.broadcast_shapes(*batch_shapes)
        shape = batch_shape

        # Broadcast inputs, preserving core dimensions.
        for i in range(self.nin):
            a, p = self.args[i], params[i]
            if p.raw or not isinstance(a, _ndarray_base):
                continue

            core_shape = a.shape[-p.core_ndim:] if p.core_ndim > 0 else ()
            self.args[i] = cupy.broadcast_to(a, batch_shape + core_shape)

    cdef create_out_args_with_types(
            self, tuple out_types, casting, const shape_t& shape,
            subtype=None, template=None):
        # TODO(seberg): Moved code, merge with below.  Differences are just
        # that this checks casting and the other allows `p.raw`.
        assert self.is_ufunc
        cdef _ndarray_base arr

        if subtype is None:
            subtype = cupy.ndarray

        for i in range(self.nout):
            a = self.get_out(i)
            if a is None:
                new = _ndarray_init(subtype, shape, out_types[i], template)
                self.set_out(i, new)
                continue

            if not isinstance(a, _ndarray_base):
                raise TypeError(
                    'Output arguments type must be cupy.ndarray')
            arr = a
            if not internal.vector_equal(arr._shape, shape):
                raise ValueError('Out shape is mismatched')

            out_type = get_dtype(out_types[i])
            _raise_if_invalid_cast(
                out_type, arr.dtype, casting, "output operand")

    cdef create_out_args_with_params(
            self, tuple out_types, tuple out_params, bint is_size_specified,
            const shape_t& shape):
        # TODO(seberg): Mostly moved code, can we merge these?
        assert not self.is_ufunc  # only makes sense for ElementwiseKernel
        cdef ParameterInfo p
        cdef _ndarray_base arr
        for i in range(self.nout):
            p = out_params[i]
            a = self.get_out(i)
            if a is None:
                # NOTE: Versions up to 14.0 did not allow explicit `None`.
                if p.raw and not is_size_specified:
                    raise ValueError('Output array size is Undecided')
                new = _ndarray_init(cupy.ndarray, shape, out_types[i], None)
                self.set_out(i, new)
                continue

            if not isinstance(a, _ndarray_base):
                raise TypeError(
                    'Output arguments type must be cupy.ndarray')
            arr = <_ndarray_base>a
            if not p.raw and not internal.vector_equal(arr._shape, shape):
                raise ValueError('Out shape is mismatched')

    cdef create_out_args_with_params_gu(
            self, tuple out_types, tuple out_params, tuple out_shapes):
        # create_out_args_with_params equivalent for gufunc-like case with
        # some args having core_ndim > 0.
        assert not self.is_ufunc
        cdef ParameterInfo p
        cdef _ndarray_base arr

        for i in range(self.nout):
            p = out_params[i]
            a = self.get_out(i)
            if a is None:
                if p.raw:
                    raise ValueError('Output array size is Undecided')
                new = _ndarray_init(
                    cupy.ndarray, out_shapes[i], out_types[i], None)
                self.set_out(i, new)
                continue

            if not isinstance(a, _ndarray_base):
                raise TypeError(
                    'Output arguments type must be cupy.ndarray')
            arr = <_ndarray_base>a
            if not p.raw and arr.shape != out_shapes[i]:
                raise ValueError('Out shape is mismatched')

    cdef result(self, bint tuple_return):
        if self.nout == 1 and not tuple_return:
            return self.get_out(0)
        else:
            return tuple([self.get_out(i) for i in range(self.nout)])

    cdef finalize_scalars(self, tuple in_types):
        # Scalars are cast before building/launching the kernel
        # so they require a finalization step.
        for i in range(self.nin):
            a = self.get_in(i)
            if type(a) is _scalar.CScalar:
                (<_scalar.CScalar>a).apply_dtype(in_types[i])

    cdef tuple get_ndarray_dtypes(self):
        """Helper for decide_params_type_core, should refactor it to
        directly use KernelArguments or ArgInfos."""
        # TODO(seberg): See above, refactor this away!
        in_ndarray_types = []
        for i in range(self.nin):
            a = self.get_in(i)
            if isinstance(a, _ndarray_base):
                t = a.dtype
            elif isinstance(a, texture.TextureObject):
                t = 'cudaTextureObject_t'
            else:
                t = None
            in_ndarray_types.append(t)

        in_ndarray_types = tuple(in_ndarray_types)

        out_ndarray_types = []
        for i in range(self.nout):
            a = self.get_out(i)
            if a is None:
                out_ndarray_types.append(None)
            else:
                out_ndarray_types.append(a.dtype)

        out_ndarray_types = tuple(out_ndarray_types)
        return in_ndarray_types, out_ndarray_types

    @property
    def in_args(self):
        # NOTE(seberg): Would be nice to refactor things so this is not
        # needed anywhere (or only for debugging purposes).
        return self.args[:self.nin]

    @property
    def out_args(self):
        cdef Py_ssize_t offset = self.nin + self.has_where
        return self.args[offset:offset + self.nout]


def _tokenize_params(s):
    # Tokenizes a params string, taking into account that "," is used to
    # separate different params but also to separate different dimensions in
    # the signature for params with core_ndim > 0 (e.g. T(n, m)).
    if not s.strip():
        return []
    depth = 0
    chunks = []
    chunk = ""
    for c in s:
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif depth == 0 and c == ',':
            chunks.append(chunk)
            chunk = ""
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
                # output is not yet created, so skip for now
                continue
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


cdef _numpy_can_cast = numpy.can_cast
cdef _numpy_result_type = numpy.result_type


@_util.memoize()
def _get_elementwise_kernel_code(
        tuple arginfos, _TypeMap type_map,
        tuple params, str operation, str name,
        str preamble, str loop_prep='', str after_loop='', tuple options=()):
    cdef _ArgInfo arginfo

    op = []
    for p, arginfo in zip(params, arginfos):
        if arginfo.is_ndarray() and not p.raw:
            if arginfo.core_ndim > 0:
                if p.is_const:
                    fmt = 'const auto {n} = _raw_{n}[_ind.get()];'
                else:
                    fmt = 'auto {n} = _raw_{n}[_ind.get()];'
            else:
                if p.is_const:
                    fmt = 'const {t} &{n} = _raw_{n}[_ind.get()];'
                else:
                    fmt = '{t} &{n} = _raw_{n}[_ind.get()];'

            op.append(fmt.format(t=p.ctype, n=p.name))

    op.append(operation)
    operation = '\n'.join(op)

    return _get_simple_elementwise_kernel_code(
        params, arginfos, operation, name, type_map,
        preamble, loop_prep, after_loop)


@_util.memoize(for_each_device=True)
def _get_elementwise_kernel(
        tuple arginfos, _TypeMap type_map,
        tuple params, str operation, str name,
        str preamble, str loop_prep='', str after_loop='', tuple options=()):
    cdef str code = _get_elementwise_kernel_code(
        arginfos, type_map, params, operation, name, preamble, loop_prep,
        after_loop
    )
    return _get_simple_elementwise_kernel_from_code(name, code, options)


def _validate_output_expression(expr, input_variables):
    # validates out core shapes is determined by an arithmetic
    # arithmetic expression, then no free variables appear in this
    # expression.
    if expr.isnumeric() or expr in input_variables:
        return expr
    if expr.isidentifier():
        return 'None'
    try:
        tree = ast.parse(expr, mode='eval')
    except SyntaxError:
        raise Exception(f'Invalid syntax in output dimension: "{expr}"')
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in input_variables:
                raise Exception(
                    f'Invalid syntax in output dimension: "{expr}"')
    return expr


def _make_core_shape_mapper(in_core_shape_info, out_core_shape_info, name):
    # Given tuples containing gufunc-like signature info, produce a shape
    # mapper function that maps core input shapes to core output shapes.
    lines = ["def core_shape_mapper(in_core_shapes):"]
    seen_dims = set()

    for i, shape_info in enumerate(in_core_shape_info):
        if not shape_info:
            continue

        lines.append(f"    if len(in_core_shapes[{i}]) != {len(shape_info)}:")
        lines.append("        raise ValueError")

        for j, dim in enumerate(shape_info):
            idx_str = f"in_core_shapes[{i}][{j}]"
            if dim.isnumeric():
                lines.append(
                    f"    if {idx_str} != {dim}:"
                    " raise ValueError"
                )
            elif dim in seen_dims:
                lines.append(
                    f"    if {idx_str} != {dim}:"
                    " raise ValueError"
                )
            else:
                lines.append(f"    {dim} = {idx_str}")
                seen_dims.add(dim)

    out_returns = []
    out_shapes_determined = True
    for i, shape_info in enumerate(out_core_shape_info):
        if not shape_info:
            out_returns.append("()")
        else:
            out_shape_parts = []
            for expr in shape_info:
                expr = _validate_output_expression(expr, seen_dims)
                if expr == 'None':
                    out_shapes_determined = False
                out_shape_parts.append(expr)
            out_str = (
                ', '.join(out_shape_parts)
                + (',' if len(shape_info) == 1 else '')
            )
            lines.append(f'    out_shape_{i} = ({out_str})')
            for j, part in enumerate(out_shape_parts):
                # Validate that all computed out dims are actually
                # non-negative integers. Skip this if the dim is the
                # None sentinel, signaling dim should be resolved by
                # user passing out args.
                if part != 'None':
                    lines.append(
                        f'    if not isinstance(out_shape_{i}[{j}], int)'
                        f' or out_shape_{i}[{j}] < 0:')
                    lines.append('        raise ValueError')
            out_returns.append(f'out_shape_{i}')

    ret_str = ', '.join(out_returns) + (',' if len(out_returns) == 1 else '')
    lines.append(f'    return ({ret_str}), {out_shapes_determined}')

    code_str = '\n'.join(lines)

    dummy_filename = f'<{name}_generated_shape_mapper>'
    linecache.cache[dummy_filename] = (
        len(code_str),
        None,
        code_str.splitlines(True),
        dummy_filename
    )
    compiled_code = compile(code_str, dummy_filename, 'exec')
    namespace = {}
    exec(compiled_code, {}, namespace)
    return namespace['core_shape_mapper']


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
        readonly tuple _in_core_ndims
        readonly tuple _out_core_ndims
        readonly object _core_shape_mapper
        readonly bint _is_gufunc_like

    def __init__(self, in_params, out_params, operation,
                 name='kernel', reduce_dims=True, preamble='',
                 no_return=False, return_tuple=False, **kwargs):
        if not compiler.is_valid_kernel_name(name):
            raise ValueError(
                'Invalid kernel name: "%s"' % name)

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

        self._is_gufunc_like = False
        self._core_shape_mapper = None
        if not all(
                x.core_ndim == 0 for x in self.in_params + self.out_params
        ):
            self._is_gufunc_like = True
            in_core_shape_info = [p.core_shape for p in self.in_params]
            out_core_shape_info = [p.core_shape for p in self.out_params]
            self._core_shape_mapper = _make_core_shape_mapper(
                in_core_shape_info, out_core_shape_info, name
            )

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
        cdef Py_ssize_t size
        cdef tuple in_types, out_types, out_shapes
        cdef KernelArguments kargs
        cdef shape_t shape

        size = kwargs.pop('size', -1)
        stream = kwargs.pop('stream', None)
        block_size = kwargs.pop('block_size', 128)
        if len(kwargs):
            raise TypeError('Wrong arguments %s' % kwargs)
        if block_size <= 0:
            raise ValueError('block_size must be greater than zero')

        for arg in args:
            if hasattr(arg, '__cupy_override_elementwise_kernel__'):
                return arg.__cupy_override_elementwise_kernel__(
                    self, *args, **kwargs)

        dev_id = device.get_device_id()

        kargs = KernelArguments.create(
            self.nin, self.nout, args, None, None, False, dev_id, self.name)

        if not self._is_gufunc_like:
            if size != -1:
                shape.assign(1, size)
            kargs.find_and_apply_shape(
                self.params, shape, shape_fixed=size != -1)
        else:
            if size != -1:
                raise ValueError(
                    'size is not supported for gufunc-like kernels')
            kargs.find_and_apply_shape_gu(self.params, shape)

        # Find parameter types after extracting dtypes.
        in_ndarray_types, out_ndarray_types = kargs.get_ndarray_dtypes()
        in_types, out_types, type_map = self._decide_params_type(
            in_ndarray_types, out_ndarray_types)

        if not self._is_gufunc_like:
            kargs.create_out_args_with_params(
                out_types, self.out_params, size != -1, shape)
        else:
            out_shapes = self._resolve_shapes(
                kargs.in_args, kargs.out_args, shape)
            kargs.create_out_args_with_params_gu(
                out_types, self.out_params, out_shapes)

        ret = None
        if not self.no_return:
            ret = kargs.result(self.return_tuple)

        if _contains_zero(shape):
            return ret

        kargs.finalize_scalars(in_types)

        if self.reduce_dims and not self._is_gufunc_like:
            shape = _reduce_dims(kargs.args, self.params, shape)

        indexer = _carray._indexer_init(shape)
        kargs.set_indexer(indexer)

        if not self._is_gufunc_like:
            arginfos = _get_arginfos(kargs.args)
        else:
            core_ndims = (p.core_ndim for p in self.params)
            arginfos = _get_arginfos(kargs.args, core_ndims=core_ndims)
        kern = self._get_elementwise_kernel(dev_id, arginfos, type_map)
        kern.linear_launch(indexer.size, kargs.args, shared_mem=0,
                           block_max_size=block_size, stream=stream)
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

    cpdef function.Function _get_elementwise_kernel(
            self, int dev_id, tuple arginfos, _TypeMap type_map):
        key = (
            dev_id,
            arginfos,
            type_map)
        kern = self._elementwise_kernel_memo.get(key, None)
        if kern is not None:
            return kern
        kern = _get_elementwise_kernel(
            arginfos, type_map, self.params, self.operation,
            self.name, self.preamble, **self.kwargs)

        # Store the compiled kernel in the cache.
        # Potentially overwrite a duplicate cache entry because
        # _get_elementwise_kernel() may include IO wait.
        in_types = []
        for x in arginfos:
            if x.type is cupy.ndarray:
                in_types.append(cupy.dtype(x.dtype))
        in_types = tuple(in_types)
        if in_types not in self._cached_codes:
            code = _get_elementwise_kernel_code(
                arginfos, type_map, self.params, self.operation,
                self.name, self.preamble, **self.kwargs)
            self._cached_codes[in_types] = code
        kern = self._elementwise_kernel_memo.setdefault(key, kern)
        return kern

    cdef tuple _resolve_shapes(
        self, list in_args, list out_args, shape_t& batch_shape
    ):
        """Returns expected output shapes for gufunc-like case."""
        cdef list in_core_shapes = []
        cdef tuple out_core_shapes
        cdef tuple batch_shape_tuple
        cdef ParameterInfo p

        for a, p in zip(in_args, self.in_params):
            if not isinstance(a, _ndarray_base) or p.core_ndim == 0:
                in_core_shapes.append(())
            else:
                in_core_shapes.append(a.shape[-p.core_ndim:])

        out_core_shapes, out_shapes_determined = self._core_shape_mapper(
            tuple(in_core_shapes))
        batch_shape_tuple = tuple(batch_shape)

        if out_shapes_determined:
            return tuple(
                batch_shape_tuple + expected_core_shape
                for expected_core_shape in out_core_shapes)

        # Resolve output-only dimension variables from supplied outputs.
        inferred_dims = {}
        for expected_shape, p, out_arg in zip(
                out_core_shapes, self.out_params, out_args):
            if None not in expected_shape or out_arg is None:
                continue

            if not isinstance(out_arg, _ndarray_base):
                raise TypeError(
                    'Output arguments type must be cupy.ndarray')
            if out_arg.ndim < p.core_ndim:
                raise ValueError('Out shape is mismatched')

            out_core_shape = out_arg.shape[-p.core_ndim:]
            for name, dim, size in zip(
                    p.core_shape, expected_shape, out_core_shape):
                if dim is None:
                    if name in inferred_dims and inferred_dims[name] != size:
                        raise ValueError(
                            f'Inconsistent output core dimension: {name}')
                    inferred_dims[name] = size

        result = []
        for expected_shape, p in zip(out_core_shapes, self.out_params):
            resolved_shape = []
            for name, dim in zip(p.core_shape or (), expected_shape):
                if dim is None:
                    if name not in inferred_dims:
                        raise RuntimeError(
                            'Out shape is indeterminate and no explicit '
                            'out argument was passed.')
                    dim = inferred_dims[name]
                resolved_shape.append(dim)

            result.append(batch_shape_tuple + tuple(resolved_shape))

        return tuple(result)

    @property
    def cached_codes(self):
        """Returns a dict that has input types as keys and codes values.

        This property method is for debugging purpose.
        The return value is not guaranteed to keep backward compatibility.
        """
        if len(self._cached_codes) == 0:
            warnings.warn(
                'No codes are cached because compilation is deferred until '
                'the first function call.')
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


cdef str fix_cast_expr(src_type, dst_type, str expr):
    src_kind = get_dtype(src_type).kind
    dst_kind = get_dtype(dst_type).kind
    if src_kind == dst_kind:
        return expr
    if src_kind == 'b':
        # HIP has an issue with bool conversions detailed below
        if runtime._is_hip_environment:
            return f'_hip_bool_cast({expr})'
        else:
            return f'({expr}) ? 1 : 0'
    if src_kind == 'c':
        if dst_kind == 'b':
            return f'({expr}) != {_scalar.get_typename(src_type)}()'
        else:  # dst_kind in 'iuf' (int, uint, float)
            return f'({expr}).real()'
    return expr


cdef function.Function _get_ufunc_kernel(
        tuple in_types, tuple out_types, routine, tuple arginfos,
        bint has_where, params,
        name, preamble, loop_prep):
    cdef _ArgInfo arginfo
    cdef str str_type, str_var

    offset_where = len(in_types)
    offset_out = offset_where
    if has_where:
        offset_out += 1

    types = []
    op = []
    if has_where:
        arginfo = arginfos[offset_where]
        if arginfo.is_ndarray():
            op.append('if(!_raw__where[_ind.get()]) continue;')
        else:
            op.append('if(!_where) continue;')
    for i, x in enumerate(in_types):
        str_var = 'in%d' % i
        str_type = str_var + '_type'
        types.append((str_type, x))
        arginfo = arginfos[i]
        if arginfo.is_ndarray():
            op.append('const {} {}({});'.format(
                str_type,
                str_var,
                fix_cast_expr(arginfo.dtype, x, f'_raw_{str_var}[_ind.get()]')
            ))

    out_op = []
    for i, x in enumerate(out_types):
        str_var = 'out%d' % i
        str_type = str_var + '_type'
        types.append((str_type, x))
        arginfo = arginfos[i + offset_out]
        op.append(f'{str_type} {str_var};')
        out_op.append('{} = {};'.format(
            f'_raw_{str_var}[_ind.get()]',
            fix_cast_expr(x, arginfo.dtype, str_var)
        ))

    type_map = _TypeMap(tuple(types))

    op.append(routine)
    op.append(';')
    op.extend(out_op)
    operation = '\n'.join(op)
    # HIP/ROCm 4.3 has an issue with ifs and ternary operators
    #
    # int bool(int x) {
    #     if (x != 0) return 1;
    #     return 0;
    # }
    #
    # bool(5) == 1;  //false
    # bool(5) == 5;  //true
    #
    # also it simplifies  (a ? 1 : 0)  directly to a, and yields
    # an incorrect value
    if runtime._is_hip_environment:
        preamble += """
        __device__ int _hip_bool_cast(long long int x) {
            volatile int a = 1;
            if (x == 0) a = 0;
            return a;
        }
        """
    # Use C++17 for xsf special function library.
    # Note: Cython only allows omitting trailing keyword arguments
    # so after_loop must be included here even though it is taking
    # the default value. See https://github.com/cython/cython/issues/1630.
    return _get_simple_elementwise_kernel(
        params, arginfos, operation, name, type_map, preamble,
        loop_prep=loop_prep, after_loop='', options=("--std=c++17",))


cdef inline int _get_kind_score(kind) except -1:
    if issubclass(kind, numpy.bool_):
        return 0
    if issubclass(kind, numpy.integer):
        return 1
    if issubclass(kind, numpy.inexact):
        return 2
    # unknown type, assume higher score
    return 3


cdef inline bint _check_should_use_weak_scalar(
        tuple in_types, tuple weaks) except? -1:
    """The promotion strategy of finding the first matching loop is not
    equipped to deal with correct promotion when mixing weak scalars and
    arrays/strong types.
    To fix this we (also NumPy when it uses this strategy) check if the scalars
    have a higher kind and do not use them if they do.

    This prevents e.g. `uint8(1) + 0.` from picking a float64 loop.
    """
    cdef int kind, max_array_kind, max_scalar_kind
    cdef bint all_scalars_or_arrays

    max_array_kind = -1
    max_scalar_kind = -1
    for in_t, weak in zip(in_types, weaks):
        if weak is False:
            kind = _get_kind_score(in_t.type)  # kind score uses scalar type
            max_array_kind = max(max_array_kind, kind)
        elif weak is int:
            max_scalar_kind = max(max_scalar_kind, 1)
        else:  # float or complex
            max_scalar_kind = max(max_scalar_kind, 2)

    all_scalars_or_arrays = max_scalar_kind == -1 or max_array_kind == -1

    return not all_scalars_or_arrays and max_array_kind >= max_scalar_kind


cdef class ufunc:

    """Universal function.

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
        readonly object name
        readonly _Ops _ops  # normal routines
        # routines based on explicitly given output dtype
        readonly _Ops _out_ops
        readonly object _preamble
        readonly object _loop_prep
        readonly object _default_casting
        readonly object _cutensor_op
        readonly int _cutensor_alpha
        readonly int _cutensor_gamma
        readonly str _scatter_op
        readonly tuple _params
        readonly tuple _params_with_where
        readonly dict _routine_cache
        readonly dict _kernel_memo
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

        if cutensor_op is not None and cuda_cutensor is not None:
            self._cutensor_op, self._cutensor_alpha, self._cutensor_gamma = (
                getattr(cuda_cutensor, cutensor_op[0]),
                cutensor_op[1], cutensor_op[2])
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
        for arg in args:
            if hasattr(arg, '__cupy_override_elementwise_kernel__'):
                return arg.__cupy_override_elementwise_kernel__(
                    self, *args, **kwargs)

        if _fusion_thread_local.is_fusing():
            return _fusion_thread_local.call_ufunc(self, *args, **kwargs)

        cdef KernelArguments kargs
        cdef function.Function kern
        cdef int dev_id
        cdef list launch_args
        cdef tuple arginfos, prepared_args
        cdef _carray.Indexer indexer
        cdef shape_t shape

        out = kwargs.pop('out', None)
        where = kwargs.pop('_where', None)
        dtype = kwargs.pop('dtype', None)
        # Note default behavior of casting is 'same_kind' on numpy>=1.10
        casting = kwargs.pop('casting', self._default_casting)
        if dtype is not None:
            dtype = get_dtype(dtype)
        if kwargs:
            raise TypeError('Wrong arguments %s' % kwargs)

        dev_id = device.get_device_id()

        kargs = KernelArguments.create(
            self.nin, self.nout, args, out, where, True, dev_id, self.name)

        # Keep the original input as the subclass initialization template,
        # before broadcasting replaces it with a view.
        def issubclass1(cls, classinfo):
            return issubclass(cls, classinfo) and cls is not classinfo
        subtype = cupy.ndarray
        template = None
        for i in range(self.nin):
            in_arg = kargs.get_in(i)
            in_arg_type = type(in_arg)
            if issubclass1(in_arg_type, cupy.ndarray):
                subtype = in_arg_type
                template = in_arg
                break

        kargs.find_and_apply_shape(None, shape, shape_fixed=False)

        if (self._cutensor_op is not None
                and _accelerator.ACCELERATOR_CUTENSOR in
                _accelerator._elementwise_accelerators):
            if (self.nin == 2 and self.nout == 1 and
                    isinstance(kargs.get_in(0), _ndarray_base) and
                    isinstance(kargs.get_in(1), _ndarray_base)):
                import cupyx.cutensor
                ret = cupyx.cutensor._try_elementwise_binary_routine(
                    kargs.get_in(0), kargs.get_in(1), dtype,
                    kargs.get_out(0),
                    self._cutensor_op,
                    self._cutensor_alpha,
                    self._cutensor_gamma,
                )
                if ret is not None:
                    return ret

        # TODO(seberg): Refactor to not fetch in_args
        op = self._ops.guess_routine(
            self.name, self._routine_cache, kargs.in_args, dtype,
            self._out_ops)

        core_in_dtypes, core_out_dtypes = op.resolve_dtypes(
            kargs.in_args, kargs.out_args)
        kargs.create_out_args_with_types(
            core_out_dtypes, casting, shape, subtype, template)

        ret = kargs.result(self.nout > 1)

        if _contains_zero(shape):
            return ret

        kargs.finalize_scalars(core_in_dtypes)

        prepared_args = None
        if shape.size() > 1 and not kargs.has_where:
            # Exclude the reserved indexer slot from the operand list.
            prepared_args = _get_contiguous_ufunc_args(
                kargs.args, len(kargs.args) - 1)
        if prepared_args is None:
            _params = (self._params_with_where if kargs.has_where
                       else self._params)
            shape = _reduce_dims(kargs.args, _params, shape)
            indexer = _carray._indexer_init(shape)
            kargs.set_indexer(indexer)
            arginfos = _get_arginfos(kargs.args)
            launch_args = kargs.args
        else:
            indexer, arginfos, launch_args = prepared_args

        kern = self._get_ufunc_kernel(
            core_in_dtypes, core_out_dtypes, dev_id, op, arginfos,
            kargs.has_where)
        # Keep kargs alive: packed CArray arguments do not own array data.
        kern.linear_launch(indexer.size, launch_args)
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

    def outer(self, A, B, **kwargs):
        """Apply the ufunc operation to all pairs of elements in A and B.

        .. seealso::
           :meth:`numpy.ufunc.outer`

        """
        A = core.array(A)
        B = core.array(B)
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
        """
        if self.name == 'cupy_add':
            return array.sum(axis, dtype, out, keepdims)
        if self.name == 'cupy_multiply':
            return array.prod(axis, dtype, out, keepdims)
        raise NotImplementedError(f'`{self.name}.reduce` is not supported yet')

    def accumulate(self, array, axis=0, dtype=None, out=None):
        """Accumulate ``array`` applying ufunc.

        .. seealso::
           :meth:`numpy.ufunc.accumulate`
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

    def __init__(
            self, tuple in_types, tuple out_types, object routine,
            object error_func, object resolution_func):
        if error_func is None:
            assert routine is not None
        else:
            assert callable(error_func)
        self.in_types = in_types
        self.out_types = out_types
        self.nin = internal.safe_int_len(in_types)
        self.nout = internal.safe_int_len(out_types)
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
        # Build in_types in-place to avoid the list indirection.
        cdef Py_ssize_t i
        cdef tuple in_types = cpython.PyTuple_New(len(in_args))

        if dtype is None:
            for i, a in enumerate(in_args):
                # Keep strong dtypes intact; Python types mark weak scalars.
                # Single input ufuncs ignore the "weak" (for integer handling).
                if type(a) is _scalar.CScalar:
                    weak_t = (<_scalar.CScalar>a).weak_t
                    if weak_t is not False and len(in_args) > 1:
                        t = weak_t
                    else:
                        t = (<_scalar.CScalar>a).descr
                elif isinstance(a, _ndarray_base):
                    t = (<_ndarray_base>a).dtype
                    weak_t = False
                else:
                    raise RuntimeError(f"Need array or CScalar got {type(a)}")

                cpython.Py_INCREF(t)
                cpython.PyTuple_SetItem(in_types, i, t)

            op = cache.get(in_types, NotImplemented)
            if op is NotImplemented:
                weaks = tuple([t[0] if type(t) is tuple else False
                               for t in in_types])

                # Guessing the routine uses the weaks information separately.
                in_types_noweak = tuple([
                    ((<tuple>t)[1] if type(t) is tuple else t)
                    for t, a in zip(in_types, in_args)
                ])

                op = self._guess_routine_from_in_types(in_types_noweak, weaks)
                cache[in_types] = op
        else:
            op = cache.get(dtype, NotImplemented)
            if op is NotImplemented:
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

        # If we reach here, NumPy let's weak-integers just be handled as int64
        # and not uint64. May also need ignore weaks for the linear search.
        if weaks is not None:
            in_types = tuple([t if w is not int else numpy.int64
                              for t, w in zip(in_types, weaks)])
            if not _check_should_use_weak_scalar(in_types, weaks):
                weaks = (False,) * len(in_types)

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
