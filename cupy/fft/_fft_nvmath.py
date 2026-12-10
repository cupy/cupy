"""nvmath-python FFT backend for cupy.fft.

On CUDA-Python builds (CUPY_USE_CUDA_PYTHON), eligible public cupy.fft calls
are dispatched here to run via stateful nvmath.fft.FFT objects cached in
CuPy's per-thread, per-device PlanCache.

Plan lifecycle and caching
--------------------------
CachedFFT adapts nvmath.fft.FFT to PlanCache:
- Opts into explicit disposal via free().
- Releases workspaces and input references after every launch.
- Keeps cached plans stream-local (avoiding cross-stream contention, see
  cupy/cupy#8079) and separate from native Plan1d/PlanNd entries.

Normalization
-------------
nvmath transforms are unnormalized.
- When cuFFT >= 11.3 and the plan cache is enabled, scaling is fused into a
  cuFFT LTO-IR store callback (_nvmath_scaling.cu).
- Otherwise, scaling runs post-execution (out /= divisor) on a shared
  unscaled plan.

Fallback policy
---------------
For known gaps including the following, execution falls back silently to
CuPy's native path:
- Resizing (n / s that differ from the default transform shape)
- Misaligned R2C inputs
- R2C/C2R over more than 3 axes, or length-1 C2R last axis
- Invalid or repeated axes, or invalid s
- Multi-GPU execution, cuFFT callback managers, or active explicit plans
- CUDA stream capture (CUDA graphs)

Unexpected nvmath rejections during keying or planning emit a RuntimeWarning
and fall back.
"""

from __future__ import annotations

import enum
from functools import cache, lru_cache
import math
import operator
from pathlib import Path
import sys
import threading
import warnings

import numpy
from nvmath.bindings import cufft as nvmath_cufft
import nvmath.fft as nvmath_fft

import cupy
from cupy.fft import _fft, config
from cupy.fft._cache import get_plan_cache


_VALID_NORMS = ('backward', 'ortho', 'forward')
_DIRECTIONS = {
    'forward': nvmath_fft.FFTDirection.FORWARD,
    'inverse': nvmath_fft.FFTDirection.INVERSE,
}
_CALLBACK_TYPES = {
    numpy.dtype(numpy.float32): 0,
    numpy.dtype(numpy.float64): 1,
    numpy.dtype(numpy.complex64): 2,
    numpy.dtype(numpy.complex128): 3,
}
_compile_lock = threading.Lock()


@cache
def _get_fft_options(fft_type, inplace):
    # nvmath never mutates FFTOptions, so reusing instances across plans is
    # safe. last_axis_parity='even' matches NumPy/CuPy's default C2R output
    # length 2 * (m - 1) (ignored for C2C/R2C);
    # result_layout='optimized' lets cuFFT pick its fastest output layout.
    # TODO(odd C2R lengths): add a parity argument; see _try_use_nvmath.
    return nvmath_fft.FFTOptions(
        fft_type=fft_type,
        inplace=inplace,
        last_axis_parity='even',
        result_layout='optimized',
    )


class _Scaling(enum.IntEnum):
    """Normalization mode applied on top of unnormalized nvmath transforms."""

    NONE = 0
    N = 1
    SQRT_N = 2

    @classmethod
    def from_norm(cls, norm, fft_direction):
        if norm == 'ortho':
            return cls.SQRT_N
        # 'forward' scales forward transforms, 'backward' inverse ones.
        if (norm == 'forward') == (fft_direction == 'forward'):
            return cls.N
        return cls.NONE

    def get_normalization_divisor(self, fft_type, shape, axes):
        """Normalize over logical transform axes, excluding batches."""
        if self is _Scaling.NONE:
            return 1
        size = 1
        for axis in axes:
            size *= shape[axis]
        if fft_type == 'C2R':
            # With the default output length (even parity), m packed values
            # encode a real axis of length 2 * (m - 1).
            # TODO(odd C2R lengths): divide by n; see _try_use_nvmath.
            packed = shape[axes[-1]]
            size = size // packed * (2 * (packed - 1))
        return math.sqrt(size) if self is _Scaling.SQRT_N else size


@cache
def _supports_lto_callbacks():
    """Standard LTO callbacks require cuFFT 11.3 (CUDA 12.6U2)."""
    return nvmath_cufft.get_version() >= 11300


@cache
def _get_scaling_ltoir(dtype, arch):
    """Return the store callback's LTO-IR for an output dtype and arch."""
    from cupy.cuda import compiler

    source = Path(__file__).with_name('_nvmath_scaling.cu').read_text()
    options = (
        '--std=c++17',
        f'-DCUPY_FFT_CALLBACK_TYPE={_CALLBACK_TYPES[dtype]}',
    )
    # Only avoids compiling the same entry twice on concurrent first calls,
    # which @cache does not prevent.
    with _compile_lock:
        return compiler._compile_module_with_cache(
            source, options, arch=arch, to_ltoir=True)


def _get_result_dtype(input_dtype, fft_type):
    """Return the FFT output dtype for a cuFFT-native input dtype."""
    if fft_type == 'R2C':
        return numpy.dtype(f'c{input_dtype.itemsize * 2}')
    if fft_type == 'C2R':
        return numpy.dtype(f'f{input_dtype.itemsize // 2}')
    return input_dtype


def _get_scaling_epilog(dtype, divisor):
    """Return a scaling epilog callback and its reciprocal scale factor
    (in output precision) for the current device and stream.

    .. note::
        The callback only holds a raw pointer to the scalar, so the caller
        must keep the scalar alive while the callback is in use. The divisor
        is assumed valid and is not checked here.
    """
    from cupy.cuda import compiler

    ltoir = _get_scaling_ltoir(dtype, compiler._get_arch())
    scalar = cupy.full(1, 1.0 / divisor, dtype=numpy.finfo(dtype).dtype)
    epilog = nvmath_fft.DeviceCallable(ltoir=ltoir, data=scalar.data.ptr)
    return epilog, scalar


class CachedFFT(nvmath_fft.FFT):
    """Wraps nvmath.fft.FFT so it can be stored in CuPy's PlanCache.

    nvmath.fft.FFT must be freed explicitly via free() rather than relying on
    garbage collection, and releases its workspace after each launch. This
    subclass hooks into PlanCache cleanup and reports zero workspace bytes so
    eviction is controlled by the cache's plan-count limit.
    """

    # How PlanCache.show_info() labels these entries, alongside the Plan1d
    # and PlanNd labels it uses for CuPy's own plans.
    _cupy_fft_cache_name = 'nvmath FFT'

    def _cupy_fft_cache_cleanup(self):
        """Release resources when PlanCache relinquishes ownership."""
        self.free()

    @property
    def gpus(self):
        """Identify this as a single-device plan to PlanCache."""
        return None

    @property
    def work_area(self):
        """Exclude released nvmath workspaces from memory accounting."""
        return None


def _normalize_axes(ndim, axes, s=None):
    """Return axes as non-negative ints, or None to fall back to native.

    ``axes`` must be None or a tuple or list of distinct ints in
    [-ndim, ndim). ``s`` is the requested shape, as in
    :func:`numpy.fft.fftn` (``(n,)`` for 1-D); only its type and length are
    checked. With ``axes=None``, ``s`` selects the last ``len(s)`` axes, as in
    NumPy.
    For ``ndim=3``:

    - ``axes=None`` gives ``(0, 1, 2)``.
    - ``axes=None, s=(8, None)`` gives ``(1, 2)``.
    - ``axes=(-1, 0), s=(8, None)`` gives ``(2, 0)``.
    - ``axes=(0, 0)`` and ``axes=(0, 1), s=(8,)`` give None.

    On None, native CuPy raises for bad arguments and handles repeated axes,
    which nvmath does not support.
    """
    # Only accept a tuple or list; leave any other s to native CuPy.
    if s is not None and type(s) not in (tuple, list):
        return None
    if axes is None:
        naxes = ndim if s is None else len(s)
        return tuple(range(ndim - naxes, ndim)) if naxes <= ndim else None
    if type(axes) not in (tuple, list):
        return None
    # One s entry per axis; otherwise native CuPy raises, as NumPy does.
    if s is not None and len(s) != len(axes):
        return None
    try:
        return _normalize_axes_cached(ndim, *axes)
    except TypeError:  # Unhashable element, such as an ndarray.
        return None


# Unpacked so typed=True keys on each axis's type (1.0 must not hit 1).
@lru_cache(maxsize=128, typed=True)
def _normalize_axes_cached(ndim, *axes):
    try:
        axes = tuple(map(operator.index, axes))
    except TypeError:
        return None
    if any(not -ndim <= axis < ndim for axis in axes):
        return None
    axes = tuple(axis % ndim for axis in axes)
    return axes if len(set(axes)) == len(axes) else None


def _is_default_shape(shape, s, axes, fft_type):
    """Return whether every entry of ``s`` is None or its default length.

    The default is the input length, except for C2R, where ``s[-1]`` is the
    output length and defaults to ``2 * (m - 1)`` for ``m`` inputs. Entries
    that are not ints return False, leaving them to native CuPy. For example:

    - C2C, ``shape=(4, 16)``, ``axes=(0, 1)``: ``s=(None, 16)`` gives True,
      ``s=(4, 8)`` gives False.
    - C2R, ``shape=(4, 9)``, ``axes=(1,)``: ``s=(16,)`` gives True,
      ``s=(17,)`` gives False.
    """
    last = len(axes) - 1
    for i, (size, axis) in enumerate(zip(s, axes)):
        if size is None:
            continue
        try:
            size = operator.index(size)
        except TypeError:
            return False
        default = shape[axis]
        if fft_type == 'C2R' and i == last:
            default = 2 * (default - 1)
        if size != default:
            return False
    return True


@cache
def _cuda_execution(device_id):
    # ExecutionCUDA is immutable; cache per device to avoid per-call overhead.
    return nvmath_fft.ExecutionCUDA(device_id=device_id)


@lru_cache(maxsize=512)
def _create_key_from_metadata(
        operand_shape, operand_strides, operand_dtype, operand_device_id,
        axes, fft_type, execution_device_id, overwrite):
    """Return ``(key, dtype, permutation, axes, options, copied)`` for an
    operand.

    Promoted, cross-device, or non-positive-stride operands, and layouts
    nvmath rejects, are copied C-contiguous as ``transpose(permutation)`` to
    the execution device, with the FFT axes innermost; ``permutation`` is
    None when no transpose is needed. C2C runs in place on copies, and on
    operands that ``overwrite`` allows to be overwritten.

    Returns None, after warning, if nvmath does not support the operand. Key
    creation depends only on these arguments, so caching the None warns once
    per operand kind. A warning filter that raises skips the cache instead.
    """
    try:
        return _create_key_from_metadata_uncached(
            operand_shape, operand_strides, operand_dtype, operand_device_id,
            axes, fft_type, execution_device_id, overwrite)
    except Exception as e:
        _warn_fallback(
            f'nvmath-python rejected this FFT, so it will run on CuPy native '
            f'cuFFT plans instead: {e!r}. Later calls with the same shape, '
            f'strides and dtype will use the native path without warning.')
        return None


_FFT_DIR = Path(__file__).parent


def _warn_fallback(message):
    # Chunked execution nests calls, so no fixed stacklevel reaches the
    # caller; point at the first frame outside cupy.fft instead.
    # TODO: when cupyx.scipy.fft dispatches to nvmath, skip its frames too so
    # its fallback warnings point at user code.
    frame = sys._getframe(1)
    stacklevel = 2
    while (frame is not None
           and Path(frame.f_code.co_filename).parent == _FFT_DIR):
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(message, RuntimeWarning, stacklevel=stacklevel)


def _create_key_from_metadata_uncached(
        operand_shape, operand_strides, operand_dtype, operand_device_id,
        axes, fft_type, execution_device_id, overwrite):
    """Build an nvmath metadata key and any copy permutation needed.

    Three paths are possible:
    1. Direct: same dtype, same device, positive strides on non-unit axes,
       and accepted by nvmath (copied=False, permutation=None).
    2. Layout-rejected copy: nvmath raises UnsupportedLayoutError with the
       (permutation, axes) needed for a C-contiguous copy.
    3. Mandatory copy: dtype promotion, cross-device operand, or a
       non-positive stride requires a copy anyway, so we pick a cuFFT-friendly
       permutation up front and do the transpose and cast in one copy.

    Returns (key, dtype, permutation, axes, options, copied).
    """
    execution = _cuda_execution(execution_device_id)
    input_dtype = numpy.dtype(_fft._output_dtype(operand_dtype, fft_type))
    # nvmath does not support zero or negative strides (e.g. broadcast or
    # reversed views); length-1 axes never step so their stride is ignored.
    nonpositive_stride = any(
        dim > 1 and stride <= 0
        for dim, stride in zip(operand_shape, operand_strides))
    can_use_directly = (
        input_dtype == operand_dtype
        and operand_device_id == execution_device_id
        and not nonpositive_stride
    )
    if can_use_directly:
        # Try passing the operand directly to nvmath without copying.
        options = _get_fft_options(
            fft_type, inplace=overwrite and fft_type == 'C2C')
        try:
            key = nvmath_fft.FFT.create_key_from_metadata(
                'cupy', operand_shape, input_dtype, execution_device_id,
                strides=operand_strides,
                strides_in_bytes=True, axes=axes, options=options,
                execution=execution)
            return key, input_dtype, None, axes, options, False  # not copied
        except nvmath_fft.UnsupportedLayoutError as e:
            permutation = tuple(e.permutation)
            axes = tuple(e.axes)
    else:
        # The operand must be copied anyway. Put batch axes (0) first,
        # FFT axes (1) last, and keep axes[-1] last (2) for R2C/C2R so the
        # copy is contiguous for cuFFT in one pass. Sort each group by
        # descending stride so copies stay cheap and equivalent layouts share
        # plans.
        ndim = len(operand_shape)
        last = None if fft_type == 'C2C' else axes[-1]
        permutation = tuple(sorted(
            range(ndim),
            key=lambda axis: (
                2 if axis == last else (1 if axis in axes else 0),
                -abs(operand_strides[axis]),
            ),
        ))
        axes = tuple(range(ndim - len(axes), ndim))
        if permutation == tuple(range(ndim)):
            permutation = None
    shape = (operand_shape if permutation is None
             else tuple(operand_shape[axis] for axis in permutation))
    # The copy is private, so C2C, the only type nvmath runs in place, can
    # overwrite it to avoid an extra output allocation.
    options = _get_fft_options(fft_type, inplace=fft_type == 'C2C')
    # Omitted strides describe a C-contiguous layout.
    key = nvmath_fft.FFT.create_key_from_metadata(
        'cupy', shape, input_dtype, execution_device_id,
        axes=axes, options=options,
        execution=execution)
    return key, input_dtype, permutation, axes, options, True  # copied


def _invert_permutation(permutation):
    """Return the inverse permutation that restores original axis order."""
    inverse = [None] * len(permutation)
    for new_axis, old_axis in enumerate(permutation):
        inverse[old_axis] = new_axis
    return tuple(inverse)


def _execute_in_chunks(operand, axes, norm, fft_direction):
    """Run a C2C FFT over more than 3 axes as batched FFTs of up to 3 axes.

    The norm applies per chunk, since chunk divisors multiply to the total.
    Axes are taken innermost first. Chunk 0 is non-empty and out-of-place, so
    it always writes a private result that later chunks transform in place.
    """
    # Run the most contiguous axes first; break stride ties by axis index.
    axes = sorted(axes, key=lambda axis: (abs(operand.strides[axis]), axis))
    out = operand
    for start in range(0, len(axes), 3):
        # C2C axes commute; canonical ascending order improves plan reuse.
        chunk_axes = tuple(sorted(axes[start:start + 3]))
        # Chunk 0 allocates a private buffer; later chunks run in place on it.
        result = _try_use_nvmath(
            out, None, chunk_axes, norm,
            fft_type='C2C', fft_direction=fft_direction,
            overwrite_operand=out is not operand)
        if result is None:
            if out is operand:
                return None
            # Finish natively, which also applies the norm per axis. out is a
            # private intermediate here, so it may be overwritten.
            cufft = cupy.cuda.cufft  # lazy import
            direction = (cufft.CUFFT_FORWARD if fft_direction == 'forward'
                         else cufft.CUFFT_INVERSE)
            return _fft._fft(out, None, tuple(axes[start:]), norm, direction,
                             overwrite_x=True)
        out = result
    return out


def _try_use_nvmath(
        operand, s, axes, norm, *, fft_type, fft_direction,
        overwrite_operand=False):
    """Execute with nvmath, or return None to use CuPy's native path.

    ``s`` and ``axes`` follow :func:`numpy.fft.fftn`. ``overwrite_operand``
    lets C2C run in place on ``operand``; only private intermediates may set
    it.

    Shape changes, misaligned real inputs, multi-GPU execution, callbacks,
    explicit plans and CUDA stream capture fall back silently. Anything nvmath
    rejects while building or planning also falls back, but warns, since which
    operands, dtypes and layouts nvmath accepts is nvmath's to decide and
    changes between versions. Failures once the plan is live propagate instead:
    see the comments on those blocks.

    Fused plans are keyed by their divisor, so plans are shared only when they
    scale identically. Callback preparation happens only on a plan miss;
    compiled code is reusable across divisors. User callback contexts remain
    native.
    """
    # --- 1. Fall back early for native-only options ---
    if type(operand) is not cupy.ndarray:
        # nvmath-python only supports native cupy.ndarray, not subclasses.
        return None
    if operand.size == 0:
        # Empty arrays are handled on CuPy's native path.
        return None
    if config.devices is not None:
        # CuPy's configured multi-GPU execution remains on the native path.
        return None
    if config.get_current_callback_manager() is not None:
        # cuFFT callbacks are supported only by CuPy's native plans.
        return None

    # Avoid importing cupy.cuda.cufft on the nvmath hot path: an active plan
    # context manager is only possible if cufft is already loaded.
    cufft = sys.modules.get('cupy.cuda.cufft')
    if cufft is not None and cufft.get_current_plan() is not None:
        return None

    stream = cupy.cuda.get_current_stream()
    if stream.is_capturing():
        # nvmath-python does not support CUDA stream capture: eager workspace
        # release and capture-recorded compute events break graph replay and
        # plan cleanup.
        return None

    # --- 2. Normalize and validate the transform axes and shape ---
    axes = _normalize_axes(operand.ndim, axes, s)
    if axes is None:
        return None
    # 1-D calls without n pass (None,); skip the per-entry check for them.
    # Test with `is`, since == on an array entry may raise.
    if (s is not None and not (len(s) == 1 and s[0] is None)
            and not _is_default_shape(operand.shape, s, axes, fft_type)):
        # TODO: pad and crop the operand here to run resizing n/s on nvmath.
        return None
    if not axes:
        # Empty axes is a no-op for C2C; let native CuPy raise for R2C/C2R.
        return operand if fft_type == 'C2C' else None
    if len(axes) > 3:
        # nvmath-python supports at most 3 axes per plan; split larger C2C
        # FFTs into chunks of up to 3 axes and fall back for R2C/C2R.
        if fft_type == 'C2C':
            return _execute_in_chunks(operand, axes, norm, fft_direction)
        else:
            # TODO: support chunked execution for R2C/C2R over >3 axes.
            return None

    if fft_type == 'C2R' and operand.shape[axes[-1]] <= 1:
        # A length-1 last axis gives 2 * (1 - 1) = 0 outputs; let native CuPy
        # raise.
        # TODO(odd C2R lengths): nvmath takes no n/s and assumes an even
        # output length. To support an odd output length n (s[-1]), resize
        # the input to n // 2 + 1 values, pass last_axis_parity='odd' (a new
        # _get_fft_options argument, also keyed in _create_key_from_metadata),
        # divide by n in _Scaling, and allow n == 1 (m == 1) here.
        return None

    # --- 3. Validate norm and direction, and compute scaling ---
    if norm is None:
        norm = 'backward'
    elif norm not in _VALID_NORMS:
        raise ValueError(
            f'Invalid norm value {norm}, should be "backward", "ortho", '
            'or "forward".')

    try:
        direction = _DIRECTIONS[fft_direction]
    except KeyError:
        raise ValueError(
            f'Unsupported FFT direction: {fft_direction!r}') from None

    # Compute divisor from the original shape/axes before section 4 may rebind
    # axes to post-permutation indices.
    scaling = _Scaling.from_norm(norm, fft_direction)
    divisor = scaling.get_normalization_divisor(fft_type, operand.shape, axes)

    # --- 4. Build the plan key, check alignment, and query the cache ---

    # Execute on the current device, as CuPy's other functions do.
    execution_device_id = cupy.cuda.runtime.getDevice()
    result = _create_key_from_metadata(
        operand.shape, operand.strides, operand.dtype,
        operand.data.device_id, axes, fft_type, execution_device_id,
        overwrite_operand)
    if result is None:
        # Rejected by nvmath (already warned); fall back to native CuPy.
        return None
    nvmath_key, dtype, permutation, axes, options, copied = result
    # cuFFT R2C requires alignment to the complex element size (2 * itemsize):
    # 8 bytes for float32, 16 bytes for float64. Checked here because any copy
    # planned above will already be aligned.
    if (fft_type == 'R2C' and not copied
            and operand.data.ptr % (2 * operand.itemsize)):
        # Native CuPy copies misaligned real inputs before execution;
        # nvmath does not.
        return None
    cache = get_plan_cache()
    # Skip LTO callback fusion when the plan cache is disabled: cuFFT's
    # nvJitLink overhead far exceeds a single post-execution scaling pass,
    # so fusion only pays off when the plan is cached and reused.
    fused = (divisor != 1 and cache.is_enabled and _supports_lto_callbacks())

    # NOTE: Keep stateful plans stream-local to avoid concurrent plan/workspace
    # reuse, which is unsafe in CuPy's stream-agnostic cache (cupy/cupy#8079).
    # Metadata and the divisor identify this built-in callback without
    # resolving code or allocating its scalar on warm hits. Unfused scaling
    # shares the unscaled plan.
    key = ('nvmath', stream.ptr, nvmath_key)
    if fused:
        key += (divisor,)
    plan = cache.get(key)
    cache_miss = plan is None

    # --- 5. Copy the input if needed, then create or bind the plan ---
    if permutation is not None:
        # Materialize the copy's layout in one pass with any promotion,
        # matching the C-contiguous metadata the key was built from. This
        # has to happen before the operand is bound to a plan on either the
        # hit or the miss path.
        operand = operand.transpose(permutation).astype(
            dtype, order='C', copy=True)
    elif copied:
        operand = operand.astype(dtype, order='C', copy=True)

    if cache_miss:
        try:
            epilog = scalar = None
            if fused:
                result_dtype = _get_result_dtype(operand.dtype, fft_type)
                epilog, scalar = _get_scaling_epilog(result_dtype, divisor)
            plan = CachedFFT(
                operand,
                axes=axes,
                options=options,
                execution=_cuda_execution(execution_device_id),
                stream=stream,
            )
            # epilog only holds a raw pointer to scalar, so keep a reference
            # on the plan to prevent scalar from being freed while cached.
            plan._cupy_normalization_scalar = scalar
            # Keep the stream alive while cached to avoid its address (part of
            # the key) being reused by a new stream that would hit this plan.
            plan._cupy_stream = stream
            plan.plan(stream=stream, epilog=epilog)
        except Exception as e:
            if plan is not None:
                plan.free()
            _warn_fallback(
                f'nvmath-python rejected this FFT, so it will run on CuPy '
                f'native cuFFT plans instead: {e!r}')
            return None
    else:
        # A cache hit guarantees the operand is compatible with this plan, so
        # unchecked reset is safe. Pass axes explicitly because equivalent
        # layouts with different ranks or transposed axes (e.g. a.T) can share
        # one key.
        plan.reset_operand_unchecked(operand, axes=axes, stream=stream)

    # --- 6. Execute, update the cache, and restore layout ---
    try:
        try:
            # Release workspace right after launch to keep cached plans' memory
            # footprint low and allow caching more plans (CachedFFT.work_area
            # reports None accordingly).
            out = plan.execute(
                direction=direction,
                stream=stream,
                release_workspace=True,
            )
        finally:
            # Drop the plan's reference to the input array once the FFT is
            # launched (or if launch fails) so the cached plan does not keep
            # it alive.
            plan.release_operand()
        if not fused and divisor != 1:
            out /= divisor
    except Exception:
        # On execution failure, free the newly created plan if it has not
        # been added to the cache yet.
        if cache_miss:
            plan.free()
        raise

    if cache_miss:
        if cache.is_enabled:
            try:
                cache[key] = plan
            except Exception:
                # Cache insertion failed (e.g. during LRU eviction), so the
                # plan has no owner and must be freed before re-raising.
                plan.free()
                raise
        else:
            # A disabled cache drops the insertion silently, so the plan has
            # no owner and has to be released here.
            plan.free()

    if permutation is not None:
        # Restore original axis order without copying.
        out = out.transpose(_invert_permutation(permutation))
    return out
