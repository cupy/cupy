from __future__ import annotations

from itertools import combinations

import numpy
import pytest

import cupy
import cupy._core._accelerator as _acc
import cupy.cuda.cutensor
from cupy._core import _cub_reduction
from cupy import testing


@pytest.mark.parametrize("order", ['C', 'F'])
class TestArrayReduction:

    @pytest.fixture(scope='class')
    @classmethod
    def exclude_cutensor(cls):
        # cuTENSOR seems to have issues in handling inf/nan in reduction-based
        # routines, so we use this fixture to skip testing it
        old_routine_accelerators = _acc.get_routine_accelerators()
        old_reduction_accelerators = _acc.get_reduction_accelerators()

        rot_acc = old_routine_accelerators.copy()
        try:
            rot_acc.remove(_acc.ACCELERATOR_CUTENSOR)
        except ValueError:
            pass
        _acc.set_routine_accelerators(rot_acc)

        red_acc = old_reduction_accelerators.copy()
        try:
            red_acc.remove(_acc.ACCELERATOR_CUTENSOR)
        except ValueError:
            pass
        _acc.set_reduction_accelerators(red_acc)

        yield

        _acc.set_routine_accelerators(old_routine_accelerators)
        _acc.set_reduction_accelerators(old_reduction_accelerators)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_all(self, xp, dtype, order):
        a = testing.shaped_random((2, 3), xp, dtype, order=order)
        return a.max()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_all_keepdims(self, xp, dtype, order):
        a = testing.shaped_random((2, 3), xp, dtype, order=order)
        return a.max(keepdims=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_axis_large(self, xp, dtype, order):
        a = testing.shaped_random((3, 1000), xp, dtype, order=order)
        return a.max(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_axis0(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.max(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_axis1(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.max(axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_axis2(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.max(axis=2)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_multiple_axes(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.max(axis=(1, 2))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_multiple_axes_keepdims(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.max(axis=(1, 2), keepdims=True)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_nan(self, exclude_cutensor, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.max()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_nan_real(self, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.max()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_nan_imag(self, xp, dtype, order):
        a = xp.array([float('nan')*1.j, 1.j, -1.j], dtype, order=order)
        return a.max()

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_inf(self, exclude_cutensor, xp, dtype, order):
        # cupy/cupy#8180
        a = xp.array([-float('inf'), -float('inf')], dtype, order=order)
        return a.max()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_all(self, xp, dtype, order):
        a = testing.shaped_random((2, 3), xp, dtype, order=order)
        return a.min()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_all_keepdims(self, xp, dtype, order):
        a = testing.shaped_random((2, 3), xp, dtype, order=order)
        return a.min(keepdims=True)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_axis_large(self, xp, dtype, order):
        a = testing.shaped_random((3, 1000), xp, dtype, order=order)
        return a.min(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_axis0(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.min(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_axis1(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.min(axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_axis2(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.min(axis=2)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_multiple_axes(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.min(axis=(1, 2))

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_multiple_axes_keepdims(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.min(axis=(1, 2), keepdims=True)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_nan(self, exclude_cutensor, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.min()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_nan_real(self, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.min()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_nan_imag(self, xp, dtype, order):
        a = xp.array([float('nan')*1.j, 1.j, -1.j], dtype, order=order)
        return a.min()

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_min_inf(self, exclude_cutensor, xp, dtype, order):
        # cupy/cupy#8180
        a = xp.array([float('inf'), float('inf')], dtype, order=order)
        return a.min()

    @pytest.mark.parametrize("has_out", [False, True])
    @pytest.mark.parametrize(
        "axis,out_shape",
        [(None, ()), (0, (3, 4)), (1, (2, 4)), (2, (2, 3)), ((1, 2), (2,))])
    @pytest.mark.parametrize("func", ['max', 'min'])
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_minmax_out(
            self, xp, dtype, order, func, axis, out_shape, has_out):
        # See gh-9032
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        if not has_out:
            return getattr(a, func)(axis=axis)
        out = xp.zeros(out_shape, dtype=dtype)
        ret = getattr(a, func)(axis=axis, out=out)
        assert ret is out
        return out

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_all(self, xp, dtype, order):
        a = testing.shaped_random((2, 3), xp, dtype, order=order)
        return a.argmax()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_axis_large(self, xp, dtype, order):
        a = testing.shaped_random((3, 1000), xp, dtype, order=order)
        return a.argmax(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_axis0(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.argmax(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_axis1(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.argmax(axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_axis2(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.argmax(axis=2)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_nan(self, exclude_cutensor, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.argmax()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_nan_real(self, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.argmax()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmax_nan_imag(self, xp, dtype, order):
        a = xp.array([float('nan')*1.j, 1.j, -1.j], dtype, order=order)
        return a.argmax()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_all(self, xp, dtype, order):
        a = testing.shaped_random((2, 3), xp, dtype, order=order)
        return a.argmin()

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_axis_large(self, xp, dtype, order):
        a = testing.shaped_random((3, 1000), xp, dtype, order=order)
        return a.argmin(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_axis0(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.argmin(axis=0)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_axis1(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.argmin(axis=1)

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_axis2(self, xp, dtype, order):
        a = testing.shaped_random((2, 3, 4), xp, dtype, order=order)
        return a.argmin(axis=2)

    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_nan(self, exclude_cutensor, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.argmin()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_nan_real(self, xp, dtype, order):
        a = xp.array([float('nan'), 1, -1], dtype, order=order)
        return a.argmin()

    @testing.for_complex_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_argmin_nan_imag(self, xp, dtype, order):
        a = xp.array([float('nan')*1.j, 1.j, -1.j], dtype, order=order)
        return a.argmin()


def _axes_for_shape(shape):
    if shape == ():
        return [None]
    ndim = len(shape)
    return [
        combo
        for r in range(1, ndim + 1)
        for combo in combinations(range(ndim), r)
    ]


@pytest.mark.parametrize(
    "shape,axis",
    [
        (shape, axis)
        for shape in [
            (),
            (0,),
            (0, 2),
            (2, 0),
            (0, 2, 3),
            (2, 0, 3),
            (2, 3, 0)
        ]
        for axis in _axes_for_shape(shape)
    ]
)
@pytest.mark.parametrize("order", ['C', 'F'])
@pytest.mark.parametrize("func", ['min', 'max', 'argmax', 'argmin'])
class TestArrayReductionZeroSize:

    @testing.numpy_cupy_allclose(
        contiguous_check=False, accept_error=ValueError)
    def test_zero_size(self, xp, shape, axis, order, func):
        # NumPy only supports axis being an int
        if func in ('argmax', 'argmin'):
            if axis is not None and len(axis) == 1:
                axis = axis[0]
            else:
                pytest.skip(
                    f"NumPy does not support axis={axis} for {func}")
        # dtype is irrelevant here, just pick one
        a = testing.shaped_random(shape, xp, xp.float32, order=order)
        return getattr(a, func)(axis=axis)


# This class compares CUB results against NumPy's. ("fallback" is CuPy's
# original kernel, also tested here to reduce code duplication.)
# Non-empty shapes keep both the first and last axis >= 128 so the
# contiguous reduction stays on the CUB block-reduction path rather than
# the short-axis fallback.
@pytest.mark.parametrize(
    "shape",
    [
        (128,), (128, 128), (128, 2, 128), (128, 2, 2, 128),
        # skip (2, 3, 0) because it would not hit the CUB code path
        (0,), (2, 0), (0, 2), (0, 2, 3), (2, 3, 0)
    ]
)
@pytest.mark.parametrize("order", ['C', 'F'])
@pytest.mark.parametrize("backend", ['device', 'block', 'fallback'])
@pytest.mark.skipif(
    not cupy.cuda.cub.available, reason='The CUB routine is not enabled')
@pytest.mark.thread_unsafe(reason="unsafe setUp and AssertFunctionIsCalled.")
class TestCubReduction:

    @pytest.fixture(autouse=True)
    def setUp(self, backend):
        self.old_routine_accelerators = _acc.get_routine_accelerators()
        self.old_reduction_accelerators = _acc.get_reduction_accelerators()
        if backend == 'device':
            _acc.set_routine_accelerators(['cub'])
            _acc.set_reduction_accelerators([])
        elif backend == 'block':
            _acc.set_routine_accelerators([])
            _acc.set_reduction_accelerators(['cub'])
        elif backend == 'fallback':
            _acc.set_routine_accelerators([])
            _acc.set_reduction_accelerators([])
        yield
        _acc.set_routine_accelerators(self.old_routine_accelerators)
        _acc.set_reduction_accelerators(self.old_reduction_accelerators)

    @testing.for_contiguous_axes()
    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose(
        contiguous_check=False, accept_error=ValueError)
    def test_cub_min(self, xp, dtype, axis, shape, order, backend):
        a = testing.shaped_random(shape, xp, dtype, order=order)

        if xp is numpy:
            return a.min(axis=axis)

        # xp is cupy, first ensure we really use CUB
        ret = cupy.empty(())  # Cython checks return type, need to fool it
        if backend == 'device':
            func_name = 'cupy._core._routines_statistics.cub.'
            if len(axis) == len(shape):
                func_name += 'device_reduce'
            else:
                func_name += 'device_segmented_reduce'
            with testing.AssertFunctionIsCalled(func_name, return_value=ret):
                a.min(axis=axis)
        elif backend == 'block':
            # this is the only function we can mock; the rest is cdef'd
            func_name = 'cupy._core._cub_reduction.'
            func_name += '_SimpleCubReductionKernel_get_cached_function'
            func = _cub_reduction._SimpleCubReductionKernel_get_cached_function
            if len(axis) == len(shape):
                times_called = 2  # two passes
            else:
                times_called = 1  # one pass
            if a.size == 0:
                times_called = 0  # _reduction.pyx has an early return path
            with testing.AssertFunctionIsCalled(
                    func_name, wraps=func, times_called=times_called):
                a.min(axis=axis)
        elif backend == 'fallback':
            pass
        # ...then perform the actual computation
        return a.min(axis=axis)

    @testing.for_all_dtypes(no_bool=True, no_float16=True)
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_cub_min_empty_axis(
        self, xp, dtype, shape, order, contiguous_check=False
    ):
        a = testing.shaped_random(shape, xp, dtype, order=order)
        return a.min(axis=())

    @testing.for_contiguous_axes()
    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose(
        contiguous_check=False, accept_error=ValueError)
    def test_cub_max(self, xp, dtype, axis, shape, order, backend):
        a = testing.shaped_random(shape, xp, dtype, order=order)

        if xp is numpy:
            return a.max(axis=axis)

        # xp is cupy, first ensure we really use CUB
        ret = cupy.empty(())  # Cython checks return type, need to fool it
        if backend == 'device':
            func_name = 'cupy._core._routines_statistics.cub.'
            if len(axis) == len(shape):
                func_name += 'device_reduce'
            else:
                func_name += 'device_segmented_reduce'
            with testing.AssertFunctionIsCalled(func_name, return_value=ret):
                a.max(axis=axis)
        elif backend == 'block':
            # this is the only function we can mock; the rest is cdef'd
            func_name = 'cupy._core._cub_reduction.'
            func_name += '_SimpleCubReductionKernel_get_cached_function'
            func = _cub_reduction._SimpleCubReductionKernel_get_cached_function
            if len(axis) == len(shape):
                times_called = 2  # two passes
            else:
                times_called = 1  # one pass
            if a.size == 0:
                times_called = 0  # _reduction.pyx has an early return path
            with testing.AssertFunctionIsCalled(
                    func_name, wraps=func, times_called=times_called):
                a.max(axis=axis)
        elif backend == 'fallback':
            pass
        # ...then perform the actual computation
        return a.max(axis=axis)

    @testing.for_all_dtypes(no_bool=True, no_float16=True)
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_cub_max_empty_axis(self, xp, dtype, shape, order):
        a = testing.shaped_random(shape, xp, dtype, order=order)
        return a.max(axis=())


_single_precision_rtol = {
    numpy.float32: 1e-6, numpy.complex64: 1e-6, 'default': 1e-7}


_where_initial_accelerators = [
    ([], []),
    (['cub'], []),
    ([], ['cub']),
    (['cutensor'], []),
    (['cuda_compute'], []),
    ([], ['cuda_compute']),
]


@pytest.fixture(params=_where_initial_accelerators,
                ids=lambda p: f'routine={p[0]}-reduction={p[1]}')
def accelerators(request):
    routine, reduction = request.param
    if 'cutensor' in routine and not cupy.cuda.cutensor.available:
        pytest.skip('cuTENSOR is not available')
    if 'cuda_compute' in routine + reduction:
        from cupy._core import _cuda_compute_common
        if _cuda_compute_common._get_cuda_compute() is None:
            pytest.skip('cuda.compute is not available')
    old_routine = _acc.get_routine_accelerators()
    old_reduction = _acc.get_reduction_accelerators()
    _acc.set_routine_accelerators(routine)
    _acc.set_reduction_accelerators(reduction)
    yield
    _acc.set_routine_accelerators(old_routine)
    _acc.set_reduction_accelerators(old_reduction)


@pytest.mark.usefixtures('accelerators')
@pytest.mark.thread_unsafe(reason='Accelerator mutation.')
class TestReductionWhereInitial:

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @pytest.mark.parametrize('axis', [None, 0, 1, -1, (0, 2), (1, 2)])
    @pytest.mark.parametrize('keepdims', [False, True])
    @testing.for_all_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose(
        contiguous_check=False, rtol=_single_precision_rtol)
    def test_where_and_initial(self, xp, dtype, func, axis, keepdims):
        a = testing.shaped_random((3, 4, 5), xp, dtype, scale=3, seed=0)
        where = testing.shaped_random((3, 4, 5), xp, xp.bool_, seed=1)
        return getattr(xp, func)(
            a, axis=axis, keepdims=keepdims, where=where, initial=1)

    @pytest.mark.parametrize('func', ['sum', 'prod'])
    @pytest.mark.parametrize('axis', [None, 0, (0, 2)])
    @testing.for_all_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose(
        contiguous_check=False, rtol=_single_precision_rtol)
    def test_where_with_identity(self, xp, dtype, func, axis):
        a = testing.shaped_random((3, 4, 5), xp, dtype, scale=3, seed=2)
        where = testing.shaped_random((3, 4, 5), xp, xp.bool_, seed=3)
        return getattr(xp, func)(a, axis=axis, where=where)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @pytest.mark.parametrize('axis', [None, 0, (1, 2)])
    @testing.for_all_dtypes(no_float16=True)
    @testing.numpy_cupy_allclose(
        contiguous_check=False, rtol=_single_precision_rtol)
    def test_initial(self, xp, dtype, func, axis):
        a = testing.shaped_random((3, 4, 5), xp, dtype, scale=3, seed=4)
        return getattr(xp, func)(a, axis=axis, initial=2)

    @pytest.mark.parametrize('func', ['max', 'min'])
    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_max_min_float16_and_bool(self, xp, dtype, func):
        a = testing.shaped_random((4, 6), xp, dtype, scale=3, seed=5)
        where = testing.shaped_random((4, 6), xp, xp.bool_, seed=6)
        return getattr(xp, func)(a, axis=1, where=where, initial=True)

    @pytest.mark.parametrize('func', ['max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_initial_on_empty(self, xp, func):
        a = xp.empty((0, 3))
        return getattr(xp, func)(a, axis=0, initial=-7)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_where_on_empty(self, xp, func):
        a = xp.empty((3, 0))
        return getattr(xp, func)(
            a, axis=1, where=xp.ones((3, 0), bool), initial=4)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @pytest.mark.parametrize('where', [
        True, False, None, numpy.True_, numpy.False_, 1, 0, 0.5,
        numpy.float32(0), numpy.longdouble(1), numpy.timedelta64(0, 's')])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_scalar_where(self, xp, func, where):
        a = testing.shaped_arange((3, 4), xp, xp.float64)
        return getattr(xp, func)(a, axis=1, where=where, initial=3)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @pytest.mark.parametrize('where', [True, False])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_0d_array_where(self, xp, func, where):
        a = testing.shaped_arange((3, 4), xp, xp.float64)
        return getattr(xp, func)(
            a, axis=0, where=xp.array(where), initial=3)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @pytest.mark.parametrize('where_shape', [(5,), (4, 1), (1, 4, 5), ()])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_where_broadcast(self, xp, func, where_shape):
        a = testing.shaped_arange((3, 4, 5), xp, xp.float32)
        where = testing.shaped_random(where_shape, xp, xp.bool_, seed=7)
        return getattr(xp, func)(a, axis=(0, 2), where=where, initial=0)

    @pytest.mark.parametrize('func', ['sum', 'max'])
    @pytest.mark.parametrize('where_shape', [(3,), (2, 3, 4, 5), (4, 4, 5)])
    def test_where_bad_shape(self, func, where_shape):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((3, 4, 5), xp, xp.float32)
            where = xp.ones(where_shape, bool)
            with pytest.raises(ValueError):
                getattr(xp, func)(a, axis=0, where=where, initial=0)

    @pytest.mark.parametrize('func', ['sum', 'max', 'all'])
    @testing.for_dtypes('bifdFD')
    def test_where_not_bool(self, func, dtype):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((3, 4), xp, xp.float32)
            kwargs = {'initial': 0} if func == 'max' else {}
            with pytest.raises(TypeError):
                getattr(xp, func)(
                    a, where=xp.ones((3, 4), dtype), **kwargs)

    @pytest.mark.parametrize('func', ['sum', 'max'])
    @pytest.mark.parametrize('where', [
        numpy.ones((3, 4), bool), numpy.True_, 'x', object()])
    def test_where_unsupported_type(self, func, where):
        a = cupy.ones((3, 4))
        if isinstance(where, numpy.bool_):
            where = numpy.array(where)
        with pytest.raises(TypeError, match='Unsupported type'):
            getattr(cupy, func)(a, where=where)

    @pytest.mark.parametrize('func', ['max', 'min'])
    @pytest.mark.parametrize('where', [
        'mask', False, numpy.True_, None])
    def test_where_requires_initial(self, func, where):
        for xp in (numpy, cupy):
            a = testing.shaped_arange((3, 4), xp, xp.float32)
            mask = a > 2 if isinstance(where, str) else where
            with pytest.raises(ValueError, match="'initial'"):
                getattr(xp, func)(a, axis=1, where=mask)

    @pytest.mark.parametrize('func', ['max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_where_true_does_not_require_initial(self, xp, func):
        a = testing.shaped_arange((3, 4), xp, xp.float32)
        return getattr(xp, func)(a, axis=1, where=True)

    @pytest.mark.parametrize('func, dtype, initial', [
        ('sum', numpy.int8, 300),
        ('sum', numpy.bool_, 5),
        ('sum', numpy.int64, 0.5),
        ('prod', numpy.int16, 1000),
        ('max', numpy.int64, 0.5),
        ('max', numpy.bool_, True),
        ('min', numpy.complex128, 0j),
        ('max', numpy.float64, numpy.nan),
        ('min', numpy.float32, numpy.inf),
    ])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_initial_casting(self, xp, func, dtype, initial):
        a = testing.shaped_arange((2, 3), xp, dtype)
        return getattr(xp, func)(a, initial=initial)

    @pytest.mark.parametrize('func, dtype, initial, error', [
        ('min', numpy.uint8, -1, OverflowError),
        ('sum', numpy.float64, 1j, TypeError),
        ('max', numpy.float64, 'x', ValueError),
        ('max', numpy.int8, numpy.int64(300), OverflowError),
        ('max', numpy.int8, numpy.float64(1e300), OverflowError),
    ])
    @pytest.mark.parametrize('shape', [(2, 3), (0, 3)])
    def test_initial_invalid(self, func, dtype, initial, error, shape):
        for xp in (numpy, cupy):
            a = xp.zeros(shape, dtype)
            with pytest.raises(error):
                getattr(xp, func)(a, axis=1, initial=initial)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_out(self, xp, func):
        a = testing.shaped_arange((4, 5), xp, xp.float64)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=8)
        out = xp.full(4, -9.0)
        ret = getattr(xp, func)(a, axis=1, out=out, where=where, initial=2)
        assert ret is out
        return out

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @testing.for_dtypes('if')
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_0d_array_initial(self, xp, func, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        return getattr(xp, func)(a, axis=1, initial=xp.array(7, dtype))

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @pytest.mark.parametrize('order', ['C', 'F'])
    @testing.numpy_cupy_allclose(rtol=1e-6)
    def test_out_view(self, xp, func, order):
        if order == 'C':
            shape, axis = (3, 4, 50000), 2
        else:
            shape, axis = (50000, 3, 4), 0
        a = testing.shaped_random(
            shape, xp, xp.float64, scale=1, order=order, seed=24)
        a = xp.asarray(1 + (a - 0.5) * 1e-3, order=order)
        where = testing.shaped_random(shape, xp, xp.bool_, seed=25)
        buf = xp.zeros((3, 8))
        out = buf[:, ::2]
        ret = getattr(xp, func)(a, axis=axis, out=out, where=where, initial=1)
        assert ret is out
        assert out.strides == (buf.strides[0], 2 * buf.itemsize)
        return buf

    @pytest.mark.parametrize('func', ['sum', 'prod'])
    @testing.for_dtypes('if')
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_dtype(self, xp, func, dtype):
        a = testing.shaped_arange((4, 5), xp, xp.int8)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=9)
        return getattr(xp, func)(
            a, axis=0, dtype=dtype, where=where, initial=3)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_noncontiguous(self, xp, func):
        a = testing.shaped_random((6, 8, 10), xp, xp.float64, seed=10)
        a = a[::2, ::-1, 1::3].transpose(2, 0, 1)
        where = testing.shaped_random((8, 6), xp, xp.bool_, seed=11).T[:3]
        return getattr(xp, func)(a, axis=(0, 1), where=where, initial=0.5)

    @pytest.mark.parametrize('func, initial', [
        ('sum', 2), ('prod', 2), ('max', 0.5), ('min', 0.5)])
    @pytest.mark.parametrize('order', ['C', 'F'])
    @testing.numpy_cupy_allclose(contiguous_check=False, rtol=1e-6)
    def test_large(self, xp, func, initial, order):
        a = testing.shaped_random(
            (3, 200000), xp, xp.float64, order=order, seed=12)
        where = testing.shaped_random(
            (3, 200000), xp, xp.bool_, order=order, seed=13)
        if func == 'prod':
            # Keep the product of 100000 elements finite and non-zero.
            a = xp.asarray(1 + (a - 0.5) * 1e-3, order=order)
        return getattr(xp, func)(a, axis=1, where=where, initial=initial)

    @pytest.mark.parametrize('func, initial', [
        ('sum', 1000), ('prod', 2), ('max', 7), ('min', -7)])
    @pytest.mark.parametrize('axis', [None, 1])
    @pytest.mark.parametrize('order', ['C', 'F'])
    @testing.numpy_cupy_allclose(contiguous_check=False, rtol=1e-6)
    def test_initial_large(self, xp, func, initial, axis, order):
        a = testing.shaped_random(
            (3, 200000), xp, xp.float64, order=order, seed=20)
        if func == 'prod':
            a = xp.ones_like(a, order=order)
        return getattr(xp, func)(a, axis=axis, initial=initial)

    @pytest.mark.parametrize('func', ['sum', 'max'])
    @pytest.mark.parametrize('axis', [None, 1])
    @pytest.mark.parametrize('order', ['C', 'F'])
    @pytest.mark.parametrize('where_kind', ['broadcast', 'other_order'])
    @testing.numpy_cupy_allclose(contiguous_check=False, rtol=1e-6)
    def test_large_mask_layout(self, xp, func, axis, order, where_kind):
        a = testing.shaped_random(
            (3, 200000), xp, xp.float64, order=order, seed=21)
        if where_kind == 'broadcast':
            where = testing.shaped_random((200000,), xp, xp.bool_, seed=22)
        else:
            where = testing.shaped_random(
                (3, 200000), xp, xp.bool_, order='F' if order == 'C' else 'C',
                seed=23)
        return getattr(xp, func)(a, axis=axis, where=where, initial=0)

    @pytest.mark.parametrize('func', ['max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_nan_masked(self, xp, func):
        a = testing.shaped_arange((3, 4), xp, xp.float64)
        a[1, 2] = xp.nan
        where = xp.ones((3, 4), bool)
        where[1, 2] = False
        return getattr(xp, func)(a, axis=1, where=where, initial=-1)

    @pytest.mark.parametrize('func', ['max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_nan_unmasked(self, xp, func):
        a = testing.shaped_arange((3, 4), xp, xp.float64)
        a[1, 2] = xp.nan
        where = testing.shaped_random((3, 4), xp, xp.bool_, seed=14)
        where[1, 2] = True
        return getattr(xp, func)(a, axis=1, where=where, initial=-1)

    @pytest.mark.parametrize('func', ['all', 'any'])
    @pytest.mark.parametrize('axis', [None, 0, 1])
    @pytest.mark.parametrize('where', ['mask', True, False])
    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_all_any(self, xp, dtype, func, axis, where):
        a = testing.shaped_random((4, 5), xp, dtype, scale=2, seed=15)
        if where == 'mask':
            where = testing.shaped_random((4, 5), xp, xp.bool_, seed=16)
        return getattr(xp, func)(a, axis=axis, where=where)

    @pytest.mark.parametrize('func, value', [('all', 1), ('any', 0)])
    @pytest.mark.parametrize('axis', [None, 1])
    @pytest.mark.parametrize('order', ['C', 'F'])
    @testing.numpy_cupy_array_equal()
    def test_all_any_large(self, xp, func, value, axis, order):
        a = xp.full((3, 200000), value, xp.float32, order=order)
        a[:, ::1000] = 1 - value
        where = xp.ones(a.shape, bool)
        where[:, ::1000] = False
        where[1, 5000] = True
        return getattr(xp, func)(a, axis=axis, where=where)

    @pytest.mark.parametrize('func', ['all', 'any'])
    @testing.numpy_cupy_array_equal()
    def test_where_overlaps_out(self, xp, func):
        buf = testing.shaped_random((3, 4), xp, xp.bool_, seed=17)
        getattr(xp, func)(buf, axis=0, out=buf[0], where=buf)
        return buf

    @pytest.mark.parametrize('func', ['sum', 'prod', 'max', 'min'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_method(self, xp, func):
        a = testing.shaped_arange((4, 5), xp, xp.float64)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=18)
        return getattr(a, func)(axis=0, where=where, initial=1)

    @pytest.mark.parametrize('func', ['add', 'multiply'])
    @testing.numpy_cupy_allclose(contiguous_check=False)
    def test_ufunc_reduce(self, xp, func):
        a = testing.shaped_arange((4, 5), xp, xp.float64)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=19)
        return getattr(xp, func).reduce(a, axis=1, where=where, initial=2)


class TestReductionWhereInitialDispatch:

    @pytest.mark.skipif(
        not cupy.cuda.cub.available, reason='The CUB routine is not enabled')
    @pytest.mark.thread_unsafe(
        reason='AssertFunctionIsCalled and accelerator mutation.')
    @pytest.mark.parametrize('kwargs', [
        {'where': 'mask'},
        {'initial': 1.0},
        {'where': 'mask', 'initial': 1.0},
    ])
    def test_cub_block_reduction_is_used(self, kwargs):
        old_routine = _acc.get_routine_accelerators()
        old_reduction = _acc.get_reduction_accelerators()
        _acc.set_routine_accelerators([])
        _acc.set_reduction_accelerators(['cub'])
        try:
            a = testing.shaped_random(
                (10, _cub_reduction._CUB_REDUCE_SIZE_THRESHOLD), cupy)
            kw = dict(kwargs)
            if kw.get('where') == 'mask':
                kw['where'] = a > 0.5
            func_name = ('cupy._core._cub_reduction.'
                         '_SimpleCubReductionKernel_get_cached_function')
            func = _cub_reduction._SimpleCubReductionKernel_get_cached_function
            with testing.AssertFunctionIsCalled(
                    func_name, wraps=func, times_called=2):
                a.sum(**kw)
            with testing.AssertFunctionIsCalled(
                    func_name, wraps=func, times_called=1):
                a.sum(axis=1, **kw)
        finally:
            _acc.set_routine_accelerators(old_routine)
            _acc.set_reduction_accelerators(old_reduction)

    def test_array_like_without_keywords(self):
        class A:
            def sum(self, axis, dtype, out, keepdims):
                return 'sum'

            def prod(self, axis, dtype, out, keepdims):
                return 'prod'

            def max(self, axis=None, out=None, keepdims=False):
                return 'max'

            def min(self, axis=None, out=None, keepdims=False):
                return 'min'

        a = A()
        assert cupy.sum(a, axis=0) == 'sum'
        assert cupy.prod(a, axis=0) == 'prod'
        assert cupy.amax(a, axis=0) == 'max'
        assert cupy.amin(a, axis=0) == 'min'
        assert cupy.add.reduce(a) == 'sum'
        assert cupy.multiply.reduce(a) == 'prod'

    def test_subclass_with_old_signature(self):
        class A(cupy.ndarray):
            def sum(self, axis=None, dtype=None, out=None, keepdims=False):
                return cupy.array(-1.0)

            def min(self, axis=None, out=None, keepdims=False):
                return cupy.array(-1)

        assert cupy.ones((3, 3)).view(A).trace() == -1
        reps = cupy.ones(3, numpy.intp).view(A)
        with pytest.raises(ValueError, match='should not be negative'):
            cupy.repeat(cupy.ones(3), reps)

    @pytest.mark.parametrize('func', ['sum', 'prod', 'amax', 'amin'])
    def test_numpy_array_input(self, func):
        a = numpy.arange(6.0).reshape(2, 3)
        numpy.testing.assert_array_equal(
            getattr(cupy, func)(a, axis=0), getattr(numpy, func)(a, axis=0))
        if func in ('sum', 'prod'):
            empty = numpy.empty(0)
            assert getattr(cupy, func)(empty) == getattr(numpy, func)(empty)

    def test_override_receives_only_given_arguments(self):
        calls = []

        class A:
            def __cupy_override_reduction_kernel__(self, *args, **kwargs):
                calls.append((args[1:], kwargs))
                return 0

        from cupy._core import _routines_math
        kernel = _routines_math.sum_auto_dtype
        kernel(A(), 0)
        kernel(A(), 0, initial=1)
        kernel(A(), 0, where=False)
        kernel(A(), 0, where=True, initial=None)
        assert [kw for _, kw in calls] == [
            {}, {'initial': 1}, {'where': False}, {}]

    @pytest.mark.parametrize('func, kwargs', [
        ('sum', {'initial': 1}),
        ('prod', {'where': True, 'initial': 2}),
        ('amax', {'where': False, 'initial': 0}),
        ('amin', {'initial': 0}),
        ('all', {'where': False}),
        ('any', {'where': False}),
    ])
    def test_fusion_rejects(self, func, kwargs):
        @cupy.fuse()
        def f(x):
            return getattr(cupy, func)(x, **kwargs)
        with pytest.raises(NotImplementedError):
            f(cupy.ones(3))
