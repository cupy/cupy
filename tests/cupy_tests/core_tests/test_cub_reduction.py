from __future__ import annotations

from itertools import combinations
import sys

import pytest

import cupy
from cupy import _environment
from cupy import testing
from cupy._core import _accelerator
from cupy._core import _cub_reduction
from cupy.cuda import memory


# This test class and its children below only test if CUB backend can be used
# or not; they don't verify its correctness as it's already extensively covered
# by existing tests
class CubReductionTestBase:
    """
    Note: call self.can_use() when arrays are already allocated, otherwise
    call self._test_can_use().
    """

    @pytest.fixture(autouse=True)
    def configure(self):
        if _environment.get_cub_path() is None:
            pytest.skip('CUB not found')
        if cupy.cuda.runtime.is_hip:
            if _environment.get_hipcc_path() is None:
                pytest.skip('hipcc is not found')

        self.can_use = cupy._core._cub_reduction._can_use_cub_block_reduction

        self.old_accelerators = _accelerator.get_reduction_accelerators()
        _accelerator.set_reduction_accelerators(['cub'])
        yield
        _accelerator.set_reduction_accelerators(self.old_accelerators)

    def _test_can_use(
            self, i_shape, o_shape, r_axis, o_axis, order, expected):
        in_args = [cupy.testing.shaped_arange(i_shape, order=order), ]
        out_args = [cupy.testing.shaped_arange(o_shape, order=order), ]
        result = self.can_use(in_args, out_args, r_axis, o_axis) is not None
        assert result is expected


_MIN_SIZE = cupy._core._cub_reduction._CUB_REDUCE_SIZE_THRESHOLD


@pytest.mark.parametrize(
    "shape", [
        (_MIN_SIZE,), (_MIN_SIZE, _MIN_SIZE+1), (_MIN_SIZE, 3, _MIN_SIZE+1),
        (_MIN_SIZE, 3, 4, _MIN_SIZE+1)]
)
@pytest.mark.parametrize(
    "order", ['C', 'F'],
)
class TestSimpleCubReductionKernelContiguity(CubReductionTestBase):

    @testing.for_contiguous_axes()
    def test_can_use_cub_contiguous(self, axis, shape, order):
        r_axis = axis
        i_shape = shape
        o_axis = tuple(i for i in range(len(i_shape)) if i not in r_axis)
        o_shape = tuple(shape[i] for i in o_axis)
        self._test_can_use(i_shape, o_shape, r_axis, o_axis, order, True)

    @testing.for_contiguous_axes()
    def test_can_use_cub_non_contiguous(self, axis, shape, order):
        # array is contiguous, but reduce_axis is not
        dim = len(shape)
        r_dim = len(axis)
        non_contiguous_axes = [i for i in combinations(range(dim), r_dim)
                               if i != axis]

        i_shape = shape
        for r_axis in non_contiguous_axes:
            o_axis = tuple(i for i in range(dim) if i not in r_axis)
            o_shape = tuple(shape[i] for i in o_axis)
            self._test_can_use(i_shape, o_shape, r_axis, o_axis,
                               order, False)


class TestSimpleCubReductionKernelMisc(CubReductionTestBase):

    def test_can_use_cub_nonsense_input1(self):
        # two inputs are not allowed
        a = cupy.random.random((2, 3, 4))
        b = cupy.random.random((2, 3, 4))
        c = cupy.empty((2, 3, ))
        assert self.can_use([a, b], [c], (2,), (0, 1)) is None

    def test_can_use_cub_nonsense_input2(self):
        # reduce_axis and out_axis do not add up to full axis set
        self._test_can_use((2, 3, 4), (2, 3), (2,), (0,), 'C', False)

    def test_can_use_cub_nonsense_input3(self):
        # array is neither C- nor F- contiguous
        a = cupy.random.random((3, 4, 5))
        a = a[:, 0:-1:2, 0:-1:3]
        assert not a.flags.forc
        b = cupy.empty((3,))
        assert self.can_use([a], [b], (1, 2), (0,)) is None

    def test_can_use_cub_zero_size_input(self):
        self._test_can_use((2, 0, 3), (), (0, 1, 2), (), 'C', False)

    # We actually just wanna test shapes, no need to allocate large memory.
    def test_can_use_cub_oversize_input1(self):
        # full reduction with array size > 64 GB
        mem = memory.alloc(100)
        a = cupy.ndarray((2**6 * 1024**3 + 1,), dtype=cupy.int8, memptr=mem)
        b = cupy.empty((), dtype=cupy.int8)
        assert self.can_use([a], [b], (0,), ()) is None

    def test_can_use_cub_oversize_input2(self):
        # full reduction with array size = 64 GB should work!
        mem = memory.alloc(100)
        a = cupy.ndarray((2**6 * 1024**3,), dtype=cupy.int8, memptr=mem)
        b = cupy.empty((), dtype=cupy.int8)
        assert self.can_use([a], [b], (0,), ()) is not None

    def test_can_use_cub_oversize_input3(self):
        # full reduction with 2^63-1 elements
        mem = memory.alloc(100)
        max_num = sys.maxsize
        a = cupy.ndarray((max_num,), dtype=cupy.int8, memptr=mem)
        b = cupy.empty((), dtype=cupy.int8)
        assert self.can_use([a], [b], (0,), ()) is None

    def test_can_use_cub_oversize_input4(self):
        # partial reduction with too many (2^31) blocks
        mem = memory.alloc(100)
        a = cupy.ndarray((2**31, 8), dtype=cupy.int8, memptr=mem)
        b = cupy.empty((), dtype=cupy.int8)
        assert self.can_use([a], [b], (1,), (0,)) is None

    @pytest.mark.thread_unsafe(
        reason="AssertFunctionIsCalled and accelerate mutation.")
    def test_can_use_accelerator_set_unset(self):
        # ensure we use CUB block reduction and not CUB device reduction
        old_routine_accelerators = _accelerator.get_routine_accelerators()
        _accelerator.set_routine_accelerators([])

        a = cupy.random.random((10, _cub_reduction._CUB_REDUCE_SIZE_THRESHOLD))
        # this is the only function we can mock; the rest is cdef'd
        func_name = ''.join(('cupy._core._cub_reduction.',
                             '_SimpleCubReductionKernel_get_cached_function'))
        func = _cub_reduction._SimpleCubReductionKernel_get_cached_function
        with testing.AssertFunctionIsCalled(
                func_name, wraps=func, times_called=2):  # two passes
            a.sum()
        with testing.AssertFunctionIsCalled(
                func_name, wraps=func, times_called=1):  # one pass
            a.sum(axis=1)
        with testing.AssertFunctionIsCalled(
                func_name, wraps=func, times_called=0):  # not used
            a.sum(axis=0)

        _accelerator.set_routine_accelerators(old_routine_accelerators)

    def test_can_use_cub_out_contiguity(self):
        # F-contiguous input: freshly allocated C-order out is allowed (will be
        # switched to F-order), but user-provided non-F-contiguous out is not.
        a_f = cupy.asfortranarray(cupy.ones((_MIN_SIZE, 2, 3)))
        out_c = cupy.zeros((2, 3), order='C')
        out_f = cupy.zeros((2, 3), order='F')
        out_s = cupy.zeros((2, 6))[:, ::2]
        assert self.can_use([a_f], [out_c], (0,), (1, 2), False) is not None
        assert self.can_use([a_f], [out_c], (0,), (1, 2), True) is None
        assert self.can_use([a_f], [out_f], (0,), (1, 2), True) is not None
        assert self.can_use([a_f], [out_s], (0,), (1, 2), True) is None

        # C-contiguous input: out must be C-contiguous for partial reductions.
        a_c = cupy.ones((2, 3, _MIN_SIZE), order='C')
        assert self.can_use([a_c], [out_c], (2,), (0, 1), True) is not None
        assert self.can_use([a_c], [out_f], (2,), (0, 1), True) is None
        assert self.can_use([a_c], [out_s], (2,), (0, 1), True) is None

    def test_cub_reduction_user_out_preserves_strides_and_values(self):
        # Regression test for cupy/cupy#10300.
        # F-order input with C-order out must not mutate out's strides.
        a_f = cupy.asfortranarray(
            cupy.arange(_MIN_SIZE * 2 * 3, dtype=cupy.float64).reshape(
                _MIN_SIZE, 2, 3
            )
        )
        ref_f = a_f.get().sum(axis=0)

        out_c = cupy.zeros((2, 3), dtype=cupy.float64, order='C')
        orig_strides = out_c.strides
        cupy.nansum(a_f, axis=0, out=out_c)
        assert out_c.flags.c_contiguous
        assert out_c.strides == orig_strides
        testing.assert_allclose(out_c, ref_f)

        # F-order input with F-order out keeps using CUB and matches reference.
        out_f = cupy.zeros((2, 3), dtype=cupy.float64, order='F')
        cupy.nansum(a_f, axis=0, out=out_f)
        assert out_f.flags.f_contiguous
        testing.assert_allclose(out_f, ref_f)

        # F-order input with strided out must not corrupt adjacent memory.
        base_f = cupy.zeros((2, 6), dtype=cupy.float64)
        out_view_f = base_f[:, ::2]
        orig_view_strides = out_view_f.strides
        cupy.nansum(a_f, axis=0, out=out_view_f)
        assert out_view_f.strides == orig_view_strides
        testing.assert_allclose(out_view_f, ref_f)
        testing.assert_array_equal(base_f[:, 1::2], 0)

        # C-order input with strided out must not corrupt adjacent memory.
        a_c = cupy.arange(2 * 3 * _MIN_SIZE, dtype=cupy.float64).reshape(
            2, 3, _MIN_SIZE
        )
        ref_c = a_c.get().sum(axis=2)

        base_c = cupy.zeros((2, 6), dtype=cupy.float64)
        cupy.nansum(a_c, axis=2, out=base_c[:, ::2])
        testing.assert_allclose(base_c[:, ::2], ref_c)
        testing.assert_array_equal(base_c[:, 1::2], 0)

        # C-order input with F-order out must not transpose values.
        out_cf = cupy.zeros((2, 3), dtype=cupy.float64, order='F')
        cupy.nansum(a_c, axis=2, out=out_cf)
        assert out_cf.flags.f_contiguous
        testing.assert_allclose(out_cf, ref_c)

        # Full reduction with keepdims=True must not mutate user out strides.
        base_1 = cupy.zeros((4, 4, 4), dtype=cupy.float64)
        out_1 = base_1[:1, :1, :1]
        orig_1_strides = out_1.strides
        cupy.nansum(a_f, keepdims=True, out=out_1)
        assert out_1.strides == orig_1_strides
        testing.assert_allclose(out_1, a_f.get().sum(keepdims=True))
