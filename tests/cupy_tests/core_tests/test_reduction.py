from __future__ import annotations

import unittest

import numpy
import pytest

import cupy
import cupy._core._accelerator as _acc
from cupy import _core
from cupy import testing
from cupy.exceptions import ComplexWarning, AxisError

from cupy.testing._protocol_helpers import (
    DummyObjectWithCuPyGetNDArray, DummyObjectWithCudaArrayInterface)


_noncontiguous_params = [
    # reduce at head axes
    {'shape': (2, 4, 3), 'trans': (2, 1, 0), 'axis': (0, 1)},
    # reduce at middle axes
    {'shape': (2, 4, 5, 3), 'trans': (3, 2, 1, 0), 'axis': (1, 2)},
    # reduce at tail axes
    {'shape': (2, 4, 3), 'trans': (2, 1, 0), 'axis': (1, 2)},
    # out_axis = (0,)
    {'shape': (0, 4, 3), 'trans': (2, 1, 0), 'axis': (0, 1)},
    # out_axis = ()
    {'shape': (2, 4, 3), 'trans': (2, 1, 0), 'axis': (0, 1, 2)},
]


class AbstractReductionTestBase:

    def get_sum_func(self):
        raise NotImplementedError()

    @testing.numpy_cupy_allclose(contiguous_check=False)
    def check_int8_sum(self, shape, xp, axis=None, keepdims=False, trans=None):
        a = testing.shaped_random(shape, xp, 'b')
        if trans:
            a = a.transpose(*trans)
        sum_func = self.get_sum_func()
        if xp == cupy:
            return sum_func(
                a, axis=axis, keepdims=keepdims)
        else:
            return a.sum(axis=axis, keepdims=keepdims, dtype='b')


class SimpleReductionFunctionTestBase(AbstractReductionTestBase):

    def get_sum_func(self):
        return _core.create_reduction_func(
            'my_sum', ('b->b',), ('in0', 'a + b', 'out0 = a', None), 0)


class TestSimpleReductionFunction(
        unittest.TestCase, SimpleReductionFunctionTestBase):
    def test_overlapping_output(self):
        kernel = _core.create_reduction_func(
            'overlapping_sum', ('q->q',),
            ('in0', 'a + b', 'out0 = a', None), 0)
        a = cupy.arange(64 * 64, dtype='int64').reshape(64, 64)
        expected = a.get()
        numpy.sum(expected, axis=1, out=expected[0])
        out = a[0]
        result = kernel(a, axis=1, out=out)
        assert result is out
        testing.assert_array_equal(a, expected)

    def test_subclass_output(self):
        class Array(cupy.ndarray):
            pass

        a = cupy.arange(6, dtype='int8').view(Array)
        result = self.get_sum_func()(a)
        assert type(result) is cupy.ndarray
        testing.assert_array_equal(result, 15)

    def test_shape1(self):
        for i in range(1, 10):
            self.check_int8_sum((2 ** i,))
            self.check_int8_sum((2 ** i - 1,))
            self.check_int8_sum((2 ** i + 1,))

    def test_shape2(self):
        for i in range(1, 10):
            self.check_int8_sum((2 ** i, 1000), axis=0)
            self.check_int8_sum((2 ** i - 1, 1000), axis=0)
            self.check_int8_sum((2 ** i + 1, 1000), axis=0)

    def test_shape3(self):
        for i in range(1, 10):
            self.check_int8_sum((2 ** i, 1000), axis=1)
            self.check_int8_sum((2 ** i - 1, 1000), axis=1)
            self.check_int8_sum((2 ** i + 1, 1000), axis=1)

    def test_shape4(self):
        self.check_int8_sum((512, 256 * 256), axis=0)
        self.check_int8_sum((512, 256 * 256), axis=1)

        self.check_int8_sum((512 + 1, 256 * 256 + 1), axis=0)
        self.check_int8_sum((512 + 1, 256 * 256 + 1), axis=1)

    def test_shape5(self):
        block_size = 512
        size = ((2 << 32) // block_size)
        self.check_int8_sum((size, 1), axis=1)
        self.check_int8_sum((size, 1), axis=0)


@testing.parameterize(*_noncontiguous_params)
class TestSimpleReductionFunctionNonContiguous(
        SimpleReductionFunctionTestBase, unittest.TestCase):

    def test_noncontiguous(self):
        self.check_int8_sum(self.shape, trans=self.trans, axis=self.axis)


@testing.parameterize(*testing.product({
    'backend': ([], ['cub']),
}))
class TestSimpleReductionFunctionComplexWarning(unittest.TestCase):

    def setUp(self):
        self.accelerators = _core.get_reduction_accelerators()
        _core.set_reduction_accelerators(self.backend)

    def tearDown(self):
        _core.set_reduction_accelerators(self.accelerators)

    @testing.for_complex_dtypes(name='c_dtype')
    @testing.for_float_dtypes(name='f_dtype')
    @testing.numpy_cupy_allclose()
    def test_warns(self, xp, c_dtype, f_dtype):
        with pytest.warns(ComplexWarning):
            out = xp.ones((8,), dtype=c_dtype).sum(dtype=f_dtype)
        return out


class TestSimpleReductionFunctionInvalidAxis:
    @pytest.mark.parametrize('axis', [
        2,
        (-3,),
        (0, 7),
    ])
    def test_axis_overrun(self, axis):
        for xp in (numpy, cupy):
            a = xp.ones((2, 2))
            with pytest.raises(AxisError):
                a.sum(axis=axis)

    @pytest.mark.parametrize('axis', [
        (1, 1),
        (0, -2),
    ])
    def test_axis_repeated(self, axis):
        for xp in (numpy, cupy):
            a = xp.ones((2, 2))
            with pytest.raises(ValueError):
                a.sum(axis=axis)


class ReductionKernelTestBase(AbstractReductionTestBase):

    def get_sum_func(self):
        return cupy.ReductionKernel(
            'T x', 'T out', 'x', 'a + b', 'out = a', '0', 'my_sum')


class TestReductionKernel(ReductionKernelTestBase, unittest.TestCase):

    def test_explicit_none_output(self):
        a = cupy.arange(6, dtype='float32').reshape(2, 3)
        result = self.get_sum_func()(a, None, axis=1)
        testing.assert_array_equal(result, a.get().sum(axis=1))

    def test_supplied_output_shape(self):
        kernel = self.get_sum_func()
        for shape in ((2, 1), (2, 3), (0, 3)):
            a = cupy.arange(numpy.prod(shape), dtype='float32').reshape(shape)
            out = cupy.empty(shape[0], dtype='float32')
            result = kernel(a, axis=1, out=out)
            assert result is out
            testing.assert_array_equal(result, a.get().sum(axis=1))

    def test_scalar_input_without_shape(self):
        kernel = cupy.ReductionKernel(
            'float32 x', 'float32 y', 'x', 'a + b', 'y = a', '0',
            'scalar_sum')
        with pytest.raises(ValueError, match='Loop size is undecided'):
            kernel(1)

    def test_shape1(self):
        for i in range(1, 10):
            self.check_int8_sum((2 ** i,))
            self.check_int8_sum((2 ** i - 1,))
            self.check_int8_sum((2 ** i + 1,))

    def test_shape2(self):
        for i in range(1, 10):
            self.check_int8_sum((2 ** i, 1000), axis=0)
            self.check_int8_sum((2 ** i - 1, 1000), axis=0)
            self.check_int8_sum((2 ** i + 1, 1000), axis=0)

    def test_shape3(self):
        for i in range(1, 10):
            self.check_int8_sum((2 ** i, 1000), axis=1)
            self.check_int8_sum((2 ** i - 1, 1000), axis=1)
            self.check_int8_sum((2 ** i + 1, 1000), axis=1)

    def test_shape4(self):
        self.check_int8_sum((512, 256 * 256), axis=0)
        self.check_int8_sum((512, 256 * 256), axis=1)
        self.check_int8_sum((512 + 1, 256 * 256 + 1), axis=0)
        self.check_int8_sum((512 + 1, 256 * 256 + 1), axis=1)


@testing.parameterize(*_noncontiguous_params)
class TestReductionKernelNonContiguous(
        ReductionKernelTestBase, unittest.TestCase):

    def test_noncontiguous(self):
        self.check_int8_sum(self.shape, trans=self.trans, axis=self.axis)


class TestReductionKernelInvalidArgument(unittest.TestCase):

    def test_invalid_kernel_name(self):
        with self.assertRaisesRegex(ValueError, 'Invalid kernel name'):
            cupy.ReductionKernel(
                'T x', 'T y', 'x', 'a + b', 'y = a', '0', name='1')


class TestReductionKernelMultipleOutputs:

    kernel = cupy.ReductionKernel(
        'T x', 'T y, T z', 'x', 'a + b', 'y = a, z = a * 2', '0', 'two_out')

    @pytest.mark.parametrize('keepdims', [False, True])
    def test_returns_all_outputs(self, keepdims):
        x = testing.shaped_arange((3, 4), cupy, 'f')
        y, z = self.kernel(x, axis=1, keepdims=keepdims)
        expected = x.sum(axis=1, keepdims=keepdims)
        testing.assert_array_equal(y, expected)
        testing.assert_array_equal(z, expected * 2)

    def test_positional_outputs(self):
        x = testing.shaped_arange((3, 4), cupy, 'f')
        y, z = cupy.empty(3, 'f'), cupy.empty(3, 'f')
        ret = self.kernel(x, y, z, axis=1)
        assert ret[0] is y and ret[1] is z
        testing.assert_array_equal(z, x.sum(axis=1) * 2)

    def test_zero_size_output(self):
        y, z = self.kernel(cupy.empty((0, 4), 'f'), axis=1)
        assert y.shape == z.shape == (0,)

    @pytest.mark.thread_unsafe(reason="Mutates the accelerators.")
    @pytest.mark.parametrize('shape, order, axis', [
        ((300, 1000), 'C', 1),
        ((1000, 6, 50), 'F', 0),
        ((100000,), 'C', None),
    ])
    def test_cub(self, shape, order, axis):
        x = testing.shaped_random(shape, cupy, 'd', order=order)
        old = _acc.get_reduction_accelerators()
        _acc.set_reduction_accelerators(['cub'])
        try:
            y, z = self.kernel(x, axis=axis)
        finally:
            _acc.set_reduction_accelerators(old)
        testing.assert_allclose(y, x.sum(axis=axis))
        testing.assert_allclose(z, 2 * x.sum(axis=axis))

    @pytest.mark.thread_unsafe(reason="Mutates the accelerators.")
    @pytest.mark.parametrize('in_params, map_expr, post_map_expr', [
        # input name clashes with a local of the CUB template
        ('T i', 'i * 2', 'y = a, z = a'),
        # _in_ind only exists in the generic kernel
        ('T x', 'x', 'y = a, z = a / _in_ind.size()'),
    ])
    @pytest.mark.parametrize('axis', [1, None])
    def test_cub_fallback(self, in_params, map_expr, post_map_expr, axis):
        k = cupy.ReductionKernel(
            in_params, 'T y, T z', map_expr, 'a + b', post_map_expr, '0',
            'cub_fallback')
        x = testing.shaped_random((300, 1000), cupy, 'd')
        old = _acc.get_reduction_accelerators()
        try:
            _acc.set_reduction_accelerators([])
            expected = k(x, axis=axis)
            _acc.set_reduction_accelerators(['cub'])
            actual = k(x, axis=axis)
        finally:
            _acc.set_reduction_accelerators(old)
        testing.assert_allclose(actual[0], expected[0])
        testing.assert_allclose(actual[1], expected[1])

    @pytest.mark.thread_unsafe(reason="Mutates the accelerators.")
    def test_cub_fallback_f_order_strides(self):
        def kernel(name):
            return cupy.ReductionKernel(
                'T i', 'T y, T z', 'i * 2', 'a + b', 'y = a, z = a', '0',
                name)
        k1, k2 = kernel('cub_fallback_f1'), kernel('cub_fallback_f2')
        x = testing.shaped_random((1000, 6, 50), cupy, 'd', order='F')
        y, z = cupy.zeros((6, 50)), cupy.zeros((6, 50))
        old = _acc.get_reduction_accelerators()
        _acc.set_reduction_accelerators(['cub'])
        try:
            first, _ = k1(x, axis=0)
            second, _ = k1(x, axis=0)
            k2(x, y, z, axis=0)
        finally:
            _acc.set_reduction_accelerators(old)
        assert first.strides == second.strides == y.strides == (400, 8)
        testing.assert_allclose(y, 2 * x.sum(axis=0))

    @pytest.mark.thread_unsafe(reason="Mutates the accelerators.")
    def test_cub_strided_outputs(self):
        x = testing.shaped_random((300, 1000), cupy, 'd')
        y, z = cupy.zeros((300, 2)), cupy.zeros((300, 2))
        old = _acc.get_reduction_accelerators()
        _acc.set_reduction_accelerators(['cub'])
        try:
            self.kernel(x, y[:, 0], z[:, 1], axis=1)
        finally:
            _acc.set_reduction_accelerators(old)
        testing.assert_allclose(y[:, 0], x.sum(axis=1))
        testing.assert_allclose(z[:, 1], 2 * x.sum(axis=1))


class TestReductionKernelCachedCode:

    @pytest.fixture(autouse=True)
    def setUp(self):
        self.old_routine_accelerators = _acc.get_routine_accelerators()
        self.old_reduction_accelerators = _acc.get_reduction_accelerators()
        # Disable CUB
        _acc.set_reduction_accelerators([])
        _acc.set_routine_accelerators([])
        yield
        _acc.set_routine_accelerators(self.old_routine_accelerators)
        _acc.set_reduction_accelerators(self.old_reduction_accelerators)

    def test_cached_code(self):
        kernel = cupy.ReductionKernel(
            'T x', 'T y', 'x', 'a + b', 'y = a', '0', name='cached_code')
        assert len(kernel._cached_codes) == 0
        x = cupy.arange(10)
        kernel(x)
        assert len(kernel._cached_codes) == 1
        kernel(x)
        assert len(kernel._cached_codes) == 1
        kernel(x.astype(cupy.float32))
        assert len(kernel._cached_codes) == 2

    def test_simple_cached_code(self):
        kernel = _core.create_reduction_func(
            'my_sum', ('q->q', 'f->f'), ('in0', 'a + b', 'out0 = a', None), 0)
        assert len(kernel._cached_codes) == 0
        x = cupy.arange(10)
        kernel(x)
        assert len(kernel._cached_codes) == 1
        kernel(x)
        assert len(kernel._cached_codes) == 1
        kernel(x.astype(cupy.float32))
        assert len(kernel._cached_codes) == 2


class TestLargeMultiDimReduction(
        ReductionKernelTestBase, unittest.TestCase):

    def test_large_dims_keep_kernels(self):
        # This test creates a CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
        # if the output array dims are not reduced
        shape = (4, 3, 2, 4, 3, 2, 2)
        axis = (1, 4, 3, 6)
        self.check_int8_sum(shape, axis=axis, keepdims=True)


class TestArgumentTypes:
    kernel = _core.create_reduction_func(
        'my_sum', ('f->f',), ('in0', 'a + b', 'out0 = a', None), 0)

    @pytest.mark.parametrize('cupy_like', [
        DummyObjectWithCuPyGetNDArray,
        DummyObjectWithCudaArrayInterface,
    ])
    def test_cupy_like_protocols(self, cupy_like):
        # Check that reduction kernels work on the cupy like protocols
        x = cupy_like(cupy.arange(10, dtype=cupy.float32))
        res = self.kernel(x)
        assert res == 45

    def test_bad_argument(self):
        with pytest.raises(TypeError, match="Argument 'a' has incorrect type"):
            self.kernel(numpy.array([1, 2, 3]))
