from __future__ import annotations

import itertools

import numpy
import pytest

import cupy
from cupy import testing
from cupy_tests.core_tests.fusion_tests import fusion_utils


def _permutate_shapes(shapes_list):
    # Permutates input shapes
    permutated_shapes_set = set()
    for shapes in shapes_list:
        for permutated_shapes in itertools.permutations(shapes):
            permutated_shapes_set.add(permutated_shapes)
    return list(permutated_shapes_set)


@pytest.mark.parametrize(
    "shapes",
    _permutate_shapes([
        # Same shapes
        ((1,), (1,)),
        ((3, 4), (3, 4)),

        # Broadcast
        ((10,), (1,)),
        ((3, 4), (3, 1)),
        ((3, 4), (1, 4)),
        ((3, 4), (4,)),
        ((3, 4), (1, 1)),
        ((3, 4), (1,)),
        ((2, 3, 4), (1, 1, 1)),
        ((3, 1), (1, 4)),
        ((2, 1, 4), (3, 1)),

        # TODO(asi1024): Fix testing.shaped_random to support 0-dim array.
        # # 0-dim shape
        # ((), ()),
        # ((1,), ()),
        # ((3,), ()),
        # ((2, 3), ()),

        # 0-size shape
        ((0,), (0,)),
        ((0,), (1,)),
        ((2, 0, 3), (2, 0, 3)),
        ((2, 0, 3), (0, 1)),

        # Large case
        ((256, 256), (256,)),
        ((256, 256), (256, 1)),
    ])
)
class TestFusionBroadcast:

    def generate_inputs(self, xp, shapes):
        shape1, shape2 = shapes
        x = testing.shaped_random(shape1, xp, 'int64', scale=10, seed=0)
        y = testing.shaped_random(shape2, xp, 'int64', scale=10, seed=1)
        return (x, y), {}

    @fusion_utils.check_fusion()
    def test_broadcast(self, xp, shapes):
        return lambda x, y: x + y

    # TODO(asi1024): Uncomment after replace fusion implementation.

    # @fusion_utils.check_fusion(accept_error=ValueError)
    # def test_broadcast_inplace(self, xp, shapes):
    #     def impl(x, y):
    #         x += y
    #     return impl


@pytest.mark.parametrize(
    "shapes",
    _permutate_shapes([
        ((2,), (3,)),
        ((2,), (0,)),
        ((3, 2), (3, 3)),
        ((3, 2), (2, 2)),
        ((3,), (1, 2)),
    ])
)
class TestFusionBroadcastInvalid:

    def generate_inputs(self, xp, shapes):
        shape1, shape2 = shapes
        x = testing.shaped_random(shape1, xp, 'int64', scale=10, seed=0)
        y = testing.shaped_random(shape2, xp, 'int64', scale=10, seed=1)
        return (x, y), {}

    @fusion_utils.check_fusion(accept_error=ValueError)
    def test_broadcast(self, xp, shapes):
        return lambda x, y: x + y

    @fusion_utils.check_fusion(accept_error=ValueError)
    def test_broadcast_inplace(self, xp, shapes):
        def impl(x, y):
            x += y
        return impl


class TestFusionParseInput:

    def generate_inputs(self, xp):
        x = testing.shaped_random((3, 4), xp, 'int64', scale=10, seed=0)
        return (x,), {}

    @fusion_utils.check_fusion()
    def test_add(self, xp):
        return lambda x: x + x

    # TODO(asi1024): Should fix cupy.ufunc
    @fusion_utils.check_fusion(accept_error=(ValueError, TypeError))
    def test_add_too_less_param(self, xp):
        return lambda x: xp.add(x)

    # TODO(asi1024): Should fix cupy.ufunc
    @fusion_utils.check_fusion(accept_error=(ValueError, TypeError))
    def test_add_too_much_param(self, xp):
        return lambda x: xp.add(x, x, x, x)

    @fusion_utils.check_fusion(accept_error=TypeError)
    def test_add_none(self, xp):
        return lambda x: x + None

    @fusion_utils.check_fusion(accept_error=TypeError)
    def test_add_object(self, xp):
        return lambda x: x + object()

    # TODO(asi1024): Should fix cupy.ufunc
    # @fusion_utils.check_fusion()
    # def test_add_out_none(self, xp):
    #     def impl(x):
    #         xp.add(x, x, None)
    #         return x
    #     return impl

    @fusion_utils.check_fusion()
    def test_add_kwargs_out_none(self, xp):
        def impl(x):
            xp.add(x, x, out=None)
        return impl

    # TODO(asi1024): Should fix cupy.ufunc
    # @fusion_utils.check_fusion(accept_error=ValueError)
    # def test_add_both_out_none(self, xp):
    #     def impl(x):
    #         xp.add(x, x, None, out=None)
    #     return impl

    @fusion_utils.check_fusion(accept_error=TypeError)
    def test_add_out_object(self, xp):
        def impl(x):
            xp.add(x, x, object())
            return x
        return impl

    @fusion_utils.check_fusion(accept_error=TypeError)
    def test_add_kwargs_out_object(self, xp):
        def impl(x):
            xp.add(x, x, out=object())
            return x
        return impl

    @fusion_utils.check_fusion()
    def test_divmod(self, xp):
        return lambda x: xp.divmod(x, x)


class TestFusionOutDtype:

    def generate_inputs(self, xp, dtype1, dtype2):
        x = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=0)
        y = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=1)
        z = testing.shaped_random((3, 4), xp, dtype2, scale=10, seed=2)
        return (x, y, z), {}

    @testing.for_all_dtypes_combination(
        names=('dtype1', 'dtype2'), full=True, no_complex=True)
    @fusion_utils.check_fusion(accept_error=TypeError)
    @testing.with_requires('numpy>=1.13')
    def test_outarg(self, xp, dtype1, dtype2):
        def impl(x, y, z):
            xp.add(x, y, out=z)
            return z
        return impl


class TestFusionScalar:

    def generate_inputs(self, xp, dtype1, dtype2):
        array = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=0)
        return (array,), {}

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion()
    def test_python_scalar_r(self, xp, dtype1, dtype2):
        def func(array):
            py_scalar = dtype2(1).item()
            return array + py_scalar

        return func

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion()
    def test_numpy_scalar_r(self, xp, dtype1, dtype2):
        def func(array):
            np_scalar = dtype2(1)
            return array + np_scalar

        return func

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion()
    def test_python_scalar_l(self, xp, dtype1, dtype2):
        def func(array):
            py_scalar = dtype2(1).item()
            return py_scalar + array

        return func

    @testing.with_requires('numpy>=1.25')
    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion()
    def test_numpy_scalar_l(self, xp, dtype1, dtype2):
        def func(array):
            np_scalar = dtype2(1)
            return np_scalar + array

        return func

    def python_scalar_param_r(self, xp, dtype1, dtype2):
        array = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=0)
        py_scalar = dtype2(1).item()
        return (array, py_scalar), {}

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(generate_inputs_name='python_scalar_param_r')
    def test_python_scalar_param_r(self, xp, dtype1, dtype2):
        def func(array, py_scalar):
            return array + py_scalar

        return func

    def python_scalar_param_l(self, xp, dtype1, dtype2):
        array = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=0)
        py_scalar = dtype2(1).item()
        return (py_scalar, array), {}

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(generate_inputs_name='python_scalar_param_l')
    def test_python_scalar_param_l(self, xp, dtype1, dtype2):
        def func(py_scalar, array):
            return py_scalar + array

        return func

    def numpy_scalar_param_r(self, xp, dtype1, dtype2):
        array = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=0)
        np_scalar = dtype2(1)
        return (array, np_scalar), {}

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(generate_inputs_name='numpy_scalar_param_r')
    def test_numpy_scalar_param_r(self, xp, dtype1, dtype2):
        def func(array, np_scalar):
            return array + np_scalar

        return func

    def numpy_scalar_param_l(self, xp, dtype1, dtype2):
        array = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=0)
        np_scalar = dtype2(1)
        return (np_scalar, array), {}

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(generate_inputs_name='numpy_scalar_param_l')
    def test_numpy_scalar_param_l(self, xp, dtype1, dtype2):
        def func(np_scalar, array):
            return np_scalar + array

        return func

    def numpy_scalar_params_binop(self, xp, dtype1, dtype2):
        scalar1 = dtype1(1)
        scalar2 = dtype2(1)
        array = testing.shaped_random((3, 4), xp, 'int64', scale=10, seed=0)
        return (scalar1, scalar2, array), {}

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(
        generate_inputs_name='numpy_scalar_params_binop')
    def test_numpy_scalar_params_binop(self, xp, dtype1, dtype2):
        def func(scalar1, scalar2, array):
            dtype = (scalar1 + scalar2).dtype
            return array.astype(dtype)

        return func

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(
        generate_inputs_name='numpy_scalar_params_binop')
    def test_scalar_inplace_update(self, xp, dtype1, dtype2):
        def func(scalar1, scalar2, array):
            scalar1_copy = scalar1
            scalar1 += scalar2
            return array + scalar1 + scalar1_copy

        return func

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(generate_inputs_name='numpy_scalar_param_r')
    def test_scalar_inplace_update_with_array(self, xp, dtype1, dtype2):
        def func(array, scalar):
            scalar += array
            return scalar

        return func

    @testing.for_all_dtypes_combination(names=('dtype1', 'dtype2'))
    @fusion_utils.check_fusion(generate_inputs_name='numpy_scalar_param_r')
    def test_scalar_and_constant_mix(self, xp, dtype1, dtype2):
        # Example from gh-8536
        def func(array, scalar):
            return 1.0 - (array * array) / (scalar * scalar)

        return func


_FUSION_INDEXING = [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(
            not fusion_utils.can_use_grid_synchronization(),
            reason='Requires CUDA grid synchronization',
        ),
    ),
]


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
@pytest.mark.parametrize('array_type,scalar', [
    ('float32', 0.7), ('int32', 300), ('complex64', 1.00000001 + 2j),
])
def test_python_scalar_product_preserves_array_dtype(
        use_indexing, array_type, scalar):
    x = cupy.zeros(3, dtype=array_type)

    @cupy.fuse()
    def product_add(x, scalar):
        if use_indexing:
            x = x[:]
        return x + scalar * scalar

    result = product_add(x, scalar)
    assert (product_add.new_fusion is not None) == use_indexing
    expected = x + scalar * scalar
    assert result.dtype == expected.dtype
    testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
def test_python_scalar_and_typed_scalar(use_indexing):
    x = cupy.zeros(3, dtype='float32')

    @cupy.fuse()
    def scale_add(x, scalar):
        if use_indexing:
            x = x[:]
        return x + 2.0 * scalar

    # Reuse the same fused callable across typed and weak Python scalars to
    # verify both dtype resolution and fusion cache key separation.
    for scalar in (numpy.float64(0.7), 0.7, numpy.float32(0.7)):
        result = scale_add(x, scalar)
        expected = x + 2.0 * scalar
        assert result.dtype == expected.dtype
        testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
def test_typed_scalar_on_left_of_python_scalar(use_indexing):
    x = cupy.zeros(3, dtype='float32')
    scale = numpy.float64(2)

    @cupy.fuse()
    def scale_add(x, s):
        if use_indexing:
            x = x[:]
        return x + scale * s

    result = scale_add(x, 0.7)
    assert (scale_add.new_fusion is not None) == use_indexing
    expected = x + scale * 0.7
    assert result.dtype == expected.dtype == cupy.float64
    testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
def test_explicit_scalar_ufunc_keeps_result_dtype(use_indexing):
    x = cupy.zeros(3, dtype='float32')

    @cupy.fuse()
    def explicit_ufunc(x, scalar):
        if use_indexing:
            x = x[:]
        return x + cupy.multiply(scalar, scalar)

    result = explicit_ufunc(x, 0.7)
    expected = x + cupy.multiply(0.7, 0.7)
    assert result.dtype == expected.dtype
    testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
def test_chained_python_scalar_operations(use_indexing):
    x = cupy.zeros(3, dtype='float32')

    @cupy.fuse()
    def add_expression(x, s):
        if use_indexing:
            x = x[:]
        return x + (-s + s * s)

    result = add_expression(x, 0.7)
    expected = x + (-0.7 + 0.7 * 0.7)
    assert result.dtype == expected.dtype
    testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
def test_augmented_assignment_rebinds_weak_scalar_result(use_indexing):
    x = cupy.zeros(3, dtype='float32')

    @cupy.fuse()
    def add_expression(x, s):
        if use_indexing:
            x = x[:]
        squared = s ** 2
        original = squared
        squared += 1.0
        return x + squared, x + original

    updated, original = add_expression(x, 2.0)
    assert (add_expression.new_fusion is not None) == use_indexing
    assert updated.dtype == original.dtype == x.dtype
    testing.assert_array_equal(updated, x + 5.0)
    testing.assert_array_equal(original, x + 4.0)


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
@pytest.mark.parametrize('scalar', [0.7, 300, 1 + 1e-4j])
def test_python_scalar_product_with_float64_array(use_indexing, scalar):
    # Explicit regression cases from gh-10515
    x = cupy.zeros(3, dtype='float64')

    @cupy.fuse()
    def product_add(x, scalar):
        if use_indexing:
            x = x[:]
        return x + scalar * scalar

    result = product_add(x, scalar)
    expected = x + scalar * scalar
    assert result.dtype == expected.dtype
    testing.assert_allclose(result, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize('use_indexing', _FUSION_INDEXING)
@pytest.mark.parametrize('s1,s2', [(1, 2), (2, 1)])
def test_comparison_scalar_not_marked_weak(use_indexing, s1, s2):
    x = cupy.array([-2, 0, 3], dtype='int8')

    @cupy.fuse()
    def clip_with_cmp(x, a, b):
        if use_indexing:
            x = x[:]
        return cupy.clip(x, a < b, 1)

    result = clip_with_cmp(x, s1, s2)
    expected = cupy.clip(x, s1 < s2, 1)
    assert result.dtype == cupy.int8
    assert result.dtype == expected.dtype
    testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('use_indexing', [False, True])
def test_bool_scalar_not_marked_weak(use_indexing):
    x = cupy.array([-2, 0, 3], dtype='int8')

    @cupy.fuse()
    def clip_with_bool(x, lo):
        if use_indexing:
            x = x[:]
        return cupy.clip(x, lo, 1)

    for lo in (False, True):
        result = clip_with_bool(x, lo)
        expected = cupy.clip(x, lo, 1)
        assert result.dtype == cupy.int8
        assert result.dtype == expected.dtype
        testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('use_indexing', [False, True])
def test_bool_and_int_scalar_cache_separation(use_indexing):
    x = cupy.array([False, True], dtype='bool')

    @cupy.fuse()
    def add_scalar(x, s):
        if use_indexing:
            x = x[:]
        return x + s

    for s in (1, True, False):
        result = add_scalar(x, s)
        assert (add_scalar.new_fusion is not None) == use_indexing
        expected = x + s
        assert result.dtype == expected.dtype
        testing.assert_array_equal(result, expected)
