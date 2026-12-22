from __future__ import annotations

import threading

from unittest import mock

import cupy
import numpy
import pytest

from cupy import testing
from cupy_tests.core_tests.fusion_tests import fusion_utils


class FusionTestBase:
    def generate_inputs(self, xp, nargs, dtype):
        inputs = [
            testing.shaped_random((3, 4), xp, dtype, scale=10, seed=seed)
            for seed in range(nargs)
        ]
        return inputs, {}

    def dtype_combination(self, xp, dtype1, dtype2):
        x = testing.shaped_random((3, 4), xp, dtype1, scale=10, seed=0)
        y = testing.shaped_random((3, 4), xp, dtype2, scale=10, seed=1)
        return (x, y), {}


class TestFusionInplaceUpdate(FusionTestBase):

    @testing.for_all_dtypes(no_bool=True)
    @fusion_utils.check_fusion(generate_inputs_args=(5,))
    def test_outarg_mixed(self, xp, dtype):
        def func(x, y, z, u, v):
            xp.add(x, y, out=z)
            xp.subtract(z, x, out=u)
            xp.multiply(z, x, out=v)
            return u

        return func

    @testing.for_all_dtypes(no_bool=True)
    @fusion_utils.check_fusion(generate_inputs_args=(2,))
    def test_iadd_multiple_times(self, xp, dtype):
        def func(x, y):
            x += y
            x += y
            x += y
            return x

        return func


class TestFusionTuple(FusionTestBase):

    @testing.for_all_dtypes(no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(3,))
    def test_tuple(self, xp, dtype):
        def func(x, y, z):
            w = x * y + z
            (x, w) = (w, x)
            return z * w + y + x

        return func

    @testing.for_all_dtypes(no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(3,))
    def test_return_tuple(self, xp, dtype):
        def func(x, y, z):
            return x + y, y + z, z * x

        return func

    @testing.for_all_dtypes(no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(3,))
    def test_multiple_outputdifferent_type_same_ufunc(self, xp, dtype):
        def func(x, y, z):
            x = x.astype('int32')
            y = x.astype('float32')
            return x + y, y + z, z + x

        return func

    @testing.for_all_dtypes(no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_return_empty_tuple(self, xp, dtype):
        def func(x):
            return ()

        return func

    @testing.for_all_dtypes(no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_return_singleton_tuple(self, xp, dtype):
        def func(x):
            return (x,)

        return func

    @pytest.mark.skipif(
        not fusion_utils.can_use_grid_synchronization(),
        reason='Requires CUDA grid synchronization')
    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(2,))
    def test_various_shape(self, xp, dtype):
        def func(x, y):
            a = x + y
            b = xp.sum(a, axis=0)
            x += b
            c = xp.sum(x, axis=0)
            y += c
            return c, b, x, y, a
        return func


class TestReturnNone(FusionTestBase):

    @testing.for_all_dtypes()
    @fusion_utils.check_fusion(generate_inputs_args=(0,))
    def test_pass(self, xp, dtype):
        def func():
            pass
        return func

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_iadd_once(self, xp, dtype):
        def func(x):
            x += 2
        return func

    @testing.for_all_dtypes(no_bool=True, no_complex=True)
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_iadd_twice(self, xp, dtype):
        def impl(x):
            x += x
            x += x
        return impl


class TestFusionNoneParams:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_python_none_parameter(self, xp, dtype):
        @cupy.fuse()
        def f(x, y, z):
            if y is None:
                return x * z
            return x + y + z

        x = testing.shaped_arange((10,), xp, dtype)
        y = testing.shaped_arange((10,), xp, dtype)
        z = testing.shaped_arange((10,), xp, dtype)
        return f(x, None, z) + f(x, y, z)


class TestSpecialValues(FusionTestBase):

    @testing.for_float_dtypes()
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_nan(self, xp, dtype):
        def func(x):
            x[:] = cupy.nan
            return x
        return func

    @testing.for_float_dtypes()
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_inf(self, xp, dtype):
        def func(x):
            x[:] = cupy.inf
            return x
        return func

    @testing.for_float_dtypes()
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_neginf(self, xp, dtype):
        def func(x):
            x[:] = -cupy.inf
            return x
        return func

    @testing.with_requires('numpy>=2.0')
    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_inf_where(self, xp, dtype):
        @cupy.fuse()
        def func(points, mask):
            return xp.where(mask[:, xp.newaxis], xp.inf, points)

        N = 256
        points = testing.shaped_random((N, 2), xp=xp, dtype=dtype)
        mask = testing.shaped_random((N,), xp=xp, dtype=dtype) > 0.5
        return func(points, mask)

    @testing.with_requires('numpy>=2.0')
    @testing.for_float_dtypes()
    @testing.numpy_cupy_allclose()
    def test_nan_where(self, xp, dtype):
        @cupy.fuse()
        def func(points, mask):
            return xp.where(mask[:, xp.newaxis], xp.nan, points)

        N = 256
        points = testing.shaped_random((N, 2), xp=xp, dtype=dtype)
        mask = testing.shaped_random((N,), xp=xp, dtype=dtype) > 0.5
        return func(points, mask)


class TestFusionDecorator:
    def test_without_paren(self):
        @cupy.fuse
        def func_wo_paren(x):
            """Fuse without parentheses"""
            return x + x

        assert func_wo_paren.__name__ == 'func_wo_paren'
        assert func_wo_paren.__doc__ == 'Fuse without parentheses'

    def test_with_paren(self):
        @cupy.fuse()
        def func_w_paren(x):
            """Fuse with parentheses"""
            return x + x

        assert func_w_paren.__name__ == 'func_w_paren'
        assert func_w_paren.__doc__ == 'Fuse with parentheses'

    def test_public_bytecode_with_kernel_name(self):
        @cupy.fuse(kernel_name='conditional_map')
        def f(x, *, negate=False):
            if negate:
                return -x
            return x + 1

        x = cupy.arange(5)
        testing.assert_array_equal(f(x), x + 1)
        testing.assert_array_equal(f(x, negate=True), -x)
        assert f.diagnostics['status'] == 'executed'
        plan = next(iter(f._plans.values()))[0]
        assert plan.regions[0].fusion.name == 'conditional_map'

    def test_public_host_scalar_arithmetic(self):
        def scale(amount):
            return 1.5 * amount + 2.

        @cupy.fuse
        def f(x, amount):
            return x * scale(amount)

        x = cupy.arange(5, dtype='float32')
        actual = f(x, 2.5)
        assert actual.dtype == x.dtype
        assert f.diagnostics['host_operations'] == ['mul', 'add']
        testing.assert_array_equal(actual, x * scale(2.5))

    def test_public_reduction_options(self):
        @cupy.fuse
        def f(x):
            return (x * x).sum(axis=1, dtype=numpy.float64, keepdims=True)

        x = cupy.arange(12, dtype='float32').reshape(3, 4)
        actual = f(x)
        assert f.diagnostics['status'] == 'executed'
        assert actual.dtype == numpy.float64
        testing.assert_array_equal(
            actual, (x * x).sum(axis=1, dtype=numpy.float64, keepdims=True))


@pytest.mark.thread_unsafe(reason="Uses mock.patch on global state")
class TestFusionKernelName:

    def check(self, xp, func, expected_name, is_elementwise):
        a = xp.arange(0, 12, dtype='d').reshape(3, 4)
        b = xp.arange(5, 17, dtype='d').reshape(3, 4)
        c = xp.arange(13, 25, dtype='d').reshape(3, 4)

        # Test kernel name (with mock)
        if xp is cupy:
            target = cupy._core._fusion_kernel.FusedKernel
            target_full_name = '{}.{}'.format(
                target.__module__, target.__name__)

            with mock.patch(target_full_name) as kernel:  # NOQA
                func(a, b, c)
                # TODO(asi1024): Uncomment after replace fusion implementation.
                # kernel.assert_called_once()
                # self.assertEqual(kernel.call_args.args[0], expected_name)

        # Test there's no error in computation (without mock)
        return func(a, b, c)

    @testing.numpy_cupy_allclose(atol=1e-5)
    def test_elementwise(self, xp):
        def func(a, b, c):
            @cupy.fuse()
            def func_a1(x, y, z):
                return (x + y) * z

            return func_a1(a, b, c)

        return self.check(xp, func, 'func_a1', True)

    @testing.numpy_cupy_allclose(atol=1e-5)
    def test_elementwise_with_name(self, xp):
        def func(a, b, c):
            @cupy.fuse(kernel_name='abc')
            def func_a1(x, y, z):
                return (x + y) * z

            return func_a1(a, b, c)

        return self.check(xp, func, 'abc', True)

    @testing.numpy_cupy_allclose(atol=1e-5)
    def test_reduction_premap(self, xp):
        def func(a, b, c):
            @cupy.fuse()
            def func_a1(x, y, z):
                return xp.sum((x + y) * z)

            return func_a1(a, b, c)

        return self.check(xp, func, 'func_a1', False)

    @testing.numpy_cupy_allclose(atol=1e-5)
    def test_reduction_postmap(self, xp):
        def func(a, b, c):
            @cupy.fuse()
            def func_a1(x):
                return xp.sqrt(xp.sum(x) + 10)

            return func_a1(a)

        return self.check(xp, func, 'func_a1', False)

    @testing.numpy_cupy_allclose(atol=1e-5)
    def test_reduction_01(self, xp):
        def func(a, b, c):
            @cupy.fuse()
            def func_a1(x, y, z):
                return xp.sqrt(xp.prod(x + y * z, axis=1) + 10)

            return func_a1(a, b, c)

        return self.check(xp, func, 'func_a1', False)

    @testing.numpy_cupy_allclose(atol=1e-5)
    def test_reduction_with_name(self, xp):
        def func(a, b, c):
            @cupy.fuse(kernel_name='abc')
            def func_a1(x, y, z):
                return xp.sum((x + y) * z)

            return func_a1(a, b, c)

        return self.check(xp, func, 'abc', False)


class TestFusionComposition:

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_array_equal()
    def test_composition(self, xp, dtype):
        @cupy.fuse()
        def f(x, y):
            return x - y * 2, x + y

        @cupy.fuse()
        def g(x, y, z):
            a, b = f(x + z, z - x * 3)
            c, d = f(x - y, y - z)
            return a + b * c - d

        @cupy.fuse()
        def h(x, y):
            a, b = f(x + y * 2, y * 3)
            return a - b * g(x - 2, x - 3, -y)

        x = testing.shaped_arange((3, 3), xp, dtype)
        y = testing.shaped_arange((3, 3), xp, dtype)
        return h(x, y)


class TestFusionCompile:

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_array_equal()
    def test_clear_cache(self, xp, dtype):
        @cupy.fuse()
        def f(x, y):
            return x - y * 2

        x = testing.shaped_arange((3, 3), xp, dtype)
        y = testing.shaped_arange((3, 3), xp, dtype)
        f.clear_cache()
        return f(x, y)


class TestFusionGetArrayModule(FusionTestBase):

    @testing.for_all_dtypes()
    @fusion_utils.check_fusion(generate_inputs_args=(1,))
    def test_get_array_module(self, xp, dtype):
        def func(x):
            assert xp == cupy.get_array_module(x)
            return x

        return func


class TestFusionThread:

    def test_thread(self):
        x = testing.shaped_arange((3, 3), cupy, cupy.int64)
        y = testing.shaped_arange((3, 3), cupy, cupy.int64)
        out = [None]

        @cupy.fuse()
        def f(x, y):
            return x + y * 2

        def _target(x, y):
            cupy.cuda.Device(0).use()
            out[0] = f(x, y)

        t = threading.Thread(target=_target, args=(x, y))
        t.daemon = True
        t.start()
        t.join()
        assert (out[0] == f(x, y)).all()

    @testing.numpy_cupy_array_equal()
    def test_thread_multiple_dtypes(self, xp):
        x1 = testing.shaped_arange((3, 3), xp, xp.int64)
        y1 = testing.shaped_arange((3, 3), xp, xp.int64)
        x2 = x1.astype(xp.float64)
        y2 = y1.astype(xp.float64)
        threads = [None] * 100
        out = [None] * 100

        @cupy.fuse()
        def f(x, y):
            return x + y * 2

        def _target(tid, x, y):
            if xp is cupy:
                xp.cuda.Device(0).use()
            out[tid] = f(x, y).astype(xp.int64)

        def run_thread(tid):
            x, y = (x1, y1) if tid % 2 == 0 else (x2, y2)
            t = threading.Thread(target=_target, args=(tid, x, y))
            threads[tid] = t
            t.daemon = True
            t.start()

        for tid in range(0, 50):
            run_thread(tid)

        for tid in range(0, 50):
            threads[tid].join()

        for tid in range(50, 100):
            run_thread(tid)

        for tid in range(50, 100):
            threads[tid].join()

        return xp.concatenate(out)


class TestFusionMultiDevice:

    @testing.multi_gpu(2)
    @testing.numpy_cupy_array_equal()
    def test_multi_device(self, xp):

        @cupy.fuse()
        def f(x, y):
            return x + y * 2

        with cupy.cuda.Device(0):
            x1 = testing.shaped_random((3, 3), xp, xp.int64, seed=0)
            y1 = testing.shaped_random((3, 3), xp, xp.int64, seed=1)
            out1 = f(x1, y1)

        with cupy.cuda.Device(1):
            x2 = testing.shaped_random((3, 3), xp, xp.int64, seed=2)
            y2 = testing.shaped_random((3, 3), xp, xp.int64, seed=3)
            out2 = f(x2, y2)

        return out1, out2


class TestFusionInvalid:

    def test_branch(self):
        @cupy.fuse()
        def f(x):
            if x > 0:
                return x
            return -x

        x = testing.shaped_random((3, 3), cupy, cupy.int64, seed=0)
        with pytest.raises(TypeError, match="Python scalar"):
            f(x)


def test_eager_on_analysis_refusal_executes_once():
    calls = []

    @cupy.fuse
    def f(x):
        calls.append(x)
        return x + 1

    x = cupy.arange(10)
    testing.assert_array_equal(f(x), x + 1)
    assert len(calls) == 1 and calls[0] is x
    assert f.diagnostics['status'] == 'eager'
