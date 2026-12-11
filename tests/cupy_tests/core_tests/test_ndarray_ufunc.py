from __future__ import annotations

import warnings

import numpy
import pytest

import cupy
import cupy.cuda.cutensor
from cupy import testing
from cupy._core import _accelerator
try:
    from ml_dtypes import bfloat16
except ImportError:
    bfloat16 = None


class C(cupy.ndarray):

    def __new__(cls, *args, info=None, **kwargs):
        obj = super().__new__(cls, *args, **kwargs)
        obj.info = info
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.info = getattr(obj, 'info', None)


class TestArrayUfunc:

    @testing.for_all_dtypes()
    def test_unary_op(self, dtype):
        a = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        outa = numpy.sin(a)
        # numpy operation produced a cupy array
        assert isinstance(outa, cupy.ndarray)
        b = a.get()
        outb = numpy.sin(b)
        assert numpy.allclose(outa.get(), outb)

    @testing.for_all_dtypes()
    def test_unary_op_out(self, dtype):
        a = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        b = a.get()
        outb = numpy.sin(b)
        # pre-make output with same type as input
        outa = cupy.array(numpy.array([0, 1, 2]), dtype=outb.dtype)
        numpy.sin(a, out=outa)
        assert numpy.allclose(outa.get(), outb)

    @testing.for_all_dtypes()
    def test_binary_op(self, dtype):
        a1 = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        a2 = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        outa = numpy.add(a1, a2)
        # numpy operation produced a cupy array
        assert isinstance(outa, cupy.ndarray)
        b1 = a1.get()
        b2 = a2.get()
        outb = numpy.add(b1, b2)
        assert numpy.allclose(outa.get(), outb)

    @testing.for_all_dtypes()
    def test_binary_op_out(self, dtype):
        a1 = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        a2 = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        outa = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        numpy.add(a1, a2, out=outa)
        b1 = a1.get()
        b2 = a2.get()
        outb = numpy.add(b1, b2)
        assert numpy.allclose(outa.get(), outb)

    @testing.for_all_dtypes()
    def test_binary_mixed_op(self, dtype):
        a1 = cupy.array(numpy.array([0, 1, 2]), dtype=dtype)
        a2 = cupy.array(numpy.array([0, 1, 2]), dtype=dtype).get()
        with pytest.raises(TypeError):
            # attempt to add cupy and numpy arrays
            numpy.add(a1, a2)
        with pytest.raises(TypeError):
            # check reverse order
            numpy.add(a2, a1)
        with pytest.raises(TypeError):
            # reject numpy output from cupy
            numpy.add(a1, a1, out=a2)
        with pytest.raises(TypeError):
            # reject cupy output from numpy
            numpy.add(a2, a2, out=a1)
        with pytest.raises(ValueError):
            # bad form for out=
            # this is also an error with numpy array
            numpy.sin(a1, out=())
        with pytest.raises(ValueError):
            # bad form for out=
            # this is also an error with numpy array
            numpy.sin(a1, out=(a1, a1))

    @testing.numpy_cupy_array_equal()
    def test_indexing(self, xp):
        a = cupy.testing.shaped_arange((3, 1), xp)[:, :, None]
        b = cupy.testing.shaped_arange((3, 2), xp)[:, None, :]
        return a * b

    @testing.numpy_cupy_array_equal()
    def test_shares_memory(self, xp):
        a = cupy.testing.shaped_arange((1000, 1000), xp, 'int64')
        b = xp.transpose(a)
        a += b
        return a

    def test_subclass_unary_op(self):
        a = cupy.array([0, 1, 2]).view(C)
        a.info = 1
        outa = cupy.sin(a)
        assert isinstance(outa, C)
        assert outa.info is not None and outa.info == 1

        b = a.get()
        outb = numpy.sin(b)
        testing.assert_allclose(outa, outb)

    @pytest.mark.parametrize('rows', [0, 2])
    def test_subclass_broadcast_template(self, rows):
        class Array(cupy.ndarray):
            def __array_finalize__(self, parent):
                self.parent = parent

        a = cupy.ones((1, 3)).view(Array)
        result = cupy.add(a, cupy.ones((rows, 3)))
        assert isinstance(result, Array)
        assert result.parent is a
        testing.assert_array_equal(result, numpy.full((rows, 3), 2.0))

    def test_subclass_binary_op(self):
        a0 = cupy.array([0, 1, 2]).view(C)
        a0.info = 1
        a1 = cupy.array([3, 4, 5]).view(C)
        a1.info = 2
        outa = cupy.add(a0, a1)
        assert isinstance(outa, C)
        # a0 is used to initialize outa.info
        assert outa.info is not None and outa.info == 1

        b0 = a0.get()
        b1 = a1.get()
        outb = numpy.add(b0, b1)
        testing.assert_allclose(outa, outb)

    def test_subclass_binary_op_mixed(self):
        a0 = cupy.array([0, 1, 2])
        a1 = cupy.array([3, 4, 5]).view(C)
        a1.info = 1
        outa = cupy.add(a0, a1)
        assert isinstance(outa, C)
        # The first appearance of C's instance is used to initialize outa.info
        assert outa.info is not None and outa.info == 1

        b0 = a0.get()
        b1 = a1.get()
        outb = numpy.add(b0, b1)
        testing.assert_allclose(outa, outb)

    @testing.numpy_cupy_array_equal()
    def test_ufunc_outer(self, xp):
        a = cupy.testing.shaped_arange((3, 4), xp)
        b = cupy.testing.shaped_arange((5, 6), xp)
        return numpy.add.outer(a, b)

    @testing.numpy_cupy_array_equal()
    def test_ufunc_at(self, xp):
        a = cupy.testing.shaped_arange((10,), xp)
        b = cupy.testing.shaped_arange((5,), xp)
        indices = xp.array([0, 3, 6, 7, 9])
        numpy.add.at(a, indices, b)
        return a

    @testing.numpy_cupy_array_equal()
    def test_ufunc_at_scalar(self, xp):
        a = cupy.testing.shaped_arange((10,), xp)
        b = 7
        indices = xp.array([0, 3, 6, 7, 9])
        numpy.add.at(a, indices, b)
        return a

    @testing.numpy_cupy_array_equal()
    def test_ufunc_reduce(self, xp):
        a = cupy.testing.shaped_arange((10, 12), xp)
        return numpy.add.reduce(a, axis=-1)

    @testing.numpy_cupy_array_equal()
    def test_ufunc_accumulate(self, xp):
        a = cupy.testing.shaped_arange((10, 12), xp)
        return numpy.add.accumulate(a, axis=-1)

    @testing.numpy_cupy_array_equal()
    def test_ufunc_reduceat(self, xp):
        a = cupy.testing.shaped_arange((10, 12), xp)
        indices = xp.array([0, 3, 6, 7, 9])
        return numpy.add.reduceat(a, indices, axis=-1)


class TestUfunc:
    def test_broadcast_error_includes_output(self):
        a = cupy.empty((0, 3))
        out = cupy.empty((2, 3))
        with pytest.raises(ValueError) as error:
            cupy.add(a, 1, out=out)
        assert str(error.value) == (
            'operands could not be broadcast together with shapes '
            '(0, 3) () (2, 3)')

    @pytest.mark.parametrize('ufunc', [
        'add',
        'sin',
    ])
    @testing.numpy_cupy_equal()
    def test_types(self, xp, ufunc):
        types = getattr(xp, ufunc).types
        if xp == numpy:
            assert isinstance(types, list)
            types = list(dict.fromkeys(  # remove dups: numpy/numpy#7897
                sig for sig in types
                # CuPy does not support the following dtypes:
                # (c)longdouble, datetime, timedelta, and object.
                if not any(t in sig for t in 'GgMmO')
            ))
        if xp == cupy and bfloat16 is not None:
            # Ugly, but fetch the char from the `loop` and remove it
            # (at the time of writing the char was E, hopefully it'll change)
            types = [t for t in types if numpy.dtype(bfloat16).char not in t]
        return types

    @testing.numpy_cupy_allclose()
    def test_unary_out_tuple(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        out = xp.zeros((2, 3), dtype)
        ret = xp.sin(a, out=(out,))
        assert ret is out
        return ret

    @testing.numpy_cupy_allclose()
    def test_unary_out_positional_none(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        return xp.sin(a, None)

    @testing.numpy_cupy_allclose()
    def test_binary_out_tuple(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        b = xp.ones((2, 3), dtype)
        out = xp.zeros((2, 3), dtype)
        ret = xp.add(a, b, out=(out,))
        assert ret is out
        return ret

    @testing.numpy_cupy_allclose()
    def test_biary_out_positional_none(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        b = xp.ones((2, 3), dtype)
        return xp.add(a, b, None)

    @testing.numpy_cupy_allclose()
    def test_divmod_out_tuple(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        b = testing.shaped_reverse_arange((2, 3), xp, dtype)
        out0 = xp.zeros((2, 3), dtype)
        out1 = xp.zeros((2, 3), dtype)
        ret = xp.divmod(a, b, out=(out0, out1))
        assert ret[0] is out0
        assert ret[1] is out1
        return ret

    @testing.numpy_cupy_allclose()
    def test_divmod_out_positional_none(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        b = xp.ones((2, 3), dtype)
        return xp.divmod(a, b, None, None)

    @testing.numpy_cupy_allclose()
    def test_divmod_out_partial(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        b = testing.shaped_reverse_arange((2, 3), xp, dtype)
        out0 = xp.zeros((2, 3), dtype)
        ret = xp.divmod(a, b, out0)  # out1 is None
        assert ret[0] is out0
        return ret

    @testing.numpy_cupy_allclose()
    def test_divmod_out_partial_tuple(self, xp):
        dtype = xp.float64
        a = testing.shaped_arange((2, 3), xp, dtype)
        b = testing.shaped_reverse_arange((2, 3), xp, dtype)
        out1 = xp.zeros((2, 3), dtype)
        ret = xp.divmod(a, b, out=(None, out1))
        assert ret[1] is out1
        return ret


class TestUfuncWhere:

    @testing.for_all_dtypes()
    @testing.numpy_cupy_allclose()
    def test_binary(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        b = testing.shaped_reverse_arange((4, 5), xp, dtype)
        out = xp.zeros((4, 5), dtype)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=0)
        ret = xp.add(a, b, out=out, where=where)
        assert ret is out
        return ret

    @testing.for_all_dtypes(no_bool=True)
    @testing.numpy_cupy_allclose(atol=1e-5, rtol=1e-5)
    def test_unary(self, xp, dtype):
        a = testing.shaped_arange((4, 5), xp, dtype)
        out = testing.shaped_reverse_arange((4, 5), xp, dtype)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=1)
        return xp.negative(a, out=out, where=where)

    @testing.numpy_cupy_allclose()
    def test_positional_out(self, xp):
        a = testing.shaped_arange((4, 5), xp, xp.float64)
        out = xp.full((4, 5), -1.0)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=2)
        return xp.sin(a, out, where=where)

    @testing.numpy_cupy_allclose()
    def test_multiple_outputs(self, xp):
        a = testing.shaped_arange((4, 5), xp, xp.float64) + 7
        out0 = xp.full((4, 5), -1.0)
        out1 = xp.full((4, 5), -2.0)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=3)
        ret = xp.divmod(a, 3.0, out=(out0, out1), where=where)
        assert ret[0] is out0 and ret[1] is out1
        return ret

    @testing.numpy_cupy_allclose()
    def test_broadcast_where(self, xp):
        a = testing.shaped_arange((4, 5), xp, xp.float32)
        out = xp.zeros((4, 5), xp.float32)
        where = xp.array([True, False, True, True, False])
        return xp.multiply(a, 3, out=out, where=where)

    @testing.numpy_cupy_allclose()
    def test_where_broadcasts_inputs(self, xp):
        a = testing.shaped_arange((5,), xp, xp.float64)
        out = xp.zeros((4, 5))
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=4)
        return xp.add(a, 1, out=out, where=where)

    def test_where_larger_than_out(self):
        for xp in (numpy, cupy):
            a = xp.ones(3)
            with pytest.raises(ValueError):
                xp.add(a, 1, out=xp.zeros(3), where=xp.ones((2, 3), bool))

    @pytest.mark.parametrize('where', [
        True, False, None, numpy.True_, numpy.False_, 1, 0, 0.5, 0j])
    @testing.numpy_cupy_array_equal()
    def test_scalar(self, xp, where):
        a = testing.shaped_arange((4, 5), xp, xp.int32)
        out = xp.full((4, 5), -1, xp.int32)
        return xp.add(a, a, out=out, where=where)

    @pytest.mark.parametrize('where', [True, False])
    def test_scalar_out_of_range(self, where):
        for xp in (numpy, cupy):
            a = xp.ones(3, xp.int8)
            with pytest.raises(OverflowError):
                xp.add(a, 300, out=xp.zeros(3, xp.int8), where=where)

    @pytest.mark.parametrize('where', [True, False])
    @testing.numpy_cupy_array_equal()
    def test_0d_array(self, xp, where):
        a = testing.shaped_arange((4, 5), xp, xp.int32)
        out = xp.full((4, 5), -1, xp.int32)
        return xp.add(a, a, out=out, where=xp.array(where))

    @testing.numpy_cupy_allclose()
    def test_casting_to_out(self, xp):
        a = testing.shaped_arange((4, 5), xp, xp.int32)
        out = xp.full((4, 5), 0.5, xp.float64)
        where = testing.shaped_random((4, 5), xp, xp.bool_, seed=5)
        return xp.add(a, a, out=out, where=where)

    @testing.numpy_cupy_array_equal()
    def test_noncontiguous(self, xp):
        a = testing.shaped_arange((6, 8), xp, xp.int64)[::2, ::-3]
        out = xp.full((8, 6), -1, xp.int64).T[::2, :3]
        where = testing.shaped_random((3, 6), xp, xp.bool_, seed=6)[:, ::2]
        xp.subtract(a, 1, out=out, where=where)
        return out

    @testing.numpy_cupy_array_equal()
    def test_where_overlaps_out(self, xp):
        m = testing.shaped_random((2 ** 20,), xp, xp.bool_, seed=7)
        x = testing.shaped_random((2 ** 20,), xp, xp.bool_, seed=8)
        xp.logical_not(x, out=m[::-1], where=m)
        return m

    @testing.numpy_cupy_array_equal()
    def test_zero_size(self, xp):
        out = xp.zeros((0, 5))
        return xp.add(out, 1, out=out, where=xp.ones((0, 5), bool))

    @testing.numpy_cupy_allclose()
    def test_outer(self, xp):
        a = testing.shaped_arange((2,), xp, xp.float64)
        b = testing.shaped_arange((3,), xp, xp.float64)
        out = xp.full((2, 3), -1.0)
        return xp.add.outer(a, b, out=out, where=xp.array([True, False, True]))

    @testing.for_dtypes('bifdFD')
    def test_non_bool_where(self, dtype):
        for xp in (numpy, cupy):
            a = xp.ones(3)
            with pytest.raises(TypeError, match="to dtype\\('bool'\\)"):
                xp.add(a, 1, out=xp.zeros(3), where=xp.ones(3, dtype))

    def test_numpy_where(self):
        a = cupy.ones(3)
        with pytest.raises(TypeError, match='Unsupported type'):
            cupy.add(a, 1, out=cupy.zeros(3), where=numpy.ones(3, bool))

    @testing.with_requires('numpy>=2.4')
    @pytest.mark.parametrize('kwargs, warns', [
        ({'where': True}, False),
        ({'where': False}, True),
        ({'where': numpy.True_}, True),
        ({'where': 'mask'}, True),
        ({'where': 'mask', 'out': None}, False),
        ({'where': 'mask', 'out': (None,)}, False),
        ({'where': 'mask', 'out': 'array'}, False),
    ])
    def test_where_without_out_warns(self, kwargs, warns):
        for xp in (numpy, cupy):
            a = xp.ones(3)
            kw = dict(kwargs)
            if kw['where'] == 'mask':
                kw['where'] = a > 0
            if kw.get('out') == 'array':
                kw['out'] = xp.zeros(3)
            with testing.assert_warns(UserWarning) if warns else \
                    warnings.catch_warnings():
                if not warns:
                    warnings.simplefilter('error')
                xp.add(a, 1, **kw)

    @testing.with_requires('numpy>=2.4')
    @pytest.mark.parametrize('out_positional', [False, True])
    def test_positional_out_warns(self, out_positional):
        for xp in (numpy, cupy):
            a = xp.ones(3)
            out = xp.zeros(3) if out_positional else None
            if out_positional:
                with warnings.catch_warnings():
                    warnings.simplefilter('error')
                    xp.add(a, 1, out, where=a > 0)
            else:
                with testing.assert_warns(UserWarning):
                    xp.add(a, 1, out, where=a > 0)

    def test_warning_points_to_caller(self):
        a = cupy.ones(3)
        with pytest.warns(UserWarning, match="'where' used without") as rec:
            cupy.add(a, 1, where=a > 0)
        assert rec[0].filename == __file__

    def test_invalid_arguments_do_not_warn(self):
        a = cupy.ones(3)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(TypeError):
                cupy.add(a, 1, where=numpy.ones(3, bool))
            with pytest.raises(TypeError):
                cupy.add(a, 1, where=a > 0, order='C')

    def test_array_ufunc(self):
        a = testing.shaped_arange((4, 5), cupy, cupy.float64)
        out = cupy.full((4, 5), -1.0)
        where = testing.shaped_random((4, 5), cupy, cupy.bool_, seed=9)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            numpy.add(a, 1, out=out, where=where)
            numpy.add(a, 1, out=None, where=where)
        expected = numpy.full((4, 5), -1.0)
        numpy.add(a.get(), 1, out=expected, where=where.get())
        testing.assert_array_equal(out, expected)

    def test_array_ufunc_defers_on_foreign_where(self):
        class Foreign:
            pass

        with pytest.raises(TypeError, match='NotImplemented'):
            numpy.add(cupy.ones(3), 1, out=cupy.zeros(3), where=Foreign())

    def test_where_override(self):
        class Where:
            def __cupy_override_elementwise_kernel__(
                    self, kernel, *args, **kwargs):
                return kernel, args, kwargs

        a = cupy.ones(3)
        where = Where()
        kernel, args, kwargs = cupy.add(a, 1, where=where)
        assert kernel is cupy.add
        assert args == (a, 1)
        assert kwargs == {'where': where}

    def test_docstring_signature(self):
        assert cupy.add.__doc__.startswith(
            "add(x1, x2, /, out=None, \\*, where=True, ")

    @pytest.mark.thread_unsafe(reason='Accelerator mutation.')
    @pytest.mark.parametrize('accelerators', [
        [], pytest.param(['cutensor'], marks=pytest.mark.skipif(
            not cupy.cuda.cutensor.available,
            reason='cuTENSOR is not available'))])
    @pytest.mark.parametrize('where', ['mask', False])
    @pytest.mark.parametrize('ufunc', ['add', 'multiply', 'subtract'])
    @testing.for_dtypes('fd')
    @testing.numpy_cupy_allclose()
    def test_accelerators(self, xp, dtype, ufunc, where, accelerators):
        a = testing.shaped_arange((20, 30), xp, dtype)
        b = testing.shaped_reverse_arange((20, 30), xp, dtype)
        out = xp.full((20, 30), -1, dtype)
        if where == 'mask':
            where = testing.shaped_random((20, 30), xp, xp.bool_, seed=8)
        old = _accelerator.get_elementwise_accelerators()
        _accelerator.set_elementwise_accelerators(accelerators)
        try:
            return getattr(xp, ufunc)(a, b, out=out, where=where)
        finally:
            _accelerator.set_elementwise_accelerators(old)

    def test_fusion_rejects_where(self):
        @cupy.fuse()
        def f(x):
            return cupy.add(x, 1, where=x > 0)
        with pytest.raises(TypeError):
            f(cupy.ones(3))
