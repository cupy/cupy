from __future__ import annotations

import numpy
import pytest
import cupy
from cupy import testing
from cupy.exceptions import AxisError


class TestPacking:

    @testing.for_int_dtypes()
    @testing.numpy_cupy_array_equal()
    def check_packbits(self, data, xp, dtype, bitorder='big'):
        # Note numpy <= 1.9 raises an Exception when an input array is bool.
        # See https://github.com/numpy/numpy/issues/5377
        a = xp.array(data, dtype=dtype)
        return xp.packbits(a, bitorder=bitorder)

    @testing.numpy_cupy_array_equal()
    def check_unpackbits(self, data, xp, bitorder='big'):
        a = xp.array(data, dtype=xp.uint8)
        return xp.unpackbits(a, bitorder=bitorder)

    def test_packbits(self):
        self.check_packbits([0])
        self.check_packbits([1])
        self.check_packbits([0, 1])
        self.check_packbits([1, 0, 1, 1, 0, 1, 1, 1])
        self.check_packbits([1, 0, 1, 1, 0, 1, 1, 1, 1])
        self.check_packbits(numpy.arange(24).reshape((2, 3, 4)) % 2)

    def test_packbits_order(self):
        for bo in ['big', 'little']:
            self.check_packbits([0], bitorder=bo)
            self.check_packbits([1], bitorder=bo)
            self.check_packbits([0, 1], bitorder=bo)
            self.check_packbits([1, 0, 1, 1, 0, 1, 1, 1], bitorder=bo)
            self.check_packbits([1, 0, 1, 1, 0, 1, 1, 1, 1], bitorder=bo)
            self.check_packbits(numpy.arange(24).reshape((2, 3, 4)) % 2,
                                bitorder=bo)

    def test_packbits_empty(self):
        # Note packbits of numpy <= 1.11 has a bug against empty arrays.
        # See https://github.com/numpy/numpy/issues/8324
        self.check_packbits([])

    @pytest.mark.parametrize('axis', [0, 1, -1])
    @pytest.mark.parametrize('bitorder', ['big', 'little'])
    @testing.numpy_cupy_array_equal()
    def test_packbits_axis(self, axis, bitorder, xp):
        a = xp.arange(7 * 8 * 9).reshape(7, 8, 9) % 3
        return xp.packbits(a[::-1, :, ::-1], axis=axis, bitorder=bitorder)

    @pytest.mark.parametrize(
        'shape, axis', [((), 0), ((2, 0), 1), ((0, 9), 1)])
    @testing.numpy_cupy_array_equal()
    def test_packbits_axis_edge_cases(self, shape, axis, xp):
        return xp.packbits(xp.ones(shape, dtype=bool), axis=axis)

    def test_packbits_invalid_axis(self):
        a = cupy.array([1, 0])
        with pytest.raises(AxisError):
            cupy.packbits(a, axis=1)
        with pytest.raises(TypeError):
            cupy.packbits(a, axis=0.5)

    def test_pack_invalid_order(self):
        a = cupy.array([10, 20, 30])
        pytest.raises(ValueError, cupy.packbits, a, bitorder='ascendant')
        pytest.raises(ValueError, cupy.packbits, a, bitorder=10.4)

    def test_pack_invalid_array(self):
        fa = cupy.array([10, 20, 30], dtype=float)
        pytest.raises(TypeError, cupy.packbits, fa)

    @testing.slow
    @pytest.mark.thread_unsafe(reason='Allocation too large.')
    @pytest.mark.parametrize(
        'bitorder, expected', [('big', 128), ('little', 1)])
    def test_packbits_large_input(self, bitorder, expected):
        a = packed = None
        try:
            a = cupy.zeros(2**31 + 1, dtype=cupy.uint8)
            a[-1] = 1
            packed = cupy.packbits(a, bitorder=bitorder)
            assert packed[-1] == expected
        except MemoryError:
            pytest.skip('out of memory in test.')
        finally:
            del packed, a
            cupy.get_default_memory_pool().free_all_blocks()

    def test_unpackbits(self):
        self.check_unpackbits([])
        self.check_unpackbits([0])
        self.check_unpackbits([1])
        self.check_unpackbits([255])
        self.check_unpackbits([100, 200, 123, 213])

    def test_unpack_invalid_array(self):
        a = cupy.array([10, 20, 30])
        pytest.raises(TypeError, cupy.unpackbits, a)
        pytest.raises(TypeError, cupy.unpackbits, a.astype(float))

    def test_pack_unpack_order(self):
        for bo in ['big', 'little']:
            self.check_unpackbits([], bitorder=bo)
            self.check_unpackbits([0], bitorder=bo)
            self.check_unpackbits([1], bitorder=bo)
            self.check_unpackbits([255], bitorder=bo)
            self.check_unpackbits([100, 200, 123, 213], bitorder=bo)

    def test_unpack_invalid_order(self):
        a = cupy.array([10, 20, 30], dtype=cupy.uint8)
        pytest.raises(ValueError, cupy.unpackbits, a, bitorder='r')
        pytest.raises(ValueError, cupy.unpackbits, a, bitorder=10)
