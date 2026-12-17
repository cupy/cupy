from __future__ import annotations

import unittest

import numpy
import pytest

import cupy
from cupy import testing
from cupy.cuda import runtime
from cupy.cuda.texture import (ChannelFormatDescriptor, CUDAarray,
                               ResourceDescriptor, TextureDescriptor,
                               TextureObject,)


class TestUserkernel(unittest.TestCase):

    def test_explicit_none_output(self):
        kernel = cupy.ElementwiseKernel(
            'T x', 'T y, T z', 'y = x + 1; z = x + 2',
            'optional_outputs')
        a = cupy.arange(6, dtype='float32')
        out = cupy.empty_like(a)
        y, z = kernel(a, None, out)
        assert z is out
        testing.assert_array_equal(y, a.get() + 1)
        testing.assert_array_equal(z, a.get() + 2)

    def test_manual_indexing(self, n=100):
        in1 = cupy.random.uniform(-1, 1, n).astype(cupy.float32)
        in2 = cupy.random.uniform(-1, 1, n).astype(cupy.float32)
        uesr_kernel_1 = cupy.ElementwiseKernel(
            'T x, T y',
            'T z',
            '''
                z = x + y;
            ''',
            'uesr_kernel_1')
        out1 = uesr_kernel_1(in1, in2)

        uesr_kernel_2 = cupy.ElementwiseKernel(
            'raw T x, raw T y',
            'raw T z',
            '''
                z[i] = x[i] + y[i];
            ''',
            'uesr_kernel_2')
        out2 = uesr_kernel_2(in1, in2, size=n)

        testing.assert_array_equal(out1, out2)

    def test_broadcast_error_ignores_raw_shape(self):
        kernel = cupy.ElementwiseKernel(
            'raw float32 raw_x, float32 x, float32 y', 'float32 z',
            'z = x + y', 'raw_broadcast_error')
        raw = cupy.empty(17, dtype='float32')
        x = cupy.empty(2, dtype='float32')
        y = cupy.empty(3, dtype='float32')
        with pytest.raises(ValueError) as error:
            kernel(raw, x, y)
        assert str(error.value) == (
            'operands could not be broadcast together with shapes '
            '() (2,) (3,)')

    def test_python_scalar(self):
        for typ in (int, float, bool):
            dtype = numpy.dtype(typ).type
            in1_cpu = numpy.random.randint(0, 1, (4, 5)).astype(dtype)
            in1 = cupy.array(in1_cpu)
            scalar_value = typ(2)
            uesr_kernel_1 = cupy.ElementwiseKernel(
                'T x, T y',
                'T z',
                '''
                    z = x + y;
                ''',
                'uesr_kernel_1')
            out1 = uesr_kernel_1(in1, scalar_value)

            expected = in1_cpu + dtype(2)
            testing.assert_array_equal(out1, expected)

    @testing.for_all_dtypes()
    def test_numpy_scalar(self, dtype):
        in1_cpu = numpy.random.randint(0, 1, (4, 5)).astype(dtype)
        in1 = cupy.array(in1_cpu)
        scalar_value = dtype(2)
        uesr_kernel_1 = cupy.ElementwiseKernel(
            'T x, T y',
            'T z',
            '''
                z = x + y;
            ''',
            'uesr_kernel_1')
        out1 = uesr_kernel_1(in1, scalar_value)

        expected = in1_cpu + dtype(2)
        testing.assert_array_equal(out1, expected)

    def test_cached_code(self):
        in1 = cupy.random.uniform(-1, 1, 100).astype(cupy.float32)
        in2 = cupy.random.uniform(-1, 1, 100).astype(cupy.float32)
        user_kernel_1 = cupy.ElementwiseKernel(
            'T x, T y',
            'T z',
            '''
                z = x + y;
            ''',
            'uesr_kernel_1')
        assert len(user_kernel_1._cached_codes) == 0
        user_kernel_1(in1, in2)
        assert len(user_kernel_1._cached_codes) == 1
        user_kernel_1(in1, in2)
        assert len(user_kernel_1._cached_codes) == 1
        user_kernel_1(in1.astype(cupy.float64), in2.astype(cupy.float64))
        assert len(user_kernel_1._cached_codes) == 2


class TestElementwiseKernelSize(unittest.TestCase):
    # Tests to check whether size argument raises ValueError correctly
    # depending on the raw specifiers of a user kernel.

    def setUp(self):
        self.arr1 = cupy.array([1, 2], dtype='float32')
        self.arr2 = cupy.array([3, 4], dtype='float32')

    def raises_size_not_allowed(self):
        return pytest.raises(ValueError, match=r'^Specified \'size\' can')

    def raises_size_required(self):
        return pytest.raises(ValueError, match=r'^Loop size is undecided\.')

    def create_kernel(self, input_raw, output_raw):
        # Creates a no-op kernel with given parameter specification.
        # input_raw and output_raw are tuples of True/False whose
        # corresponding parameter will be designated as 'raw' if True.
        input_types = (
            ', '.join([
                '{}float32 x{}'.format(
                    ('raw ' if raw else ''), i)
                for i, raw in enumerate(input_raw)]))
        output_types = (
            ', '.join([
                '{}float32 y{}'.format(
                    ('raw ' if raw else ''), i)
                for i, raw in enumerate(output_raw)]))
        return cupy.ElementwiseKernel(input_types, output_types, '', 'kernel')

    def test_all_raws(self):
        # Input arrays are all raw -> size required
        kernel1 = self.create_kernel((True, True), (False,))
        kernel1(self.arr1, self.arr2, size=2)
        with self.raises_size_required():
            kernel1(self.arr1, self.arr2)
        kernel2 = self.create_kernel((True, True), (True,))
        kernel2(self.arr1, self.arr2, size=2)
        with self.raises_size_required():
            kernel2(self.arr1, self.arr2)

    def test_all_scalars(self):
        kernel = self.create_kernel((False,), (False,))
        with self.raises_size_required():
            kernel(1)
        assert kernel(1, size=2).shape == (2,)

    def test_no_arguments(self):
        kernel = self.create_kernel((), (False,))
        with self.raises_size_required():
            kernel()
        assert kernel(size=2).shape == (2,)

    def test_all_nonraws(self):
        # All arrays are not raw -> size not allowed
        kernel1 = self.create_kernel((False, False), (False,))
        with self.raises_size_not_allowed():
            kernel1(self.arr1, self.arr2, size=2)
        kernel2 = self.create_kernel((False, False), (True,))
        with self.raises_size_not_allowed():
            kernel2(self.arr1, self.arr2, size=2)

    def test_some_nonraws(self):
        # Some arrays are not raw -> size not allowed
        kernel1 = self.create_kernel((True, False), (False,))
        with self.raises_size_not_allowed():
            kernel1(self.arr1, self.arr2, size=2)
        kernel2 = self.create_kernel((False, True), (False,))
        with self.raises_size_not_allowed():
            kernel2(self.arr1, self.arr2, size=2)
        kernel3 = self.create_kernel((True, False), (True,))
        with self.raises_size_not_allowed():
            kernel3(self.arr1, self.arr2, size=2)
        kernel4 = self.create_kernel((False, True), (True,))
        with self.raises_size_not_allowed():
            kernel4(self.arr1, self.arr2, size=2)

    def test_scalars_and_nonraws(self):
        # Combination of scalars and non-raw arrays -> size not allowed
        kernel1 = self.create_kernel((False, False), (False,))
        with self.raises_size_not_allowed():
            kernel1(self.arr1, 7, size=2)
        kernel2 = self.create_kernel((False, False), (False,))
        with self.raises_size_not_allowed():
            kernel2(7, self.arr1, size=2)
        kernel3 = self.create_kernel((False, False), (True,))
        with self.raises_size_not_allowed():
            kernel3(self.arr1, 7, size=2)
        kernel4 = self.create_kernel((False, False), (True,))
        with self.raises_size_not_allowed():
            kernel4(7, self.arr1, size=2)

    def test_scalars_and_raws_and_nonraws(self):
        # Combination of scalars and raw arrays and non-raw arrays
        #                                                   -> size not allowed
        kernel1 = self.create_kernel((False, False, True), (False,))
        with self.raises_size_not_allowed():
            kernel1(self.arr1, 7, self.arr2, size=2)
        kernel2 = self.create_kernel((False, False, True), (True,))
        with self.raises_size_not_allowed():
            kernel2(self.arr1, 7, self.arr2, size=2)

    def test_scalars_and_raws(self):
        # Combination of scalars and raw arrays -> size required
        kernel1 = self.create_kernel((True, False), (False,))
        kernel1(self.arr1, 7, size=2)
        with self.raises_size_required():
            kernel1(self.arr1, 7)
        kernel2 = self.create_kernel((False, True), (False,))
        kernel2(7, self.arr1, size=2)
        with self.raises_size_required():
            kernel2(7, self.arr1)
        kernel3 = self.create_kernel((True, False), (True,))
        kernel3(self.arr1, 7, size=2)
        with self.raises_size_required():
            kernel3(self.arr1, 7)
        kernel4 = self.create_kernel((False, True), (True,))
        kernel4(7, self.arr1, size=2)
        with self.raises_size_required():
            kernel4(7, self.arr1)

    def test_size_determined_by_output(self):
        # All the input args are unsized, but the size can be determined by the
        # output arg. size argument is not allowed.

        # Raw input
        kernel1 = self.create_kernel((True,), (False,))
        kernel1(self.arr1, self.arr2)
        with self.raises_size_not_allowed():
            kernel1(self.arr1, self.arr2, size=2)

        # Scalar input
        kernel2 = self.create_kernel((False,), (False,))
        kernel2(self.arr1, self.arr2)
        with self.raises_size_not_allowed():
            kernel2(7, self.arr2, size=2)

        # No input
        kernel3 = self.create_kernel((), (False,))
        kernel3(self.arr1)
        with self.raises_size_not_allowed():
            kernel3(self.arr1, size=2)

    def test_no_input_and_raw_output(self):
        # No input and the given output is raw -> size required
        kernel1 = self.create_kernel((), (True,))
        kernel1(self.arr1, size=2)
        with self.raises_size_required():
            kernel1(self.arr1)


@testing.parameterize(*testing.product({
    'value': [-1, 2 ** 32, 2 ** 63 - 1, -(2 ** 63)],
}))
class TestUserkernelScalar(unittest.TestCase):

    @testing.for_all_dtypes()
    @testing.numpy_cupy_array_equal()
    def test_scalar(self, xp, dtype):
        x = testing.shaped_arange((2, 3, 4), xp, dtype)
        y = numpy.array(self.value).astype(dtype)[()]
        if xp is numpy:
            return x + y
        else:
            kernel = cupy.ElementwiseKernel('T x, T y', 'T z', 'z = x + y')
            return kernel(x, y)


class TestUserkernelManualBlockSize(unittest.TestCase):

    def test_invalid_block_size(self):
        x = testing.shaped_arange((2, 3, 4), cupy, cupy.float32)
        kernel = cupy.ElementwiseKernel('T x, T y', 'T z', 'z = x + y')
        with pytest.raises(ValueError):
            kernel(x, 1, block_size=0)

    def test_block_size(self):
        x = testing.shaped_arange((2, 3, 4), cupy, cupy.float32)
        kernel = cupy.ElementwiseKernel('T x, T y', 'T z', 'z = x + y')
        y = kernel(x, 1, block_size=1)
        testing.assert_array_equal(y, x + 1)


@testing.parameterize(*testing.product({
    'dimensions': ((64, 0, 0), (64, 32, 0), (64, 32, 19)),
}))
@pytest.mark.skipif(runtime.is_hip,
                    reason='texture support on HIP is not yet implemented')
class TestElementwiseKernelTexture(unittest.TestCase):

    def _prep_texture(self):
        width, height, depth = self.dimensions
        dim = 3 if depth != 0 else 2 if height != 0 else 1

        # generate input data and allocate output buffer
        shape = (depth, height, width) if dim == 3 else \
                (height, width) if dim == 2 else \
                (width,)

        # prepare input, output, and texture memory
        # self.data holds the data stored in the texture memory
        tex_data = cupy.random.random(shape, dtype=cupy.float32)
        ch = ChannelFormatDescriptor(32, 0, 0, 0,
                                     runtime.cudaChannelFormatKindFloat)
        arr = CUDAarray(ch, width, height, depth)
        arr.copy_from(tex_data)

        # create resource and texture descriptors
        res = ResourceDescriptor(runtime.cudaResourceTypeArray, cuArr=arr)
        address_mode = (runtime.cudaAddressModeClamp,
                        runtime.cudaAddressModeClamp)
        tex = TextureDescriptor(address_mode, runtime.cudaFilterModePoint,
                                runtime.cudaReadModeElementType)

        # create a texture object
        return TextureObject(res, tex), tex_data, shape

    def _prep_kernel1D(self):
        return cupy.ElementwiseKernel(
            'T x, U texObj',
            'T y',
            '''
            T temp = tex1D<T>(texObj,
                              float(i)
                              );
            y = temp + x;
            ''', name='test_tex1D')

    def _prep_kernel2D(self):
        return cupy.ElementwiseKernel(
            'T x, U texObj, uint64 width',
            'T y',
            '''
            T temp = tex2D<T>(texObj,
                              (float)(i % width),
                              (float)(i / width)
                              );
            y = temp + x;
            ''', name='test_tex2D')

    def _prep_kernel3D(self):
        return cupy.ElementwiseKernel(
            'T x, U texObj, uint64 width, uint64 height',
            'T y',
            '''
            T temp = tex3D<T>(texObj,
                              (float)((i % (width * height)) % width),
                              (float)((i % (width * height)) / width),
                              (float)((i / (width * height)))
                              );
            y = temp + x;
            ''', name='test_tex3D')

    def test_texture_input(self):
        width, height, depth = self.dimensions
        dim = 3 if depth != 0 else 2 if height != 0 else 1

        texobj, data, shape = self._prep_texture()
        ker = getattr(self, f'_prep_kernel{dim}D')()

        # prepare input
        args = [None, texobj]
        size = width
        if height > 0:
            size *= height
            args.append(width)
        if depth > 0:
            size *= depth
            args.append(height)
        in_arr = cupy.arange(size, dtype=cupy.float32)
        in_arr = in_arr.reshape(shape)
        args[0] = in_arr

        # compute and validate output
        out_arr = ker(*args)
        expected = in_arr + data
        testing.assert_allclose(out_arr, expected)


class TestHeaderPreambleOrdering:

    @pytest.mark.thread_unsafe(reason='Modifies _error_on_unknown_header')
    def test_user_preamble_include_sees_generated_typedef(
            self, tmp_path, monkeypatch):
        from cupy._core import _header_cache_keys

        # User headers included via preamble (even under <cuda/...> via -I)
        # must remain after generated parameter typedefs (T).
        cuda_dir = tmp_path / 'cuda'
        cuda_dir.mkdir()
        (cuda_dir / 'user_typedef_helper.cuh').write_text(
            '__device__ inline T add_typedef_one(T v) { return v + T(1); }\n'
        )
        monkeypatch.setattr(
            _header_cache_keys, '_error_on_unknown_header', False
        )

        kern = cupy.ElementwiseKernel(
            'T x',
            'T y',
            'y = add_typedef_one(x)',
            'test_user_typedef_header',
            preamble='#include <cuda/user_typedef_helper.cuh>\n',
            options=(f'-I{tmp_path}',),
        )
        x = cupy.arange(16, dtype=cupy.float32)
        y = kern(x)
        testing.assert_array_equal(y, x + 1)

        code = next(iter(kern.cached_codes.values()))
        assert code.index('typedef float T;') < code.index(
            '#include <cuda/user_typedef_helper.cuh>'
        )

    def test_internal_header_preamble_precedes_typedef(self):
        kern = cupy.ElementwiseKernel(
            'T x',
            'T y',
            'y = x + T(2)',
            'test_internal_hdr_preamble',
            _header_preamble='#include <cupy/math_constants.h>\n',
        )
        x = cupy.arange(8, dtype=cupy.float32)
        y = kern(x)
        testing.assert_array_equal(y, x + 2)

        code = next(iter(kern.cached_codes.values()))
        assert code.index('#include <cupy/math_constants.h>') < code.index(
            'typedef float T;'
        )

    @pytest.mark.skipif(runtime.is_hip, reason='translate_cucomplex is CUDA')
    def test_get_cupy_header_immutable_after_translate_cucomplex(self):
        import importlib
        from cupyx.scipy.ndimage import _spline_prefilter_core

        expected = cupy._core.core._get_cupy_header()
        rk = cupy.RawKernel(
            '#include <cuComplex.h>\n'
            'extern "C" __global__ void k_cplx(cuFloatComplex* x) {}\n',
            'k_cplx',
            translate_cucomplex=True,
        )
        rk.compile()

        assert cupy._core.core._get_cupy_header() == expected
        importlib.reload(_spline_prefilter_core)
        assert _spline_prefilter_core._FILTER_GENERAL.startswith(expected)
