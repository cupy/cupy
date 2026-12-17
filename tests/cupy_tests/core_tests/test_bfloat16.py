from __future__ import annotations

import numpy
import pytest

import cupy
from cupy.cuda import runtime
from cupy import testing
from cupy._core import _accelerator


if not runtime.is_hip and cupy.cuda.get_local_runtime_version() < 12020:
    # We may be ablel to enable this, but for now skip to pass tests.
    pytest.skip(allow_module_level=True,
                reason="bfloat16 is missing some features")

if numpy.lib.NumpyVersion(numpy.__version__) < "2.1.2":
    pytest.skip(allow_module_level=True,
                reason="bfloat16 not enabled due to NumPy bug.")


ml_dtypes = pytest.importorskip('ml_dtypes')
BF16 = numpy.dtype(ml_dtypes.bfloat16)
TOL = float(ml_dtypes.finfo(BF16).eps)

# Interesting test values including special values
TEST_VALUES = numpy.array(
    [0.0, 1, -1, 2, 100,
     0.5, -0.5, 10.0, -10.0,
     numpy.inf, -numpy.inf, numpy.nan],
    dtype=BF16)


def _assert_sorting_equal(result, expected, reference, axis):
    if ((reference.ndim > 1 and axis is not None)
            or _accelerator.ACCELERATOR_CUDA_COMPUTE
            not in _accelerator.get_routine_accelerators()):
        testing.assert_array_equal(result, expected)
        return

    # One-dimensional native radix can reorder distinct NaN encodings.
    # Check the ordered numeric prefix and the exact contents of the NaN tail.
    first_nan = numpy.count_nonzero(~numpy.isnan(reference))
    actual = result.get()
    numpy.testing.assert_array_equal(actual[:first_nan], expected[:first_nan])
    numpy.testing.assert_array_equal(
        numpy.sort(actual[first_nan:]), numpy.sort(expected[first_nan:]))


@pytest.mark.parametrize('axis', [None, 0, 1, -1])
@pytest.mark.parametrize('shape', [(16,), (2, 8)])
@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('use_method', [False, True])
@pytest.mark.parametrize('func', ['sort', 'argsort'])
def test_sorting(func, use_method, descending, axis, shape):
    if axis == 1 and len(shape) == 1:
        pytest.skip('axis out of bounds')
    if use_method and func == 'sort' and axis is None:
        pytest.skip('ndarray.sort requires an integer axis')

    # Include duplicate values, signed zeros, NaNs of both signs, and values
    # outside float16's range. Use float32 as the reference so NumPy's sorting
    # order for ml_dtypes does not affect the expected NaN placement.
    values = numpy.array([
        numpy.nan, 3, -0., 1e30, -numpy.inf, 3, numpy.inf, 0.,
        -numpy.nan, -1e30, 1e-30, -1e-30, -2, 3, numpy.nan, 0.,
    ], dtype=BF16).reshape(shape)
    reference = values.astype(numpy.float32)
    keys = -reference if descending else reference
    indices = numpy.argsort(keys, axis=axis, kind='stable')
    bits = values.view(numpy.uint16)
    if func == 'argsort':
        expected = indices
    else:
        expected = numpy.take_along_axis(bits, indices, axis=axis)

    a = cupy.asarray(values)
    if use_method:
        result = getattr(a, func)(axis=axis, descending=descending)
        if func == 'sort':
            result = a
    else:
        result = getattr(cupy, func)(a, axis=axis, descending=descending)
    if func == 'sort':
        assert result.dtype == BF16
        result = result.view(numpy.uint16)
    _assert_sorting_equal(result, expected, reference, axis)


@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('func', ['sort', 'argsort'])
def test_sorting_all_encodings(func, descending):
    # Cover every encoding twice, including signaling/quiet NaNs of both
    # signs, their payloads, infinities, subnormals, and signed zero. Check
    # original bits so canonicalizing values instead of keys cannot pass.
    bits = numpy.tile(numpy.arange(65536, dtype=numpy.uint16), 2)
    numpy.random.default_rng(0).shuffle(bits)
    values = bits.view(BF16)
    reference = values.astype(numpy.float32)
    keys = -reference if descending else reference
    indices = numpy.argsort(keys, kind='stable')

    result = getattr(cupy, func)(cupy.asarray(values), descending=descending)
    if func == 'argsort':
        expected = indices
    else:
        result = result.view(numpy.uint16)
        expected = bits[indices]
    _assert_sorting_equal(result, expected, reference, axis=-1)


def test_lexsort():
    keys = numpy.array([
        [3, 1, 2, 1, numpy.nan, -numpy.inf, 1, numpy.inf],
        [0, 0, 0, 0, numpy.nan, 0, 0, numpy.nan],
    ], dtype=BF16)
    expected = numpy.lexsort(keys.astype(numpy.float32))
    testing.assert_array_equal(cupy.lexsort(cupy.asarray(keys)), expected)


@pytest.mark.parametrize('shape', [(0,), (2, 0), (0, 3), (1,)])
@pytest.mark.parametrize('func', ['sort', 'argsort'])
def test_sorting_empty_or_singleton(shape, func):
    a = cupy.zeros(shape, dtype=BF16)
    result = getattr(cupy, func)(a)
    assert result.shape == shape
    assert result.dtype == (
        BF16 if func == 'sort' else numpy.dtype(numpy.intp))
    testing.assert_array_equal(result.astype(numpy.float32),
                               numpy.zeros(shape, dtype=numpy.float32))


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('use_sorter', [False, True])
@pytest.mark.parametrize('query_dtype', [BF16, numpy.float32, numpy.int32])
def test_searchsorted(side, use_sorter, query_dtype):
    values = TEST_VALUES.astype(numpy.float32)
    queries = numpy.array([-10, -1, 0, 1, 2, 10], dtype=query_dtype)
    if query_dtype != numpy.int32:
        queries = numpy.concatenate([
            queries, numpy.array([numpy.nan, -numpy.inf, numpy.inf],
                                 dtype=query_dtype)])
    sorter = numpy.argsort(values, kind='stable') if use_sorter else None
    if not use_sorter:
        values = numpy.sort(values)
    expected = numpy.searchsorted(values, queries.astype(numpy.float32),
                                  side=side, sorter=sorter)
    result = cupy.searchsorted(
        cupy.asarray(values.astype(BF16)), cupy.asarray(queries), side=side,
        sorter=None if sorter is None else cupy.asarray(sorter))
    testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('right', [False, True])
@pytest.mark.parametrize('decreasing', [False, True])
def test_digitize(right, decreasing):
    bins = numpy.array([-numpy.inf, -1, 0, 0, 1, numpy.inf], dtype=BF16)
    if decreasing:
        bins = bins[::-1].copy()
    expected = numpy.digitize(TEST_VALUES.astype(numpy.float32),
                              bins.astype(numpy.float32), right=right)
    result = cupy.digitize(cupy.asarray(TEST_VALUES), cupy.asarray(bins),
                           right=right)
    testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('func', ['partition', 'argpartition'])
@pytest.mark.parametrize('size', [16, 20000])
def test_partition(func, size):
    # Exercise both the Thrust fallback and the partial-selection kernels.
    values = numpy.random.default_rng(0).normal(size=size).astype(BF16)
    a = cupy.asarray(values)
    result = getattr(cupy, func)(a, 5)
    if func == 'argpartition':
        result = a[result]
    expected = numpy.sort(values.astype(numpy.float32))[:6]
    testing.assert_array_equal(
        cupy.sort(result[:6]).astype(numpy.float32), expected)


@pytest.mark.parametrize("start,stop,step", [
    (0, 10, 1),
    (0, 10, 2),
    (0, 10, -1),
    (0, 50, 0.5),
])
@testing.numpy_cupy_allclose()
def test_arange(xp, start, stop, step):
    return xp.arange(start, stop, step, dtype=BF16)


@pytest.mark.parametrize('func', [
    'positive', 'negative', 'absolute', 'sqrt', 'conjugate',
    'isnan', 'isinf', 'isfinite', 'signbit',
    # Exponential and logarithmic functions:
    'exp', 'expm1', 'exp2', 'log', 'log10', 'log2', 'log1p',
    # Trigonometric functions:
    'sin', 'cos', 'tan', 'arcsin', 'arccos', 'arctan',
    'deg2rad', 'rad2deg',
    # Hyperbolic functions:
    'sinh', 'cosh', 'tanh', 'arcsinh', 'arccosh', 'arctanh',
    # Rounding:
    'rint', 'floor', 'ceil', 'trunc', 'fix',
    # Misc:
    'cbrt', 'square', 'fabs', 'sign', 'reciprocal',
])
@pytest.mark.filterwarnings(  # Fix deprecated in 2.5 (use trunc)
    'ignore:numpy.fix is deprecated:DeprecationWarning')
@numpy.errstate(all='ignore')
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_unary(xp, func):
    a = xp.array(TEST_VALUES, dtype=BF16)
    if func in {'sign'}:
        a = a[~xp.isnan(a)]  # cupy v14 behaves poorly for NaN
    return getattr(xp, func)(a)


@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_sinc(xp):
    a = xp.array(TEST_VALUES, dtype=BF16)
    a = a[~xp.isnan(a)]  # cupy v14 behaves poorly for NaN

    res = xp.sinc(a)
    if xp == numpy:
        res = res.astype(BF16)
    return res


@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
@numpy.errstate(over='ignore')
def test_i0(xp):
    a = xp.array(TEST_VALUES, dtype=BF16)
    # CuPy inf's go to NaNs, ignore that
    a = a[~xp.isinf(a)]

    res = xp.i0(a)
    if xp == numpy:
        # NumPy always returns float64.
        res = res.astype(BF16)
    return res


@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_angle(xp):
    # XXX(seberg): CuPy doesn't handle NaN correctly, so don't test.
    a = xp.array(TEST_VALUES[:-1], dtype=BF16)
    res = xp.angle(a, deg=False)
    if xp == numpy:
        res = res.astype(BF16)  # some versions of NumPy return float32
    return res


@pytest.mark.parametrize('func', [
    'add', 'subtract', 'multiply', 'divide', 'power', 'floor_divide',
    'remainder',
    'hypot', 'arctan2', 'logaddexp', 'logaddexp2', 'heaviside', 'fmod',
])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_binary(xp, func):
    x = xp.asarray(TEST_VALUES)
    if func in {'floor_divide', 'remainder'}:
        # XXX(seberg): CUDA handles some non-finite values differently
        x = x[xp.isfinite(x)]

    y = x[:, None]  # Broadcasting to test all combinations
    with numpy.errstate(all='ignore'):
        return getattr(xp, func)(x, y)


@pytest.mark.parametrize('func', [
    'greater', 'greater_equal', 'less', 'less_equal', 'equal', 'not_equal',
    'copysign', 'nextafter', 'maximum', 'minimum', 'fmax', 'fmin',
])
@testing.numpy_cupy_allclose(rtol=0, atol=0)
def test_binary_exact(xp, func):
    x = xp.asarray(TEST_VALUES)
    y = x[:, None]  # Broadcasting to test all combinations
    with numpy.errstate(all='ignore'):
        return getattr(xp, func)(x, y)


def test_nextafter_subnormal():
    x = cupy.array([0x0001, 0x8001], dtype=cupy.uint16).view(BF16)
    direction = cupy.array([0x0003, 0x8003], dtype=cupy.uint16).view(BF16)
    result = cupy.nextafter(x, direction)
    testing.assert_array_equal(result.view(cupy.uint16), [0x0002, 0x8002])


@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_clip(xp):
    # XXX(seberg): Unimplemented in ml_dtypes if this fails add loop.
    a = xp.array([0.0, 2.0, 5.0, 10.0, -5.0], dtype=BF16)
    return xp.clip(a, 1, 4)


@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_modf(xp):
    a = xp.array(TEST_VALUES, dtype=BF16)
    a = a[xp.isfinite(a)]
    frac, integer = xp.modf(a)
    # Stack the results to compare both outputs
    return xp.stack([frac, integer])


@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_frexp(xp):
    a = xp.array(TEST_VALUES, dtype=BF16)
    a = a[xp.isfinite(a)]
    mantissa, exponent = xp.frexp(a)
    # Return mantissa for comparison (exponent is int)
    return mantissa


@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_ldexp(xp):
    a = xp.array([1.0, 2.0, 0.5, -1.0, 0.0], dtype=BF16)
    b = xp.array([1, 2, -1, 3, 0], dtype=xp.int32)
    return xp.ldexp(a, b)


@pytest.mark.parametrize('shapes', [
    # Make size large enough that float32 compute type should matter
    ((10, 20_000), (20_000, 10)),
    ((30_000,), (30_000,)),
    # Batched matmul:
    ((2, 10, 20_000), (2, 20_000, 10)),
    # Broadcast batched matmul (`_mat_ptrs` + `sgemmBatched`):
    ((1, 10, 20_000), (2, 20_000, 10)),
])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_matmul(xp, shapes):
    shape_a, shape_b = shapes
    a = testing.shaped_arange(shape_a, xp, dtype=BF16)
    b = testing.shaped_arange(shape_b, xp, dtype=BF16)
    res = xp.matmul(a, b)
    if xp == numpy:
        # NumPy returns float32 we don't
        res = res.astype(BF16)
    return res


@pytest.mark.parametrize('func', [
    'sum', 'prod', 'min', 'max', 'mean',
    'nansum', 'nanmin', 'nanmax',
    # For some reason, NumPy result includes NaN:
    pytest.param('nanprod', marks=[pytest.mark.xfail]),
])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_reductions(xp, func):
    a = xp.asarray(TEST_VALUES.reshape(3, 4))
    with numpy.errstate(all='ignore'):
        return getattr(xp, func)(a, axis=1)


@pytest.mark.parametrize('func', [
    'sum', 'prod', 'mean', 'nansum',
    # For some reason, NumPy result includes NaN:
    pytest.param('nanprod', marks=[pytest.mark.xfail]),
])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_reductions_dtype(xp, func):
    a = xp.asarray(TEST_VALUES.reshape(3, 4))
    with numpy.errstate(all='ignore'):
        return getattr(xp, func)(a, axis=1, dtype=BF16)


@pytest.mark.parametrize('func', ['sum', 'prod', 'min', 'max', 'mean'])
@pytest.mark.parametrize('data', [
    numpy.arange(1, 10_000),
    numpy.random.uniform(0.5, 2, size=10_000),
])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_reductions_large(xp, func, data):
    # Mainly for sum test that we use a float32 compute type, this makes
    # sense, but NumPy + bfloat16 isn't great about it (at least yet).
    # NOTE(seberg): Using values that underflow to 0 in product returns
    # NaN on CuPy when testing (but also for float32).
    a = xp.asarray(data, dtype=BF16)
    if xp == numpy:
        a = a.astype(numpy.float32)
        with numpy.errstate(over='ignore'):
            res = getattr(xp, func)(a).astype(BF16)
    else:
        res = getattr(xp, func)(a)
    return res


@pytest.mark.parametrize('func', ['var', 'std'])
@testing.numpy_cupy_allclose(rtol=2 * TOL, atol=2 * TOL)
def test_var_std(xp, func):
    # Same as reduction test above, but with larger tolerance.
    a = xp.asarray(TEST_VALUES.reshape(3, 4))
    with numpy.errstate(all='ignore'):
        return getattr(xp, func)(a)


@pytest.mark.parametrize('func', ['cumsum', 'cumprod'])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_scan(xp, func):
    a = xp.asarray(TEST_VALUES.reshape(3, 4))
    with numpy.errstate(all='ignore'):
        return getattr(xp, func)(a)


@pytest.mark.parametrize('func', ['var', 'std'])
@testing.numpy_cupy_allclose(rtol=2 * TOL, atol=2 * TOL)
def test_var_std_large(xp, func):
    # Check float32 compute type (same as above but with larger tolerance).
    a = xp.asarray(numpy.arange(1, 10_000), dtype=BF16)
    if xp == numpy:
        a = a.astype(numpy.float32)
        res = getattr(xp, func)(a).astype(BF16)
    else:
        res = getattr(xp, func)(a)
    return res


@pytest.mark.parametrize('func', ['var', 'std'])
def test_var_std_out(func):
    # Using `out=` does not change computation precision.
    a = cupy.arange(10_000, dtype=BF16)
    no_out = getattr(cupy, func)(a)
    out = cupy.empty((), dtype=BF16)
    ret = getattr(cupy, func)(a, out=out)
    assert ret is out
    cupy.testing.assert_array_equal(out, no_out)


@pytest.mark.parametrize('from_dtype', [
    numpy.float16, numpy.float32, numpy.float64, numpy.int8, numpy.int32])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_astype_to_bfloat16(xp, from_dtype):
    a = xp.asarray(TEST_VALUES)
    if numpy.dtype(from_dtype).kind == "i":
        a = a[xp.isfinite(a)]
    return a.astype(from_dtype).astype(BF16)


@pytest.mark.parametrize('to_dtype', [
    numpy.float16, numpy.float32, numpy.float64, numpy.int8, numpy.int32])
@testing.numpy_cupy_allclose(rtol=TOL, atol=TOL)
def test_astype_from_bfloat16(xp, to_dtype):
    a = xp.asarray(TEST_VALUES)
    if numpy.dtype(to_dtype).kind == "i":
        a = a[xp.isfinite(a)]
    return a.astype(to_dtype)


# Values that double-round through float32, plus rounding boundaries.
ROUNDING_VALUES = [
    (numpy.float64, 1.0 + 2.0**-8 + 2.0**-26, 0x3f81),
    (numpy.float64, numpy.nextafter(1.01171875, 0.0), 0x3f81),
    (numpy.float64, 1.0 + 2.0**-8, 0x3f80),
    (numpy.float64, 127.5 * 2.0**-133, 0x0080),
    (numpy.float64, numpy.nextafter(2.0**-134, numpy.inf), 0x0001),
    (numpy.float64, numpy.nextafter(
        (2.0 - 2.0**-8) * 2.0**127, 0.0), 0x7f7f),
    (numpy.float64, -(1.0 + 2.0**-8 + 2.0**-26), 0xbf81),
    (numpy.int32, 16842753, 0x4b81),
    (numpy.uint32, 16842753, 0x4b81),
    (numpy.int64, 16973823, 0x4b81),
    (numpy.uint64, 16973823, 0x4b81),
    (numpy.int64, -16973823, 0xcb81),
    (numpy.int32, -16973823, 0xcb81),
    (numpy.int64, 16973824, 0x4b82),
    (numpy.int32, -(2**31), 0xcf00),
    (numpy.uint32, 2**32 - 1, 0x4f80),
    (numpy.int64, -(2**63), 0xdf00),
    (numpy.uint64, 2**64 - 1, 0x5f80),
]


@pytest.mark.parametrize('source_dtype, value, expected', ROUNDING_VALUES)
def test_astype_to_bfloat16_rounding(source_dtype, value, expected):
    a = cupy.asarray(numpy.array([value], dtype=source_dtype))
    result = a.astype(BF16)
    assert int(result.view(cupy.uint16).get()[0]) == expected


@pytest.mark.parametrize('func', [
    lambda x: x + ml_dtypes.bfloat16(numpy.inf),
    lambda x: x + x,
    lambda x: cupy.sqrt(x),
    lambda x: x.astype(numpy.float32),
    lambda x: x + ml_dtypes.bfloat16(2),
    lambda x: cupy.sum(x),  # prefer cupy.sum as attr only works for new path
])
@pytest.mark.parametrize('old_fusion', [True, False])
def test_fusion_basic(func, old_fusion):
    # NOTE(seberg): As of writing v14.0 no attempt made for old-fusion.
    arr = cupy.asarray(TEST_VALUES)
    expected = func(arr)
    count = 0

    def count_calls(x):
        nonlocal count
        count += 1
        return func(x)

    if old_fusion:
        fused = cupy._core.fusion.Fusion(count_calls, 'bf16_fuse_test')
    else:
        fused = cupy._core.new_fusion.Fusion(count_calls, 'bf16_fuse_test')

    actual = fused(arr)
    # If old-fusion doesn't work, it would try again with new fusion and
    # count_calls would be called twice, so ensure that isn't the case.
    assert count == 1
    cupy.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)
