"""L3 tests for dsfloat64/dscomplex128 dtype definitions and route metadata.

These tests do not allocate device memory, so they run without an NPU.
"""

from __future__ import annotations

import numpy
import pytest

import cupy
from cupy._core import _dtype
from cupy.backends.ascend.api import acl_utils


pytestmark = pytest.mark.ascend_dtype_filter_off


def test_dsfloat_dtype_exports():
    assert cupy.dsfloat64.metadata['dsdtype'] == 'dsfloat64'
    assert cupy.dsfloat64.itemsize == 8
    assert cupy.dscomplex128.metadata['dsdtype'] == 'dscomplex128'
    assert cupy.dscomplex128.itemsize == 16


def test_full_name_resolution():
    assert _dtype.get_dtype('dsfloat64') == cupy.dsfloat64
    assert _dtype.get_dtype('dscomplex128') == cupy.dscomplex128
    dt, itemsize = _dtype.get_dtype_with_itemsize('dsfloat64', True)
    assert dt == cupy.dsfloat64
    assert itemsize == 8


def test_name_helper():
    assert _dtype.get_dsdtype_name(cupy.dsfloat64) == 'dsfloat64'
    assert _dtype.get_dsdtype_name(cupy.dscomplex128) == 'dscomplex128'
    assert _dtype.get_dsdtype_name(numpy.dtype(numpy.float64)) is None
    assert _dtype.resolve_dsdtype('dsfloat64') == cupy.dsfloat64
    assert _dtype.resolve_dsdtype('float64') is None


def test_double_dsfloat64_host_roundtrip():
    src = numpy.array(
        [0.0, 0.1, -1.0 / 3.0, numpy.inf, -numpy.inf, numpy.nan],
        dtype=numpy.float64)
    bits = _dtype.double_array_to_dsfloat64(src, cupy.dsfloat64)
    assert bits.dtype == cupy.dsfloat64
    assert bits.shape == src.shape
    assert bits['hi'].dtype == numpy.dtype('<f4')
    assert bits['lo'].dtype == numpy.dtype('<f4')

    got = _dtype.dsfloat64_array_to_double(bits)
    assert got.dtype == numpy.float64
    numpy.testing.assert_allclose(got[:3], src[:3], rtol=1e-6, atol=1e-7)
    assert numpy.isposinf(got[3])
    assert numpy.isneginf(got[4])
    assert numpy.isnan(got[5])


def test_dsfloat64_host_conversion_preserves_fortran_order():
    src = numpy.arange(6, dtype=numpy.float64).reshape(2, 3)
    bits = _dtype.double_array_to_dsfloat64(src, cupy.dsfloat64, 'F')
    assert bits.flags.f_contiguous
    out = numpy.empty((2, 3), dtype=numpy.float64, order='F')
    got = _dtype.dsfloat64_array_to_double(bits, out, 'F')
    assert got is out
    numpy.testing.assert_array_equal(got, src)


def test_complex128_dscomplex128_host_roundtrip():
    src = numpy.array(
        [0.0 + 0.0j, 0.1 + 0.2j, -1.0 / 3.0 - 2.5j,
         numpy.inf * (1 + 1j), complex(numpy.nan, 1.0)],
        dtype=numpy.complex128)
    bits = _dtype.complex_array_to_dscomplex128(src, cupy.dscomplex128)
    assert bits.dtype == cupy.dscomplex128
    assert bits.shape == src.shape
    assert bits.dtype.itemsize == 16
    for field in ('re_hi', 're_lo', 'im_hi', 'im_lo'):
        assert bits[field].dtype == numpy.dtype('<f4')

    got = _dtype.dscomplex128_array_to_complex(bits)
    assert got.dtype == numpy.complex128
    numpy.testing.assert_allclose(
        got[:3], src[:3], rtol=1e-6, atol=1e-7)
    # dsfloat64 lanes carry inf/nan in the hi word; lo is 0 so the pair
    # round-trips the special value exactly.
    assert numpy.isinf(got[3]) and numpy.isinf(src[3])
    assert numpy.isnan(got[4].real)


def test_dscomplex128_host_conversion_preserves_fortran_order():
    src = numpy.arange(6, dtype=numpy.float64).reshape(
        2, 3).astype(numpy.complex128) * (1 + 1j)
    bits = _dtype.complex_array_to_dscomplex128(src, cupy.dscomplex128, 'F')
    assert bits.flags.f_contiguous
    out = numpy.empty((2, 3), dtype=numpy.complex128, order='F')
    got = _dtype.dscomplex128_array_to_complex(bits, out, 'F')
    assert got is out
    numpy.testing.assert_allclose(got, src, rtol=1e-6, atol=1e-7)


@pytest.fixture(scope='module')
def loaded_dsfloat_ops():
    try:
        acl_utils.py_load_dsfloat64_ops()
    except RuntimeError as e:
        pytest.skip(f'dsfloat64 custom ops unavailable: {e}')
    return acl_utils


def test_cos_route_after_load(loaded_dsfloat_ops):
    routes = loaded_dsfloat_ops.py_list_dsfloat_routes()
    assert 'ascend_cos:dsfloat64 -> ascend_cos_dsfloat64' in routes


def test_table_driven_registry(loaded_dsfloat_ops):
    registered = {name for name, _ in loaded_dsfloat_ops.py_list_acl_ufuncs()}
    dsfloat_ops = {n for n in registered if n.endswith('_dsfloat64')}
    assert len(dsfloat_ops) >= 70
    assert 'ascend_cos_dsfloat64' in dsfloat_ops
    assert 'ascend_add_dsfloat64' in dsfloat_ops


def test_dsfloat64_reduction_candidates():
    candidates = set(acl_utils.py_list_dsfloat_reduction_candidates())
    assert {'ascend_sum_dsfloat64',
            'ascend_max_dsfloat64',
            'ascend_min_dsfloat64'} <= candidates


def test_dsfloat64_reduction_registration_api():
    candidates = set(acl_utils.py_list_dsfloat_reduction_candidates())
    registered = acl_utils.py_dsfloat64_reduction_op()
    assert isinstance(registered, list)
    assert set(registered) <= candidates
    # Historical misspelling kept as an alias.
    assert acl_utils.py_dsfloat64_reduciton_op() == registered


def test_availability_toggle():
    before = acl_utils.py_dsfloat_ops_available()
    try:
        acl_utils.py_set_dsfloat64_ops_available(False)
        assert not acl_utils.py_dsfloat_ops_available()
        acl_utils.py_set_dsfloat64_ops_available(True)
        assert acl_utils.py_dsfloat_ops_available()
    finally:
        acl_utils.py_set_dsfloat64_ops_available(before)


@pytest.fixture(scope='module')
def loaded_dscomplex_ops():
    try:
        acl_utils.py_load_dscomplex128_ops()
    except RuntimeError as e:
        pytest.skip(f'dscomplex128 custom ops unavailable: {e}')
    return acl_utils


def test_dscomplex_routes_after_load(loaded_dscomplex_ops):
    routes = loaded_dscomplex_ops.py_list_dscomplex_routes()
    assert 'ascend_add:dscomplex128 -> ascend_add_dscomplex128' in routes
    assert 'ascend_multiply:dscomplex128 -> ascend_multiply_dscomplex128' in routes
    assert 'ascend_exp:dscomplex128 -> ascend_exp_dscomplex128' in routes


def test_dscomplex_table_driven_registry(loaded_dscomplex_ops):
    registered = {name for name, _ in loaded_dscomplex_ops.py_list_acl_ufuncs()}
    dscomplex_ops = {n for n in registered if n.endswith('_dscomplex128')}
    assert {'ascend_add_dscomplex128',
            'ascend_subtract_dscomplex128',
            'ascend_multiply_dscomplex128',
            'ascend_divide_dscomplex128',
            'ascend_negative_dscomplex128',
            'ascend_conjugate_dscomplex128',
            'ascend_reciprocal_dscomplex128',
            'ascend_exp_dscomplex128',
            'ascend_sqrt_dscomplex128'} <= dscomplex_ops
