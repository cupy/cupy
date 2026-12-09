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


def test_availability_toggle():
    before = acl_utils.py_dsfloat_ops_available()
    try:
        acl_utils.py_set_dsfloat64_ops_available(False)
        assert not acl_utils.py_dsfloat_ops_available()
        acl_utils.py_set_dsfloat64_ops_available(True)
        assert acl_utils.py_dsfloat_ops_available()
    finally:
        acl_utils.py_set_dsfloat64_ops_available(before)
