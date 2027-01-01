from __future__ import annotations

import subprocess
import sys
import warnings

import numpy
import numpy.typing
import pytest

import cupy
import cupy.typing


class TestClassGetItem:

    def test_class_getitem(self):
        from typing import Any
        cupy.ndarray[Any, Any]


class TestNBitBase:

    def test_import_no_nbitbase_warning(self):
        code = (
            'import warnings\n'
            'warnings.filterwarnings(\n'
            '    "error", message=".*NBitBase.*",\n'
            '    category=DeprecationWarning)\n'
            'import cupy\n'
            'import cupy.typing\n'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr

    def test_lazy_reexport(self):
        if numpy.lib.NumpyVersion(numpy.__version__) >= '2.6.0':
            with pytest.warns(DeprecationWarning, match='NBitBase'):
                assert cupy.typing.NBitBase is numpy.typing.NBitBase
            # Accessing NBitBase again should keep warning (no caching).
            with pytest.warns(DeprecationWarning, match='NBitBase'):
                assert cupy.typing.NBitBase is numpy.typing.NBitBase
        else:
            assert cupy.typing.NBitBase is numpy.typing.NBitBase

    def test_star_import_and_missing_attr(self):
        ns = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            exec('from cupy.typing import *', ns)
        assert 'NBitBase' in ns
        assert ns['ArrayLike'] is numpy.typing.ArrayLike
        assert ns['DTypeLike'] is numpy.typing.DTypeLike
        assert ns['NDArray'] is cupy.typing.NDArray
        assert 'TYPE_CHECKING' not in ns
        with pytest.raises(AttributeError):
            _ = cupy.typing.nonexistent_attr
