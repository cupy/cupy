from __future__ import annotations

import pickle
import subprocess
import sys

import pytest

try:
    from cupy_backends.cuda.libs import _cutensor
    _cutensor_available = True
except ImportError:
    _cutensor_available = False


@pytest.mark.skipif(not _cutensor_available, reason='cuTensor is unavailable')
class TestExceptionPicklable:

    def test(self):
        e1 = _cutensor.CuTensorError(1)
        e2 = pickle.loads(pickle.dumps(e1))
        assert e1.args == e2.args
        assert str(e1) == str(e2)


class TestDeprecation:

    @pytest.mark.skipif(
        not _cutensor_available, reason='cuTensor is unavailable')
    @pytest.mark.parametrize('stmt', [
        'import cupy_backends.cuda.libs.cutensor as m',
        'from cupy_backends.cuda.libs import cutensor as m',
        'import cupy_backends.cuda.libs as libs; m = libs.cutensor',
        'import cupy.cuda.cutensor as m',
    ])
    def test_import_warns(self, stmt):
        code = (
            f'{stmt}\n'
            'assert not hasattr(m, "warnings")\n'
            'assert hasattr(m, "create")\n'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True, text=True, check=True,
        )
        assert 'DeprecationWarning' in proc.stderr
        assert 'nvmath.bindings.cutensor' in proc.stderr
        assert 'nvmath.bindings.cutensorMp' in proc.stderr

    @pytest.mark.skipif(
        not _cutensor_available, reason='cuTensor is unavailable')
    def test_shim_preserves_capi(self):
        code = (
            'import warnings\n'
            'with warnings.catch_warnings():\n'
            '    warnings.simplefilter("ignore", DeprecationWarning)\n'
            '    from cupy_backends.cuda.libs import cutensor, _cutensor\n'
            'assert cutensor.__pyx_capi__ is _cutensor.__pyx_capi__\n'
        )
        subprocess.run(
            [
                sys.executable,
                '-W', 'error:.*cuTENSOR.*:DeprecationWarning',
                '-c', code,
            ],
            capture_output=True, text=True, check=True,
        )

    def test_internal_paths_do_not_warn(self):
        code = (
            'import cupy\n'
            'cupy.show_config()\n'
        )
        if _cutensor_available:
            code += 'import cupyx.cutensor\n'
        subprocess.run(
            [
                sys.executable,
                '-W', 'error:.*cuTENSOR.*:DeprecationWarning',
                '-W', 'error:.*cuSPARSELt.*:DeprecationWarning',
                '-c', code,
            ],
            capture_output=True, text=True, check=True,
        )

    def test_unavailable_raises_without_warning(self):
        code = (
            'import sys\n'
            'sys.modules["cupy_backends.cuda.libs._cutensor"] = None\n'
            'try:\n'
            '    import cupy_backends.cuda.libs.cutensor\n'
            'except ImportError:\n'
            '    pass\n'
            'else:\n'
            '    raise AssertionError("Expected ImportError")\n'
            'import cupy.cuda.cutensor as ct\n'
            'assert ct.available is False\n'
        )
        subprocess.run(
            [
                sys.executable,
                '-W', 'error:.*cuTENSOR.*:DeprecationWarning',
                '-c', code,
            ],
            capture_output=True, text=True, check=True,
        )
