from __future__ import annotations

import subprocess
import sys

import pytest

try:
    from cupy_backends.cuda.libs import _cusparselt  # noqa: F401
    _cusparselt_available = True
except ImportError:
    _cusparselt_available = False


class TestDeprecation:

    @pytest.mark.skipif(
        not _cusparselt_available, reason='cuSPARSELt is unavailable')
    @pytest.mark.parametrize('stmt', [
        'import cupy_backends.cuda.libs.cusparselt as m',
        'from cupy_backends.cuda.libs import cusparselt as m',
        'import cupy_backends.cuda.libs as libs; m = libs.cusparselt',
    ])
    def test_import_warns(self, stmt):
        code = (
            f'{stmt}\n'
            'assert not hasattr(m, "warnings")\n'
            'assert hasattr(m, "Handle")\n'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True, text=True, check=True,
        )
        assert 'DeprecationWarning' in proc.stderr
        assert 'nvmath.bindings.cusparseLt' in proc.stderr

    def test_unavailable_raises_without_warning(self):
        code = (
            'import sys\n'
            'sys.modules["cupy_backends.cuda.libs._cusparselt"] = None\n'
            'try:\n'
            '    import cupy_backends.cuda.libs.cusparselt\n'
            'except ImportError:\n'
            '    pass\n'
            'else:\n'
            '    raise AssertionError("Expected ImportError")\n'
        )
        subprocess.run(
            [
                sys.executable,
                '-W', 'error:.*cuSPARSELt.*:DeprecationWarning',
                '-c', code,
            ],
            capture_output=True, text=True, check=True,
        )
