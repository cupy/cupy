from __future__ import annotations

import pytest

import cupy
from cupy import testing
import cupyx.scipy.special


@pytest.mark.parametrize('name', [
    'beta', 'ellipj', 'gamma', 'gammainc', 'loggamma', 'rgamma'])
@pytest.mark.parametrize('xsf_first', [True, False])
def test_preamble_compatible_with_xsf(name, xsf_first):
    # Fusion joins preambles in an arbitrary order, so their macros and
    # constants must not clash with names in the XSF headers.
    preambles = [
        '#include <cupy/xsf/cephes/const.h>',
        '#include <cupy/xsf/cephes/gamma.h>',
        '#include <cupy/xsf/cephes/igam.h>',
        getattr(cupyx.scipy.special, name)._preamble,
    ]
    if not xsf_first:
        preambles.reverse()
    f = cupy._core.create_ufunc(
        f'cupy_test_preamble_{name}_{xsf_first}', ('d->d',),
        'out0 = in0 + xsf::cephes::detail::MAXLOG',
        preamble='\n'.join(preambles))
    testing.assert_allclose(f(cupy.zeros(2)), 709.782712893384)
