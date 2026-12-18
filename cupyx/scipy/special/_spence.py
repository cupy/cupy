from __future__ import annotations

from cupy import _core


spence = _core.create_ufunc(
    'cupyx_scipy_special_spence', ('f->f', 'd->d', 'F->F', 'D->D'),
    'out0 = xsf::spence(in0)',
    preamble='#include <cupy/xsf/spence.h>',
    doc=r'''Spence's function, or dilogarithm, :math:`\mathrm{Li}_2(1-z)`.

    The branch cut lies along the negative real axis. For negative real
    inputs, use a complex dtype to obtain the complex value.

    .. seealso:: :func:`scipy.special.spence`

    ''')
