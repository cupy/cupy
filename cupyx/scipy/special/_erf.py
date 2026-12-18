from __future__ import annotations

from cupy import _core


erf = _core.create_ufunc(
    'cupyx_scipy_special_erf', ('e->d', 'f->f', 'd->d'),
    'out0 = erf(in0)',
    doc='''Error function.

    .. seealso:: :func:`scipy.special.erf`

    ''')


erfc = _core.create_ufunc(
    'cupyx_scipy_special_erfc', ('e->d', 'f->f', 'd->d'),
    'out0 = erfc(in0)',
    doc='''Complementary error function.

    .. seealso:: :func:`scipy.special.erfc`

    ''')


erfcx = _core.create_ufunc(
    'cupyx_scipy_special_erfcx',
    (
        'e->d',
        'f->f',
        'd->d',
        ('F->F', 'out0 = xsf::erfcx(in0)'),
        ('D->D', 'out0 = xsf::erfcx(in0)'),
    ),
    'out0 = erfcx(in0)',
    preamble='#include <cupy/xsf/erf.h>',
    doc='''Scaled complementary error function.

    .. seealso:: :func:`scipy.special.erfcx`

    ''')


erfinv = _core.create_ufunc(
    'cupyx_scipy_special_erfinv', ('f->f', 'd->d'),
    'out0 = erfinv(in0);',
    doc='''Inverse function of error function.

    .. seealso:: :func:`scipy.special.erfinv`

    .. note::
        The behavior close to (and outside) the domain follows that of SciPy.

    ''')


erfcinv = _core.create_ufunc(
    'cupyx_scipy_special_erfcinv', ('f->f', 'd->d'),
    'out0 = erfcinv(in0);',
    doc='''Inverse function of complementary error function.

    .. seealso:: :func:`scipy.special.erfcinv`

    .. note::
        The behavior close to (and outside) the domain follows that of SciPy.

    ''')
