from __future__ import annotations

from cupy import _core


wright_bessel_preamble = "#include <cupy/xsf/wright_bessel.h>"

wright_bessel = _core.create_ufunc(
    'cupyx_scipy_special_wright_bessel', ('fff->f', 'ddd->d'),
    'out0 = xsf::wright_bessel(in0, in1, in2)',
    preamble=wright_bessel_preamble,
    doc="""Wright's generalized Bessel function

    .. seealso:: :func:`scipy.special.wright_bessel`

    """)

log_wright_bessel = _core.create_ufunc(
    'cupyx_scipy_special_log_wright_bessel', ('fff->f', 'ddd->d'),
    'out0 = xsf::log_wright_bessel(in0, in1, in2)',
    preamble=wright_bessel_preamble,
    doc="""Natural logarithm of Wright's generalized Bessel function.

    This can return finite values for large ``x`` where :func:`wright_bessel`
    overflows.

    .. seealso:: :func:`scipy.special.log_wright_bessel`

    """)
