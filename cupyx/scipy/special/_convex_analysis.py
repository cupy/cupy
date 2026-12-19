from __future__ import annotations

from cupy import _core


_preamble = '#include <cupy/xsf/convex_analysis.h>'


entr = _core.create_ufunc(
    'cupyx_scipy_special_entr', ('f->f', 'd->d'),
    'out0 = xsf::entr(in0)',
    preamble=_preamble,
    doc='''Elementwise function for computing entropy.

    .. seealso:: :func:`scipy.special.entr`

    ''')


kl_div = _core.create_ufunc(
    'cupyx_scipy_special_kl_div', ('ff->f', 'dd->d'),
    'out0 = xsf::kl_div(in0, in1)',
    preamble=_preamble,
    doc='''Elementwise function for computing Kullback-Leibler divergence.

    .. seealso:: :func:`scipy.special.kl_div`

    ''')


rel_entr = _core.create_ufunc(
    'cupyx_scipy_special_rel_entr', ('ff->f', 'dd->d'),
    'out0 = xsf::rel_entr(in0, in1)',
    preamble=_preamble,
    doc='''Elementwise function for computing relative entropy.

    .. seealso:: :func:`scipy.special.rel_entr`

    ''')


huber = _core.create_ufunc(
    'cupyx_scipy_special_huber', ('ff->f', 'dd->d'),
    'out0 = xsf::huber(in0, in1)',
    preamble=_preamble,
    doc='''Elementwise function for computing the Huber loss.

    .. seealso:: :func:`scipy.special.huber`

    ''')


pseudo_huber = _core.create_ufunc(
    'cupyx_scipy_special_pseudo_huber', ('ff->f', 'dd->d'),
    'out0 = xsf::pseudo_huber(in0, in1)',
    preamble=_preamble,
    doc='''Elementwise function for computing the Pseudo-Huber loss.

    .. seealso:: :func:`scipy.special.pseudo_huber`

    ''')
