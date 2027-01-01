from __future__ import annotations

from cupy import _core


logit_definition = """
template <typename T>
static __device__ T logit(T x) {
    x /= 1 - x;
    return log(x);
}

"""


logit = _core.create_ufunc(
    'cupy_logit',
    (
        ('e->d', "out0 = logit(double(in0))"),
        'f->f',
        'd->d',
    ),
    'out0 = logit(in0)',
    preamble=logit_definition,
    doc='''Logit function.

    Args:
        x (cupy.ndarray): input data

    Returns:
        cupy.ndarray: values of logit(x)

    .. seealso:: :func:`scipy.special.logit`

    ''')


expit_definition = """
template <typename T>
static __device__ T expit(T x) {
    return 1 / (1 + exp(-x));
}

"""


expit = _core.create_ufunc(
    'cupy_expit',
    (
        ('e->d', "out0 = expit(double(in0))"),
        'f->f',
        'd->d',
    ),
    'out0 = expit(in0)',
    preamble=expit_definition,
    doc='''Logistic sigmoid function (expit).

    Args:
        x (cupy.ndarray): input data (must be real)

    Returns:
        cupy.ndarray: values of expit(x)

    .. seealso:: :func:`scipy.special.expit`

    .. note::
        expit is the inverse of logit.

    ''')


# log_expit implemented based on log1p as in SciPy's scipy/special/_logit.h

log_expit_definition = """
template <typename T>
static __device__ T log_expit(T x)
{
    if (x < 0.0) {
        return x - log1p(exp(x));
    } else {
        return -log1p(exp(-x));
    }
}

"""


log_expit = _core.create_ufunc(
    'cupy_log_expit',
    (
        ('e->d', "out0 = log_expit(double(in0))"),
        'f->f',
        'd->d',
    ),
    'out0 = log_expit(in0)',
    preamble=log_expit_definition,
    doc='''Logarithm of the logistic sigmoid function.

    Args:
        x (cupy.ndarray): input data (must be real)

    Returns:
        cupy.ndarray: values of log(expit(x))

    .. seealso:: :func:`scipy.special.log_expit`

    .. note::
        The function is mathematically equivalent to ``log(expit(x))``, but
        is formulated to avoid loss of precision for inputs with large
        (positive or negative) magnitude.
    ''')


_boxcox_preamble = '#include <cupy/xsf/boxcox.h>'


boxcox = _core.create_ufunc(
    'cupy_boxcox',
    ('ee->f', 'ff->f', 'dd->d'),
    'out0 = xsf::boxcox(in0, in1)',
    preamble=_boxcox_preamble,
    doc='''Compute the Box-Cox transformation.

    Args:
        x (cupy.ndarray): input data (must be real)
        lmbda (cupy.ndarray): power parameter of the Box-Cox transformation

    Returns:
        cupy.ndarray: values of boxcox(x, lmbda)

    .. seealso:: :func:`scipy.special.boxcox`

    ''')


boxcox1p = _core.create_ufunc(
    'cupy_boxcox1p',
    ('ee->f', 'ff->f', 'dd->d'),
    'out0 = xsf::boxcox1p(in0, in1)',
    preamble=_boxcox_preamble,
    doc='''Compute the Box-Cox transformation of ``1 + x``.

    Args:
        x (cupy.ndarray): input data (must be real)
        lmbda (cupy.ndarray): power parameter of the Box-Cox transformation

    Returns:
        cupy.ndarray: values of boxcox1p(x, lmbda)

    .. seealso:: :func:`scipy.special.boxcox1p`

    ''')


inv_boxcox = _core.create_ufunc(
    'cupy_inv_boxcox',
    ('ee->f', 'ff->f', 'dd->d'),
    'out0 = xsf::inv_boxcox(in0, in1)',
    preamble=_boxcox_preamble,
    doc='''Compute the inverse of the Box-Cox transformation.

    Args:
        x (cupy.ndarray): input data (must be real)
        lmbda (cupy.ndarray): power parameter of the Box-Cox transformation

    Returns:
        cupy.ndarray: values of inv_boxcox(x, lmbda)

    .. seealso:: :func:`scipy.special.inv_boxcox`

    ''')


inv_boxcox1p = _core.create_ufunc(
    'cupy_inv_boxcox1p',
    ('ee->f', 'ff->f', 'dd->d'),
    'out0 = xsf::inv_boxcox1p(in0, in1)',
    preamble=_boxcox_preamble,
    doc='''Compute the inverse of the Box-Cox transformation of ``1 + x``.

    Args:
        x (cupy.ndarray): input data (must be real)
        lmbda (cupy.ndarray): power parameter of the Box-Cox transformation

    Returns:
        cupy.ndarray: values of inv_boxcox1p(x, lmbda)

    .. seealso:: :func:`scipy.special.inv_boxcox1p`
''')
