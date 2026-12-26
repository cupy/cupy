from __future__ import annotations


import math
import operator
import sys


_next_fast_len_cache: dict[tuple[int, list[int]], int] = {}


def _next_fast_len_impl(n, primes):
    if len(primes) == 0:
        return math.inf
    result = _next_fast_len_cache.get((n, primes), None)
    if result is None:
        if n == 1:
            result = 1
        else:
            p = primes[0]
            result = min(
                _next_fast_len_impl((n + p - 1) // p, primes) * p,
                _next_fast_len_impl(n, primes[1:]))
        _next_fast_len_cache[(n, primes)] = result
    return result


def next_fast_len(target, real=False):
    """Find the next fast size to ``fft``.

    Args:
        target (int): The size of input array.
        real (bool): ``True`` if the FFT involves real input or output.
            This parameter is of no use, and only for compatibility to
            SciPy's interface.

    Returns:
        int: The smallest fast length greater than or equal to the input value.

    .. seealso:: :func:`scipy.fft.next_fast_len`

    .. note::
        It may return a different value to :func:`scipy.fft.next_fast_len`
        as pocketfft's prime factors are different from cuFFT's factors.
        For details, see the `cuFFT documentation`_.

    .. _cuFFT documentation:
        https://docs.nvidia.com/cuda/cufft/index.html#accuracy-and-performance
    """
    if target == 0:
        return 0

    primes = (2, 3, 5, 7)
    return _next_fast_len_impl(target, primes)


def _prev_fast_len_impl(target: int, primes: tuple[int, ...]) -> int:
    if not primes:
        # Only powers of two remain.
        return 1 << (target.bit_length() - 1)

    # Try each power of this factor with the best remaining cofactor.
    best = 1
    power = 1
    while power <= target:
        rest = _prev_fast_len_impl(target // power, primes[1:])
        best = max(best, power * rest)
        if best == target:
            break
        power *= primes[0]
    return best


def prev_fast_len(target, real=False):
    """Find the largest fast FFT length no greater than the target.

    Args:
        target (int): Maximum transform length.
        real (bool): Accepted for SciPy compatibility. As with
            :func:`next_fast_len`, cuFFT uses the same factors for
            real and complex transforms.

    Returns:
        int: The largest length at most ``target`` whose prime factors
        are all in (2, 3, 5, 7), or zero if the target is zero.

    .. note::
        The result can differ from SciPy because cuFFT and pocketfft
        favor different factors.

    .. seealso:: :func:`scipy.fft.prev_fast_len`, :func:`next_fast_len`
    """
    target = operator.index(target)
    if not -sys.maxsize - 1 <= target <= sys.maxsize:
        raise OverflowError('Target length does not fit in Py_ssize_t')
    if target < 0:
        raise ValueError('Target length must be positive')
    if target == 0:
        return 0
    return _prev_fast_len_impl(target, (7, 5, 3))
