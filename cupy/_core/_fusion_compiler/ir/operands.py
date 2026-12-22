"""What an operand looks like to IR construction.

Two things are arrays here: a ``cupy.ndarray``, which exists, and a
``PendingArray``, which does not exist yet.  ``prepare_call`` produces
the second itself, so ``ir/`` knows both of its operand kinds by name and
these are type checks rather than a structural protocol.

The third kind is a host number, and it is a ``CScalar``: CuPy's own
wrapper, which carries the dtype, the rank, the weakness and the value,
and that is everything the compiler asks of one.  A number is turned
into one as it enters -- ``host_scalar`` -- so that nothing downstream
has to ask NumPy what a Python float is.
"""

from __future__ import annotations

import numpy as np

from cupy._core._scalar import CScalar
from cupy._core.core import ndarray as _ndarray

from .deferred import PendingArray


#: Which of the three an operand is, for a region that has interned one.
#: ``PreparedRegion._site`` records it as it mints the row, so the
#: readers that take an operand back out read a field rather than each
#: working out again what the operand was.
PRODUCED = 0
ARRAY = 1
CONSTANT = 2


def is_array(value):
    """Whether ``context.operand`` takes this, rather than ``constant``."""
    return type(value) is PendingArray or isinstance(value, _ndarray)


def is_deferred_array(value):
    """Whether this array is one that does not exist yet.

    An ``ndarray`` holds its data; a ``PendingArray`` is waiting on a call
    that has not been built or a graph that has not run.
    """
    return type(value) is PendingArray


def is_host_scalar(value):
    """Whether this operand is a host number, wrapped as one.

    The third kind, beside the two arrays: what ``host_scalar`` made of
    a number it could hold.  Anything it could not hold answers no.
    """
    return type(value) is CScalar


def host_scalar(value):
    """A host number as the ``CScalar`` that answers for it, or None.

    **None where there is no such object**, which a caller has to say
    what it wants done about: a normalized index array is an operand too
    and no ``CScalar`` describes one, and an ``int`` wider than 64 bits
    overflows, where NumPy's answer is an object array.  Answering with
    the value itself would let a caller that forgot to look carry on
    with something that is not a scalar and does not say so.
    """
    if type(value) is CScalar:
        return value
    try:
        return CScalar(value)
    except (TypeError, OverflowError):
        return None


def operand_dtype(value):
    """The dtype this operand offers, whether or not it is an array.

    How a resolver reads one while it is still deciding what to state.
    What the operation is then keyed by comes from ``operand_types``, on
    the operands the region sites.
    """
    if type(value) is PendingArray or isinstance(value, _ndarray):
        return value.dtype
    if type(value) is CScalar:
        return value.dtype
    return np.asarray(value).dtype


def operand_rank(value):
    """How many axes this operand has; a host number has none.

    Asked of an array that is still waiting on a call, this is answered
    from the cacheable half of that call rather than by counting the
    extents it would produce, because deriving the extents is the
    expensive question and nearly every resolver asks this one.
    """
    if type(value) is PendingArray or isinstance(value, _ndarray):
        return value.ndim
    if type(value) is CScalar:
        return 0
    return np.ndim(value)


def operand_shape(value):
    """This operand's extents, as the host already knows them."""
    if type(value) is PendingArray or isinstance(value, _ndarray):
        return tuple(value.shape)
    if type(value) is CScalar:
        return ()
    return np.shape(value)


def operand_types(value):
    """What one array offers: its dtype, rank, weakness and kind.

    All of an operand that reaches a result's dtype or rank, which is
    what an operation is looked up by, so it is asked as one question
    rather than as four that each dispatch on the same type again.

    **Only a host scalar can be weak**: an array is as strong as its
    dtype, and so is anything a call produced.  Weakness is in here
    because NEP 50 promotes a Python number by its type rather than by
    the dtype NumPy would give it, so ``a + 2.0`` over float32 stays
    float32 while ``a + np.float64(2.0)`` does not -- two calls that
    offer the same dtypes and select different loops.

    **And the kind is in here because nothing else tells a 0-d array
    from a host number.**  Both offer the same dtype, no axes and --
    for a NumPy scalar -- the same strength, so four linalg resolvers
    had to ask ``is_array`` on every call to refuse what cannot be
    contracted.  Saying which kind it is makes that a fact behind the
    key, settled once per distinct call shape.

    Arrays only, and that is why there is no dispatch here.
    ``PreparedRegion._site`` is the one caller, it has already asked
    ``is_array``, and a host number's entry it reads off the
    ``CScalar`` it has just made rather than coming back here for it.
    """
    return (value.dtype, value.ndim, False, ARRAY)
