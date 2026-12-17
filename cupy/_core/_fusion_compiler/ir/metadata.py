"""A frozen description of an array that holds no array."""

from __future__ import annotations

from dataclasses import dataclass

from ..host_functions import host_type_is_safe
from .operands import is_array, is_deferred_array


@dataclass(frozen=True)
class ArrayMetadata:
    """What an operation may read about an operand before it has data.

    Contiguity is optional because a deferred array has no layout yet; None
    means unknown rather than false.
    """

    dtype: object
    shape: tuple
    c_contiguous: bool | None = None
    f_contiguous: bool | None = None

    @property
    def ndim(self):
        return len(self.shape)


def array_metadata(value):
    """Project arrays to metadata, preserving available host arguments.

    This is what a resolver reads an operand through: it is handed the
    array itself, so the dtype, the shape and the layout come straight off
    it.  A deferred array has no allocation to read flags from, and
    answers for the operation that will make it instead; where even that
    promises nothing, the answer is None rather than false.
    """

    if is_array(value):
        if is_deferred_array(value):
            return ArrayMetadata(value.dtype, tuple(value.shape),
                                 value.c_contiguous, value.f_contiguous)
        return ArrayMetadata(value.dtype, tuple(value.shape),
                             bool(value.flags.c_contiguous),
                             bool(value.flags.f_contiguous))
    if host_type_is_safe(value) and issubclass(type(value), tuple):
        return tuple(array_metadata(item) for item in value)
    if host_type_is_safe(value) and issubclass(type(value), list):
        return [array_metadata(item) for item in value]
    if type(value) is slice:
        return slice(*(array_metadata(item)
                       for item in (value.start, value.stop, value.step)))
    return value
