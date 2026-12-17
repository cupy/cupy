"""Scalar, tensor, attribute, and runtime shape representations for Core IR."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Any, Protocol
from types import BuiltinFunctionType, FunctionType
from collections.abc import Mapping, Sequence

import numpy as np
from ..diagnostics import GraphBreakError
from .operands import is_array


class IRType(Protocol):
    def canonical(self) -> Any: ...


class ScalarExpr(Protocol):
    def evaluate(self, inputs: Sequence[Any]) -> Any: ...

    def canonical(self) -> Any: ...


SCALAR_ATTRIBUTE_TYPES = frozenset(
    {str, bytes, int, float, complex, bool, type(None)})


def freeze_attr(value: Any) -> Any:
    """Return a deterministic, JSON-compatible view of an IR attribute.

    Ordered by how often each answer is the right one. Most attributes are
    scalars, and most of the rest describe themselves; the abstract checks
    are last because ``collections.abc`` membership is the expensive way to
    ask and every concrete case above has already been settled.
    """
    kind = type(value)
    if kind in SCALAR_ATTRIBUTE_TYPES:
        return value
    canonical = getattr(value, "canonical", None)
    if canonical is not None and callable(canonical):
        return canonical()
    if kind is tuple or kind is list:
        return tuple(freeze_attr(item) for item in value)
    if kind is dict:
        return tuple(
            sorted((key, freeze_attr(item)) for key, item in value.items())
        )
    if isinstance(value, np.dtype):
        # Preserve custom dtype classes, parameters, fields and metadata.
        return ("dtype", freeze_attr(value.__reduce__()))
    if isinstance(value, np.generic):
        return ("scalar", freeze_attr(value.dtype), value.tobytes().hex())
    if isinstance(value, Mapping):
        return tuple(
            sorted((key, freeze_attr(item)) for key, item in value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(freeze_attr(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(freeze_attr(item) for item in value))
    if isinstance(value, (type, FunctionType, BuiltinFunctionType)):
        return (value.__module__, value.__qualname__)
    return value


def _type_flag(kind, name):
    # Compiler markers must not invoke user metaclass attribute hooks.
    return any(type.__getattribute__(base, '__dict__').get(name) is True
               for base in type.__getattribute__(kind, '__mro__'))


def attribute_key(value):
    """Hash configuration while distinguishing opaque Python objects."""
    kind = type(value)
    # Every configuration is keyed through here on the way to an interned
    # description, so the common shapes come first and the ones that key
    # as themselves are returned rather than wrapped. A value keys as
    # itself when Python's equality is the equivalence the compiler wants;
    # the four below are where it is not, or where a bare value could
    # collide with another kind's key.
    if kind is int or kind is str or value is None:
        return value
    if kind is float:
        return kind, struct.pack('=d', value)
    if kind is bool:
        return kind, value
    if kind is complex:
        return kind, struct.pack('=dd', value.real, value.imag)
    if kind is tuple:
        return tuple(attribute_key(item) for item in value)
    if kind is dict:
        return tuple(sorted((name, attribute_key(item))
                            for name, item in value.items()))
    if kind is bytes:
        return kind, value
    if isinstance(value, np.dtype):
        if value.kind in '?biufc' and kind.__module__ == 'numpy.dtypes':
            # Metadata is deliberately not part of this. NumPy's own
            # equality ignores it and nothing here reads it, so two dtypes
            # differing only in metadata describe the same operation.
            return 'dtype', value.str
        return 'dtype', attribute_key(value.__reduce__())
    if isinstance(value, np.generic):
        return 'scalar', attribute_key(value.dtype), value.tobytes()
    if isinstance(value, Mapping):
        return tuple(sorted((name, attribute_key(item))
                            for name, item in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(attribute_key(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(attribute_key(item) for item in value)
    if isinstance(value, slice):
        return 'slice', attribute_key((value.start, value.stop, value.step))
    if is_array(value) or _type_flag(kind, '_host_unresolved'):
        raise GraphBreakError(
            'unresolved device-derived configuration cannot be a cache key')
    if hasattr(value, 'canonical') and callable(value.canonical):
        return type(value), attribute_key(value.canonical())
    return kind, id(value)


@dataclass(frozen=True)
class StorageVersionType:
    """Compile-time dependency on a logical storage update."""

    def canonical(self):
        return ('storage_version',)

    def format(self):
        return 'storage_version'


@dataclass(frozen=True)
class ConstScalarExpr:
    value: Any

    def evaluate(self, inputs: Sequence[Any]) -> Any:
        return self.value

    def canonical(self) -> Any:
        return ("constant_scalar", freeze_attr(self.value))


@dataclass(frozen=True)
class _Operand:
    """An instruction-local argument, independent of graph input numbering."""

    index: int

    def evaluate(self, operands: Sequence[Any]) -> Any:
        return operands[self.index]

    def canonical(self) -> Any:
        return ('operand', self.index)


@dataclass(frozen=True)
class InputScalarExpr:
    input_index: int

    def evaluate(self, inputs: Sequence[Any]) -> Any:
        value = np.asarray(inputs[self.input_index])
        if value.ndim:
            raise TypeError("constructor dimensions must be scalar")
        return value.item()

    def canonical(self) -> Any:
        return ("input_scalar", self.input_index)


@dataclass(frozen=True)
class InputBindingExpr(InputScalarExpr):
    """Read a completed host argument, including tuples and slices."""

    def evaluate(self, inputs: Sequence[Any]) -> Any:
        return inputs[self.input_index]

    def canonical(self) -> Any:
        return ('input_binding', self.input_index)


def resolve_shape_arguments(
    value: Any, inputs: Sequence[Any], bindings=None,
) -> Any:
    """Resolve nested references to runtime values or symbolic bindings."""
    if isinstance(value, _Operand):
        index = value.index if bindings is None else bindings[value.index]
        return inputs[index]
    if isinstance(value, InputScalarExpr) or (
            hasattr(value, "evaluate") and hasattr(value, "canonical")):
        return value.evaluate(inputs)
    if isinstance(value, (tuple, list)):
        return tuple(resolve_shape_arguments(item, inputs, bindings)
                     for item in value)
    if isinstance(value, Mapping):
        return {key: resolve_shape_arguments(item, inputs, bindings)
                for key, item in value.items()}
    if isinstance(value, slice):
        return slice(*(resolve_shape_arguments(item, inputs, bindings)
                       for item in (value.start, value.stop, value.step)))
    return value


def view_shape(name, shape, args, kwargs, bound_method=False):
    """Infer view metadata without allocating storage proportional to shape."""
    if name in {"ravel", "flatten"}:
        dummy = np.empty((0,) * len(shape))
    else:
        dummy = np.lib.stride_tricks.as_strided(
            np.empty(1), shape=shape, strides=(0,) * len(shape))
    if name == "getitem":
        result = dummy[args[0]]
    elif bound_method:
        result = getattr(dummy, name)(*args, **kwargs)
    else:
        result = getattr(np, name)(dummy, *args, **kwargs)
    return ((math.prod(shape),) if name in {"ravel", "flatten"}
            else np.shape(result))


def _stated_rank(shape):
    """How many axes a shape argument names; a bare extent names one."""
    return len(shape) if isinstance(shape, (tuple, list)) else 1


def _index_rank(rank, index):
    """How many axes a basic index leaves.

    A slice keeps the axis it takes and a ``None`` adds one that was not
    there; an integer removes the axis it names.  Whatever the index does
    not reach -- the axes an ellipsis stands for, and the trailing ones it
    never mentions -- is taken whole, which is the rank it has left over.
    """
    parts = list(index) if isinstance(index, tuple) else [index]
    named = sum([1 for part in parts
                 if part is not None and part is not Ellipsis])
    kept = sum([1 for part in parts
                if part is None or type(part) is slice])
    return kept + rank - named


def view_rank(name, rank, args, kwargs, bound_method=False):
    """How many axes a view produces, without working out their sizes.

    The counting half of ``view_shape``, and the half an unbuilt result is
    read for: a resolver downstream asks how many axes its operand has far
    more often than it asks how large they are, and applying the view to
    extents nobody has computed would make the cheap question force the
    expensive one.  Each rule is the one CuPy's reshaping follows, stated
    over the arguments rather than carried out over a dummy array.
    """
    if name in {"ravel", "flatten"}:
        return 1
    if name in {"reshape", "broadcast_to"}:
        return _stated_rank(args[0])
    if name == "expand_dims":
        axis = args[0]
        return rank + (len(axis) if isinstance(axis, (tuple, list)) else 1)
    if name == "getitem":
        return _index_rank(rank, args[0])
    if name in {"moveaxis", "swapaxes", "transpose"}:
        # A permutation, whichever way it is spelled.
        return rank
    raise TypeError(
        "{} does not say how many axes it produces".format(name))


# ------------------------------------- the arithmetic a shape rule does
#
# An extent is a number, here and everywhere.  It used to be either a
# number or a symbolic dimension over the graph's inputs, so that one
# compiled plan served every size, and each of these took a ``one`` or a
# ``Shapes`` saying which it was working in.  A plan is keyed per input
# shape now, so the symbolic half is gone and the arithmetic is the
# arithmetic.


def broadcast_extents(shapes: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """These shapes broadcast together, which is NumPy's own rule.

    Written by hand until extents stopped being symbolic, because a
    dimension that might turn out to be one could not be decided here
    and became a ``BroadcastDim`` instead.  Numbers decide now, so the
    rule is the one NumPy already states.
    """
    return np.broadcast_shapes(*shapes)


@dataclass(frozen=True)
class HostScalarType:
    """A Python or NumPy scalar, before conversion to a device dtype."""

    python_type: type

    def canonical(self) -> Any:
        return ("host_scalar", freeze_attr(self.python_type))


@dataclass(frozen=True)
class ScalarType:
    dtype: np.dtype

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", np.dtype(self.dtype))

    @classmethod
    def from_dtype(cls, dtype: Any) -> ScalarType:
        return cls(np.dtype(dtype))

    @property
    def numpy_dtype(self) -> np.dtype:
        return self.dtype

    def canonical(self) -> Any:
        return ("scalar", freeze_attr(self.dtype))


@dataclass(frozen=True)
class TensorType:
    """A dtype and the extents this call has, as numbers.

    The extents are **this** call's, which is what makes the type, the
    structural hash built from it and the trace key holding it all say
    which sizes a plan was made for.  One plan serves one shape, and a
    call with other extents misses and builds -- which is also what
    keeps every extent-dependent decision a build makes covered by the
    key rather than by a guard evaluated afterwards.
    """

    dtype: np.dtype
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        object.__setattr__(
            self, "shape", tuple(int(extent) for extent in self.shape))

    @property
    def numpy_dtype(self) -> np.dtype:
        return self.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def canonical(self) -> Any:
        return ("tensor", freeze_attr(self.dtype), self.shape)


ValueType = HostScalarType | ScalarType | TensorType


def broadcast_shape(types: Sequence[TensorType]) -> tuple[int, ...]:
    """These types' shapes broadcast together."""
    return broadcast_extents([value.shape for value in types])
