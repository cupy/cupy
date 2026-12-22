"""Prepared eager callables and shared runtime bindings for CoreIR."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import operator

import cupy as cp
from .ir.types import resolve_shape_arguments


@dataclass(frozen=True)
class CallableBinding:
    """Custom callable and static options, without runtime array data."""

    function: object
    options: tuple = ()
    unwrap_tuple: bool = False

    @property
    def cache_key(self):
        return id(self.function), self.options, self.unwrap_tuple

    def invoke(self, op, arguments):
        # A host number reaches here as what it came in as, because the
        # core.constant holding it hands over the Python number where it
        # was one. There is no weakness left to put back.
        result = self.function(*arguments, **dict(self.options))
        return result[0] if self.unwrap_tuple else result


def bind_callable(builder, function, **kwargs):
    key = f'callable{len(builder.runtime_bindings)}'
    builder.runtime_bindings[key] = CallableBinding(function, **kwargs)
    return key


@dataclass(frozen=True)
class FinalizationContext:
    """Per-executable data available when preparing semantic operations."""

    bindings: dict


def _dynamic_argument(value):
    if hasattr(value, 'evaluate') and hasattr(value, 'canonical'):
        return True
    if isinstance(value, (tuple, list)):
        return any(_dynamic_argument(item) for item in value)
    if isinstance(value, Mapping):
        return any(_dynamic_argument(item) for item in value.values())
    if isinstance(value, slice):
        return any(_dynamic_argument(item) for item in (
            value.start, value.stop, value.step))
    return False


def _prepare_view_transform(name, args, kwargs, bound_method, function=None,
                            *, bindings=None):
    if not _dynamic_argument((args, kwargs)):
        args = resolve_shape_arguments(args, ())
        kwargs = resolve_shape_arguments(kwargs, ())
        if name == 'getitem':
            index = args[0]
            return lambda value, operands: value[index]
        if bound_method:
            method = operator.methodcaller(name, *args, **kwargs)
            return lambda value, operands: method(value)
        function = getattr(cp, name) if function is None else function
        return lambda value, operands: function(value, *args, **kwargs)

    if name == 'getitem':
        index = args[0]
        return lambda value, operands: value[
            resolve_shape_arguments(index, operands, bindings)]
    if bound_method:
        return lambda value, operands: getattr(value, name)(
            *resolve_shape_arguments(args, operands, bindings),
            **resolve_shape_arguments(kwargs, operands, bindings))
    function = getattr(cp, name) if function is None else function
    return lambda value, operands: function(
        value, *resolve_shape_arguments(args, operands, bindings),
        **resolve_shape_arguments(kwargs, operands, bindings))
