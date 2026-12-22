"""Callable declarations and the resolvers registered against them.

Declarations are module-qualified paths, resolved with ordinary imports when
the registry is first used. The lookup tables keep the callable objects alive
and use them directly as keys. A ``.__call__`` path registers instance calls
through that type. This is capture-time dispatch; prepared execution does not
consult this registry.

A registration is what tells one call from another, so nothing a resolver
does has to recover which call it was: the resolver behind ``cupy:absolute``
is the one registered for both ``cupy:abs`` and ``cupy:absolute``, and no
alias table runs per call.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module
from typing import Any

import cupy as cp
from cupy._core.core import ndarray as _array_type

from ..host_functions import mark_compiler_owned


_registrations: list[tuple[str, Any]] = []


def register(path: str, resolver: Any) -> Any:
    """Resolve calls to ``path`` with ``resolver``.

    ``path`` is ``module:qualname`` -- ``cupy:add``, ``cupy:ndarray.astype``,
    ``cupy:ElementwiseKernel.__call__`` -- and names the object the user
    calls. A resolver is handed the call's arguments, with the receiver
    already prepended, and returns what ``prepare_call`` handed back, a
    container holding one, or -- where the call builds nothing -- its
    result.

    Registering is also what declares the resolver compiler-owned, which is
    everything a resolver needs said about it except for the two the
    interpreter reaches by opcode; those say ``mark_compiler_owned``
    themselves.
    """
    mark_compiler_owned(resolver)
    _registrations.append((path, resolver))
    _registry.cache_clear()
    return resolver


def _resolve_path(path):
    module, qualname = path.split(':')
    target = import_module(module)
    *attributes, name = qualname.split('.')
    for attribute in attributes:
        target = (
            _array_type if target is cp and attribute == 'ndarray'
            else getattr(target, attribute))
    return target, name


@cache
def _registry():
    functions, types = {}, {}
    for path, resolver in _registrations:
        target, name = _resolve_path(path)
        if name == '__call__' and isinstance(target, type):
            types[target] = resolver
        else:
            functions[getattr(target, name)] = resolver
    return functions, types


def lookup_callable(function):
    return _registry()[0].get(function)


def lookup_callable_type(cls):
    types = _registry()[1]
    for base in cls.__mro__:
        translation = types.get(base)
        if translation is not None:
            return translation
    return None


def lookup_array_method(name):
    # Symbolic arrays do not have concrete bound methods. Resolve their method
    # names through the same descriptor entries as actual ndarray methods.
    return lookup_callable(getattr(_array_type, name, None))
