"""Explicit permission for opaque calls in compiler-owned host programs."""

from __future__ import annotations

from types import BuiltinMethodType, MethodType, ModuleType
from functools import cache
import inspect

import numpy as np

from .diagnostics import GraphBreakError


class HostCompilationError(RuntimeError):
    """Compiler-owned code requested an undeclared or unsupported operation."""


_safe_host_functions: dict[int, object] = {}
_foldable_host_functions: dict[int, tuple[object, object]] = {}
_compiler_owned_code: set = set()
_singleton_types = {type(None), type(Ellipsis), type(NotImplemented)}
_host_types: list[tuple[type, bool, bool]] = []


@cache
def _numpy_host_types():
    scalars = tuple(set(np.sctypeDict.values()) - {np.object_})
    dtypes = tuple({type(np.dtype(cls)) for cls in scalars})
    # Keep the types alive and use identity keys: metaclasses can define
    # arbitrary hashing and equality on type objects too.
    return ({id(cls): cls for cls in scalars},
            {id(cls): cls for cls in dtypes})


@cache
def _described_type():
    """The described-value type the walk reads, bound on first use.

    It lives in ``ir``, which imports this module, so naming it at import
    time would close a cycle through the package.
    """
    from .ir.metadata import ArrayMetadata

    return ArrayMetadata


# Types that are the whole of their value's answer, and the type objects a
# registered function may legitimately be handed as a value.  Both name only
# immortal builtins, so their identities are stable.
_plain_types = frozenset(id(cls) for cls in (
    type(None), bool, int, float, complex, str, bytes, range,
    type(Ellipsis), type(NotImplemented)))
_class_values = frozenset(id(cls) for cls in (
    bool, int, float, complex, str, bytes, tuple, list, dict, type(None)))
_container_types = frozenset(id(cls) for cls in (tuple, list, dict))


def _understood(value, active):
    """Whether one argument's representation is one the compiler reads."""
    metadata_type = _described_type()
    scalars, dtypes = _numpy_host_types()
    # Identity keys throughout: a metaclass can define arbitrary hashing and
    # equality on type objects too.
    kind = type(value)
    if id(kind) in _plain_types:
        return True
    if id(kind) in scalars:
        return not value.dtype.hasobject and value.dtype.metadata is None
    if id(kind) in dtypes:
        return value.metadata is None
    if id(value) in scalars or id(value) in dtypes:
        return True
    if kind is type:
        return id(value) in _class_values
    if kind is metadata_type:
        return (_understood(value.dtype, active)
                and _understood(value.shape, active))
    if kind is slice:
        return all(_understood(item, active)
                   for item in (value.start, value.stop, value.step))
    # Safe structural reads do not establish that a custom type's conversions
    # or other methods are understood by arbitrary registered functions.
    if id(kind) not in _container_types:
        return False
    if id(value) in active:
        return False
    active.add(id(value))
    try:
        if kind is dict:
            return all(_understood(key, active) and _understood(item, active)
                       for key, item in dict.items(value))
        return all(_understood(item, active) for item in value)
    finally:
        active.discard(id(value))


def host_arguments_understood(*values: object) -> bool:
    """Inspect known representations only; reject opaque leaves and cycles."""
    active: set[int] = set()
    return all(_understood(value, active) for value in values)


def host_call_admitted(function, *arguments):
    """A bound receiver is an argument too, including for built-in methods."""
    if function is invoke_safe_host_function:
        function, *arguments = arguments
    if type(function) in (MethodType, BuiltinMethodType):
        owner = function.__self__
        if owner is not None and type(owner) is not ModuleType:
            return host_arguments_understood(owner, *arguments)
    return host_arguments_understood(*arguments)


def safe_host_type(cls, *, sequence=False, immutable=False):
    """Declare a type's basic container operations safe for host capture.

    Length, iteration and indexing with a safe key must be free of observable
    effects. Immutability describes the container itself, not its contents.
    This does not promise that arbitrary keys or methods are effect-free.
    """
    _host_types.append((cls, sequence, immutable))
    return cls


def host_type_is_safe(value, *, sequence=False, immutable=False):
    """Test exact type identity without invoking a user metaclass."""
    kind = type(value)
    return any(kind is cls and (not sequence or is_sequence)
               and (not immutable or is_immutable)
               for cls, is_sequence, is_immutable in _host_types)


def _safe_host_key(value):
    kind = type(value)
    if kind is tuple:
        return all(_safe_host_key(item) for item in value)
    return any(kind is cls for cls in (
        type(None), bool, int, float, complex, str, bytes))


def host_subscript_is_safe(owner, index):
    """Avoid implicit user calls or errors while inspecting a host value."""
    if not host_type_is_safe(owner):
        return False
    if issubclass(type(owner), dict):
        if not _safe_host_key(index) or not all(
                _safe_host_key(key) for key in dict.__iter__(owner)):
            return False
        return dict.__contains__(owner, index)
    if type(index) is slice:
        parts = index.start, index.stop, index.step
        return all(part is None or type(part) is int for part in parts) \
            and index.step != 0
    if type(index) not in (int, bool):
        return False
    return -len(owner) <= index < len(owner)


for _type in (tuple, str, bytes, range):
    safe_host_type(_type, sequence=True, immutable=True)
safe_host_type(list, sequence=True)
safe_host_type(dict)


def singleton_type(cls):
    """Declare that a compiler-owned type has exactly one possible instance.

    This is a semantic promise, rather than an instance cache. In particular,
    types whose construction merely prefers a shared instance do not qualify.
    """
    _singleton_types.add(cls)
    return cls


def is_singleton_type(cls):
    return cls in _singleton_types


def mark_compiler_owned(resolver):
    """Declare that ``resolver``'s body is ours, so the interpreter decodes it.

    Compiler-owned code decodes rows a user's does not: its ``raise`` and
    its imports are legal, because the body is ours and its code, defaults
    and global and closure bindings do not change.  That is a fact about
    the code and not about who reached it, so it is said here, once, and
    the frame decoded from that code carries it from then on.

    Said here rather than against the frame itself because ``frame.pyx``
    reaches ``ir/`` through the decoder, so ``ir/`` cannot reach back
    while either is importing.  A frame asks on the one call that decodes.
    """
    function = getattr(resolver, '__func__', resolver)
    code = getattr(function, '__code__', None)
    if code is not None:
        _compiler_owned_code.add(code)
    return resolver


def is_compiler_owned(code):
    return code in _compiler_owned_code


def safe_host_function(function):
    """Support a host call with understood arguments, preserving its effects.

    Opaque arguments and container contents refuse capture before execution.
    The implementation must not invalidate array or binding assumptions;
    registration cannot make arbitrary callbacks compatible with capture.
    This is an execution permission, not a purity declaration. Registration
    returns the original callable and can therefore also be used as a
    decorator. The function may deliberately raise GraphBreakError when its
    arguments cannot be handled without materializing device data.
    """
    _safe_host_functions[id(function)] = function
    return function


def foldable_host_function(function=None, *, when=None):
    """Permit constant folding on immutable arguments, without effects.

    The result must depend only on the arguments. Warnings and other effects
    are forbidden; deterministic exceptions are allowed. Dynamic calls still
    preserve validation errors like ordinary safe host calls. ``when`` can
    restrict folding to argument combinations with this guarantee; other
    combinations remain ordinary effectful calls.
    """
    if function is None:
        return lambda function: foldable_host_function(function, when=when)
    _foldable_host_functions[id(function)] = function, when
    return safe_host_function(function)


def is_foldable_host_function(function):
    return id(function) in _foldable_host_functions


def is_safe_host_function(function):
    if type(function) is MethodType:
        function = function.__func__
    elif (type(function) is BuiltinMethodType
          and function.__self__ is not None):
        function = inspect.getattr_static(
            type(function.__self__), function.__name__, function)
    return (function is GraphBreakError
            or _safe_host_functions.get(id(function)) is function)


def invoke_safe_host_function(function, *args, **kwargs):
    if not is_safe_host_function(function):
        raise HostCompilationError(
            f'undeclared opaque host call: {function!r}')
    return function(*args, **kwargs)


# These are explicit execution permissions. None promises purity.
for _function in (
        bool, int, float, complex, str, bytes, tuple, list, dict, len, hash,
        abs, round, slice, range, enumerate, zip,
        ValueError, TypeError, IndexError, KeyError, RuntimeError,
        NotImplementedError,
        dict.get, dict.pop, dict.items, dict.keys, dict.values, dict.copy,
        dict.update, list.append, list.extend, list.pop,
        str.upper, str.lower, str.startswith, str.endswith):
    safe_host_function(_function)
