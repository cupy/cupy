"""Bytecode frontend for CuPy fusion."""

from __future__ import annotations

from dataclasses import dataclass
import builtins
import dis
import functools
import inspect
import operator
import sys
import threading
import time
import types
from typing import Any

import numpy as np

import cupy as cp
from cupy._core import new_fusion


class Unsupported(TypeError):
    """An operation cannot be compiled without executing user code."""


class _DevicePredicate(Unsupported):
    """An array predicate requires device control-flow lowering."""


_PYTHON_SCALARS = (bool, int, float, complex)
_SCALAR_TYPES = frozenset(
    np.dtype(code).type for code in '?bBhHiIlLqQefdFD')


def _is_python_scalar(value):
    if isinstance(value, Value):
        return (value.kind == 'host_scalar'
                or type(value.sample) in _PYTHON_SCALARS)
    return type(value) in _PYTHON_SCALARS


@dataclass(eq=False)
class Value:
    name: str
    kind: str
    sample: object = None
    source: str | None = None


@dataclass
class ArraySpec:
    """Type metadata for a computed array; never allocates device storage."""
    dtype: np.dtype
    ndim: int


@dataclass
class Metadata:
    """Host metadata expression, evaluated without touching device data."""
    source: str
    sample: object


@dataclass
class Method:
    receiver: Value
    name: str


@dataclass
class Operation:
    """An operation's recognition and implementation definition."""
    name: str
    implementation: object
    kind: str = 'map'
    keywords: frozenset = frozenset()

    def matches(self, function):
        return function is self.implementation

    def emit(self, arguments, keywords, render, bind):
        args = [render(arg) for arg in arguments]
        args.extend(f'{key}={render(value)}'
                    for key, value in keywords.items())
        return f'{bind(self.implementation)}({", ".join(args)})'


class Elementwise(Operation):
    def __init__(self, name, implementation, nin=None):
        super().__init__(name, implementation)
        self.nin = implementation.nin if nin is None else nin


class LiteralSquare(Elementwise):
    def emit(self, arguments, keywords, render, bind):
        return f'{bind(_literal_square)}({render(arguments[0])})'


class Reduction(Operation):
    def __init__(self, name, implementation):
        super().__init__(name, implementation, 'reduction',
                         frozenset({'axis', 'dtype', 'keepdims'}))


class Allocation(Operation):
    def __init__(self, name, implementation):
        super().__init__(name, implementation, 'allocation',
                         frozenset({'shape', 'dtype', 'order', 'fill_value'}))


class Library(Operation):
    """A known implementation, emitted as an ordered region boundary."""

    def __init__(self, name, implementation, keywords=()):
        super().__init__(name, implementation, 'library', frozenset(keywords))


def _literal_square(array):
    # Match ndarray.__pow__(array, 2), including boolean promotion. The
    # metadata branch runs during tracing, so this remains a fused map.
    if array.dtype.kind == 'b':
        array = cp.add(array, np.int64(0))
    return cp.square(array)


_LITERAL_SQUARE = LiteralSquare('square', cp.square)
_GETITEM = Library('getitem', operator.getitem)
_SETITEM = Library('setitem', operator.setitem)
_LOOP_RESULT = Operation('loop_result', operator.getitem, 'host')
_INPLACE = {symbol: Library(symbol, op)
            for symbol, op in (
                ('+=', operator.iadd), ('-=', operator.isub),
                ('*=', operator.imul), ('/=', operator.itruediv))}


def _elementwise_operations():
    # Ufuncs already own dtype resolution and CUDA implementations. Recognize
    # their identities rather than maintaining another list of math functions.
    # Multi-output ufuncs need tuple-valued IR nodes and are excluded for now.
    operations = {}
    for name, function in vars(cp).items():
        if isinstance(function, cp.ufunc) and function.nout == 1:
            canonical = function.name.removeprefix('cupy_')
            if getattr(cp, canonical, None) is not function:
                canonical = name
            operations.setdefault(id(function),
                                  Elementwise(canonical, function))
    return list(operations.values())


_OPERATIONS: list[Any] = _elementwise_operations()
_OPERATIONS += [Elementwise('where', cp.where, 3)]
_OPERATIONS += [Reduction(name, getattr(cp, name)) for name in (
    'sum', 'prod', 'min', 'max', 'all', 'any')]
_OPERATIONS += [Allocation(name, getattr(cp, name)) for name in (
    'empty', 'zeros', 'ones', 'full', 'empty_like', 'zeros_like', 'ones_like',
    'full_like')]
_OPERATIONS += [Library(name, getattr(cp, name), keywords)
                for name, keywords in (
                    ('matmul', ()), ('dot', ()), ('tensordot', ('axes',)),
                    ('reshape', ('shape', 'order')),
                    ('transpose', ('axes',)),
                    ('ascontiguousarray', ('dtype',)),
                    ('clip', ('a_min', 'a_max', 'out')),
                    ('copyto', ('casting', 'where')),
                    ('mean', ('axis', 'dtype', 'keepdims')),
                    ('std', ('axis', 'dtype', 'ddof', 'keepdims')))]
_OPERATIONS += [Library('linalg.' + name, getattr(cp.linalg, name), keywords)
                for name, keywords in (('solve', ()), ('inv', ()),
                                       ('cholesky', ()),
                                       ('norm', ('ord', 'axis', 'keepdims')))]
_OPERATIONS += [Library('fft.' + name, getattr(cp.fft, name),
                        ('n', 'axis', 'norm')) for name in ('fft', 'ifft')]
_BY_NAME = {op.name: op for op in _OPERATIONS}
_BY_ID = {id(op.implementation): op for op in _OPERATIONS}
_BINARY = dict(zip(
    ('+', '-', '*', '/', '//', '%', '**', '&', '|', '^', '<<', '>>'),
    ('add', 'subtract', 'multiply', 'true_divide', 'floor_divide',
     'remainder', 'power', 'bitwise_and', 'bitwise_or', 'bitwise_xor',
     'left_shift', 'right_shift')))
_BINARY['@'] = 'matmul'
_HOST_BINARY = {
    symbol: Operation(implementation.__name__, implementation, 'host')
    for symbol, implementation in zip(
        ('+', '-', '*', '/', '//', '%', '**', '&', '|', '^', '<<', '>>'),
        (operator.add, operator.sub, operator.mul, operator.truediv,
         operator.floordiv, operator.mod, operator.pow, operator.and_,
         operator.or_, operator.xor, operator.lshift, operator.rshift))
}
_COMPARE = {'<': 'less', '<=': 'less_equal', '==': 'equal',
            '!=': 'not_equal', '>': 'greater', '>=': 'greater_equal'}
_HOST_COMPARE = {'<': operator.lt, '<=': operator.le, '==': operator.eq,
                 '!=': operator.ne, '>': operator.gt, '>=': operator.ge}
_HOST_SCALAR_COMPARE = {
    symbol: Operation(implementation.__name__, implementation, 'host')
    for symbol, implementation in _HOST_COMPARE.items()
}
_UNARY = {'UNARY_NEGATIVE': 'negative', 'UNARY_POSITIVE': 'positive',
          'UNARY_INVERT': 'invert', 'UNARY_NOT': 'logical_not'}
_HOST_UNARY = {
    opcode: Operation(implementation.__name__, implementation, 'host')
    for opcode, implementation in (
        ('UNARY_NEGATIVE', operator.neg), ('UNARY_POSITIVE', operator.pos),
        ('UNARY_INVERT', operator.invert))
}


@dataclass
class Node:
    operation: Operation
    arguments: tuple
    keywords: dict
    output: Value
    location: dict


@dataclass
class RuntimeRange:
    stop: Value


class HostLoop(Library):
    def __init__(self, plan, array_loop):
        super().__init__('host_range', self.execute)
        self.plan = plan
        self.array_loop = array_loop
        if array_loop is not None:
            plan.report['device_loop'] = array_loop.report

    def execute(self, stop, *state):
        if self.array_loop is not None:
            result = self.array_loop.execute(stop, state)
            if result is not None:
                return result
        for index in range(stop):
            state = self.plan.execute(*state, index)
        return state


@dataclass
class Analysis:
    function: types.FunctionType  # Strong reference protects against id reuse.
    instructions: tuple
    signature: inspect.Signature
    offsets: dict


class Analyzer:
    def __init__(self):
        self.functions = {}
        self.hits = 0

    def analyse(self, function):
        if not (3, 11) <= sys.version_info[:2] <= (3, 14):
            raise Unsupported('Prototype supports CPython 3.11 through 3.14')
        entry = self.functions.get(id(function))
        if entry is not None:
            self.hits += 1
            return entry
        if type(function) is not types.FunctionType:
            raise Unsupported('Callable has no supported Python definition')
        if function.__code__.co_exceptiontable:
            raise Unsupported('Exception handlers are not supported yet')
        instructions = tuple(dis.get_instructions(function))
        entry = Analysis(function, instructions, inspect.signature(function),
                         {i.offset: n for n, i in enumerate(instructions)})
        self.functions[id(function)] = entry
        return entry


def _compile_source(source, bindings, name):
    # CuPy/NumPy C extensions may import helpers using the caller's builtins.
    # The source is compiler-owned, not a sandbox for arbitrary Python text.
    namespace = {'__builtins__': vars(builtins), **bindings}
    exec(compile(source, f'<cupy-bytecode:{name}>', 'exec'), namespace)
    return namespace[name]


def _walk_values(value):
    if isinstance(value, Value):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _walk_values(item)
    elif type(value) is slice:
        yield from _walk_values((value.start, value.stop, value.step))


class Builder:
    def __init__(self, analyzer, *, loop_name=None, backend='new_fusion'):
        self.analyzer = analyzer
        self.nodes = []
        self.guards = []
        self.callees = []
        self.active = set()
        self.location = {}
        self.loop_targets = set()
        self.unrolled = 0
        self.loop_name = loop_name
        self.backend = backend
        self.runtime_range_seen = False

    def fail(self, reason, error=Unsupported):
        loc = self.location
        raise error(
            f'{loc.get("function", "function")}:'
            f'{loc.get("line", "?")} (bytecode '
            f'{loc.get("offset", "?")}): {reason}')

    def input(self, source, sample, *, receiver=False):
        if sample is None:
            return None
        if type(sample) is cp.ndarray:
            kind = 'array'
        elif type(sample) in _PYTHON_SCALARS or type(sample) in _SCALAR_TYPES:
            kind = 'bool' if type(sample) in (bool, np.bool_) else 'scalar'
        elif receiver:
            kind = 'object'
        else:
            self.fail(f'Unsupported input type: {type(sample).__name__}')
        return Value(source, kind, sample, source)

    def operation(self, op, args, kwargs):
        if (op in (_GETITEM, _SETITEM, *_INPLACE.values()) and (
                not args or not isinstance(args[0], Value)
                or args[0].kind != 'array')):
            self.fail('Indexing and mutation require an array operand')
        if op.kind == 'map':
            if len(args) == op.nin + 1 and 'out' not in kwargs:
                args, kwargs = args[:-1], dict(kwargs, out=args[-1])
            if len(args) != op.nin:
                self.fail(f'{op.name} requires {op.nin} inputs')
            if 'out' in kwargs:
                out = kwargs['out']
                if not isinstance(out, Value) or out.kind != 'array':
                    self.fail('The output argument requires an array')
                if not isinstance(op.implementation, cp.ufunc):
                    self.fail(f'Unsupported keyword for {op.name}: out')
                op = Library(op.name, op.implementation, ('out',))
        if op.kind == 'reduction' and len(args) != 1:
            self.fail('Reduction options must be keywords; '
                      'out= is unsupported')
        if op.kind == 'reduction' and any(
                isinstance(value, (Value, Metadata))
                for value in kwargs.values()):
            self.fail('Reduction options must be static in this prototype')
        if set(kwargs) - op.keywords:
            self.fail(f'Unsupported keyword for {op.name}: '
                      f'{sorted(set(kwargs) - op.keywords)}')
        if any(isinstance(v, Value) and v.kind == 'object'
               for v in _walk_values(args)):
            self.fail('Objects cannot be numerical operands')
        if op.kind != 'allocation' and any(
                isinstance(v, Metadata) for v in (*args, *kwargs.values())):
            self.fail('Runtime metadata operands require '
                      'an allocation boundary')
        kind = ('array' if op.kind in ('allocation', 'reduction') or any(
            v.kind == 'array' for v in _walk_values(args)) else 'scalar')
        if op.kind == 'host':
            kind = 'host_scalar'
        value = Value(f'v{len(self.nodes)}', kind)
        self.nodes.append(Node(op, tuple(args), dict(kwargs), value,
                               self.location.copy()))
        return value

    def sample(self, value):
        """Infer only types needed to prepare a non-linear callee."""
        if not isinstance(value, Value):
            return value
        if value.sample is not None:
            return value.sample
        node = next((n for n in self.nodes if n.output is value), None)
        if node is None:
            self.fail('No type information for input')
        samples = [self.sample(v) for v in node.arguments]
        arrays = [v for v in samples if type(v) in (cp.ndarray, ArraySpec)]
        dtypes = [v.dtype if type(v) in (cp.ndarray, ArraySpec)
                  or type(v) in _SCALAR_TYPES else
                  np.dtype(bool) if type(v) is bool else type(v)
                  for v in samples]
        if node.operation.kind == 'map':
            ufunc = getattr(np, node.operation.name)
            dtype = ufunc.resolve_dtypes(tuple(dtypes) + (None,))[-1]
            if node.operation is _LITERAL_SQUARE and dtypes[0].kind == 'b':
                dtype = np.dtype('int64')
            ndim = max((v.ndim for v in arrays), default=0)
        elif node.operation.kind == 'reduction':
            # Infer reduction metadata without evaluating a reduction. This
            # also lets literal-power lowering see through a reduced mean.
            dtype = np.dtype(node.keywords.get('dtype') or dtypes[0])
            name = node.operation.name
            if name in ('all', 'any'):
                dtype = np.dtype(bool)
            elif (name in ('sum', 'prod')
                  and node.keywords.get('dtype') is None
                  and dtype.kind in 'biu'
                  and dtype.itemsize < np.dtype('intp').itemsize):
                dtype = np.dtype('uintp' if dtype.kind == 'u' else 'intp')
            ndim = max((v.ndim for v in arrays), default=0)
            if not node.keywords.get('keepdims', False):
                axis = node.keywords.get('axis')
                ndim = (0 if axis is None else ndim -
                        (len(axis) if type(axis) is tuple else 1))
        elif node.operation.name in ('matmul', 'dot') and len(arrays) == 2:
            left, right = arrays
            if left.ndim not in (1, 2) or right.ndim not in (1, 2):
                self.fail('Callee typing after matmul/dot requires '
                          '1D/2D inputs')
            dtype = np.result_type(*dtypes)
            ndim = left.ndim + right.ndim - 2
        elif node.operation is _GETITEM and arrays:
            dtype, ndim = arrays[0].dtype, arrays[0].ndim
            index = samples[1]
            indices = index if type(index) is tuple else (index,)
            if not all(type(i) in (int, slice) for i in indices):
                self.fail('Callee typing requires basic integer/slice '
                          'indexing')
            ndim -= sum(type(i) is int for i in indices)
        else:
            self.fail(f'No callee type rule for {node.operation.name}')
        value.sample = (ArraySpec(dtype, ndim) if arrays
                        else np.dtype(dtype).type(0))
        return value.sample

    def attribute(self, obj, name):
        if (isinstance(obj, Metadata) and isinstance(obj.sample, np.dtype)
                and name == 'kind'):
            return Metadata(f'{obj.source}.kind', obj.sample.kind)
        if isinstance(obj, Value):
            if obj.kind == 'object':
                sample = obj.sample
                typ = type(sample)
                if (inspect.getattr_static(typ, '__getattribute__')
                        is not object.__getattribute__
                        or inspect.getattr_static(typ, '__getattr__', None)
                        is not None):
                    self.fail('Custom attribute lookup is unsupported')
                definition = inspect.getattr_static(typ, name, None)
                if type(definition) is FusedFunction:
                    return definition.func, obj
                if type(definition) is types.FunctionType:
                    return definition, obj
                if (definition is not None and inspect.getattr_static(
                        type(definition), '__get__', None) is not None):
                    self.fail(f'Descriptor {name!r} is unsupported')
                missing = object()
                value = inspect.getattr_static(sample, name, missing)
                if value is missing:
                    self.fail(f'No stored instance attribute {name!r}')
                # Source identifiers come from validated Python attributes.
                source = f'{obj.source}.{name}'
                return self.input(source, value)
            if name in ('shape', 'ndim', 'size', 'dtype'):
                if obj.kind != 'array' or obj.source is None:
                    self.fail('Metadata currently requires an input array')
                return Metadata(f'{obj.source}.{name}',
                                getattr(obj.sample, name))
            if name == 'T':
                return self.operation(_BY_NAME['transpose'], (obj,), {})
            if name in ('sum', 'prod', 'min', 'max', 'all', 'any', 'mean',
                        'std', 'reshape', 'transpose'):
                return Method(obj, name)
            self.fail(f'Unsupported numerical attribute {name!r}')
        if type(obj) is types.ModuleType:
            if name not in vars(obj):
                self.fail(f'Dynamic module attribute {name!r}')
            return vars(obj)[name]
        self.fail(f'Unsupported attribute lookup {name!r}')

    def call(self, function, args, kwargs):
        if isinstance(function, Method):
            if (function.name in ('reshape', 'transpose') and len(args) > 1
                    or function.name == 'transpose' and args
                    and type(args[0]) is int):
                args = (tuple(args),)
            return self.operation(_BY_NAME[function.name],
                                  (function.receiver, *args), kwargs)
        if isinstance(function, tuple) and len(function) == 2:
            function, receiver = function
            return self.run(function, (receiver, *args), kwargs)
        if type(function) is types.MethodType:
            # Bound methods captured in globals are not runtime arguments.
            self.fail('Pass the receiver as an argument instead of capturing '
                      'a bound method')
        op = _BY_ID.get(id(function))
        if op is not None and op.matches(function):
            return self.operation(op, args, kwargs)
        if isinstance(function, cp.ufunc) and function.nout == 1:
            op = Elementwise(function.name.removeprefix('cupy_'), function)
            return self.operation(op, args, kwargs)
        if function is abs:
            return self.operation(_BY_NAME['absolute'], args, kwargs)
        if function is range:
            if sys.version_info[:2] != (3, 14) or kwargs:
                self.fail('Host range analysis requires CPython 3.14')
            if (self.loop_name is not None and not self.runtime_range_seen
                    and len(self.active) == len(args) == 1
                    and isinstance(args[0], Value)
                    and args[0].source is not None
                    and type(args[0].sample) is int):
                self.runtime_range_seen = True
                return RuntimeRange(args[0])
            values = []
            for arg in args:
                sample = (arg.sample if isinstance(arg, (Value, Metadata))
                          else arg)
                if type(sample) is not int:
                    self.fail('Host range bounds must be static or '
                              'input integers')
                if isinstance(arg, (Value, Metadata)):
                    source = arg.source
                    if source is None:
                        self.fail('Host range requires an input bound')
                    self.guards.append((f'({source} == {sample!r})', True))
                values.append(sample)
            return range(*values)
        if type(function) is FusedFunction:
            function = function.func
        if type(function) is types.FunctionType:
            if id(function) in self.active:
                self.fail('Recursive call cycles are excluded')
            lengths = len(self.nodes), len(self.guards), len(self.callees)
            unrolled = self.unrolled
            try:
                return self.run(function, args, kwargs)
            except Unsupported as original:
                del self.nodes[lengths[0]:]
                del self.guards[lengths[1]:]
                del self.callees[lengths[2]:]
                self.unrolled = unrolled
                bound = self.analyzer.analyse(function).signature.bind(
                    *args, **kwargs)
                bound.apply_defaults()
                values = tuple(bound.arguments.values())
                from cupy._core._fusion_bytecode_kernel import compile_kernel
                try:
                    samples = tuple(map(self.sample, values))
                    plan = compile_kernel(function, samples,
                                          self.analyzer)
                except Unsupported as error:
                    raise type(original)(
                        f'{original}\nCallee lowering: {error}') from None
                operation = Library(function.__qualname__, plan.execute)
                operation.plan = plan
                self.callees.extend(plan.report['callees'])
                result = self.operation(operation, values, {})
                result.sample = ArraySpec(plan.execute.dtype, 0)
                return result
        self.fail('Call has neither compilable bytecode nor a registered '
                  'CUDA implementation')

    def host(self, value):
        if isinstance(value, Metadata):
            return value.source, value.sample
        if isinstance(value, Value):
            if value.kind == 'bool' and value.source is not None:
                return value.source, bool(value.sample)
            if value.kind == 'array':
                self.fail('Device-data predicates require a Python scalar '
                          'or supported device control flow', _DevicePredicate)
            self.fail('Device-data predicates and non-boolean scalar '
                      'predicates are not supported yet')
        if type(value) in (bool, int, str, type(None)):
            return repr(value), value
        if type(value) in (tuple, frozenset):
            parts = [self.host(item) for item in value]
            if any(type(sample) not in (bool, int, str, type(None))
                   for _, sample in parts):
                self.fail('Host containers require primitive literal values')
            source = ('(' + ', '.join(src for src, _ in parts) + ',)'
                      if parts else '()')
            samples = tuple(sample for _, sample in parts)
            if type(value) is frozenset:
                return f'frozenset({source})', frozenset(samples)
            return source, samples
        if (isinstance(value, np.dtype) or
                type(value) is type and value in _SCALAR_TYPES):
            dtype = np.dtype(value)
            return f'_dtype({dtype.str!r})', dtype
        self.fail('Unsupported host predicate')

    def loop_inputs(self, local):
        state = {}
        for name, value in local.items():
            if isinstance(value, Value):
                parameter = f'a{len(state)}'
                sample = value.sample
                source = (None if sample is None
                          or isinstance(sample, ArraySpec) else parameter)
                state[name] = Value(parameter, value.kind, sample, source)
            elif isinstance(value, (Metadata, tuple, list, slice)):
                self.fail('Runtime ranges require simple loop inputs')
        return state

    def finish_loop(self, local, bound, before, state, start, guards):
        nodes = self.nodes[start:]
        if (len(self.guards) != guards or not any(
                n.operation in (_SETITEM, *_INPLACE.values())
                or 'out' in n.keywords for n in nodes)):
            self.fail('Runtime ranges require an unguarded array update')
        results = tuple(local[name] for name in state)
        for name, value in zip(state, results):
            old = state[name]
            if old is value:
                continue
            if (old.kind != 'array' or value not in state.values()
                    or value.kind != 'array' or old.sample is None
                    or value.sample is None
                    or (old.sample.dtype, old.sample.ndim)
                    != (value.sample.dtype, value.sample.ndim)):
                self.fail('Runtime ranges can only rebind compatible buffers')
        if any(local[name] is not value for name, value in before.items()
               if name not in state):
            self.fail('Runtime ranges cannot rebind non-buffer locals')

        # Compile the body as a separate plan. Its arguments are the current
        # local bindings, and its return values supply the next iteration.
        body = Builder(self.analyzer, backend=self.backend)
        body.nodes = nodes
        plan = Emitter(body, len(state) + 1, results, self.loop_name).build()
        from cupy._core._fusion_array_loop import compile_array_loop
        array_loop = compile_array_loop(
            nodes, tuple(state.values()), results, self.loop_name)
        del self.nodes[start:]
        carried = self.operation(HostLoop(plan, array_loop),
                                 (bound, *(before[name] for name in state)),
                                 {})
        local.clear()
        local.update(before)
        for index, (name, value) in enumerate(zip(state, results)):
            if state[name] is not value:
                result = self.operation(_LOOP_RESULT, (carried, index), {})
                result.kind, result.sample = value.kind, value.sample
                local[name] = result

    def run(self, function, arguments, keywords):
        if id(function) in self.active:
            self.fail('Recursive call cycles are not supported yet')
        entry = self.analyzer.analyse(function)
        if function.__code__.co_flags & (inspect.CO_GENERATOR
                                         | inspect.CO_COROUTINE):
            self.fail('Generators and coroutines are unsupported')
        self.callees.append(function.__qualname__)
        bound = entry.signature.bind(*arguments, **keywords)
        bound.apply_defaults()
        local = dict(bound.arguments)
        closure = dict(zip(function.__code__.co_freevars,
                           (cell.cell_contents
                            for cell in function.__closure__ or ())))
        stack = []
        kw_names = ()
        index = 0
        self.active.add(id(function))
        previous = self.location
        previous_targets, self.loop_targets = self.loop_targets, set()
        runtime_loop = None
        try:
            while index < len(entry.instructions):
                ins = entry.instructions[index]
                self.location = {'function': function.__qualname__,
                                 'line': ins.positions.lineno,
                                 'offset': ins.offset}
                index += 1
                name = ins.opname
                if name in ('RESUME', 'NOP', 'NOT_TAKEN', 'CACHE', 'PUSH_NULL',
                            'COPY_FREE_VARS', 'EXTENDED_ARG'):
                    continue
                if name.startswith('LOAD_FAST'):
                    names = (ins.argval if isinstance(ins.argval, tuple)
                             else (ins.argval,))
                    if any(key not in local for key in names):
                        self.fail('Local may be undefined')
                    stack.extend(local[key] for key in names)
                elif name == 'STORE_FAST':
                    local[ins.argval] = stack.pop()
                elif name == 'STORE_FAST_STORE_FAST':
                    for key in ins.argval:
                        local[key] = stack.pop()
                elif name == 'STORE_FAST_LOAD_FAST':
                    store, load = ins.argval
                    local[store] = stack.pop()
                    if load not in local:
                        self.fail('Local may be undefined')
                    stack.append(local[load])
                elif name in ('LOAD_CONST', 'LOAD_SMALL_INT',
                              'LOAD_COMMON_CONSTANT'):
                    stack.append(ins.argval)
                elif name == 'LOAD_GLOBAL':
                    key = ins.argval
                    builtins = function.__builtins__
                    if key in function.__globals__:
                        stack.append(function.__globals__[key])
                    elif key in builtins:
                        stack.append(builtins[key])
                    else:
                        self.fail(f'Unbound global {key!r}')
                elif name == 'LOAD_DEREF':
                    stack.append(closure[ins.argval])
                elif name in ('LOAD_ATTR', 'LOAD_METHOD'):
                    stack.append(self.attribute(stack.pop(), ins.argval))
                elif name == 'KW_NAMES':
                    kw_names = function.__code__.co_consts[ins.arg]
                elif name == 'PRECALL':
                    pass
                elif name in ('CALL', 'CALL_KW', 'CALL_FUNCTION',
                              'CALL_METHOD'):
                    keys = stack.pop() if name == 'CALL_KW' else kw_names
                    kw_names = ()
                    count = ins.arg
                    values = stack[-count:] if count else []
                    if count:
                        del stack[-count:]
                    target = stack.pop()
                    positional = values[:count - len(keys)]
                    kwargs = dict(zip(keys, values[count - len(keys):]))
                    stack.append(self.call(target, positional, kwargs))
                elif name == 'BINARY_OP':
                    right, left = stack.pop(), stack.pop()
                    symbol = ins.argrepr
                    scalar_symbol = symbol.removesuffix('=')
                    if symbol == '[]':
                        if isinstance(left, Metadata) and type(right) is int:
                            stack.append(Metadata(f'{left.source}[{right}]',
                                                  left.sample[right]))
                        else:
                            stack.append(self.operation(_GETITEM,
                                                        (left, right), {}))
                    elif symbol in _INPLACE and isinstance(left, Value) \
                            and left.kind == 'array':
                        stack.append(self.operation(_INPLACE[symbol],
                                                    (left, right), {}))
                    elif (scalar_symbol in _HOST_BINARY
                          and _is_python_scalar(left)
                          and _is_python_scalar(right)):
                        stack.append(self.operation(
                            _HOST_BINARY[scalar_symbol], (left, right), {}))
                    elif symbol in _BINARY:
                        name, operands = _BINARY[symbol], (left, right)
                        if (symbol == '**' and type(right) is int
                                and right == 2
                                and isinstance(left, Value)
                                and left.kind == 'array'):
                            stack.append(self.operation(
                                _LITERAL_SQUARE, (left,), {}))
                        else:
                            stack.append(self.operation(_BY_NAME[name],
                                                        operands, {}))
                    else:
                        self.fail(f'Unsupported operator {symbol!r}')
                elif name == 'BINARY_SUBSCR':
                    right, left = stack.pop(), stack.pop()
                    if isinstance(left, Metadata) and type(right) is int:
                        stack.append(Metadata(f'{left.source}[{right}]',
                                              left.sample[right]))
                    else:
                        stack.append(self.operation(_GETITEM,
                                                    (left, right), {}))
                elif name == 'BUILD_SLICE':
                    items = stack[-ins.arg:]
                    del stack[-ins.arg:]
                    stack.append(slice(*items))
                elif name == 'BINARY_SLICE':
                    stop, start, value = stack.pop(), stack.pop(), stack.pop()
                    stack.append(self.operation(
                        _GETITEM, (value, slice(start, stop)), {}))
                elif name == 'STORE_SUBSCR':
                    subscript, array, value = (stack.pop(), stack.pop(),
                                               stack.pop())
                    self.operation(_SETITEM, (array, subscript, value), {})
                elif name == 'STORE_SLICE':
                    stop, start = stack.pop(), stack.pop()
                    array, value = stack.pop(), stack.pop()
                    self.operation(_SETITEM,
                                   (array, slice(start, stop), value), {})
                elif name == 'GET_ITER':
                    value = stack.pop()
                    if isinstance(value, RuntimeRange):
                        stack.append(value)
                    elif type(value) is range:
                        stack.append(iter(value))
                    else:
                        self.fail('Element iteration requires '
                                  'the CUDA frontend')
                elif name == 'FOR_ITER':
                    iterator = stack[-1]
                    if isinstance(iterator, RuntimeRange):
                        end = entry.offsets[ins.argval]
                        backedge = entry.instructions[end - 1]
                        if (len(stack) != 1 or runtime_loop is not None
                                or backedge.argval != ins.offset
                                or not backedge.opname.startswith(
                                    'JUMP_BACKWARD')
                                or any(op.opcode in dis.hasjump
                                       or op.opname.startswith('RETURN')
                                       for op in entry.instructions[
                                           index:end - 1])):
                            self.fail('Runtime ranges require a straight-line '
                                      'loop body')
                        before = local.copy()
                        state = self.loop_inputs(before)
                        runtime_loop = (iterator.stop, before, state,
                                        len(self.nodes), len(self.guards))
                        local.update(state)
                        source = f'a{len(state)}'
                        stack.append(Value(source, 'scalar', 0, source))
                        continue
                    self.loop_targets.add(ins.offset)
                    value = next(iterator, None)
                    if value is None:
                        index = entry.offsets[ins.argval]
                    else:
                        self.unrolled += 1
                        if self.unrolled > 32:
                            self.fail('Host range expansion is limited '
                                      'to 32 iterations')
                        stack.append(value)
                elif name == 'END_FOR':
                    pass
                elif name == 'POP_ITER':
                    stack.pop()
                elif name == 'COMPARE_OP':
                    right, left = stack.pop(), stack.pop()
                    symbol = ins.argrepr.replace('bool(', '').rstrip(')')
                    if (isinstance(left, Metadata)
                            or isinstance(right, Metadata)):
                        lsrc, lval = self.host(left)
                        rsrc, rval = self.host(right)
                        sample = _HOST_COMPARE[symbol](lval, rval)
                        stack.append(Metadata(f'({lsrc} {symbol} {rsrc})',
                                              sample))
                    elif (symbol in _HOST_SCALAR_COMPARE
                          and _is_python_scalar(left)
                          and _is_python_scalar(right)):
                        stack.append(self.operation(
                            _HOST_SCALAR_COMPARE[symbol], (left, right), {}))
                    elif symbol in _COMPARE:
                        stack.append(self.operation(_BY_NAME[_COMPARE[symbol]],
                                                    (left, right), {}))
                    else:
                        self.fail(f'Unsupported comparison {symbol!r}')
                elif name == 'CONTAINS_OP':
                    right, left = stack.pop(), stack.pop()
                    lsrc, lval = self.host(left)
                    rsrc, rval = self.host(right)
                    if (type(lval) not in (bool, int, str, type(None))
                            or type(rval) not in (str, tuple, frozenset)
                            or type(rval) is not str and any(
                                type(item) not in (bool, int, str, type(None))
                                for item in rval)):
                        self.fail('Host membership requires primitive values '
                                  'and immutable literal containers')
                    symbol = 'not in' if ins.arg else 'in'
                    sample = operator.contains(rval, lval)
                    stack.append(Metadata(f'({lsrc} {symbol} {rsrc})',
                                          not sample if ins.arg else sample))
                elif name == 'IS_OP':
                    right, left = stack.pop(), stack.pop()
                    if left is not None and right is not None:
                        self.fail('Identity tests require None')
                    stack.append((left is right) != bool(ins.arg))
                elif name in _UNARY:
                    value = stack.pop()
                    if name == 'UNARY_NOT' and (
                            isinstance(value, Metadata) or
                            isinstance(value, Value) and value.kind == 'bool'
                            or type(value) is bool):
                        source, sample = self.host(value)
                        stack.append(Metadata(f'not ({source})', not sample))
                    elif name in _HOST_UNARY and _is_python_scalar(value):
                        stack.append(self.operation(
                            _HOST_UNARY[name], (value,), {}))
                    else:
                        if name == 'UNARY_NOT':
                            if (isinstance(value, Value)
                                    and value.kind == 'array'):
                                self.fail('Python not requires a host '
                                          'predicate; array truth is not '
                                          'elementwise', _DevicePredicate)
                            self.fail('Python not requires a host predicate; '
                                      'array truth is not elementwise')
                        stack.append(self.operation(_BY_NAME[_UNARY[name]],
                                                    (value,), {}))
                elif name == 'TO_BOOL':
                    # Branch handling validates provenance without evaluating
                    # array truth or a user-defined __bool__.
                    pass
                elif name.startswith('POP_JUMP') and name.endswith(
                        ('IF_NONE', 'IF_NOT_NONE')):
                    value = stack.pop()
                    if (value is not None and isinstance(value, Value)
                            and value.source is None):
                        self.fail('Identity tests require an input or literal')
                    if (value is None) == name.endswith('IF_NONE'):
                        if ins.argval <= ins.offset:
                            self.fail('Loops are not supported yet')
                        index = entry.offsets[ins.argval]
                elif name.startswith('POP_JUMP') and (
                        'IF_FALSE' in name or 'IF_TRUE' in name):
                    source, sample = self.host(stack.pop())
                    outcome = bool(sample)
                    self.guards.append((source, outcome))
                    take = outcome if 'IF_TRUE' in name else not outcome
                    if take:
                        if ins.argval <= ins.offset:
                            self.fail('Loops are not supported yet')
                        index = entry.offsets[ins.argval]
                elif name in ('JUMP_FORWARD', 'JUMP_ABSOLUTE', 'JUMP_BACKWARD',
                              'JUMP_BACKWARD_NO_INTERRUPT'):
                    if runtime_loop is not None:
                        self.finish_loop(local, *runtime_loop)
                        runtime_loop = None
                        continue
                    if (ins.argval <= ins.offset
                            and ins.argval not in self.loop_targets):
                        self.fail('Loops are not supported yet')
                    index = entry.offsets[ins.argval]
                elif name == 'BUILD_TUPLE':
                    count = ins.arg
                    value = tuple(stack[-count:]) if count else ()
                    if count:
                        del stack[-count:]
                    stack.append(value)
                elif name == 'UNPACK_SEQUENCE':
                    value = stack.pop()
                    if type(value) is not tuple or len(value) != ins.arg:
                        self.fail('Only fixed tuples can be unpacked')
                    stack.extend(reversed(value))
                elif name == 'COPY':
                    stack.append(stack[-ins.arg])
                elif name == 'SWAP':
                    stack[-1], stack[-ins.arg] = stack[-ins.arg], stack[-1]
                elif name == 'POP_TOP':
                    stack.pop()
                elif name == 'RETURN_VALUE':
                    return stack.pop()
                elif name == 'RETURN_CONST':
                    return ins.argval
                else:
                    self.fail(f'Unsupported instruction {name}')
            self.fail('Function has no return')
        finally:
            self.active.remove(id(function))
            self.location = previous
            self.loop_targets = previous_targets


@dataclass
class Region:
    """Compiler-owned code passed to the tracing backend."""

    source: str
    fusion: object
    operations: tuple
    backend: str


@dataclass
class Plan:
    execute: object
    accepts: object
    regions: list
    source: str
    report: dict


class Emitter:
    def __init__(self, builder, nargs, result, name):
        self.builder, self.nargs, self.result = builder, nargs, result
        self.name = name
        self.bindings = {'_bool': bool, '_dtype': np.dtype}
        self.regions = []

    def bind(self, value):
        name = f'_b{len(self.bindings)}'
        self.bindings[name] = value
        return name

    def render(self, value, names=None):
        if isinstance(value, Value):
            if names is not None:
                return names[value]
            if value.source is not None:
                return value.source
            return value.name
        if isinstance(value, Metadata):
            return value.source
        if type(value) is tuple:
            if not value:
                return '()'
            return '(' + ', '.join(self.render(v, names) for v in value) + ',)'
        if type(value) is slice:
            return f'{self.bind(slice)}(' + ', '.join(
                self.render(v, names)
                for v in (value.start, value.stop, value.step)
            ) + ')'
        if value is Ellipsis or type(value) in (
                type(None), bool, int, float, complex, str):
            return self.bind(value)
        if type(value) in _SCALAR_TYPES or any(value is t for t in (
                np.float16, np.float32, np.float64, np.int32, np.int64,
                np.uint8, np.complex64, np.complex128)):
            return self.bind(value)
        raise Unsupported(f'Unsupported constant: {type(value).__name__}')

    def build(self):
        args = ', '.join(f'a{i}' for i in range(self.nargs))
        lines = [f'def execute({args}):']
        nodes = self.builder.nodes

        def is_region_node(node):
            if node.operation.kind == 'reduction':
                return (node.keywords.get('dtype') is None
                        and not node.keywords.get('keepdims', False))
            return node.operation.kind == 'map'

        # Give each reduction its own region when there are multiple
        # reductions, so they can be scheduled independently.
        staged_reductions = sum(n.operation.kind == 'reduction'
                                for n in nodes) > 1
        start = 0
        while start < len(nodes):
            node = nodes[start]
            if not is_region_node(node):
                expr = node.operation.emit(node.arguments, node.keywords,
                                           self.render, self.bind)
                lines.append(f'    {node.output.name} = {expr}')
                start += 1
                continue
            end = start
            map_rank = None
            while end < len(nodes) and is_region_node(nodes[end]):
                rank = None
                if nodes[end].operation.kind == 'map':
                    try:
                        rank = self.builder.sample(nodes[end].output).ndim
                    except (TypeError, AttributeError, ValueError):
                        pass
                    # Compute broadcast arrays (for example, column means)
                    # once before their higher-rank consumers. Scalar-only
                    # expressions retain their existing compiler selection.
                    if (map_rank is not None and rank is not None
                            and 0 < map_rank < rank):
                        break
                map_rank = rank
                end += 1
                if (staged_reductions and
                        nodes[end - 1].operation.kind == 'reduction'):
                    break
            segment = nodes[start:end]
            produced = {n.output for n in segment}
            external = []
            for n in segment:
                for value in _walk_values((n.arguments,
                                           tuple(n.keywords.values()))):
                    if value not in produced and value not in external:
                        external.append(value)
            needed = set(_walk_values(self.result))
            for n in nodes[end:]:
                needed.update(_walk_values((n.arguments,
                                            tuple(n.keywords.values()))))
            outputs = [n.output for n in segment if n.output in needed]
            if not outputs:
                raise Unsupported('Discarded arithmetic regions '
                                  'are unsupported')
            names = {v: f'p{i}' for i, v in enumerate(external)}
            body = [f'def region({", ".join(names.values())}):']
            for n in segment:
                expr = n.operation.emit(n.arguments, n.keywords,
                                        lambda v: self.render(v, names),
                                        self.bind)
                names[n.output] = n.output.name
                body.append(f'    {n.output.name} = {expr}')
            body.append('    return ' + self.render(
                outputs[0] if len(outputs) == 1 else tuple(outputs), names))
            source = '\n'.join(body) + '\n'
            function = _compile_source(source, self.bindings, 'region')
            name = (f'{self.name}_{len(self.regions)}' if self.regions
                    else self.name)
            fused = new_fusion.Fusion(function, name)
            backend = 'new_fusion'
            if self.builder.backend == 'core_ir':
                from cupy._core._fusion_core_ir import prepare_region

                core = prepare_region(name, segment, external, outputs, fused)
                if core is not None:
                    fused, backend = core, 'core_ir'
            operations = tuple(n.operation.name for n in segment)
            self.regions.append(Region(source, fused, operations, backend))
            target = ', '.join(v.name for v in outputs)
            params = ', '.join(self.render(v) for v in external)
            lines.append(f'    {target} = {self.bind(fused)}({params})')
            start = end
        lines.append(f'    return {self.render(self.result)}')
        source = '\n'.join(lines) + '\n'
        execute = _compile_source(source, self.bindings, 'execute')
        tests = [f'(_bool({src}) == {outcome!r})'
                 for src, outcome in self.builder.guards]
        guard = f'def accepts({args}):\n    return ' + (
            ' and '.join(tests) if tests else 'True') + '\n'
        accepts = _compile_source(guard, self.bindings, 'accepts')
        report = {
            'status': 'analysed', 'callees': self.builder.callees,
            'guards': [{'expression': s, 'outcome': v}
                       for s, v in self.builder.guards],
            'allocations': [n.location | {'operation': n.operation.name}
                            for n in nodes
                            if n.operation.kind == 'allocation'],
            'host_operations': [n.operation.name for n in nodes
                                if n.operation.kind == 'host'],
            'regions': [{'operations': list(r.operations), 'source': r.source,
                         'backend': r.backend}
                        for r in self.regions],
            'kernel_launches': None,
            'kernel_launch_note': 'Not instrumented; regions are not launches',
            'scalar_contract': {'int': 'int64', 'float': 'float64',
                                'complex': 'complex128', 'bool': 'bool',
                                'numpy_warnings': False},
        }
        boundaries = [dict(operation=n.operation.name,
                           plan=getattr(n.operation, 'plan', None).report
                           if hasattr(n.operation, 'plan') else None)
                      for n in nodes if n.operation.kind == 'library']
        if boundaries:
            report['boundaries'] = boundaries
        if self.builder.unrolled:
            report['expanded_iterations'] = self.builder.unrolled
        return Plan(execute, accepts, self.regions, source, report)


class FusedFunction:
    """Compile a Python function on demand and cache guarded plans."""

    def __init__(self, function, kernel_name=None, *, allow_eager=False,
                 backend='new_fusion'):
        if type(function) is not types.FunctionType:
            raise Unsupported('Decorate a Python function definition')
        self.func = function
        functools.update_wrapper(self, function, updated=())
        self._device_kernel_name = kernel_name
        if kernel_name is None:
            kernel_name = function.__name__
            if not kernel_name.isascii() or not kernel_name.isidentifier():
                kernel_name = 'cupy_fused'
        elif (not isinstance(kernel_name, str) or not kernel_name.isascii()
              or not kernel_name.isidentifier()):
            raise ValueError(f'Invalid kernel name: {kernel_name!r}')
        self._kernel_name = kernel_name
        if backend not in ('new_fusion', 'core_ir'):
            raise ValueError(f'Unknown fusion backend: {backend!r}')
        self._backend = backend
        self._allow_eager = allow_eager
        self._set_signature()
        self._analyzer = Analyzer()
        self._plans = {}
        self._cache_lock = threading.Lock()
        self.diagnostics = None

    def _set_signature(self):
        self._signature = inspect.signature(self.func)
        self._positional = tuple(self._signature.parameters)
        self._fast_bind = all(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in self._signature.parameters.values())

    def __get__(self, instance, owner=None):
        return self if instance is None else types.MethodType(self, instance)

    def clear_cache(self):
        """Clear this wrapper's plans and transitive callee analyses."""
        with self._cache_lock:
            self._analyzer = Analyzer()
            self._plans.clear()
            self._set_signature()
            self.diagnostics = None

    def _arguments(self, args, kwargs):
        if (self._fast_bind and not kwargs
                and len(args) == len(self._positional)):
            return args
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
               for p in self._signature.parameters.values()):
            raise Unsupported('Variadic root signatures are unsupported')
        return tuple(bound.arguments[key] for key in self._positional)

    def _key(self, args):
        key = []
        for index, arg in enumerate(args):
            typ = type(arg)
            if typ is cp.ndarray:
                key.append((arg.dtype, arg.ndim))
            elif typ in _PYTHON_SCALARS:
                if typ is int:
                    np.int64(arg)
                key.append((typ, bool(arg) if typ is bool else None))
            elif arg is None:
                key.append(None)
            elif typ in _SCALAR_TYPES:
                key.append((arg.dtype, bool(arg) if typ is np.bool_ else None))
            elif index == 0 and self._positional[0] in ('self', 'cls'):
                key.append(('receiver', typ))
            else:
                raise Unsupported(f'Unsupported input type: {typ.__name__}')
        return tuple(key)

    def _select(self, args):
        try:
            key = self._key(args)
        except Exception as exc:
            self.diagnostics = {'status': 'rejected',
                                'error': f'{type(exc).__name__}: {exc}'}
            raise
        for plan in self._plans.get(key, ()):
            if plan.accepts(*args):
                return plan, True
        with self._cache_lock:
            for plan in self._plans.get(key, ()):
                if plan.accepts(*args):
                    return plan, True
            return self._compile(args, key), False

    def _compile(self, args, key):
        before = time.perf_counter()

        def analyse(builder):
            positional, keywords = [], {}
            for i, (parameter, arg) in enumerate(zip(
                    self._signature.parameters.values(), args)):
                value = builder.input(
                    f'a{i}', arg, receiver=i == 0
                    and parameter.name in ('self', 'cls'))
                if parameter.kind == parameter.KEYWORD_ONLY:
                    keywords[parameter.name] = value
                else:
                    positional.append(value)
            result = builder.run(self.func, positional, keywords)
            emitter = Emitter(builder, len(args), result, self._kernel_name)
            return emitter.build()

        try:
            try:
                builder = Builder(self._analyzer, loop_name=self._kernel_name,
                                  backend=self._backend)
                try:
                    plan = analyse(builder)
                except Unsupported:
                    if not builder.runtime_range_seen:
                        raise
                    plan = analyse(Builder(self._analyzer,
                                           backend=self._backend))
            except Unsupported as original:
                # Iterative functions need device control flow, which cannot
                # be represented by a straight-line tracing backend.
                from cupy._core._fusion_bytecode_kernel import compile_kernel
                try:
                    plan = compile_kernel(
                        self.func, args, self._analyzer,
                        self._device_kernel_name or 'iterative')
                except Unsupported as kernel_error:
                    raise type(original)(
                        f'{original}\nSingle-kernel lowering: '
                        f'{kernel_error}') from None
        except Exception as exc:
            self.diagnostics = {
                'status': 'rejected',
                'error': f'{type(exc).__name__}: {exc}',
                'analysis_seconds': time.perf_counter() - before}
            raise
        plan.report['analysis_seconds'] = time.perf_counter() - before
        plan.report['analysed_functions'] = len(self._analyzer.functions)
        plan.report['analysis_cache_hits'] = self._analyzer.hits
        self._plans.setdefault(key, []).append(plan)
        return plan

    def explain(self, *args, **kwargs):
        """Analyse without user execution, allocation or CUDA compilation."""
        args = self._arguments(args, kwargs)
        plan, hit = self._select(args)
        self.diagnostics = dict(plan.report, cache_hit=hit)
        return self.diagnostics

    def __call__(self, *args, **kwargs):
        if self._allow_eager and not any(isinstance(arg, cp.ndarray)
                                         for arg in (*args, *kwargs.values())):
            return self.func(*args, **kwargs)
        try:
            arguments = self._arguments(args, kwargs)
            plan, hit = self._select(arguments)
        except Unsupported as exc:
            if not self._allow_eager or isinstance(exc, _DevicePredicate):
                raise
            self.diagnostics = {'status': 'eager', 'reason': str(exc)}
            return self.func(*args, **kwargs)
        # Execution errors propagate. Never retry the original function.
        report = dict(plan.report, cache_hit=hit, status='executing')
        try:
            result = plan.execute(*arguments)
        except Exception as exc:
            self.diagnostics = dict(
                report, status='execution_failed',
                error=f'{type(exc).__name__}: {exc}')
            raise
        report['status'] = 'executed'
        self.diagnostics = report
        return result


def fuse(function=None, *, kernel_name=None, backend='new_fusion'):
    """Fuse supported CuPy operations in a Python function.

    Use as ``@cupy.fuse`` or ``@cupy.fuse(kernel_name='name')``.
    Compiled plans are cached on the decorated function. Reuse that
    function across calls to reuse its plans.

    Calls with no CuPy arrays use ordinary Python execution. If bytecode
    analysis cannot compile a function, it can execute eagerly before any
    compiled work has run. Unsupported device predicates raise an error.

    Args:
        function (callable): Python function to decorate.
        kernel_name (str): Name of the first generated kernel.
        backend (str): Use ``'core_ir'`` to try the experimental Core IR
            compiler for read-only array regions.
    """
    if function is None:
        return functools.partial(
            fuse, kernel_name=kernel_name, backend=backend)
    return FusedFunction(function, kernel_name, allow_eager=True,
                         backend=backend)
