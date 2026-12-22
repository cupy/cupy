"""Lower numerical regions from the bytecode frontend to Core IR."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import numpy as np

import cupy as cp
from cupy._core._fusion_bytecode import (
    Value, _LITERAL_SQUARE, _is_python_scalar,
)
from cupy._core._fusion_compiler.backends.cupy import CuPyBackend
from cupy._core._fusion_compiler.diagnostics import GraphBreakError
from cupy._core._fusion_compiler.ir import GraphBuilder
from cupy._core._fusion_compiler.ir.callables import lookup_callable
from cupy._core._fusion_compiler.ir.region import PreparedRegion
from cupy._core._fusion_compiler.ir.resolution import build_prepared
from cupy._core._fusion_compiler.registry import prepare_graph


_MISS = object()


@dataclass(frozen=True)
class _Operand:
    index: int


def prepare_region(name, nodes, inputs, outputs, fallback):
    """Bind resolver identities without retaining the analysis samples."""
    if not inputs or any(value.kind != 'array' for value in inputs):
        return None

    positions = {value: _Operand(i) for i, value in enumerate(inputs)}
    calls = []
    for node in nodes:
        # Scalar-only calls can have different materialization semantics.
        # Require an array on every call, including maps with literal inputs.
        if not any(isinstance(arg, Value) for arg in node.arguments):
            return None
        if any(not isinstance(arg, Value) and not (
                _is_python_scalar(arg) or isinstance(arg, np.generic))
                for arg in node.arguments):
            return None
        resolver = lookup_callable(node.operation.implementation)
        if resolver is None:
            return None
        operands = tuple(positions[arg] if isinstance(arg, Value) else arg
                         for arg in node.arguments)
        calls.append((resolver, operands, dict(node.keywords),
                      node.operation is _LITERAL_SQUARE))
        positions[node.output] = _Operand(len(inputs) + len(calls) - 1)
    return _Region(name, calls, tuple(positions[v].index for v in outputs),
                   fallback)


class _BuildContext:
    """The read-only subset of the resolver and IR builder interface."""

    def __init__(self, name):
        self.region = PreparedRegion()
        self.builder = GraphBuilder(name)

    def operand(self, array):
        return self.builder.add_input(array)

    def constant(self, value):
        return self.builder.add_tensor_constant(value)

    def bind(self, pending, value):
        # Subsequent calls and live-outs read the SSA value by call position.
        pass


class _Region:
    def __init__(self, name, calls, outputs, fallback):
        self.name = name
        self.calls = calls
        self.outputs = outputs
        self.fallback = fallback
        self.backend = CuPyBackend()
        self._plans = {}
        self._lock = Lock()

    def _compile(self, args, positions):
        context = _BuildContext(self.name)
        values = list(args)
        for resolver, operands, keywords, literal_square in self.calls:
            arguments = tuple(values[arg.index] if isinstance(arg, _Operand)
                              else arg for arg in operands)
            if literal_square and arguments[0].dtype.kind == 'b':
                add = lookup_callable(cp.add)
                arguments = (add(context, arguments[0], np.int64(0)),)
            values.append(resolver(context, *arguments, **keywords))

        region = context.region
        region.produced = [None] * len(region)
        for position in range(len(region)):
            build_prepared(context, region, position)
        outputs = tuple(region.produced[values[index].position]
                        for index in self.outputs)
        runtime_inputs = context.builder.runtime_inputs
        graph = context.builder.finish(outputs)
        prepared = prepare_graph(graph, runtime_inputs)
        if prepared.storage_checks:
            raise GraphBreakError('read-only region requires alias checks')
        executable = prepared.compile(self.backend, runtime_inputs)
        return executable, tuple(positions[id(array)]
                                 for array in runtime_inputs)

    def __call__(self, *args):
        if not all(type(arg) is cp.ndarray for arg in args):
            return self.fallback(*args)
        # GraphBuilder interns identical input objects. Include their identity
        # pattern in the signature without keeping the objects in the cache.
        positions = {}
        key = tuple((arg.dtype, arg.shape, positions.setdefault(id(arg), i))
                    for i, arg in enumerate(args))
        plan = self._plans.get(key, _MISS)
        if plan is _MISS:
            with self._lock:
                if key not in self._plans:
                    try:
                        plan = self._compile(args, positions)
                    except GraphBreakError:
                        plan = None
                    if len(self._plans) >= self.backend.cache_size:
                        self._plans.pop(next(iter(self._plans)))
                    self._plans[key] = plan
                else:
                    plan = self._plans[key]
        if plan is None:
            return self.fallback(*args)
        executable, permutation = plan
        results = executable(tuple(args[i] for i in permutation))
        return results[0] if len(self.outputs) == 1 else results
