"""Capture construction and runtime metadata for Core IR graphs."""

from __future__ import annotations


from copy import copy
from typing import Any
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

from .core import Graph
from .operands import is_host_scalar
from .operations import make_instruction
from .ssa import Instruction, Op, Region, SourceLocation, Value
from .types import (
    InputScalarExpr,
    HostScalarType,
    ScalarExpr,
    ScalarType,
    TensorType,
    ValueType,
)
from .types import InputBindingExpr, ConstScalarExpr
from itertools import islice, count


class _OperationScope:
    """An append-only delta over a suspended scope, without copying its IR."""

    def __init__(self, parent):
        self.parent, self.length, self.additions = parent, len(parent), []

    def __len__(self):
        return self.length + len(self.additions)

    def __iter__(self):
        yield from islice(self.parent, self.length)
        yield from self.additions

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self)[index]
        if index < 0:
            index += len(self)
        return (self.parent[index] if index < self.length else
                self.additions[index - self.length])

    def append(self, operation):
        self.additions.append(operation)

    def extend(self, operations):
        self.additions.extend(operations)

    def commit(self):
        parent = self.parent
        if isinstance(parent, _OperationScope):
            if self.length < parent.length:
                parent.length, parent.additions = self.length, []
            else:
                del parent.additions[self.length - parent.length:]
        else:
            del parent[self.length:]
        parent.extend(self.additions)
        self.parent, self.length, self.additions = parent, len(parent), []
        return parent


class GraphBuilder:
    """Capture builder for the versioned Core dialect."""

    def __init__(self, name: str = "captured") -> None:
        self.name = name
        self.namespace = object()
        # All tentative scopes allocate in one namespace. Refusal leaves holes.

        self._ids = count()
        self._inputs: list[Value] = []
        self._input_objects: list[Any] = []
        self._input_by_identity: dict[int, Value] = {}
        self._operations: list[Instruction] | _OperationScope = []
        self._owned_operations: list[Instruction] = []
        self._scope_stack: list[list[Instruction] | _OperationScope] = [
            self._operations]
        self.runtime_bindings: dict[str, Any] = {}

    @property
    def runtime_inputs(self) -> tuple[Any, ...]:
        return tuple(self._input_objects)

    @property
    def current_operations(self) -> tuple[Instruction, ...]:
        return tuple(self._scope_stack[-1])

    @property
    def operations(self) -> tuple[Instruction, ...]:
        """The enclosing graph, excluding unfinished structured regions."""
        return tuple(self._operations)

    def fork(self) -> GraphBuilder:
        """Keep existing values; isolate additions until the fork is adopted.

        The parent is suspended while capturing the child, so new IDs and
        input positions can continue directly from the shared prefix.
        Subclasses with additional mutable state must extend this method.
        """
        return self.checkpoint()

    def checkpoint(self) -> GraphBuilder:
        """Snapshot tables and a detached delta, without copying prefix IR."""
        child = copy(self)
        child._parent_mark = len(self._owned_operations)
        child._owned_operations = []
        child._inputs = self._inputs.copy()
        child._input_objects = self._input_objects.copy()
        child._input_by_identity = self._input_by_identity.copy()
        child._scope_stack = [_OperationScope(scope)
                              for scope in self._scope_stack]
        child._operations = child._scope_stack[0]
        child.runtime_bindings = self.runtime_bindings.copy()
        return child

    def adopt(self, child: GraphBuilder) -> None:
        """Adopt a chosen snapshot without changing the builder's identity."""
        if self.namespace is not child.namespace:
            raise ValueError('cannot adopt an unrelated graph builder')
        self._detach(self._owned_operations[child._parent_mark:])
        del self._owned_operations[child._parent_mark:]
        self._owned_operations.extend(child._owned_operations)
        child._owned_operations = []
        self._inputs = child._inputs
        self._input_objects = child._input_objects
        self._input_by_identity = child._input_by_identity
        self._scope_stack = [
            scope.commit() if isinstance(scope, _OperationScope) else scope
            for scope in child._scope_stack]
        self._operations = self._scope_stack[0]
        self.runtime_bindings = child.runtime_bindings

    @staticmethod
    def _detach(operations):
        """Remove abandoned uses explicitly; DCE cannot roll back a write."""
        seen = set()

        def detach(operation):
            if id(operation) in seen:
                return
            seen.add(id(operation))
            for region in operation.regions:
                for nested in region.operations:
                    detach(nested)
            for value in operation.inputs:
                value._uses[:] = [use for use in value._uses
                                  if use.user is not operation]

        for operation in operations:
            detach(operation)

    def discard(self):
        self._detach(self._owned_operations)
        self._owned_operations = []

    def begin_operation_scope(
        self, operations: list[Instruction] | None = None
    ) -> None:
        """Begin a detached structured-region body."""
        self._scope_stack.append([] if operations is None else operations)

    def end_operation_scope(self) -> list[Instruction] | _OperationScope:
        if len(self._scope_stack) == 1:
            raise RuntimeError("cannot end the graph's root operation scope")
        return self._scope_stack.pop()

    def add_input(
        self, runtime_value: Any, *, deduplicate: bool = True
    ) -> Value:
        identity = id(runtime_value)
        existing = self._input_by_identity.get(identity)
        if deduplicate and existing is not None:
            existing_index = self._inputs.index(existing)
            if self._input_objects[existing_index] is runtime_value:
                return existing
        value_type: ValueType
        if isinstance(runtime_value, np.generic):
            value_type = ScalarType.from_dtype(runtime_value.dtype)
        elif hasattr(runtime_value, "shape") and hasattr(
            runtime_value, "dtype"
        ):
            value_type = TensorType(runtime_value.dtype, runtime_value.shape)
        else:
            value_type = ScalarType.from_dtype(np.asarray(runtime_value).dtype)
        value = self.new_value(value_type)
        self._inputs.append(value)
        self._input_objects.append(runtime_value)
        self._input_by_identity[identity] = value
        return value

    @property
    def input_values(self):
        return tuple(self._inputs)

    def add_host_input(self, value):
        result = self.new_value(HostScalarType(type(value)))
        self._inputs.append(result)
        self._input_objects.append(value)
        return result

    def add_constant(self, value: Any, dtype: Any = None) -> Value:
        if dtype is None:
            array = np.asarray(value)
            value, dtype = array.item(), array.dtype
        return self.emit(
            "core.constant",
            (),
            (ScalarType.from_dtype(dtype),),
            {"value": value, "dtype": dtype},
        )[0]

    def add_tensor_constant(self, value: Any) -> Value:
        if is_host_scalar(value):
            # A host number arrives as the object that already says what
            # it is, and what it is is the whole of a scalar constant.
            return self.add_constant(value.value, value.dtype)
        array = np.asarray(value)
        if array.ndim == 0:
            return self.add_constant(array.item())
        value_type = TensorType(array.dtype, array.shape)
        return self.emit(
            "core.tensor_constant",
            (),
            (value_type,),
            {
                "dtype": array.dtype,
                "shape": tuple(int(dimension) for dimension in array.shape),
                "values": tuple(array.reshape(-1).tolist()),
            },
        )[0]

    def scalar_expr(self, value: Value) -> ScalarExpr:
        if not isinstance(value.type, (ScalarType, HostScalarType)):
            raise TypeError("shape expressions require scalar values")
        for index, graph_input in enumerate(self._inputs):
            if graph_input.id == value.id:
                return (InputBindingExpr(index)
                        if isinstance(value.type, HostScalarType)
                        else InputScalarExpr(index))
        if isinstance(value.owner, Instruction) and value.owner.opcode in {
                'host.constant', 'core.constant'}:
            return ConstScalarExpr(value.owner.attrs['value'])
        raise NotImplementedError(
            'computed dimensions require completed scalar inputs')

    def emit(
        self,
        opcode: str | Op,
        inputs: Iterable[Value],
        output_types: Sequence[ValueType],
        attrs: Mapping[str, Any] | None = None,
        source: SourceLocation | None = None,
        *,
        annotations: Mapping[str, Any] | None = None,
        arguments: Any = (),
    ) -> tuple[Value, ...]:
        budget = getattr(self, 'speculation_budget', None)
        if budget is not None:
            budget.operation()
        outputs = tuple(
            self.new_value(value_type) for value_type in output_types
        )
        self._scope_stack[-1].append(
            make_instruction(opcode, tuple(inputs), outputs, attrs, source,
                             annotations=annotations, arguments=arguments)
        )
        self._owned_operations.append(self._scope_stack[-1][-1])
        return outputs

    def build_region(
        self,
        argument_types: Sequence[ValueType],
        build: Callable[[tuple[Value, ...]], Iterable[Value]],
    ) -> Region:
        arguments = tuple(
            self.new_region_argument(item) for item in argument_types
        )
        self.begin_operation_scope()
        try:
            outputs = tuple(build(arguments))
        finally:
            operations = self.end_operation_scope()
        return Region(arguments, tuple(operations), outputs)

    def append(self, operation):
        """Attach an instruction with already allocated result bindings."""
        budget = getattr(self, 'speculation_budget', None)
        if budget is not None:
            try:
                budget.operation()
            except BaseException:
                self._detach((operation,))
                raise
        self._scope_stack[-1].append(operation)
        self._owned_operations.append(operation)

    def emit_regions(
        self,
        opcode: str | Op,
        inputs: Iterable[Value],
        output_types: Sequence[ValueType],
        regions: Sequence[Region],
        attrs: Mapping[str, Any] | None = None,
        source: SourceLocation | None = None,
        *,
        annotations: Mapping[str, Any] | None = None,
        arguments: Any = (),
    ) -> tuple[Value, ...]:
        budget = getattr(self, 'speculation_budget', None)
        if budget is not None:
            budget.operation()
        outputs = tuple(
            self.new_value(value_type) for value_type in output_types
        )
        self._scope_stack[-1].append(
            make_instruction(
                opcode, tuple(inputs), outputs, attrs, source, tuple(regions),
                annotations=annotations,
                arguments=arguments,
            )
        )
        self._owned_operations.append(self._scope_stack[-1][-1])
        return outputs

    def finish(self, outputs: Sequence[Value]) -> Graph:
        graph = Graph(
            self.name,
            tuple(self._inputs),
            tuple(self._operations),
            tuple(outputs),
            runtime_bindings=self.runtime_bindings,
        )
        graph.validate()
        return graph

    def new_value(self, value_type: ValueType) -> Value:
        return Value(next(self._ids), value_type)

    def new_region_argument(self, value_type: ValueType) -> Value:
        return self.new_value(value_type)
