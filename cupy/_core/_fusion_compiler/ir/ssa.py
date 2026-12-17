"""SSA ownership and mutation primitives for structured regions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any, ClassVar, TYPE_CHECKING
from collections.abc import Iterable, Mapping

from .traits import OpTrait
from .types import (
    IRType, SCALAR_ATTRIBUTE_TYPES, _Operand, attribute_key, freeze_attr,
)
from .types import resolve_shape_arguments


if TYPE_CHECKING:
    from .core import Graph


_CATEGORY_TRAITS = {
    'elementwise': OpTrait.ELEMENTWISE, 'reduction': OpTrait.REDUCTION,
    'scan': OpTrait.SCAN, 'ordering': OpTrait.ORDERING,
    'indexing': OpTrait.INDEXING, 'creation': OpTrait.CREATION,
    'view': OpTrait.VIEW, 'linalg': OpTrait.LINALG, 'fft': OpTrait.FFT,
    'control_flow': OpTrait.REGION_BRANCH,
}


def _immutable_attr(value: Any) -> Any:
    if type(value) in SCALAR_ATTRIBUTE_TYPES:
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({key: _immutable_attr(item)
                                 for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_immutable_attr(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_immutable_attr(item) for item in value)
    return value


@dataclass(frozen=True)
class SourceLocation:
    filename: str
    line: int | None
    bytecode_offset: int | None

    def canonical(self) -> None:
        # Diagnostics must not perturb specialization or kernel identity.
        return None


@dataclass(frozen=True)
class Use:
    user: Instruction
    index: int


class Value:
    """An SSA value, either an operation result or region argument."""

    __slots__ = ("_id", "_type", "owner", "_uses")

    def __init__(self, id: int, type: IRType) -> None:
        self._id = id
        self._type = type
        self.owner: Instruction | Region | None = None
        self._uses: list[Use] = []

    @property
    def id(self) -> int:
        return self._id

    @property
    def type(self) -> IRType:
        return self._type

    @property
    def uses(self) -> tuple[Use, ...]:
        return tuple(self._uses)

    def replace_all_uses_with(self, replacement: Value) -> None:
        if self.type.canonical() != replacement.type.canonical():
            raise TypeError(
                f"cannot replace %{self.id} with incompatible %{replacement.id}"  # noqa: E501 (verbatim generated source/message)
            )
        for use in tuple(self._uses):
            use.user.replace_operand(use.index, replacement)
        owner = self.owner
        graph = (
            owner.graph if isinstance(owner, (Instruction, Region)) else None
        )
        if graph is not None:
            changed = False

            def replace_region_outputs(region: Region) -> None:
                nonlocal changed
                for index, output in enumerate(region._outputs):
                    if output is self:
                        region._outputs[index] = replacement
                        changed = True
                for operation in region.operations:
                    for nested in operation.regions:
                        replace_region_outputs(nested)

            replace_region_outputs(graph.body)
            if changed:
                graph._touch()

    def canonical(self) -> Any:
        return (self.id, self.type.canonical())

    def __repr__(self) -> str:
        return f"%{self.id}"


class Op:
    """An immutable operation description, independent of SSA placement.

    Equality describes semantic configuration, never operands, result values,
    source locations, or ownership. Opaque attribute payloads compare by
    identity; serializable graph fingerprints remain a separate concern.
    """

    __slots__ = ("_opcode", "_attrs", "_key", "_hash")
    traits: ClassVar[frozenset[OpTrait]] = frozenset()
    operand_count: ClassVar[int | None] = None
    result_count: ClassVar[int | None] = None
    region_count: ClassVar[int | None] = None
    required_attributes: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, opcode: str, attrs: Mapping[str, Any] | None = None):
        attributes = MappingProxyType({
            key: _immutable_attr(value)
            for key, value in (attrs or {}).items()})
        key = type(self), opcode, attribute_key(attributes)
        object.__setattr__(self, "_opcode", opcode)
        object.__setattr__(self, "_attrs", attributes)
        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_hash", hash(key))

    def __setattr__(self, name, value):
        raise AttributeError("operation descriptions are immutable")

    def __delattr__(self, name):
        raise AttributeError("operation descriptions are immutable")

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, Op) and self._key == other._key

    @property
    def opcode(self):
        return self._opcode

    @property
    def attrs(self):
        return self._attrs

    def with_attributes(self, attrs):
        return type(self)(self.opcode, attrs)

    def verify(self, instruction):
        """Validate description-specific constraints after schema checks."""

    def verify_schema(self, instruction):
        """Apply class-owned schema constraints to an SSA occurrence."""
        if '.' not in self.opcode:
            raise ValueError(f'operation names must be namespaced: '
                             f'{self.opcode!r}')
        for count, values, name in (
                (self.operand_count, instruction.inputs, 'operand'),
                (self.result_count, instruction.outputs, 'result'),
                (self.region_count, instruction.regions, 'region')):
            if count is not None and len(values) != count:
                raise ValueError(f'{self.opcode} expects {count} {name}(s), '
                                 f'got {len(values)}')
        missing = self.required_attributes.difference(self.attrs)
        if missing:
            raise ValueError(f'{self.opcode} is missing attributes '
                             f'{sorted(missing)!r}')

    def verify_attributes(self):
        """Check the configuration representation, independently of SSA."""

    def has_trait(self, trait, instruction=None):
        return trait in self.traits

    def finalize(self, instruction, context):
        if type(self).call is Op.call:
            raise TypeError(f'no eager implementation for {self.opcode}')
        return partial(self.call, instruction)

    def call(self, instruction, arguments, context):
        raise NotImplementedError(f'no call implementation for {self.opcode}')

    def canonical(self):
        return self.opcode, freeze_attr(self.attrs)


class Instruction:
    """One SSA occurrence of an immutable operation description."""

    def __init__(
        self,
        op: Op,
        inputs: Iterable[Value],
        outputs: Iterable[Value],
        source: SourceLocation | None = None,
        regions: Iterable[Region] = (),
        *,
        annotations: Mapping[str, Any] | None = None,
        arguments: Any = (),
    ) -> None:
        if not isinstance(op, Op):
            raise TypeError("Instruction requires an unbound Op")
        self._op = op
        self._annotations = MappingProxyType({
            key: _immutable_attr(value)
            for key, value in (annotations or {}).items()})
        inputs, self._arguments = self.bind_arguments(inputs, arguments)
        self._inputs = list(inputs)
        self._outputs = list(outputs)
        self.source = source
        self._regions = list(regions)
        self.parent_region: Region | None = None
        for index, value in enumerate(self._inputs):
            value._uses.append(Use(self, index))
        for value in self._outputs:
            if value.owner is not None:
                raise ValueError(
                    f"SSA result %{value.id} already has an owner")
            value.owner = self
        for region in self._regions:
            region.parent_operation = self

    @staticmethod
    def map_arguments(value, transform):
        """Map a structured call without exposing its operand encoding."""
        value = transform(value)
        if isinstance(value, (tuple, list)):
            return tuple(Instruction.map_arguments(item, transform)
                         for item in value)
        if isinstance(value, Mapping):
            return MappingProxyType({
                key: Instruction.map_arguments(item, transform)
                for key, item in value.items()})
        if isinstance(value, slice):
            return slice(*(Instruction.map_arguments(item, transform)
                           for item in (value.start, value.stop, value.step)))
        return value

    @staticmethod
    def bind_arguments(inputs, arguments):
        """Own a call recipe and collect its SSA leaves as flat operands."""
        if type(arguments) is tuple and not arguments:
            # An empty recipe names no leaves, so walking it finds nothing to
            # encode and nothing to append to the operands.
            return tuple(inputs), arguments
        inputs = list(inputs)
        positions = {value: index for index, value in enumerate(inputs)}

        def bind(value):
            if not isinstance(value, Value):
                return value
            if value not in positions:
                positions[value] = len(inputs)
                inputs.append(value)
            return _Operand(positions[value])

        bound = Instruction.map_arguments(arguments, bind)
        return tuple(inputs), bound

    @property
    def arguments(self):
        """Immutable structured bindings into this Instruction's operands."""
        return self._arguments

    def resolve_arguments(self, operands):
        return resolve_shape_arguments(self.arguments, operands)

    def prepare_call(self, function):
        """Bind a callable to this Instruction's positional/keyword tree."""
        positional, keyword = self.arguments
        if (not keyword and len(positional) == len(self.inputs)
                and all(isinstance(value, _Operand) and value.index == index
                        for index, value in enumerate(positional))):
            return function

        def invoke(*operands):
            positional, keyword = self.resolve_arguments(operands)
            return function(*positional, **keyword)

        return invoke

    @property
    def op(self) -> Op:
        return self._op

    @op.setter
    def op(self, replacement: Op) -> None:
        if not isinstance(replacement, Op):
            raise TypeError("Instruction requires an unbound Op")
        if replacement is not self._op:
            self._op = replacement
            self._touch()

    @property
    def opcode(self) -> str:
        return self.op.opcode

    @property
    def name(self) -> str:
        return self.opcode

    @property
    def function_name(self) -> str:
        """The operation performed, as CuPy spells it.

        A consumer asking this does not care whether the operation keeps its
        name as a class constant or as configuration, and most of them are
        the only reason a name was ever readable through ``attrs``.
        """
        return self.op.function_name

    @property
    def inputs(self) -> tuple[Value, ...]:
        return tuple(self._inputs)

    @property
    def attrs(self) -> Mapping[str, Any]:
        return self.op.attrs

    @property
    def annotations(self) -> Mapping[str, Any]:
        """Per-instruction compiler data, separate from Op configuration."""
        return self._annotations

    @property
    def operands(self) -> tuple[Value, ...]:
        return self.inputs

    @property
    def external_inputs(self) -> tuple[Value, ...]:
        """Explicit operands plus free values captured by nested regions."""
        values = list(self.inputs)
        for region in self.regions:
            defined = {argument.id for argument in region.arguments}
            defined.update(
                output.id
                for operation in region.operations
                for output in operation.outputs
            )
            used = [
                value
                for operation in region.operations
                for value in operation.external_inputs
            ]
            used.extend(region.outputs)
            values.extend(value for value in used if value.id not in defined)
        return tuple(dict.fromkeys(values))

    @property
    def outputs(self) -> tuple[Value, ...]:
        return tuple(self._outputs)

    @property
    def results(self) -> tuple[Value, ...]:
        return self.outputs

    @property
    def regions(self) -> tuple[Region, ...]:
        return tuple(self._regions)

    @property
    def graph(self) -> Graph | None:
        region = self.parent_region
        return region.graph if region is not None else None

    def has_trait(self, trait: OpTrait) -> bool:
        return self.op.has_trait(trait, self)

    def is_effect_free(self) -> bool:
        return self.has_trait(OpTrait.PURE) and all(
            child.is_effect_free()
            for region in self.regions
            for child in region.operations
        )

    def is_removable(self) -> bool:
        """May discard this operation when its results are unused.

        This permits dead reads without permitting their reordering or CSE.
        Nested effects and checked errors prevent removal.
        """
        return (not self.has_trait(OpTrait.MAY_RAISE)
                and (self.has_trait(OpTrait.PURE)
                     or self.has_trait(OpTrait.DISCARDABLE))
                and all(child.is_removable()
                        for region in self.regions
                        for child in region.operations))

    def is_category(self, *categories: str) -> bool:
        """Query semantic operation categories without inspecting name prefixes."""  # noqa: E501 (verbatim generated source/message)
        return any(
            category in _CATEGORY_TRAITS
            and self.has_trait(_CATEGORY_TRAITS[category])
            for category in categories
        )

    def verify(self):
        self.op.verify_attributes()
        self.op.verify_schema(self)
        self.op.verify(self)

    def finalize(self, context):
        """Prepare and validate execution before running captured effects."""
        function = self.op.finalize(self, context)
        if not callable(function):
            raise TypeError(f'eager finalization for {self.opcode} returned '
                            'a non-callable')
        return function

    def rebuild(self, inputs, outputs, regions=(), *, attrs=None,
                annotations=None, arguments=None):
        op = self.op if attrs is None else self.op.with_attributes(attrs)
        return Instruction(op, inputs, outputs, self.source, regions,
                           annotations=(self.annotations if annotations is None
                                        else annotations),
                           arguments=(self.arguments if arguments is None
                                      else arguments))

    def set_attribute(self, name: str, value: Any) -> None:
        attrs = dict(self.attrs)
        attrs[name] = value
        replacement = self.op.with_attributes(attrs)
        if replacement != self.op:
            self.op = replacement

    def set_annotation(self, name: str, value: Any) -> None:
        annotations = dict(self.annotations)
        annotations[name] = _immutable_attr(value)
        self._annotations = MappingProxyType(annotations)
        self._touch()

    def replace_operand(self, index: int, replacement: Value) -> None:
        current = self._inputs[index]
        if current is replacement:
            return
        if current.type.canonical() != replacement.type.canonical():
            raise TypeError("replacement operand has an incompatible type")
        current._uses.remove(Use(self, index))
        self._inputs[index] = replacement
        replacement._uses.append(Use(self, index))
        self._touch()

    def erase(self, *, safe: bool = True) -> None:
        if self.parent_region is None:
            raise ValueError("cannot erase a detached operation")
        if safe and any(value.uses for value in self.outputs):
            raise ValueError(f"cannot erase live operation {self.opcode}")
        self.parent_region.erase(self, safe=safe)

    def canonical(self) -> Any:
        return (
            self.opcode,
            tuple(value.id for value in self.inputs),
            tuple(value.canonical() for value in self.outputs),
            freeze_attr(self.attrs),
            freeze_attr(self.annotations),
            freeze_attr(self.arguments),
            tuple(region.canonical() for region in self.regions),
        )

    def _touch(self) -> None:
        if self.graph is not None:
            self.graph._touch()


class Region:
    """An owned SSA instruction sequence with arguments and yielded outputs."""

    def __init__(
        self,
        arguments: Iterable[Value] = (),
        operations: Iterable[Instruction] = (),
        outputs: Iterable[Value] = (),
    ) -> None:
        self._arguments = list(arguments)
        self._operations: list[Instruction] = []
        self._outputs = list(outputs)
        self.parent_operation: Instruction | None = None
        self.parent_graph: Graph | None = None
        for argument in self._arguments:
            if argument.owner is not None:
                raise ValueError(
                    f"region argument %{argument.id} already has an owner")
            argument.owner = self
        for operation in operations:
            self.append(operation)

    @property
    def arguments(self) -> tuple[Value, ...]:
        return tuple(self._arguments)

    @property
    def operations(self) -> tuple[Instruction, ...]:
        return tuple(self._operations)

    @property
    def outputs(self) -> tuple[Value, ...]:
        return tuple(self._outputs)

    @property
    def graph(self) -> Graph | None:
        region: Region | None = self
        while region is not None:
            if region.parent_graph is not None:
                return region.parent_graph
            operation = region.parent_operation
            region = None if operation is None else operation.parent_region
        return None

    def append(self, operation: Instruction) -> None:
        self.insert(len(self._operations), operation)

    def add_argument(self, value: Value) -> None:
        if value.owner is not None and value.owner is not self:
            raise ValueError(f"SSA value %{value.id} already has an owner")
        value.owner = self
        self._arguments.append(value)
        self._touch()

    def insert(self, index: int, operation: Instruction) -> None:
        if (operation.parent_region is not None
                and operation.parent_region is not self):
            previous = operation.parent_region
            previous._operations.remove(operation)
            previous._touch()
        if operation in self._operations:
            self._operations.remove(operation)
            index = min(index, len(self._operations))
        self._operations.insert(index, operation)
        operation.parent_region = self
        self._touch()

    def erase(self, operation: Instruction, *, safe: bool = True) -> None:
        if operation not in self._operations:
            raise ValueError("operation does not belong to this region")
        graph = self.graph
        if safe and any(
            value.uses or graph is not None and graph.is_output(value)
            for value in operation.outputs
        ):
            raise ValueError(f"cannot erase live operation {operation.opcode}")
        for index, value in enumerate(tuple(operation.inputs)):
            value._uses.remove(Use(operation, index))
        self._operations.remove(operation)
        operation.parent_region = None
        self._touch()

    def set_outputs(self, outputs: Iterable[Value]) -> None:
        self._outputs = list(outputs)
        self._touch()

    def _touch(self) -> None:
        graph = self.graph
        if graph is not None:
            graph._touch()

    def canonical(self) -> Any:
        return (
            tuple(value.canonical() for value in self.arguments),
            tuple(operation.canonical() for operation in self.operations),
            tuple(value.id for value in self.outputs),
        )


def verify_graph(graph: Graph) -> None:
    """Verify ownership, identity, dominance, schemas and region visibility."""
    seen_ids: set[int] = set()

    def define(value, owner):
        if value.id in seen_ids:
            raise ValueError(f"value %{value.id} is defined more than once")
        if value.owner is not owner:
            raise ValueError(f"SSA value %{value.id} has invalid owner")
        seen_ids.add(value.id)

    def verify_region(region, enclosing):
        defined = dict(enclosing)
        for argument in region.arguments:
            define(argument, region)
            defined[argument.id] = argument
        for operation in region.operations:
            if operation.parent_region is not region:
                raise ValueError(
                    f"operation {operation.opcode} has invalid owner")
            for operand_index, operand in enumerate(operation.inputs):
                if defined.get(operand.id) is not operand:
                    raise ValueError(
                        f"operation {operation.opcode} uses undefined or "
                        f"non-dominating value %{operand.id}")
                if Use(operation, operand_index) not in operand.uses:
                    raise ValueError(
                        f"SSA value %{operand.id} has an "
                        "inconsistent use list")
            operation.verify()
            for output in operation.outputs:
                define(output, operation)
            for nested in operation.regions:
                if nested.parent_operation is not operation:
                    raise ValueError(
                        "region has inconsistent operation ownership")
                verify_region(nested, defined)
            for output in operation.outputs:
                defined[output.id] = output
        for output in region.outputs:
            if defined.get(output.id) is not output:
                raise ValueError(
                    f"region output %{output.id} is undefined or not visible")

    if graph.body.parent_graph is not graph:
        raise ValueError("graph body has invalid owner")
    verify_region(graph.body, {})


class _IRCloner:
    def __init__(self):
        self.values = {}

    def value(self, original):
        existing = self.values.get(original.id)
        if existing is None:
            existing = self.values[original.id] = Value(
                original.id, original.type)
        elif (existing.type is not original.type
                and existing.type.canonical() != original.type.canonical()):
            raise TypeError(f"incompatible types for SSA value %{original.id}")
        return existing

    def operation(self, original):
        return original.rebuild(
            tuple(self.value(value) for value in original.inputs),
            tuple(self.value(value) for value in original.outputs),
            tuple(self.region(region) for region in original.regions),
        )

    def region(self, original):
        return self.body(original.arguments, original.operations,
                         original.outputs)

    def body(self, arguments, operations, outputs):
        arguments = tuple(self.value(value) for value in arguments)
        operations = tuple(self.operation(operation)
                           for operation in operations)
        return Region(
            arguments, operations,
            tuple(self.value(value) for value in outputs),
        )


def clone_region_parts(arguments, operations, outputs):
    """Build an independently owned structured-region projection by SSA id."""
    return _IRCloner().body(arguments, operations, outputs)
