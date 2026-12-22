"""Logical allocation identities and composable, contents-independent views.

References describe arrays; memory.read selects their contents at a particular
program point. A view never introduces a new allocation. Operations that might
copy remain ordinary opaque operations instead of reference transformations.

A reference is said twice here, for the two sides that need one.
``ViewReference`` is the one a value carries while it is being made: the
interpreter is holding the array, so a view is a chain to append to and
there is nothing to emit until something reads through it.
``ArrayReferences`` is the same statement recovered from a finished graph,
which is what the storage and aliasing passes work from, and which has to
keep working for IR this capture path did not build.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .operands import operand_shape
from .ssa import Instruction, Value, _immutable_attr
from .types import (
    TensorType, freeze_attr, resolve_shape_arguments,
)
from . import operations


@dataclass(frozen=True)
class ViewTransform:
    name: str
    args: tuple
    kwargs: tuple
    bound_method: bool

    def __post_init__(self):
        # Capture owns recipes independently of caller-owned containers and
        # independently of the Op shared by multiple Instructions.
        object.__setattr__(self, 'args', _immutable_attr(self.args))
        object.__setattr__(self, 'kwargs', _immutable_attr(self.kwargs))

    def canonical(self):
        return ('view_transform', self.name, freeze_attr(self.args),
                freeze_attr(self.kwargs), self.bound_method)


def _basic_index(index):
    if isinstance(index, tuple):
        return all(_basic_index(item) for item in index)
    return (index is None or index is Ellipsis or isinstance(index, slice)
            or isinstance(index, int) and not isinstance(index, bool))


def _definite_view(name, args, kwargs):
    return (name == 'getitem' and _basic_index(args[0])
            or name in {'transpose', 'squeeze', 'swapaxes', 'moveaxis',
                        'expand_dims', 'broadcast_to'}
            or name == 'reshape' and kwargs.get('copy') is False)


def view_transforms(instruction):
    """Read an Instruction's binding recipe or derive fully static options."""
    description = instruction.op
    if instruction.opcode == 'view.squeeze':
        return (ViewTransform('squeeze', (description.axes,), (), False),)
    if instruction.opcode == 'view.sliding_window':
        return (ViewTransform('sliding_window_view', (description.width,),
                              (('axis', description.axis),), False),)
    steps = (description.steps if instruction.opcode == 'view.apply' else
             ((description.name, description.bound_method),))
    return tuple(ViewTransform(name, args, tuple(kwargs.items())
                               if hasattr(kwargs, 'items') else kwargs,
                               bound_method)
                 for (name, bound_method), (args, kwargs) in
                 zip(steps, instruction.arguments, strict=True))


def reference_transforms(op):
    """Return definite alias transformations, never a maybe-copy reshape."""
    if not op.is_category('view'):
        return None
    transforms = view_transforms(op)
    if (op.opcode == 'view.apply' or all(
            _definite_view(item.name, item.args, dict(item.kwargs))
            for item in transforms)):
        return transforms
    return None


def is_view(operation):
    return (operation.is_category('view')
            or operation.opcode == 'elementwise.cast'
            and not operation.attrs.get('copy', True))


def _compose_bindings(parent_operands, parent_bindings, operands, bindings):
    """Join operand tables without traversing or rewriting shared recipes."""
    combined = tuple({v.id: v for v in (*parent_operands, *operands)}.values())
    positions = {v.id: index + 1 for index, v in enumerate(combined)}

    def remap(groups, original):
        indices = (0, *(positions[v.id] for v in original))
        return tuple(tuple(indices[index] for index in group)
                     for group in groups)

    joined = (*remap(parent_bindings, parent_operands),
              *remap(bindings, operands))
    return combined, joined


def view_bindings(op, transforms):
    return op.annotations.get(
        'view_bindings', (tuple(range(len(op.inputs))),) * len(transforms))


@dataclass(frozen=True)
class ViewReference:
    """Storage, and the chain of views that reaches it, as a value.

    What ``ArrayReference`` recovers by walking a finished graph, carried
    on the array the interpreter is deferring instead.  A view allocates
    nothing and computes nothing -- it is a header over somebody else's
    storage -- so there is nothing to emit when one is made, and a view of
    a view is one more step on the same chain rather than a second
    instruction to be fused back together afterwards.

    ``dtype`` and ``extents`` are what it produces, and ``type`` is the
    two of them together, for the instruction that eventually
    materializes.
    """

    base: Value
    dtype: Any
    extents: tuple
    transforms: tuple[ViewTransform, ...] = ()
    operands: tuple[Value, ...] = ()
    bindings: tuple = ()

    @property
    def type(self):
        return TensorType(self.dtype, self.extents)

    def materialize(self, builder):
        """The one instruction that builds this chain's strided header.

        Emitted by whoever reads through the view, because that is who
        needs the header: a kernel is handed an array, not a recipe.  A
        reference naming no transforms is the storage itself.
        """
        if not self.transforms:
            return self.base
        steps = tuple((item.name, item.bound_method)
                      for item in self.transforms)
        value, = builder.emit(
            operations.ViewApplyOp(steps),
            (self.base, *self.operands), (self.type,),
            arguments=tuple((item.args, item.kwargs)
                            for item in self.transforms),
            annotations={'view_bindings': self.bindings})
        return value


def storage_reference(context, operand):
    """The storage ``operand`` names, as a chain another view can extend.

    The operand is what the build has for it: a chain an earlier view
    produced, which another view extends rather than reads; a value an
    earlier call produced; or an array the caller handed in, which
    placing is how it gets into the graph.
    """
    if type(operand) is ViewReference:
        return operand
    if type(operand) is Value:
        return ViewReference(operand, operand.type.numpy_dtype,
                             operand.type.shape)
    value = context.operand(operand)
    return ViewReference(value, value.type.numpy_dtype,
                         tuple(operand_shape(operand)))


def definite_view(transform):
    """Whether this step certainly aliases, rather than maybe copying."""
    return _definite_view(transform.name, transform.args,
                          dict(transform.kwargs))


def compose_view(reference, transform, extents):
    """``reference`` with one more view on the end, emitting nothing.

    What the step produces is the caller's to say, because the operation
    knows its own reshaping and NumPy is the expensive way to find it
    out: dropping named axes is a fact about axes, not a call.

    The recipe keeps its keyword arguments as a tuple of items, which is
    what ``ViewTransform`` declares.  A region is keyed on the arguments
    a call was prepared with, verbatim, and a mapping frozen to a
    ``MappingProxyType`` cannot be hashed; a key that cannot be hashed is
    a region with no cache entry, which is how every fused call holding a
    view came to recompile its graph.  The key is built from the
    preparations rather than from the instructions now, so the hazard
    moved but did not change.

    ``transform`` arrives with the arguments the call was given, and
    binding them collects whatever runtime values they hold as operands
    of the chain, so that the recipe can be replayed against one
    instruction's operands.
    """
    inputs, arguments = Instruction.bind_arguments(
        (reference.base,), ((transform.args, transform.kwargs),))
    operands, bindings = _compose_bindings(
        reference.operands, reference.bindings,
        inputs[1:], (tuple(range(len(inputs))),))
    args, keyword = arguments[0]
    return ViewReference(
        reference.base, reference.dtype, tuple(extents),
        (*reference.transforms,
         ViewTransform(transform.name, args, keyword,
                       transform.bound_method)),
        operands, bindings)


def apply_view_transforms(value, transforms, operands, array_module,
                          bindings=None):
    """Construct array headers from a normalized logical view recipe."""
    bindings = (None,) * len(transforms) if bindings is None else bindings
    for transform, indices in zip(transforms, bindings, strict=True):
        args = resolve_shape_arguments(transform.args, operands, indices)
        kwargs = resolve_shape_arguments(dict(transform.kwargs),
                                         operands, indices)
        if transform.name == 'getitem':
            value = value[args[0]]
        elif transform.bound_method:
            value = getattr(value, transform.name)(*args, **kwargs)
        else:
            value = getattr(array_module, transform.name)(
                value, *args, **kwargs)
    return value


@dataclass(frozen=True)
class ArrayReference:
    base: Value
    origins: frozenset[int]
    transforms: tuple[ViewTransform, ...] = ()
    operands: tuple[Value, ...] = ()
    bindings: tuple = ()


class ArrayReferences:
    """Allocation origins and normalized views, without concrete versions."""

    def __init__(self, graph):
        self.graph = graph
        self.references = {}
        self.opaque = set()

        def root(value, origins=None):
            if isinstance(value.type, TensorType):
                self.references[value.id] = ArrayReference(
                    value, frozenset((value.id,))
                    if origins is None else origins)

        def sources(values):
            return frozenset(origin for v in values
                             for origin in self.origins(v.id))

        def visit(region, incoming=None):
            for value in region.arguments:
                root(value, incoming)
            for op in region.operations:
                transforms = reference_transforms(op)
                if transforms is not None:
                    parent = self.references[op.inputs[0].id]
                    operands, bindings = _compose_bindings(
                        parent.operands, parent.bindings,
                        op.inputs[1:], view_bindings(op, transforms))
                    self.references[op.outputs[0].id] = ArrayReference(
                        parent.base, parent.origins,
                        (*parent.transforms, *transforms), operands, bindings)
                    continue
                if op.opcode in {'memory.read', 'memory.write'}:
                    origins = sources(op.inputs[:1])
                elif is_view(op):
                    origins = sources(op.inputs)
                    self.opaque.update(origins)
                    self.opaque.update(v.id for v in op.outputs)
                elif op.regions:
                    incoming_origins = sources(op.inputs)
                    self.opaque.update(sources(op.external_inputs))
                    for child in op.regions:
                        visit(child, incoming_origins)
                    regions = (op.regions[-1:] if op.opcode ==
                               'control_flow.while' else op.regions)
                    for index, value in enumerate(op.outputs):
                        origins = frozenset(
                            origin for child in regions
                            for origin in sources(
                                child.outputs[index:index + 1]))
                        if op.opcode != 'control_flow.if':
                            origins |= incoming_origins
                        root(value, origins)
                        self.opaque.update(origins)
                        self.opaque.add(value.id)
                    continue
                else:
                    origins = None
                for value in op.outputs:
                    root(value, origins)

        visit(graph.body)

    def __getitem__(self, index):
        return self.references[index]

    def origins(self, index):
        ref = self.references.get(index)
        return frozenset() if ref is None else ref.origins
