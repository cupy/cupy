"""Forward storage reads while preserving observable writes as Core IR effects.

A tensor-producing SSA value also names the fresh logical storage of its Python
array. memory.read snapshots its current contents; memory.write changes those
contents without changing its identity. No array allocation is implied by a
storage name. Writes to input storage survive independently of graph outputs;
updates to fresh, unallocated temporary storage become ordinary SSA values.
"""

from __future__ import annotations


from .core import Graph
from .array_reference import ArrayReferences, is_view, reference_transforms
from .passes import DCEPass
from .ssa import Instruction, Region, Value
from .types import TensorType
from .types import StorageVersionType
from ..aliasing import AliasFacts, storage_overlap
from . import operations as ir_operations


def verify_storage_dependency(op):
    """Verify the private version/dependency IR before it reaches lowering."""

    version = StorageVersionType()
    name = op.opcode.removeprefix("memory.")
    if name == "update" and op.outputs[0].type != version:
        raise ValueError(f"{op.opcode} has an invalid result type")
    if name == "publish":
        if any(v.type != version for v in op.inputs):
            raise ValueError(f"{op.opcode} requires storage versions")
        return
    first = int(bool(op.attrs.get("physical"))) if name == "update" else 0
    if len(op.inputs) != first + 1:
        raise ValueError(f"{op.opcode} has invalid value operands")
    if name == "observe":
        valid = not isinstance(op.inputs[0].type, StorageVersionType) and (
            isinstance(op.inputs[0].type, TensorType)
            and isinstance(op.outputs[0].type, TensorType)
            or op.inputs[0].type.canonical() == op.outputs[0].type.canonical()
        )
    else:
        valid = isinstance(op.inputs[first].type, TensorType)
        if first:
            valid &= isinstance(op.inputs[0].type, TensorType)
    if not valid:
        raise ValueError(f"{op.opcode} has invalid value operands")
    if op.attrs.get("snapshot") and not isinstance(
        op.outputs[0].type, TensorType
    ):
        raise ValueError(f"{op.opcode} must snapshot tensor contents")


def prune_dead_code(graph):
    """Run early DCE before dead accesses can affect storage planning."""
    graph = graph.clone()
    DCEPass().run(graph)
    return graph


def simplify_storage(
    graph,
    *,
    runtime_inputs=None,
    alias_facts=None,
    checks=None,
    preserve_outputs=False,
):
    """Construct version dependencies, prune with DCE, then materialize."""
    if not preserve_outputs and not any(
        op.opcode.startswith("memory.") for op in graph.walk_operations()
    ):
        return graph
    graph = build_storage_versions(
        prune_dead_code(graph),
        runtime_inputs=runtime_inputs,
        alias_facts=alias_facts,
        preserve_outputs=preserve_outputs,
    )
    # prune_dead_code copies to leave its caller's graph alone. This graph was
    # just constructed here and no caller holds it, so prune it where it is.
    DCEPass().run(graph)
    if checks is not None:
        for op in graph.walk_operations():
            checks.update(op.annotations.get("storage_checks", ()))
    return lower_storage_versions(graph)


class _StorageDependencies:
    """Own current contents and physical writes awaiting publication.

    Physical overlap commits pending writes at a permanent barrier. Later DCE
    may remove the access that selected it, but cannot remove this boundary.
    No later alias access needs to remember or retain an ordering dependency.
    """

    def __init__(
        self, references, external, update, *, runtime_inputs, alias_facts
    ):
        self._external = external
        self._update = update
        self._required = set()
        self._may_overlap = storage_overlap(
            references,
            runtime_inputs,
            AliasFacts() if alias_facts is None else alias_facts,
            self._required,
        )
        self._latest = {}
        self._pending = {}

    def contents(self, storage):
        version = self._latest.get(storage)
        if version is None:
            return None
        return version.owner.inputs[int(version.owner.attrs["physical"])]

    def assumptions(self):
        return (
            {"storage_checks": tuple(sorted(self._required))}
            if self._required
            else {}
        )

    def before_operation(self, op, operations, *, nested):
        """Commit at overlap/effect boundaries; retain disjointness checks."""
        self._required.clear()
        if op.opcode == "memory.barrier":
            self.publish(operations)
            return
        view = is_view(op) or bool(op.regions)
        if not nested and self._pending:
            accesses = (
                op.inputs[:1]
                if op.opcode in {"memory.read", "memory.write"}
                else op.inputs
                if view
                else ()
            )
            if any(
                (view or storage != reference.id)
                and self._may_overlap(storage, reference.id)
                for storage in self._pending
                for reference in accesses
                if isinstance(reference.type, TensorType)
            ):
                self.publish(operations)
                operations.append(
                    Instruction(
                        ir_operations.MemoryBarrierOp(),
                        (),
                        (),
                        annotations={"reason": "potential storage overlap"},
                    )
                )
                self._required.clear()
        if (
            not nested
            and op.opcode not in {"memory.read", "memory.write"}
            and not op.is_effect_free()
        ):
            self.publish(operations)

    def write(self, op, operands, operations):
        storage = op.inputs[0].id
        physical = storage in self._external
        inputs = operands if physical else operands[1:]
        version = self._update(
            operations,
            inputs,
            physical,
            op.source,
            {**self.assumptions(), "write_annotations": op.annotations},
        )
        self._latest[storage] = version
        if physical:
            self._pending[storage] = version

    def publish(self, operations):
        """Root visible writes and forget knowledge crossing this boundary."""
        if self._pending:
            operations.append(
                Instruction(
                    ir_operations.MemoryPublishOp(),
                    tuple(self._pending.values()),
                    (),
                )
            )
        self._pending.clear()
        for storage in tuple(self._latest):
            if storage in self._external:
                del self._latest[storage]


def build_storage_versions(
    graph, *, runtime_inputs=None, alias_facts=None, preserve_outputs=False
):
    """Express logical updates, observations and materialization as SSA edges.

    Full temporary updates consume only their new contents. Physical identities
    remain operands when views or external observers need actual storage.
    Publications root externally observable versions at effect boundaries.
    Selected physical materialization barriers survive subsequent dead code.
    """

    references = ArrayReferences(graph)
    values = {v.id: Value(v.id, v.type) for v in graph.inputs}
    # A known view alone never forces allocation. Partial writes and opaque
    # layout/control operations retain the conservative physical-storage path.
    physical = set(values) | references.opaque
    for op in graph.walk_operations():
        if op.opcode == "memory.write":
            ref = references[op.inputs[0].id]
            if ref.transforms:
                physical.add(ref.base.id)
        transforms = reference_transforms(op)
        if transforms is not None and any(
            step.name == "reshape" for step in transforms
        ):
            # Keep a fixed layout for no-copy reshapes until rebasing can
            # prove that the replacement base admits the same strided view.
            physical.add(references[op.outputs[0].id].base.id)
    external = set(values) | {
        key
        for key, ref in references.references.items()
        if ref.base.id in physical
    }
    escaped = {v.id for v in graph.outputs}
    # A read used as another write's source must retain its snapshot when
    # subsequent writes can modify the original buffer (e.g. swapping arrays).
    escaped.update(
        op.inputs[1].id
        for op in graph.operations
        if op.opcode == "memory.write"
    )
    escaped.update(
        value.id
        for op in graph.walk_operations()
        if is_view(op)
        for value in op.inputs
    )
    written = {
        op.inputs[0].id
        for op in graph.operations
        if op.opcode == "memory.write"
    }
    for storage in written:
        roots = references.origins(storage)
        if roots != frozenset((storage,)):
            external.add(storage)
            external.update(roots)
    mutable = (written & external) | {
        root
        for storage in written & external
        for root in references.origins(storage)
    }
    written_storage = frozenset(mutable)
    if preserve_outputs:
        inputs = {value.id for value in graph.inputs}
        mutable.update(
            value.id
            for value in graph.outputs
            if isinstance(value.type, TensorType)
        )
        mutable.update(
            root
            for value in graph.outputs
            for root in references.origins(value.id)
            if root not in inputs
        )
    # Distinct escaping references must remain distinct Python array objects,
    # even when their contents and view transformations happen to be equal.
    escaping_views = [
        value
        for value in graph.outputs
        if isinstance(value.type, TensorType)
        and references[value.id].transforms
    ]
    mutable.update(value.id for value in escaping_views)
    mutable.update(references[value.id].base.id for value in escaping_views)
    next_id = (
        max(
            (
                v.id
                for v in (
                    *graph.inputs,
                    *(v for op in graph.walk_operations() for v in op.outputs),
                    *(
                        v
                        for op in graph.walk_operations()
                        for region in op.regions
                        for v in region.arguments
                    ),
                )
            ),
            default=-1,
        )
        + 1
    )

    def update(operations, inputs, physical, source, annotations):
        nonlocal next_id
        value = Value(next_id, StorageVersionType())
        next_id += 1
        operations.append(
            Instruction(
                ir_operations.MemoryUpdateOp(physical),
                inputs,
                (value,),
                source,
                annotations=annotations,
            )
        )
        return value

    dependencies = _StorageDependencies(
        references,
        external,
        update,
        runtime_inputs=runtime_inputs,
        alias_facts=alias_facts,
    )
    resolved = {}
    allocations = {}

    def resolve_reference(value, operations, *, identity=False):
        nonlocal next_id
        ref = references[value.id]
        if value.id in external:
            return values[value.id]
        current = dependencies.contents(ref.base.id)
        if current is None:
            current = values[ref.base.id]
        elif identity and preserve_outputs:
            # A virtual write may reuse its payload numerically, but an
            # escaping destination must not become that payload's array object.
            key = ref.base.id, current.id
            if key not in allocations:
                result = Value(next_id, ref.base.type)
                next_id += 1
                operations.append(
                    Instruction(
                        ir_operations.IdentityOp(),
                        (current,),
                        (result,),
                        annotations={"storage_identity": (ref.base.id,)},
                    )
                )
                allocations[key] = result
            current = allocations[key]
        if not ref.transforms:
            return current
        key = value.id, current.id, identity
        if key not in resolved:
            result = Value(next_id, value.type)
            next_id += 1
            operations.append(
                Instruction(
                    ir_operations.ViewApplyOp(
                        tuple(
                            (item.name, item.bound_method)
                            for item in ref.transforms
                        )
                    ),
                    (current, *(values[v.id] for v in ref.operands)),
                    (result,),
                    arguments=tuple(
                        (item.args, dict(item.kwargs))
                        for item in ref.transforms
                    ),
                    annotations={
                        "view_bindings": ref.bindings,
                        **(
                            {"storage_identity": (value.id,)}
                            if identity
                            else {}
                        ),
                    },
                )
            )
            resolved[key] = result
        return resolved[key]

    def build(region, *, nested=False):
        for arg in region.arguments:
            values.setdefault(arg.id, Value(arg.id, arg.type))
        operations = []
        for op in region.operations:
            if (
                reference_transforms(op) is not None
                and op.outputs[0].id not in external
                and not nested
            ):
                # This declares a reference, not an observation of contents.
                continue
            dependencies.before_operation(op, operations, nested=nested)
            if op.opcode == "memory.barrier":
                operations.append(op.rebuild((), ()))
                continue
            if op.opcode == "memory.read":
                storage = op.inputs[0]
                if storage.id not in external:
                    current = resolve_reference(storage, operations)
                else:
                    current = dependencies.contents(storage.id)
                    if current is None:
                        current = values[storage.id]
                snapshot = op.outputs[0].id in escaped and bool(
                    references.origins(current.id) & written_storage
                )
                result = Value(op.outputs[0].id, op.outputs[0].type)
                operations.append(
                    Instruction(
                        ir_operations.MemoryObserveOp(snapshot),
                        (current,),
                        (result,),
                        op.source,
                        annotations=dependencies.assumptions(),
                    )
                )
                values[result.id] = result
                continue
            if op.opcode == "memory.write":
                if nested:
                    raise ValueError(
                        "writes inside device regions unsupported"
                    )
                dependencies.write(
                    op, tuple(values[v.id] for v in op.inputs), operations
                )
                continue
            annotations = {**op.annotations, **dependencies.assumptions()}
            regions = tuple(build(child, nested=True) for child in op.regions)
            outputs = tuple(Value(v.id, v.type) for v in op.outputs)
            operands = [
                resolve_reference(v, operations, identity=True)
                if isinstance(v.type, TensorType) and v.id not in values
                else values[v.id]
                for v in op.inputs
            ]
            if any(v.id in mutable for v in op.outputs):
                annotations["storage_identity"] = tuple(
                    v.id for v in op.outputs
                )
            operations.append(
                op.rebuild(
                    tuple(operands), outputs, regions, annotations=annotations
                )
            )
            values.update((v.id, v) for v in outputs)
        outputs = tuple(
            resolve_reference(value, operations, identity=True)
            if isinstance(value.type, TensorType) and value.id not in external
            else values[value.id]
            for value in region.outputs
        )
        if not nested:
            dependencies.publish(operations)
        return Region(
            tuple(values[v.id] for v in region.arguments),
            tuple(operations),
            outputs,
        )

    region = build(graph.body)
    result = Graph(
        graph.name,
        region.arguments,
        region.operations,
        region.outputs,
        runtime_bindings=graph.runtime_bindings,
    )
    result.validate()
    return result


def lower_storage_versions(graph):
    """Materialize live version dependencies into ordinary Core IR effects."""
    values, versions, committed = {}, {}, set()

    def commit(version, operations):
        if version.id in committed:
            return
        target, payload, op = versions[version.id]
        if target is not None:
            operations.append(
                Instruction(
                    ir_operations.MemoryWriteOp(),
                    (target, payload),
                    (),
                    op.source,
                    annotations=op.annotations["write_annotations"],
                )
            )
        committed.add(version.id)

    def lower(region):
        for arg in region.arguments:
            values.setdefault(arg.id, Value(arg.id, arg.type))
        operations = []
        for op in region.operations:
            if op.opcode == "memory.update":
                physical = op.attrs["physical"]
                versions[op.outputs[0].id] = (
                    values[op.inputs[0].id] if physical else None,
                    values[op.inputs[int(physical)].id],
                    op,
                )
                continue
            if op.opcode == "memory.publish":
                for version in op.inputs:
                    commit(version, operations)
                continue
            if op.opcode == "memory.observe":
                current = values[op.inputs[0].id]
                if op.attrs["snapshot"]:
                    result = Value(op.outputs[0].id, op.outputs[0].type)
                    operations.append(
                        Instruction(
                            ir_operations.MemoryReadOp(),
                            (current,),
                            (result,),
                            op.source,
                        )
                    )
                    values[result.id] = result
                else:
                    values[op.outputs[0].id] = current
                continue
            regions = tuple(lower(child) for child in op.regions)
            outputs = tuple(Value(v.id, v.type) for v in op.outputs)
            annotations = {
                k: v
                for k, v in op.annotations.items()
                if k != "storage_checks"
            }
            operations.append(
                op.rebuild(
                    tuple(values[v.id] for v in op.inputs),
                    outputs,
                    regions,
                    annotations=annotations,
                )
            )
            values.update((v.id, v) for v in outputs)
        return Region(
            tuple(values[v.id] for v in region.arguments),
            tuple(operations),
            tuple(values[v.id] for v in region.outputs),
        )

    region = lower(graph.body)
    result = Graph(
        graph.name,
        region.arguments,
        region.operations,
        region.outputs,
        runtime_bindings=graph.runtime_bindings,
    )
    result.validate()
    return result
