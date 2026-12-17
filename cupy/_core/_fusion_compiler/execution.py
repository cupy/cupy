"""Build and execute cached plans from mixed semantic and compiled CoreIR."""

from __future__ import annotations
from dataclasses import dataclass, field
from ._runtime import Program, Step, ValueReference as _ValueReference
from .ir.control_flow import is_host_control
from . import ir
from .ir import operations as ir_operations
from . import eager


@dataclass
class Call:
    """A runtime binding, kept outside serializable CoreIR attributes.

    Buffered calls use CuPy's kernel ABI (inputs followed by explicit outputs).
    Other calls receive (arguments, execution_context) and return their result.
    Masked elementwise calls receive their destination in context.target and
    return that buffer. Both conventions return one object per SSA result.
    """

    function: object
    inputs: tuple
    outputs: tuple
    kind: str
    source: str = ""
    kwargs: dict = field(default_factory=dict)
    buffered: bool = True
    masked: bool = False

    @property
    def cache_key(self):
        return id(self)


def call_operation(call, bindings, *, regions=()):
    """Make a detached call without changing the source graph's use lists.

    Graph construction joins these fresh operands/results by SSA id. A pass
    must preserve dependency/effect order and the replaced region's boundary.
    """
    index = len(bindings)
    while f"call{index}" in bindings:
        index += 1
    key = f"call{index}"
    bindings[key] = call
    return ir.Instruction(
        ir_operations.ExecutionCallOp(),
        tuple(ir.Value(v.id, v.type) for v in call.inputs),
        tuple(ir.Value(v.id, v.type) for v in call.outputs),
        regions=regions,
        annotations={"binding": key, "kind": call.kind},
    )


class _Step(Step):
    @classmethod
    def prepare(cls, op, context, bind, release, *, layout=None):
        children = tuple(
            _Program.prepare(r, context, bind, layout=layout)
            for r in op.regions
        )
        if op.opcode == "execution.call":
            call = context.bindings[op.annotations["binding"]]
        else:
            kind = (
                "barrier"
                if op.opcode == "memory.barrier"
                else "write"
                if op.opcode == "memory.write"
                else "host"
                if is_host_control(op)
                else "view"
                if op.is_category("view")
                else "control"
                if children
                else "library"
            )
            call = Call(
                op.finalize(context),
                op.inputs,
                op.outputs,
                kind,
                f"// eager {op.opcode}",
                buffered=False,
                masked=op.is_category("elementwise")
                and bool(op.attrs.get("has_where")),
            )
        buffers = tuple(
            None if index is None else bind(op.inputs[index])
            for index in op.annotations.get(
                "output_buffers", (None,) * len(op.outputs)
            )
        )
        return cls(
            call,
            children,
            tuple(bind(v) for v in op.inputs[: len(call.inputs)]),
            tuple(bind(v) for v in op.outputs),
            buffers,
            release,
        )


class _Program(Program):
    """Prepare slots, captures, and releases for the Cython runner."""

    @classmethod
    def prepare(cls, region, context, parent_bind=None, *, layout=None):
        references, template = ({}, []) if layout is None else layout
        layout = (references, template)
        captures, owned, imported, constants = ([], set(), set(), set())

        def define(value):
            reference = references.get(value.id)
            if reference is None:
                reference = _ValueReference(len(template), value.type)
                references[value.id] = reference
                template.append(None)
            owned.add(reference.slot)
            return reference

        inputs = tuple(define(value) for value in region.arguments)

        def bind(value):
            result = references.get(value.id)
            if result is None:
                raise ValueError(f"execution value %{value.id} is unbound")
            if result.slot not in owned and result.slot not in imported:
                if parent_bind is None:
                    raise ValueError(f"execution value %{value.id} is unbound")
                imported.add(result.slot)
                captures.append((result, parent_bind(value)))
            return result

        operations, last_use = ([], {})
        for op in region.operations:
            results = tuple(define(value) for value in op.outputs)
            if op.opcode == "core.constant":
                template[results[0].slot] = op.op.launch_value()
                constants.add(results[0].slot)
                continue
            index = len(operations)
            for value in op.external_inputs:
                last_use[bind(value).slot] = index
            for ref in results:
                last_use.setdefault(ref.slot, index)
            operations.append(op)
        outputs = tuple(bind(value) for value in region.outputs)
        for ref in outputs:
            last_use.pop(ref.slot, None)
        releases = [[] for _ in operations]
        for slot, index in last_use.items():
            if slot in owned and slot not in constants:
                releases[index].append(slot)
        prepared = tuple(
            (
                _Step.prepare(op, context, bind, tuple(release), layout=layout)
                for op, release in zip(operations, releases)
            )
        )
        return cls(inputs, outputs, tuple(captures), tuple(template), prepared)


class Executable:
    """Common execution and diagnostics for a prepared array graph."""

    def __init__(self, graph, program, backend):
        self.graph, self.program = (graph, program)
        self._program = _Program.prepare(
            program.body, eager.FinalizationContext(program.runtime_bindings)
        )
        self.steps = tuple(step.call for step in self._program.steps)
        self.cache_hit = False
        self.source = "\n\n// ---- stage ----\n\n".join(
            call.source for call in self.steps
        )
        self.kernel_count = sum(
            call.kind not in {"view", "host", "barrier"} for call in self.steps
        )
        self.metadata = {
            "backend": backend,
            "stage_count": len(self.steps),
            "stage_kinds": [call.kind for call in self.steps],
            "fused_elementwise_count": sum(
                call.kind == "elementwise" for call in self.steps
            ),
            "fused_reduction_count": sum(
                call.kind == "reduction" for call in self.steps
            ),
            "kernel_count_estimated": True,
        }

    def __call__(self, runtime_inputs):
        return self._program.run(runtime_inputs, (), runtime_inputs)
