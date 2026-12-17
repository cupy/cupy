"""A thin CoreIR prototype using existing CuPy kernels and library calls."""

from __future__ import annotations

import math
import re

import cupy as cp

from ...execution import Call, call_operation
from ...ir import Graph, OpTrait, TensorType
from ...ir.control_flow import has_host_effects
from ..base import GraphBackend
from . import kernels


def _fusible(op):
    return kernels.can_inline_host_if(op) or (
        op.is_category("elementwise")
        and not op.attrs.get("has_where")
        and op.attrs.get("layout") != "library"
    )


def _inside(operation, owners):
    while operation is not None:
        if operation in owners:
            return True
        region = operation.parent_region
        operation = None if region is None else region.parent_operation
    return False


class _Planner:
    def __init__(self, graph, options):
        self.graph, self.options = graph, options
        self.producers = {
            v.id: op for op in graph.operations for v in op.outputs
        }
        self.positions = {op: n for n, op in enumerate(graph.operations)}
        self.available = {v.id for v in graph.inputs}
        self.available.update(
            op.outputs[0].id
            for op in graph.operations
            if op.opcode == "core.constant"
        )
        self.final = {v.id for v in graph.outputs}
        self.steps = [
            op for op in graph.operations if op.opcode == "core.constant"
        ]
        self.bindings = dict(graph.runtime_bindings)
        self.changed = False

    def same_shape(self, left, right):
        return (
            left.type.shape if isinstance(left.type, TensorType) else ()
        ) == (right.type.shape if isinstance(right.type, TensorType) else ())

    def size_is(self, value, axes, size):
        return math.prod(value.type.shape[axis] for axis in axes) == size

    def name(self):
        """A label for the kernel, which identifies nothing.

        **The code is what identifies a kernel.**  CuPy memoizes a
        compiled kernel on its whole source, so two bodies sharing a
        name are two kernels and cost nothing, while one body under two
        names is two compiles for the same text -- 58ms each, and a
        disk-cache entry apiece.  The risk is entirely on one side.

        So this says the fused function it came from and where in it,
        and reads nothing else.  It used to digest the graph, which
        meant anything that reached an ``Op``'s attributes reached the
        name: a ``casting`` rule no kernel reads would have compiled
        twice.  CuPy's own kernels are named this way too -- every
        ``cupy.add`` loop is ``cupy_add`` whatever its dtypes.
        """
        prefix = re.sub("[^a-zA-Z0-9_]", "_", self.graph.name)
        return f"cupy_core_{prefix}_{len(self.steps)}"

    def maps(self, values, stops=()):
        operations, leaves, seen = set(), {}, set(stops)

        def visit(value):
            if value.id in seen:
                return
            seen.add(value.id)
            op = self.producers.get(value.id)
            if op is not None and op.opcode == "core.constant":
                return
            if value.id in self.available:
                leaves[value.id] = value
            elif op is not None and _fusible(op):
                operations.add(op)
                for source in op.external_inputs:
                    visit(source)
            else:
                raise kernels._UnsupportedError(
                    "scalar region crosses a library call"
                )

        for value in values:
            visit(value)
        return operations, tuple(leaves[key] for key in sorted(leaves))

    def append(self, step):
        if isinstance(step, Call):
            self.steps.append(call_operation(step, self.bindings))
            self.changed = True
        else:
            self.steps.append(step)
        self.available.update(v.id for v in step.outputs)

    def primitive(self, op):
        if op.opcode in {"memory.write", "memory.barrier"} or has_host_effects(
            op
        ):
            position = self.positions[op]
            tail = self.graph.operations[position:]
            if op.opcode == "memory.write" and all(
                item.opcode == "memory.write" for item in tail
            ):
                # Compute returns and all final write sources together before
                # committing storage; this also keeps snapshot values intact.
                self.materialize(
                    (*self.graph.outputs, *(item.inputs[1] for item in tail))
                )
            else:
                # Preserve values that lazy fusion might otherwise compute
                # after an ordered write changed their operands' storage.
                self.materialize(
                    tuple(
                        value
                        for earlier in self.graph.operations[:position]
                        for value in earlier.outputs
                        if value.id in self.final
                        or any(
                            self.positions.get(use.user, position) >= position
                            for use in value.uses
                        )
                    )
                )
        self.materialize(op.external_inputs)
        self.append(op)

    def materialize(self, values):
        groups = []
        for value in values:
            if value.id in self.available:
                continue
            op = self.producers[value.id]
            if not _fusible(op) or not isinstance(value.type, TensorType):
                self.primitive(op)
            else:
                for group in groups:
                    if self.same_shape(value, next(iter(group.values()))):
                        group[value.id] = value
                        break
                else:
                    groups.append({value.id: value})
        for group in groups:
            outputs = tuple(
                v for v in group.values() if v.id not in self.available
            )
            if not outputs:
                continue
            try:
                operations, inputs = self.maps(outputs)
                step = kernels.elementwise(
                    self.name(), self.producers, inputs, outputs, self.options
                )
            except (kernels._UnsupportedError, TypeError, ValueError):
                for value in outputs:
                    if value.id not in self.available:
                        self.primitive(self.producers[value.id])
            else:
                self.append(step)

    def same_reduction(self, left, right):
        return (
            tuple(left.attrs["axes"]) == tuple(right.attrs["axes"])
            and bool(left.attrs["keepdims"]) == bool(right.attrs["keepdims"])
            and self.same_shape(left.inputs[0], right.inputs[0])
            and self.same_shape(left.outputs[0], right.outputs[0])
        )

    def depends(self, value, ids):
        if value.id in ids:
            return True
        op = self.producers.get(value.id)
        return (
            op is not None
            and value.id not in self.available
            and any(self.depends(v, ids) for v in op.external_inputs)
        )

    def reductions(self, first):
        reductions, region, reduced_ids = [], [], set()
        for op in self.graph.operations[self.positions[first]:]:
            if op.has_trait(OpTrait.HOST) and all(
                v.id in self.available for v in op.outputs
            ):
                continue
            if op.opcode == "core.constant" or _fusible(op):
                region.append(op)
            elif (
                op.is_category("reduction")
                and kernels.can_reduce(op)
                and self.same_reduction(op, first)
                and not any(self.depends(v, reduced_ids) for v in op.inputs)
            ):
                reductions.append(op)
                reduced_ids.update(v.id for v in op.outputs)
            else:
                break
        mapped = tuple(v for op in reductions for v in op.inputs)
        if any(
            op.function_name in {"min", "max", "nanmin", "nanmax"}
            for op in reductions
        ) and self.size_is(first.inputs[0], first.attrs["axes"], 0):
            for op in reductions:
                self.primitive(op)
            return
        try:
            pre, inputs = self.maps(mapped)
            if (len(inputs) > 1 or len(reductions) > 1) and self.size_is(
                first.outputs[0], range(first.outputs[0].type.ndim), 1
            ):
                # CuPy's CUB path requires one input and one output. Its
                # generic full reduction otherwise uses only one block.
                self.materialize(mapped)
                for op in reductions:
                    self.primitive(op)
                return
            # Shared tensor expressions must survive for consumers outside
            # this reduction group. Custom bodies can depend on element i.
            keep = [
                v
                for op in pre
                for v in op.outputs
                if op.opcode == "elementwise.custom_cuda"
                or v.id in self.final
                or any(
                    not _inside(use.user, pre) and use.user not in reductions
                    for use in v.uses
                )
            ]
            self.materialize(keep)
            pre, _ = self.maps(mapped)
            post, allowed = set(), set(reduced_ids) | self.available
            for op in region:
                if (
                    op.opcode != "elementwise.custom_cuda"
                    and _fusible(op)
                    and all(
                        v.id in allowed
                        or self.producers.get(v.id) is not None
                        and self.producers[v.id].opcode == "core.constant"
                        for v in op.inputs
                    )
                    and all(
                        v.id in reduced_ids
                        or not isinstance(v.type, TensorType)
                        for v in op.inputs
                        if v.id
                        not in {
                            result.id
                            for item in post
                            for result in item.outputs
                        }
                    )
                    and self.same_shape(op.outputs[0], first.outputs[0])
                    and self.depends(op.outputs[0], reduced_ids)
                ):
                    post.add(op)
                    allowed.update(v.id for v in op.outputs)
            candidates = [
                v
                for op in (*reductions, *sorted(post, key=self.positions.get))
                for v in op.outputs
            ]
            outputs = tuple(
                v
                for v in candidates
                if len(reductions) > 1
                and v.id in reduced_ids
                or v.id in self.final
                or any(use.user not in post for use in v.uses)
            )
            _, inputs = self.maps((*mapped, *outputs), reduced_ids)
            if not pre and not post and len(reductions) == 1:
                self.primitive(first)
                return
            step = kernels.reduction(
                self.name(),
                self.producers,
                inputs,
                outputs,
                reductions,
                self.options,
            )
        except (kernels._UnsupportedError, TypeError, ValueError):
            for op in reductions:
                self.primitive(op)
        else:
            self.append(step)

    def finish(self):
        # Front-load host values before looking for reduction post-maps.
        # Effectful host operations must stay after any preceding effects.
        hoisted, can_hoist_effects = set(), True
        for op in self.graph.operations:
            if (
                op.has_trait(OpTrait.HOST)
                and (
                    op.is_effect_free()
                    and not op.has_trait(OpTrait.MAY_RAISE)
                    or can_hoist_effects
                )
                and all(v.id in self.available for v in op.inputs)
            ):
                self.append(op)
                hoisted.add(op)
            elif not op.is_effect_free() or op.has_trait(OpTrait.MAY_RAISE):
                can_hoist_effects = False
        for op in self.graph.operations:
            if op in hoisted:
                continue
            if (
                op.opcode == "core.constant"
                or all(v.id in self.available for v in op.outputs)
                and op.is_effect_free()
            ):
                continue
            if _fusible(op):
                continue
            if op.is_category("reduction") and kernels.can_reduce(op):
                self.reductions(op)
            else:
                self.primitive(op)
        self.materialize(self.graph.outputs)
        if not self.changed:
            return self.graph
        return Graph(
            self.graph.name,
            self.graph.inputs,
            tuple(self.steps),
            self.graph.outputs,
            runtime_bindings=self.bindings,
        )


class CuPyBackend(GraphBackend):
    name = "cupy"

    def __init__(self, *, fast_math=False, nvrtc_options=(), cache_size=128):
        super().__init__(cache_size=cache_size)
        self.options = tuple(nvrtc_options)
        if fast_math:
            self.options += (
                "-ffast-math" if cp.cuda.runtime.is_hip else "--use_fast_math",
            )

    def transform(self, graph, runtime_inputs):
        graph = kernels.prepare_host_branches(graph)
        return _Planner(graph, self.options).finish()
