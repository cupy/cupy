"""Bind explicit storage writes to kernel destinations during lowering."""

from __future__ import annotations

from ..eager import FinalizationContext
from ..execution import Call, call_operation
from ..ir import Instruction, Value


def lower_write_buffers(graph):
    """Absorb adjacent writes without hiding effects in the interpreter.

    Destination buffers are extra SSA operands of execution.call. Its
    output_buffers attribute maps each result to its destination operand, or
    None for a fresh allocation. Escaping results keep independent storage.
    """
    if not any(op.opcode == 'memory.write' for op in graph.walk_operations()):
        return graph
    graph = graph.clone()
    context = FinalizationContext(graph.runtime_bindings)
    escaped = {v.id for v in graph.outputs}
    escaped.update(v.id for op in graph.walk_operations()
                   for region in op.regions for v in region.outputs)

    def lower(region, captures):
        available = captures | {v.id for v in region.arguments}
        operations = region.operations
        for position, op in enumerate(operations):
            if op.parent_region is None:
                continue
            for child in op.regions:
                lower(child, available)
            writes = []
            for following in operations[position + 1:]:
                if following.opcode != 'memory.write':
                    break
                writes.append(following)
            if (writes and not op.regions
                    and 'output_buffers' not in op.annotations):
                if op.opcode == 'execution.call':
                    call = graph.runtime_bindings[op.annotations['binding']]
                elif (op.is_category('elementwise')
                      and op.attrs.get('has_where')):
                    call = Call(op.finalize(context),
                                op.inputs, op.outputs, 'library',
                                f'// eager {op.opcode}', buffered=False,
                                masked=True)
                else:
                    call = None
                if call is not None and (call.buffered or call.masked):
                    destinations, absorbed = {}, []
                    results = {v.id: v for v in op.outputs}
                    for write in writes:
                        target, source = write.inputs
                        if (source.id not in results or source.id in escaped
                                or source.id in destinations
                                or target.id not in available
                                or any(target.id == v.id
                                       for v in destinations.values())
                                or any(use.user not in writes or use.index != 1
                                       for use in source.uses)):
                            # Keep the order of the remaining writes. Moving
                            # a later write before an unabsorbed one needs
                            # additional dependency/alias reasoning.
                            break
                        destinations[source.id] = target
                        absorbed.append(write)
                    if absorbed:
                        replacement = call_operation(
                            call, graph.runtime_bindings)
                        operands = list(op.inputs)
                        buffers = []
                        for result in op.outputs:
                            target = destinations.get(result.id)
                            buffers.append(None if target is None else
                                           len(operands))
                            if target is not None:
                                operands.append(target)
                        replacement = Instruction(
                            replacement.op,
                            operands,
                            tuple(Value(v.id, v.type) for v in op.outputs),
                            op.source,
                            annotations={**replacement.annotations,
                                         'output_buffers': tuple(buffers)})
                        region.insert(region.operations.index(op), replacement)
                        for write in absorbed:
                            write.erase()
                        for value, new in zip(op.outputs, replacement.outputs):
                            value.replace_all_uses_with(new)
                        op.erase()
            available.update(v.id for v in op.outputs)

    lower(graph.body, set())
    graph.validate()
    return graph
