"""Contracts for structured scalar-controlled while operations."""

from __future__ import annotations
from .traits import OpTrait


def is_host_control(operation):
    return operation.annotations.get("predicate") == "host" and all(
        child.has_trait(OpTrait.HOST)
        or child.opcode == "core.constant"
        or is_host_control(child)
        for region in operation.regions
        for child in region.operations
    )


def has_host_effects(operation):
    """Whether a region can execute observable host work or host exceptions."""
    pending = [operation]
    while pending:
        item = pending.pop()
        if item.has_trait(OpTrait.HOST) and (
            not item.is_effect_free() or item.has_trait(OpTrait.MAY_RAISE)
        ):
            return True
        pending.extend(
            child for region in item.regions for child in region.operations
        )
    return False


def verify_if(operation):
    for region in operation.regions:
        if region.arguments or len(region.outputs) != len(operation.outputs):
            raise ValueError("if branches must yield the result arity")
        if any(
            (
                left.type.canonical() != right.type.canonical()
                for left, right in zip(region.outputs, operation.outputs)
            )
        ):
            raise ValueError("if branch results must retain their types")


def verify_for(operation):
    count = len(operation.outputs)
    region = operation.regions[0]
    if (
        len(operation.inputs) < 3 + count
        or len(region.arguments) != count + 1
        or len(region.outputs) != count
    ):
        raise ValueError("for carried-state arity mismatch")
    if (
        not isinstance(operation.attrs["static_step"], int)
        or not operation.attrs["static_step"]
    ):
        raise ValueError("for static_step must be a nonzero integer")
    for values in zip(
        operation.inputs[3: 3 + count],
        operation.outputs,
        region.arguments[1:],
        region.outputs,
    ):
        if any(
            value.type.canonical() != values[0].type.canonical()
            for value in values[1:]
        ):
            raise ValueError("for carried state must retain its type")


def verify_while(operation):
    count = len(operation.outputs)
    if not count or len(operation.inputs) < count:
        raise ValueError(
            "while requires an initial operand per carried result"
        )
    condition, body = operation.regions
    if len(condition.outputs) != 1 or len(body.outputs) != count:
        raise ValueError(
            "while condition must yield one predicate "
            "and body must yield carried state"
        )
    for region in (condition, body):
        if len(region.arguments) != count:
            raise ValueError(
                "while region argument arity must match carried state"
            )
    for values in zip(
        operation.inputs[:count],
        operation.outputs,
        condition.arguments,
        body.arguments,
        body.outputs,
    ):
        if any(
            value.type.canonical() != values[0].type.canonical()
            for value in values[1:]
        ):
            raise ValueError("while carried state must retain its type")
