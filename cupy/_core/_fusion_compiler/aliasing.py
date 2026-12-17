"""Demand-driven, per-invocation facts about logical array storage."""

from __future__ import annotations

import weakref

import cupy as cp


class AliasFacts:
    """Memoize concrete overlap queries without retaining array allocations."""

    def __init__(self):
        self._pairs = {}

    def clear(self):
        self._pairs.clear()

    def may_overlap(self, left, right):
        # NOTE(seberg): Consider reporting proven identity separately if that
        # simplifies callers. For now this is only a conservative Boolean.
        if left is right:
            return True
        x, y = (left, right) if id(left) < id(right) else (right, left)
        key = id(x), id(y)
        cached = self._pairs.get(key)
        if cached is None or cached[0]() is not x or cached[1]() is not y:
            cached = (weakref.ref(x), weakref.ref(y),
                      cp.may_share_memory(x, y))
            self._pairs[key] = cached
        return cached[2]


def storage_overlap(references, inputs, facts, checks):
    """Prove storage disjointness, recording only runtime assumptions used.

    Fresh allocations are disjoint without checks; views inherit their roots.
    Retaining a conservative barrier needs no assumption about runtime inputs.
    Without runtime inputs, distinct input roots may overlap.
    """
    positions = {v.id: i for i, v in enumerate(references.graph.inputs)}

    def may_overlap(left, right):
        required = set()
        for a in references.origins(left):
            for b in references.origins(right):
                if a == b:
                    return True
                if a not in positions or b not in positions:
                    continue
                if inputs is None:
                    return True
                i, j = sorted((positions[a], positions[b]))
                if facts.may_overlap(inputs[i], inputs[j]):
                    return True
                required.add((i, j))
        checks.update(required)
        return False

    return may_overlap


def matches_storage(checks, inputs, facts):
    return all(not facts.may_overlap(inputs[i], inputs[j])
               for i, j in checks)
