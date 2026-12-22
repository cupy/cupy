"""Compilation and caching shared by graph-transforming backends."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock

from ..execution import Executable
from .buffers import lower_write_buffers


def _build_executable(backend, graph, runtime_inputs):
    graph.validate()
    transformed = backend.transform(graph, runtime_inputs)
    transformed.validate()
    for before, after in ((graph.inputs, transformed.inputs),
                          (graph.outputs, transformed.outputs)):
        if tuple(v.canonical() for v in before) != tuple(
                v.canonical() for v in after):
            raise ValueError('backend transform changed the graph boundary')

    transformed = lower_write_buffers(transformed)
    return Executable(graph, transformed, backend.name)


def compile_graph(backend, graph, runtime_inputs):
    """Cache a graph rewrite and construct its shared executable.

    The key is the structural hash, which carries the extents a plan was
    made for, so an entry answers for the shapes it was built from and
    for no others. It used to be a coarse key that several plans could
    sit behind, chosen between by a shape predicate evaluated per call;
    extents in the type are what made that unnecessary.
    """
    key = (graph.structural_hash,
           tuple((key, value.cache_key)
                 for key, value in graph.runtime_bindings.items()))
    cache = backend._cache
    result = cache.get(key)
    if result is not None:
        result.cache_hit = True
        try:
            cache.move_to_end(key)
        except KeyError:
            # A concurrent miss may have evicted this entry. The local
            # reference is still valid for this call.
            pass
        return result
    candidate = _build_executable(backend, graph, runtime_inputs)
    result = cache.setdefault(key, candidate)
    if result is not candidate:
        result.cache_hit = True
    if len(cache) > backend.cache_size:
        evicted = []
        with backend._cache_lock:
            while len(cache) > backend.cache_size:
                evicted.append(cache.popitem(last=False))
        # Drop executables outside the lock: finalizers can run Python.
        del evicted
    return result


class GraphBackend:
    """Rewrite supported regions, preserving remaining semantic operations.

    Transforms must not execute captured operations or mutate the input graph.
    Returned graphs preserve the input/output ABI and effect order. This base
    supplies shared execution preparation and bounded executable caching.
    Leave operations that cannot be compiled in the returned graph; their
    finalizers supply reference execution.

    ``transform`` is handed the runtime inputs, and **nothing in the tree
    reads them any more**: a graph states the extents it was built from,
    so planning is a question about the graph alone. They are still
    passed because a backend outside the tree may want the arrays, and
    because ``registry.prepare_graph`` does read them -- it asks the
    arrays themselves whether two inputs overlap.
    """

    def __init__(self, *, cache_size=128):
        self.cache_size = int(cache_size)
        if self.cache_size < 0:
            raise ValueError('cache_size must be nonnegative')
        self._cache = OrderedDict()
        # Keyed by the optimized graph. The registry keeps a second table
        # in front of this one, keyed by what a region is before it is
        # built, so that a repeat call reaches an executable without
        # building a graph to hash; this one still answers for a region
        # that is new but optimizes to something already compiled, and
        # for callers that reach compile() directly.
        self._traced = OrderedDict()
        self._cache_lock = Lock()

    def clear_cache(self):
        # In-flight compilations retain the old dictionary; they cannot
        # repopulate the newly cleared cache.
        self._cache = OrderedDict()
        self._traced = OrderedDict()

    def compile(self, graph, runtime_inputs):
        """Convenience entry to the shared compiler, not a backend hook."""
        return compile_graph(self, graph, runtime_inputs)
