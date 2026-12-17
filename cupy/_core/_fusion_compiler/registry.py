"""Backend selection and fixed Core IR compilation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from threading import RLock
from typing import Any
from collections.abc import Callable

from cupy import _util

from .aliasing import AliasFacts, matches_storage
from .ir import Graph
from .optimizer import OptimizationReport, optimize_core
from .backends.base import (
    GraphBackend, compile_graph as compile_backend_graph,
)
from .execution import Executable
from .backends.cupy import CuPyBackend
from .backends.eager import EagerBackend


_lock = RLock()
_backends: dict[str, Callable[..., GraphBackend] | GraphBackend] = {}


def compile_graph(
    backend: GraphBackend,
    graph: Graph,
    runtime_inputs: tuple[Any, ...],
) -> Executable:
    """Clean up Core IR once, then rewrite and compile for the backend."""
    return prepare_graph(graph, runtime_inputs).compile(
        backend, runtime_inputs)


def compile_region(backend, builder, outputs, runtime_inputs):
    """Compile what was just built, and say what it assumed about storage.

    Storage simplification asks the arrays themselves whether two inputs
    overlap, so a plan is only this call's plan while the answers it
    recorded still hold; ``storage_checks`` names the pairs it assumed
    disjoint, and a graph without aliasable writes records none.
    """
    prepared = prepare_graph(builder.finish(outputs), runtime_inputs)
    return (prepared.compile(backend, runtime_inputs),
            prepared.storage_checks)


def recall_region(backend, key):
    """The plan this region compiled to before, if it has run before.

    The key is what the region *is* -- its calls, as positions -- rather
    than a hash of the IR it becomes, so reaching this costs no graph.

    **It cannot be unhashable by the time it gets here**, and no longer
    guards against one. A region key names the resolution the calls
    walked to and adds extents, constants and the outputs, none of
    which is anything but an integer, a string or a ``CScalar`` -- and
    the walk itself refuses an edge it cannot hold as it is used, which
    is where a configuration a dictionary cannot take is caught. This
    used to answer a miss instead, which was correct and cost a silent
    24x.
    """
    return backend._traced.get(key)


def usable_plan(plan, runtime_inputs):
    """Whether a remembered plan still holds for these arrays."""
    return not plan.storage_checks or matches_storage(
        plan.storage_checks, runtime_inputs, AliasFacts())


def remember_region(backend, key, executable, storage_checks, permutation):
    cache = backend._traced
    cache[key] = TracedPlan(executable, storage_checks, permutation)
    if len(cache) > backend.cache_size:
        evicted = []
        with backend._cache_lock:
            while len(cache) > backend.cache_size:
                # Oldest rather than least recently used: one entry per
                # distinct trace is few enough that recency has nothing to
                # say that insertion order does not.
                evicted.append(cache.popitem(last=False))
        # Drop executables outside the lock: finalizers can run Python.
        del evicted


@dataclass(frozen=True)
class TracedPlan:
    """An executable, what it assumed, and where its inputs come from.

    ``permutation`` is the one thing a region cannot work out for itself.
    The graph's inputs are in the order the build placed them, which is
    not the order the region's operands were first seen in, so a run that
    builds nothing needs the correspondence recorded by the run that did.
    """

    executable: Executable
    storage_checks: tuple
    permutation: tuple


def prepare_graph(graph, runtime_inputs, *, alias_facts=None,
                  preserve_outputs=False):
    """Return optimized IR and the storage assumptions needed to reuse it."""
    checks = set()
    graph, report = optimize_core(
        graph, runtime_inputs=runtime_inputs, alias_facts=alias_facts,
        checks=checks, preserve_outputs=preserve_outputs)
    return PreparedGraph(graph, tuple(sorted(checks)), report)


@dataclass(frozen=True)
class PreparedGraph:
    """One pre-backend result; compilation consumes this graph directly."""

    graph: Graph
    storage_checks: tuple
    optimization_report: OptimizationReport

    def compile(self, backend, runtime_inputs):
        if not isinstance(backend, GraphBackend):
            raise TypeError('backends must derive from GraphBackend')
        # Execution and caching are shared services. Backend extensions only
        # rewrite graphs; they do not replace the executable implementation.
        executable = compile_backend_graph(backend, self.graph, runtime_inputs)
        executable.metadata.setdefault(
            "core_optimization", asdict(self.optimization_report))
        return executable


def register_backend(
    name: str,
    backend: Callable[..., GraphBackend] | GraphBackend,
    *,
    replace: bool = False,
) -> None:
    """Experimentally register a graph backend; this API is unstable."""
    if not isinstance(backend, GraphBackend) and not callable(backend):
        raise TypeError('backends must derive from GraphBackend')
    _util.experimental('cupy._core._fusion_compiler.registry.register_backend')
    with _lock:
        if not replace and name in _backends:
            raise KeyError(f"backend {name!r} is already registered")
        _backends[name] = backend


def _cupy_backend(**kwargs):
    return CuPyBackend(**kwargs)


def _eager_backend(**kwargs):
    return EagerBackend(**kwargs)


def _register_builtin_backends():
    with _lock:
        _backends.setdefault("cupy", _cupy_backend)
        _backends.setdefault("eager", _eager_backend)


def get_backend(name: str = "cupy", **kwargs: Any) -> GraphBackend:
    _register_builtin_backends()
    with _lock:
        try:
            candidate = _backends[name]
        except KeyError as error:
            raise KeyError(f"unknown backend {name!r}") from error
    if isinstance(candidate, GraphBackend):
        if kwargs:
            raise TypeError(
                f"backend instance {name!r} does not accept options")
        return candidate
    backend = candidate(**kwargs)
    if not isinstance(backend, GraphBackend):
        raise TypeError('backends must derive from GraphBackend')
    return backend


def available_backends() -> tuple[str, ...]:
    _register_builtin_backends()
    with _lock:
        return tuple(sorted(_backends))
