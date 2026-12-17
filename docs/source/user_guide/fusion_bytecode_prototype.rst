Bytecode fusion prototype
=========================

``cupy.fuse`` analyses Python bytecode, inlines supported Python callees and
partitions GPU work into compiled regions and ordered calls to CuPy routines.

Usage
-----

From a built CuPy checkout::

    import cupy as cp
    @cp.fuse
    def score(x):
        energy = (cp.exp(-abs(x)) * cp.sin(x)**2).sum(axis=1)
        mass = (1 / (1 + cp.exp(-x))).sum(axis=1)
        return cp.sqrt(energy) / (mass + 1)

    x = cp.ones((4096, 64), dtype=cp.float32)
    report = score.explain(x)  # No user execution, allocation or CUDA compilation
    result = score(x)
    print(score.diagnostics)
    score.clear_cache()

``@cp.fuse``, ``@cp.fuse()``, ``@cp.fuse(kernel_name='name')`` and
``cp.fuse(function)`` all use the bytecode frontend. Diagnostics include
generated Python source, operations,
callees, branch guards, allocation locations, analysis time, selected backends,
and failures. ``explain`` can populate analysis/plan caches but never calls the
user function or runs its operations. CUDA compilation remains lazy. Kernel
launch counts are explicitly unknown; a compiled region is not a launch count.
Phase-specific CUDA compilation timing is not yet implemented.

Experimental Core IR backend
----------------------------

Use ``@cp.fuse(backend='core_ir')`` to try the Core IR compiler for
read-only numerical regions. The host executor still schedules allocation,
library calls and writes in source order. Runtime scalar parameters and
operations without a Core IR resolver use the existing fusion path. Python
and NumPy scalar literals can appear in eligible array expressions.

``explain()`` identifies regions eligible for Core IR before any GPU work
runs. Each region prepares and caches an executable using the concrete
shapes and dtypes passed to it at runtime. Changing only an array's extent
can reuse the outer host plan and still require preparing a new region
executable. Use ``clear_cache()`` to discard both levels.

Branches, allocation, and Python callees
---------------------------------------

This example calls an ordinary, undecorated Python helper. Its bytecode is
analysed recursively and its arithmetic is inlined into the caller's region::

    def wave(x, bias):
        return cp.sin(x + bias) * cp.cos(x)

    def adjusted(x, use_bias):
        if x.shape[0] <= 8:
            return cp.tanh(x)
        if use_bias:
            bias = cp.ones_like(x)
            return wave(x, bias)
        return wave(x, 0)

    compiled = cp.fuse(adjusted)
    x = cp.linspace(-1, 1, 160_000_000, dtype=cp.float32)

    a = compiled(x, True)      # Allocate bias, then execute one fused region
    b = compiled(x, False)     # Inline wave without allocating bias
    c = compiled(x[:4], True)  # Select tanh; neither allocate nor analyse wave

The helper is defined outside ``adjusted``: this demonstrates a nested call,
not runtime function creation inside the compiled body. Function creation is
not currently supported. Repeated analysis of ``wave`` reuses its identity
cache entry. Selected boolean/shape paths have separate guarded plans, and
allocation still happens on every execution of the applicable path.

Architecture
------------

The frontend follows a selected path through ``dis`` instructions, representing
numerical work as operation/value nodes. It inlines supported Python callees
without executing them. Operation classes own identity matching, accepted
keywords, and implementation emission. Only registered CuPy operations enter
the generated region functions; arbitrary Python callbacks are rejected.

The executor is also a generated Python function, so warm calls do not replay
the bytecode interpreter or execute a general instruction dispatch loop.
Allocations are explicit host calls between numerical regions. Each numerical
region is compiled through CuPy's array-tracing kernel backend.
Runtime errors propagate without replaying the region or original function.
Fusion thread-local state is restored after tracing.
Calls without CuPy inputs execute the original function. When analysis raises
an unsupported-operation error, the public decorator can run the original
function once before any compiled operation has run. ``explain`` reports the
compiler's refusal directly. Unsupported array truth tests also raise during
execution.

For multiple reductions, the initial partitioner splits after each reduction.
This avoids the grid-synchronized multi-reduction path for the score example.
It is a simple heuristic, not a scheduling cost model. Single-reduction
functions can retain their post-map in the same region. Straight-line regions
reuse the existing CUDA code generators and reductions; the iterative frontend
below has a small dedicated CUDA emitter.

With CUB enabled, the tracing backend can combine a compatible map, a
single-axis reduction, and a scalar post-map in one ``ReductionKernel``.
For two-dimensional inputs with sufficiently long reductions, this uses
CUB's block reducer along a contiguous reduction axis or a stride-aware
kernel on a noncontiguous view. Large contiguous one-dimensional inputs use
CUB's two-pass full reduction. These paths read directly from the input
without allocating an array for the mapped values.

Literal squares and fallback scheduling
--------------------------------------

Array powers with a literal Python integer exponent of 2 use ``square``
instead of the general ``power`` ufunc. Boolean arrays retain the int64
promotion of ``ndarray.__pow__``. Runtime exponents are not specialized by
value. The device-loop emitter also lowers literal squares to multiplication.
Reduction dtype/rank inference lets this apply through reduced means; arrays
used in broadcasting, such as column means, are computed before higher-rank
consumers instead of being recomputed for every input element.

The tracing fallback backend sizes CUDA grids from the active device's SM
count and the compiled kernel's occupancy, with a cap for small input work.
When a large reduction has fewer output groups than SMs, its output-driven
fused reduction cannot use the whole device. That execution switches to
ordinary parallel CuPy reductions between fused elementwise stages. The same
staging path handles devices without cooperative launch support; it is also
used for multi-stage execution on HIP. Device limits are cached per device,
while the scheduling decision remains dependent on the current input shape.
Staged CUDA signatures distinguish ranks, contiguity and index widths.

This uses the existing reduction implementations and their dtype, axis and
stream handling rather than introducing a device-specific reduction tree.
A frontend region may use more than one CUDA kernel.

Supported subset
----------------

* Read-only numerical expressions using single-output CuPy namespace ufuncs,
  including inverse/hyperbolic trig, ``arctan2``, ``isnan``, ``isinf``,
  ``isfinite`` and logical operations, and ``sum``, ``prod``, ``min``, ``max``,
  ``all``, and ``any``. Ufunc identities are discovered once at import and
  dispatched through a dictionary; aliases share their canonical operation.
  Multi-output ufuncs such as ``modf`` and ``frexp`` remain unsupported.
  Reduction options must be static. Array reduction methods normalize to
  their registered CuPy operations.
* Statically resolved Python callees, including definitions without source.
  Recursive call cycles are rejected.
* Positional/keyword/default argument binding, fixed tuples, and ordinary
  instance methods declared with ``@fuse``. Method receivers conventionally
  use the first parameter name ``self``. Numerical instance attributes are
  read again on each execution; methods are analysed by their underlying
  class function definition, including overrides.
* Branches controlled by input booleans or supported input-array metadata
  predicates, including shape comparisons, dtype comparisons, and
  ``dtype.kind`` comparisons. Host membership predicates support ``in`` and
  ``not in`` with strings, tuples, and frozensets of primitive literals.
  These predicates use host metadata without device string operations. The
  selected branch alone is analysed. Guard outcomes are checked at dispatch,
  allowing shape-dependent variants under the same dtype/ndim key.
* ``empty``, ``zeros``, ``ones``, ``full`` and their ``_like`` variants, using
  supported host shape arguments or input-array metadata. Allocations remain
  at runtime and inside their selected branch. Initialization is delegated to
  the original constructor rather than fused with its consumer.

NumPy arrays, numerical subclasses, properties and custom attribute hooks
are outside the compiler's input model. Single-output ufunc calls with an
array ``out`` become ordered CuPy calls. Exceptions,
generators, coroutines, recursive calls, dynamic call resolution and arbitrary
callbacks are explicitly excluded from the compiler's scope.
Metadata of computed intermediate arrays, variadic signatures and discarded
arithmetic regions are
also outside the subset. A scalar-only region invokes its registered CuPy
operations directly. Pure Python numeric binary expressions use Python
operators and keep their scalar types.
The frontend accepts CPython 3.11--3.14; runtime validation currently covers
3.14 only. It does not use CPython frame hooks.

Analysis-time dispatch and composition
--------------------------------------

The operation registry distinguishes fusible operations from ordered library
boundaries. The emitter flushes numerical regions at a boundary, invokes the
known implementation on the current stream, and resumes fusion afterwards.
The initial library set includes ``matmul``/``@``, ``dot``, ``tensordot``,
``reshape``, ``transpose``/``.T``, ``ascontiguousarray``, ``mean``, ``std``,
``linalg.solve``, ``linalg.inv``, ``linalg.cholesky``, ``linalg.norm`` and
one-dimensional ``fft.fft``/``fft.ifft``. This is an explicit registry, not
permission to call arbitrary functions found in the CuPy namespace.

Statically resolved numerical helpers are first analysed inline. If a helper
requires the iterative frontend, analysis prepares that kernel as a boundary
instead. For example, ``sigma_clipped_mean(cp.sin(data @ weight))`` composes a
matrix-library call, a fused linear region and a cooperative loop kernel.
Preparing such a helper uses dtype/rank metadata rather than evaluating CuPy
operations or allocating sample arrays. Initial computed-argument typing covers
registered elementwise operations, 1D/2D ``matmul``/``dot`` and basic indexing;
other combinations are rejected explicitly. Source-free functions still work.

Indexing, slice assignment and ``+=``/``-=``/``*=``/``/=`` on arrays are ordered
boundaries delegated to native CuPy, including for strided inputs.
Pending expressions are materialized before a write; views retain native
aliasing, overlapping assignments use CuPy's implementation, and errors
preserve preceding effects without replay. General indexed writes inside a
cooperative device loop are not implemented.

On CPython 3.14, a straight-line ``range(steps)`` loop in the decorated
function can reuse a compiled body when ``steps`` is a Python integer argument
and the body updates an array through indexed assignment, an in-place
operator, or a ufunc with ``out=``. The body can swap existing buffers of
matching dtype and rank. Other bindings from before the loop must retain
their values, and the body cannot branch or depend on analysis-time guards.
Each iteration runs in order on the current stream. Changing the step
count reuses the plan. The :ref:`heat equation use case <fusion_heat_equation>`
shows a double-buffered stencil using ordinary slices and zero-valued
ghost cells.

On CUDA, the compiler can put the entire loop into one kernel when its
body is one slice assignment over disjoint, equal-length 1D float32 or
float64 buffers, with optional swapping of the destination and one other
buffer. The slice bounds are static with unit step. Supported arithmetic
is addition, subtraction, multiplication, and true division. A per-element
loop keeps its state in registers when every operand uses the destination
index. An offset read from the buffer written on a previous iteration
requires a barrier between steps. Reads at an offset from an immutable
buffer need no barrier. A shifted read from the current destination
requires a snapshot, so it uses the host plan. Runtime shape and overlap
checks also select the host plan when necessary. ``explain`` reports the
device loop under the ``host_range`` boundary.

Other short host-known ``range`` loops containing library operations can be
expanded during analysis, up to 32 total iterations. Input integer bounds
are guarded for these plans. Library calls in device-dependent loops remain
unsupported. Ordinary device loops continue to use the single-kernel path
described below. Dispatch occurs at analysis;
cached ``score`` calls acquire no extra runtime dispatcher. See
``examples/fusion/bytecode_dispatch.py`` for runnable compositions.

Single-kernel iteration prototype
--------------------------------

On CPython 3.14, ``cupy.fuse`` also tries a CUDA bytecode
lowering when the straight-line frontend refuses a function. The target is one
scalar-output kernel for element counting and iterative sigma clipping, as
shown in ``examples/fusion/bytecode_iteration.py``. This path emits device jumps,
loops and reductions directly, rather than calling CuPy operations in a
host loop. Analysis does not execute the original function or compile CUDA.

An element loop can conditionally add independent contributions to a
zero-initialized scalar accumulator. Threads visit disjoint input elements and
combine their accumulators before returning. Reading the running accumulator
in a predicate, breaking out of element iteration, and returning an element
local are rejected because these depend on sequential iteration order.

Uniform ``range(stop)`` loops support conditions and ``break`` based on device
reductions. Boolean indexing of the input becomes a virtual filtered view:
``len``, ``mean`` and population ``std`` visit selected values without allocating
or compacting a variable-length array. Selection is snapshotted when a view is
stored, so subsequent mask updates do not change that view. ``all`` supplies
convergence tests. Masks and temporary selection storage are allocated before
launch and reused across iterations; initializing and updating them happens in
the same kernel. Sigma clipping uses three boolean workspace arrays.

This deliberately limited implementation accepts one one-dimensional input
array, Python scalar parameters, and produces a zero-dimensional
CuPy output. In particular, counting returns a device int64 scalar instead of
reading a Python integer back to the host. Integer, float32 and float64 inputs
and strided views are supported; float16 and complex inputs are excluded.
Array results, input mutation, general indexing and loop-carried element
dependencies remain unsupported inside this device kernel. Local input-array
rebinding with unchanged dtype uses reusable workspace, leaving the caller's
input unchanged; it cannot be combined with filtered views. Registered basic
arithmetic and ``sin``, ``cos``, ``tan``, ``exp``, ``log``, ``sqrt`` and ``tanh``
can occur inside device loops. The explicit device-math table also covers
inverse/hyperbolic trig, binary ``arctan2``/``hypot``, logarithm/exponential
variants, and ``isnan``/``isinf``/``isfinite``/``signbit``. This emitter uses
registered CUDA scalar math functions, rather than assuming every namespace
ufunc has a device-loop lowering. Reduction order can
change floating-point rounding and, near a clipping threshold, mask decisions.

Scheduling is confined to iterative plans; cached straight-line calls such as
``score`` do not invoke this scheduler. Inputs up to 16,384 elements use an
ordinary launch of one block of 256 threads. Larger inputs use a cooperative
grid when the device supports it, otherwise retaining the one-block schedule.
The initial heuristic assigns about 4,096 elements per block and caps the grid
at one block per SM, bounded by the compiled kernel's occupancy. Device
capabilities, occupancy and compiled variants are cached; input size remains
dynamic under the same dtype/ndim plan.

Each function body has a sequence of phases. Dense array passes and element
iteration retain the same grid-stride ownership, so an element is read by the
thread that wrote it and these phases need no barriers. Reductions first
combine thread values within each block, then publish block partials into
scratch storage and synchronize the grid. Every block computes the same
result before continuing. A second barrier protects scratch reuse. Counting
needs this collective only at the end; sigma clipping needs collectives inside
each iteration for statistics and convergence. All blocks take the same
reduction-dependent branches and loop exits. This preserves one kernel launch
without a host-controlled iteration loop or an initialization kernel.

Sigma clipping retains three boolean workspace arrays. Multi-block execution
also allocates eight bytes of reduction scratch per block, reused for all
reductions. Single-block calls need no reduction scratch or cooperative launch.
``explain`` includes generated CUDA, phase descriptions, workspace count and
the planned launch count. After execution, ``diagnostics['schedule']`` describes
the selected device, block count and reduction scratch size. CUDA graph tests
check the actual launch structure. The heuristic is intentionally simple;
cooperative launches and global barriers can cost more than one-block execution
near the crossover.

Caching and scalar policy
-------------------------

Each wrapper owns an analysis cache keyed by ``id(function)``. Strong function
references prevent accidental reuse of an identity after garbage collection.
Stable function definitions reuse analysis; lambdas and dynamic functions
recreated on every call do not share entries merely because their code matches.

Plan selection uses numerical dtype/ndim, Python scalar origin, boolean values,
receiver class, and metadata-predicate outcomes. Numerical scalar values are
runtime inputs. The existing backends retain their own kernel/shape caches.
Changing an array's shape does not freeze an observed host allocation shape.

There are no automatic dependency guards for replaced code, defaults, global
or closure bindings, class definitions, or operation registrations. Call
``clear_cache()`` on each affected root wrapper after such changes. This clears
both its plans and its transitive callee analyses. Changing ordinary numerical
argument values or stored numerical attribute values does not require clearing;
changing an attribute's structural role does.

Python scalar types stay weak for backend promotion, while NumPy scalars
retain their explicit dtypes. Device scalar representations include int64,
float64, complex128 and bool. Input integer conversion can raise on values
outside int64. Host Python arithmetic retains its native semantics.

Arithmetic follows the executing CUDA implementation. NumPy warnings and
``seterr`` callbacks are not emulated. No arithmetic is evaluated to discover
errors during analysis; CUDA may produce NaN/Inf instead of host exceptions.
No additional range checks emulate Python arbitrary-precision arithmetic.

Testing
-------

From a built CUDA checkout::

    python -m pytest -q tests/cupy_tests/core_tests/test_fusion_bytecode*.py \
        tests/cupy_tests/core_tests/test_fusion_scheduling.py
