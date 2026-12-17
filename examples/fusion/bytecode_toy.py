"""Matrix, fused expressions, a device loop, and ordered slice updates.

Run from the checkout: python -m examples.fusion.bytecode_toy
The complete function is a prepared multi-stage plan; relax() is one kernel.
"""
from __future__ import annotations

import cupy as cp
from cupy._core._fusion_bytecode import fuse


def relax(values, max_iter):
    """A scalar-output loop with a data-dependent exit, on the device."""
    for _ in range(max_iter):
        values = 0.75 * cp.tanh(values) + 0.1
        if cp.mean(values) > 0.25:
            break
    return cp.mean(values)


def toy(data, weights, max_iter=8):
    projected = data @ weights                  # Registered matrix boundary.
    values = cp.sin(projected) + 0.1 * projected  # Fused linear region.
    snapshot = values + 1                       # Preserve pre-write values.
    level = relax(values, max_iter)             # Prepared loop kernel.
    values[1:] = values[:-1]                    # Overlapping slice assignment.
    values[0] = level
    values -= level                            # Ordered in-place operation.
    return cp.tanh(values) + snapshot, level    # Fused region after mutation.


if __name__ == '__main__':
    data = cp.linspace(-1, 1, 65536 * 3, dtype=cp.float32).reshape(-1, 3)
    weights = cp.asarray([0.2, -0.5, 0.8], dtype=cp.float32)
    compiled = fuse(toy)

    # Check changing runtime parameters, zero iterations, and different exits.
    for shift, iterations in ((0., 8), (0., 0), (1., 3)):
        inputs = data + shift
        expected = toy(inputs, weights, iterations)
        actual = compiled(inputs, weights, iterations)
        for result, reference in zip(actual, expected):
            cp.testing.assert_allclose(result, reference,
                                       rtol=3e-5, atol=2e-6)

    report = compiled.diagnostics
    print('Matches eager CuPy; cached plan reused:', report['cache_hit'])
    print('Boundaries:', [b['operation'] for b in report['boundaries']])
    loop = next(b['plan'] for b in report['boundaries'] if b['plan'])
    print('Loop schedule:', loop['schedule'])
