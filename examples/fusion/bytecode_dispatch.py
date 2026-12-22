"""Run with python -m examples.fusion.bytecode_dispatch from the checkout."""
from __future__ import annotations

import cupy as cp
from cupy._core._fusion_bytecode import fuse
from examples.fusion.bytecode_iteration import sigma_clipped_mean


def pipeline(data, weight):
    return sigma_clipped_mean(cp.sin(data @ weight)) * 2


def matrix_iterations(data, weight, steps):
    for _ in range(steps):
        data = cp.sin(data @ weight) + data
    return data


def update(data):
    previous = data + 1
    data[1:] = data[:-1]
    return previous, data


if __name__ == '__main__':
    data = cp.linspace(-1, 1, 65536, dtype=cp.float32).reshape(-1, 2)
    weight = cp.asarray([0.5, 0.25], dtype=cp.float32)
    compiled = fuse(pipeline)
    cp.testing.assert_allclose(compiled(data, weight), pipeline(data, weight),
                               rtol=3e-5, atol=2e-6)
    boundaries = compiled.diagnostics['boundaries']
    print('pipeline boundaries:', [b['operation'] for b in boundaries])
    matrix = cp.eye(4, dtype=cp.float32)
    repeat = fuse(matrix_iterations)
    cp.testing.assert_allclose(repeat(matrix, matrix, 3),
                               matrix_iterations(matrix, matrix, 3))
    print('expanded iterations:', repeat.diagnostics['expanded_iterations'])
    actual, reference = cp.arange(10), cp.arange(10)
    for result, expected in zip(fuse(update)(actual), update(reference)):
        cp.testing.assert_array_equal(result, expected)
    print('ordered overlapping mutation: passed')
