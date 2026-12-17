"""A 1-D heat equation with zero-valued ghost cells and two buffers."""
from __future__ import annotations

import cupy as cp


@cp.fuse
def solve_heat_equation(src, dst, timesteps, k):
    """Update two nonoverlapping 1-D buffers with matching shape and dtype.

    Both buffers include one zero-valued ghost cell at each end.
    """
    for _ in range(timesteps):
        left = src[:-2]
        center = src[1:-1]
        right = src[2:]
        dst[1:-1] = center + k * (left - 2 * center + right)
        src, dst = dst, src
    return src


if __name__ == '__main__':
    src = cp.zeros(4098, dtype=cp.float32)
    src[1025:3073] = 1
    dst = cp.zeros_like(src)
    solution = solve_heat_equation(src, dst, 101, 0.25)
    print(solution[1021:1030])
