"""Input generation and workloads for the public reduction sweep."""

from __future__ import annotations

from dataclasses import dataclass

import cupy as cp


def add_one(x):
    return x + 1


def map_chain(x):
    return cp.tanh(cp.sin(x) * cp.cos(x) + x * 0.5)


def row_norm(x):
    return cp.sqrt((x * x).sum(axis=1) + 0.001)


def score(x):
    energy = (cp.exp(-cp.absolute(x)) * cp.sin(x)**2).sum(axis=1)
    mass = (1 / (1 + cp.exp(-x))).sum(axis=1)
    return cp.sqrt(energy) / (mass + 1)


def mapped_total(x):
    return cp.sum(cp.sin(x)) + 1


def method_total(x):
    return cp.sin(x).sum() + 1


def mapped_columns(x):
    return cp.sum(cp.sin(x), axis=0) + 1


def two_input_total(x, y):
    return cp.sum(cp.sin(x) * y) + 1


def allocation_mid(x):
    mapped = cp.sin(x) * x
    return cp.tanh(mapped + cp.ones_like(x)) * cp.cos(x)


@dataclass(frozen=True)
class Case:
    workload: str
    profile: str
    shape: tuple
    layout: str = 'C'
    dtype: str = 'float32'


def cases(sms):
    for count in (1, 128, 4096, 2**24, 2**26):
        for workload in ('add_one', 'map_chain'):
            yield Case(workload, f'n{count}', (count,))
    for profile, shape in (
        ('small', (64, 64)), ('large', (32768, 512)),
        ('xlarge', (65536, 1024)),
    ):
        for workload in ('row_norm', 'score', 'allocation_mid'):
            yield Case(workload, profile, shape)
    # The staged fallback uses a strict input-size comparison at 512 * SMs.
    for count in (128, 4096, 512 * sms - 1, 512 * sms, 512 * sms + 1,
                  2**18, 2**20, 2**24):
        yield Case('mapped_total', f'n{count}', (count,))
        yield Case('method_total', f'n{count}', (count,))
    # For long contiguous rows, the cutover is at one output group per SM.
    for groups in (16, sms - 1, sms, sms + 1, 512, 4096):
        yield Case('row_norm', f'groups{groups}', (groups, 8192))
    for layout in ('C', 'F', 'strided'):
        yield Case('row_norm', f'layout-{layout}', (128, 131072), layout)
        yield Case('mapped_columns', f'layout-{layout}', (131072, 128),
                   layout)
    for dtype in ('float16', 'float64'):
        yield Case('row_norm', f'wide-{dtype}', (128, 65536), dtype=dtype)
    yield Case('two_input_total', 'large', (2**24,))


def inputs(case):
    rng = cp.random.RandomState(42)
    shape = case.shape
    if case.layout == 'strided':
        shape = (*shape[:-1], shape[-1] * 2)
    # Positive, nontrivial inputs keep reduction comparisons well-conditioned
    # even when the order of accumulation changes. Keep half sums finite.
    x = (rng.random_sample(shape, dtype=cp.float32) * 0.4 + 0.1)
    if case.workload == 'row_norm' and case.dtype == 'float16':
        x *= 0.25
    x = x.astype(case.dtype, order=case.layout if case.layout == 'F' else 'C',
                 copy=False)
    if case.layout == 'strided':
        x = x[..., ::2]
    if case.workload == 'two_input_total':
        return x, rng.random_sample(shape, dtype=cp.float32)
    return (x,)
