"""Workloads and input variants for public fusion benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import cupy as cp


def score(x):
    energy = (cp.exp(-cp.absolute(x)) * cp.sin(x)**2).sum(axis=1)
    mass = (1 / (1 + cp.exp(-x))).sum(axis=1)
    return cp.sqrt(energy) / (mass + 1)


def envelope(x):
    return cp.exp(-cp.absolute(x))


def wave(x, scale):
    return cp.sin(x) * scale + cp.cos(x)


def nested_chain(x, scale):
    return cp.sqrt(envelope(x) + wave(x, scale)**2)


def boolean_branch(x, flag):
    if flag:
        return cp.sin(x) * cp.cos(x) + x * 2
    return cp.tanh(x) * cp.exp(-x)


def shape_branch(x):
    if x.shape[1] <= 128:
        return cp.sin(x) * cp.cos(x) + x
    return cp.tanh(x) * envelope(x)


def conditional_allocation(x, flag):
    if flag:
        bias = cp.full(x.shape, 0.25, dtype=x.dtype)
        return cp.sin(x + bias) * cp.cos(x) + x * x
    return cp.tanh(x) * cp.exp(-x)


def shaped_allocation(x):
    bias = cp.zeros((x.shape[0], 1), dtype=x.dtype)
    return cp.sin(x + bias) * cp.cos(x) + x


def multiple_outputs(x):
    sine = cp.sin(x)
    return sine * sine + sine, cp.cos(x) - sine


class Transform:
    def __init__(self, scale, bias):
        self.scale, self.bias = scale, bias

    def helper(self, x):
        return cp.sin(x) * self.scale

    def apply(self, x):
        return cp.tanh(self.helper(x) + self.bias) * cp.cos(x)


@dataclass
class Case:
    name: str
    function: object
    arguments: tuple


def cases(x):
    for label, typ in (('numpy', np.float32), ('python', float)):
        values = tuple((x, typ(s)) for s in (0.25, 0.75, 0.5))
        yield Case(f'nested_{label}_scalars', nested_chain, values)
    flags = tuple((x, flag) for flag in (True, False))
    yield Case('boolean_alternating', boolean_branch, flags)
    yield Case('allocation_alternating', conditional_allocation, flags)
    if x.size >= 512 and x.size % 512 == 0 and x.flags.c_contiguous:
        narrow, wide = x.reshape(-1, 64), x.reshape(-1, 512)
        yield Case('shape_alternating', shape_branch, ((narrow,), (wide,)))
    yield Case('shaped_allocation', shaped_allocation, ((x,),))
    bias = cp.linspace(-0.1, 0.2, x.shape[1], dtype=x.dtype)
    models = (Transform(np.float32(0.5), bias),
              Transform(np.float32(0.75), -bias))
    yield Case('instance_alternating', Transform.apply,
               tuple((model, x) for model in models))
    yield Case('multiple_outputs', multiple_outputs, ((x,),))
