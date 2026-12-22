"""Compare public CuPy fusion entry points from separately built checkouts."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import cupy as cp
import numpy as np
from cupy._core import _accelerator, _fusion_kernel

import _reduction_cases as sweep
from examples.fusion import _bytecode_benchmark_cases as examples


ROOT = Path(__file__).resolve().parents[2]
ITERATION = ROOT / 'examples/fusion/bytecode_iteration.py'


def iteration_workloads():
    # The historical example imports the bytecode module absent from main.
    module = ast.parse(ITERATION.read_text(), filename=str(ITERATION))
    names = {'filter_agg', 'sigma_clipped_mean'}
    module.body = [node for node in module.body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'cp': cp}
    exec(compile(module, str(ITERATION), 'exec'), namespace)
    return {name: namespace[name] for name in names}


def chain(x):
    for _ in range(5):
        x = x * 0.75 + 0.125
    return x


def mapped_sum(x):
    return cp.sum(cp.sin(x) * 0.5 + x, axis=-1)


def axis0_sum(x):
    return cp.sum(cp.sin(x) * 0.5 + x, axis=0)


def minmax(x):
    mapped = cp.sin(x) + x
    return cp.min(mapped, axis=-1), cp.max(mapped, axis=-1)


def softmax(x):
    exp = cp.exp(x - cp.max(x, axis=-1, keepdims=True))
    return exp / cp.sum(exp, axis=-1, keepdims=True)


def scan(x):
    return cp.cumsum(x * 0.5 + 0.125, axis=-1) * 0.25


def _host_scale(x):
    return x * 1.5 + 2.


def host_branch_helper(x, flag=True, scale=2.5):
    if flag:
        return x * _host_scale(scale)
    return x + _host_scale(scale)


def broadcast_reduction(x):
    return (x - cp.mean(x, axis=0))**2


def matmul_epilogue(x, w):
    return cp.tanh(x @ w) + 1


def device_branch(x):
    if cp.sum(x) > 0:
        return cp.exp(x)
    return cp.tanh(x)


def dtype_guard(x):
    if x.dtype.kind == 'f':
        return cp.sin(x) + 1
    return x + 2


def strided_mutation(x):
    x[::2] += 1
    return x


def _run_mutation(function):
    # Include the reset copy in both paths, so calls have identical inputs.
    def run(x):
        return function(x.copy())

    return run


def feature_cases():
    names = (
        'chain', 'chain_fp16', 'map_chain_strided', 'mapped_sum',
        'wide_mapped_sum', 'axis0_sum', 'minmax', 'softmax', 'scan',
        'nested_python_scalars', 'nested_numpy_scalars', 'boolean_alternating',
        'shape_alternating', 'host_branch_helper', 'allocation_alternating',
        'shaped_allocation', 'multiple_outputs', 'instance_alternating',
        'broadcast_reduction', 'matmul_epilogue', 'device_branch',
        'filter_agg', 'sigma_clipped_mean', 'dtype_guard', 'strided_mutation',
    )
    for profile in ('small', 'large'):
        small = profile == 'small'
        for name in names:
            layout = 'strided' if name == 'map_chain_strided' else 'C'
            dtype = 'float16' if name == 'chain_fp16' else 'float32'
            shape = (64, 64) if small else (32768, 512)
            if name == 'wide_mapped_sum' and not small:
                shape = (128, 131072)
            if name == 'matmul_epilogue' and not small:
                shape = (16384, 256)
            if name in ('filter_agg', 'sigma_clipped_mean'):
                shape = (4096,) if small else (2**20,)
            if name == 'strided_mutation':
                shape = (4096,) if small else (2**24,)
            yield sweep.Case(name, profile, shape, layout, dtype)


def workload(case):
    name = case.workload
    if name in ('filter_agg', 'sigma_clipped_mean'):
        function = iteration_workloads()[name]
        count, = case.shape
        if name == 'filter_agg':
            x = cp.arange(count, dtype=cp.float32) - 17
            return function, ((x,),), lambda x: cp.count_nonzero(x % 2 == 0)
        host = np.random.default_rng(42).normal(size=count).astype('float32')
        host[::100] *= 100
        return function, ((cp.asarray(host), 1.5, 5),), function
    args = sweep.inputs(case)
    if name in vars(sweep) and callable(vars(sweep)[name]):
        function = vars(sweep)[name]
    elif name in ('chain_fp16', 'map_chain_strided', 'wide_mapped_sum'):
        function = {'chain_fp16': chain, 'map_chain_strided': sweep.map_chain,
                    'wide_mapped_sum': mapped_sum}[name]
    elif name in globals():
        function = globals()[name]
    else:
        item = next(item for item in examples.cases(args[0])
                    if item.name == name)
        return item.function, item.arguments, item.function
    if name == 'matmul_epilogue':
        rng = cp.random.RandomState(43)
        cols = case.shape[-1]
        args += (rng.random_sample((cols, cols), dtype=cp.float32) * .2 - .1,)
    eager = _run_mutation(function) if name == 'strided_mutation' else function
    return function, (args,), eager


def validate(result, reference):
    if isinstance(reference, tuple):
        assert isinstance(result, tuple)
        for actual, expected in zip(result, reference, strict=True):
            validate(actual, expected)
        return
    result, reference = cp.asarray(result), cp.asarray(reference)
    assert result.shape == reference.shape, (result.shape, reference.shape)
    assert result.dtype == reference.dtype, (result.dtype, reference.dtype)
    if result.dtype.kind in 'biu':
        cp.testing.assert_array_equal(result, reference)
    else:
        tol = 3e-3 if result.dtype == np.float16 else 3e-5
        cp.testing.assert_allclose(result, reference, rtol=tol, atol=tol / 4)


def batch(function, variants, repeats, stream):
    stream.synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record(stream)
    begin = time.perf_counter_ns()
    for _ in range(repeats):
        for args in variants:
            _output = function(*args)
    cpu = (time.perf_counter_ns() - begin) / 1000
    stop.record(stream)
    stop.synchronize()
    calls = repeats * len(variants)
    return cpu / calls, cp.cuda.get_elapsed_time(start, stop) * 1000 / calls


def measure(function, variants, stream, trials, small):
    _, pilot = batch(function, variants, 3, stream)
    repeats = max(1, min(1024, int(10000 / max(pilot, 1) / len(variants))))
    samples = [batch(function, variants, repeats, stream)
               for _ in range(trials)]
    result = {'submit_us': statistics.median(row[0] for row in samples),
              'event_us': statistics.median(row[1] for row in samples),
              'repeats_per_variant': repeats, 'samples': samples}
    if small:
        samples = []
        for _ in range(51):
            for args in variants:
                begin = time.perf_counter_ns()
                _output = function(*args)
                stream.synchronize()
                samples.append((time.perf_counter_ns() - begin) / 1000)
        result['sync_us'] = statistics.median(samples)
        result['sync_samples_us'] = samples
    return result


def replay(function, variants, stream, trials, event_us):
    stream.synchronize()
    repeats = max(1, min(32, int(5000 / event_us / len(variants))))
    stream.begin_capture()
    try:
        for _ in range(repeats):
            for args in variants:
                _output = function(*args)
    finally:
        graph = stream.end_capture()
    calls = repeats * len(variants)
    kernels = graph.debug_dot_str().count('shape="octagon"') / calls
    graph.launch(stream)
    stream.synchronize()
    launches = max(1, min(32, int(8000 / event_us / calls)))
    samples = []
    for _ in range(trials):
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record(stream)
        for _ in range(launches):
            graph.launch(stream)
        stop.record(stream)
        stop.synchronize()
        samples.append(cp.cuda.get_elapsed_time(start, stop) * 1000
                       / (launches * calls))
    return {'kernels': kernels, 'event_us': statistics.median(samples),
            'samples': samples}


def route(fused):
    info = getattr(fused, 'diagnostics', None)
    if info is None:
        return {'route': 'main trace' if fused.new_fusion else 'main legacy'}
    if info['status'] == 'eager':
        return {'route': 'eager fallback', 'reason': info.get('reason')}
    if info.get('backend') == 'scheduled_cuda':
        return {'route': 'device loop', 'schedule': dict(info['schedule'])}
    if not info.get('regions'):
        return {'route': 'bytecode native ops'}
    return {'route': 'bytecode regions', 'regions': len(info['regions']),
            'native_boundaries': [x['operation']
                                  for x in info.get('boundaries', ())]}


def run(case, label, trials, first_only):
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        function, variants, eager = workload(case)
        input_bytes = [sum(x.nbytes for x in args if isinstance(x, cp.ndarray))
                       for args in variants]
        row = asdict(case) | {'label': label, 'variant_count': len(variants),
                              'input_bytes': statistics.mean(input_bytes)}
        small = row['input_bytes'] <= 4096 * np.dtype('float64').itemsize
        row['classification'] = 'latency' if small else 'throughput'
        fused = cp.fuse(function)
        measured = (_run_mutation(fused) if case.workload == 'strided_mutation'
                    else fused)
        row['routes'] = []
        if label == 'main' and case.workload == 'filter_agg':
            data = variants[0][0][:16]
            try:
                validate(fused(data), eager(data))
            except Exception as error:
                row['reason'] = repr(error)
                row['status'] = 'error'
            else:
                row['status'] = 'probe only'
            row['probe_size'] = 16
        else:
            try:
                stream.synchronize()
                for index, args in enumerate(variants):
                    before = time.perf_counter_ns()
                    result = measured(*args)
                    stream.synchronize()
                    if index == 0:
                        row['first_us'] = ((time.perf_counter_ns() - before)
                                           / 1000)
                    row['routes'].append(route(fused))
                    validate(result, eager(*args))
            except AssertionError as error:
                row.update(status='incorrect', reason=str(error))
            except Exception as error:
                row.update(status='error', reason=repr(error))
            else:
                row['status'] = 'ok'
        if first_only:
            return row
        row['eager'] = measure(eager, variants, stream, trials, small)
        if row['status'] == 'ok':
            row['fused'] = measure(measured, variants, stream, trials, small)
            try:
                row['graph'] = replay(measured, variants, stream, trials,
                                      row['fused']['event_us'])
            except Exception as error:
                row['graph_error'] = repr(error)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', choices=('main', 'branch', 'pre-switch'),
                        required=True)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--workloads', nargs='+')
    parser.add_argument('--profiles', nargs='+')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--first-only', action='store_true')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    sms = cp.cuda.Device().attributes['MultiProcessorCount']
    backend = Path(_fusion_kernel.__file__)
    print(json.dumps(dict(type='environment', label=args.label,
                          cupy=cp.__version__, cupy_file=cp.__file__,
                          frontend=cp.fuse.__module__,
                          fusion_kernel_sha256=hashlib.sha256(
                              backend.read_bytes()).hexdigest(),
                          gpu=cp.cuda.runtime.getDeviceProperties(0)[
                              'name'].decode(),
                          device=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          runtime=cp.cuda.runtime.runtimeGetVersion(),
                          driver=cp.cuda.runtime.driverGetVersion(),
                          numpy=np.__version__, python=sys.version.split()[0],
                          accelerators=_accelerator.get_reduction_accelerators(),
                          trials=args.trials, first_only=args.first_only,
                          sms=sms)), flush=True)
    cases = [*sweep.cases(sms), *feature_cases()]
    for case in reversed(cases) if args.reverse else cases:
        if args.workloads and case.workload not in args.workloads:
            continue
        if args.profiles and case.profile not in args.profiles:
            continue
        try:
            row = run(case, args.label, args.trials, args.first_only)
        except Exception as error:
            row = asdict(case) | dict(label=args.label, status='harness-error',
                                      reason=repr(error))
        print(json.dumps(row), flush=True)
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
