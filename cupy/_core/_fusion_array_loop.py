"""Lower a uniform range loop over one affine array assignment."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import cupy as cp

from cupy._core._fusion_bytecode import (
    Unsupported, Value, _BY_NAME, _GETITEM, _SETITEM)
from cupy._core._fusion_bytecode_kernel import (
    DeviceExpressions, Expr, Launcher, _PREAMBLE, ctype)


_ARITHMETIC = dict(zip(
    ('add', 'subtract', 'multiply', 'true_divide'),
    ('+', '-', '*', '/')))
_FLOAT_DTYPES = (np.dtype('float32'), np.dtype('float64'))


class Compiler(DeviceExpressions):
    def __init__(self, state):
        self.inputs = {value: index for index, value in enumerate(state)}
        self.arrays = {}
        self.scalars = {}
        self.reads = []
        self.computations = []
        self.values = {}
        for value, index in self.inputs.items():
            sample = value.sample
            if type(sample) is cp.ndarray and sample.ndim == 1:
                self.arrays[index] = sample.dtype
            elif type(sample) in (int, float):
                self.scalars[index] = type(sample)
            else:
                self.fail('Array loops require 1D arrays and Python scalars')

    def fail(self, message):
        raise Unsupported(message)

    def access(self, base, subscript):
        slot = self.inputs.get(base)
        if (slot not in self.arrays or type(subscript) is not slice
                or (subscript.step is not None and
                    (type(subscript.step) is not int or subscript.step != 1))
                or any(end is not None and type(end) is not int
                       for end in (subscript.start, subscript.stop))):
            self.fail('Expected a unit-stride slice of a loop input')
        return slot, subscript

    def read(self, base, subscript):
        slot, section = self.access(base, subscript)
        result = Expr(f'r{len(self.reads)}', self.arrays[slot], array=True)
        self.reads.append((slot, section))
        return result

    def operand(self, value):
        if not isinstance(value, Value):
            return self.scalar(value)
        if value in self.values:
            return self.values[value]
        slot = self.inputs.get(value)
        if slot in self.scalars:
            typ = self.scalars[slot]
            return Expr(f's{slot}', np.dtype(typ), weak=typ)
        return self.read(value, slice(None))

    def build(self, nodes, state, results, name):
        if not nodes or nodes[-1].operation is not _SETITEM:
            self.fail('Expected a final slice assignment')
        dest, section, value = nodes[-1].arguments
        target, section = self.access(dest, section)
        dtype = self.arrays[target]
        if dtype not in _FLOAT_DTYPES or set(self.arrays.values()) != {dtype}:
            self.fail('Array buffers must share a float32 or float64 dtype')
        changed = [i for i, (old, new) in enumerate(zip(state, results))
                   if old is not new]
        swap = None
        if changed:
            if len(changed) != 2 or target not in changed:
                self.fail('Expected a swap involving the destination buffer')
            swap = next(index for index in changed if index != target)
            if results[target] is not state[swap] or results[swap] is not dest:
                self.fail('Expected a swap involving the destination buffer')

        for node in nodes[:-1]:
            op = node.operation
            if op is _GETITEM:
                expression = self.read(*node.arguments)
            elif (op.name in _ARITHMETIC and op is _BY_NAME[op.name]
                  and not node.keywords):
                expression = self.binary(
                    _ARITHMETIC[op.name], *map(self.operand, node.arguments))
                if not expression.array:
                    self.fail('Expected elementwise array arithmetic')
                label = f'op_{node.output.name}'
                self.computations.append(
                    f'const {ctype(expression.dtype)} {label} = '
                    f'{expression.code};')
                expression = replace(expression, code=label)
            else:
                self.fail('Operation is unsupported in a device array loop')
            self.values[node.output] = expression
        expression = self.operand(value).code

        # Output lane i owns one physical index in each disjoint buffer.
        # A shifted read from the destination itself needs a snapshot.
        shifted = [slot for slot, view in self.reads
                   if (view.start or 0) != (section.start or 0)]
        if target in shifted:
            self.fail('Shifted reads from the destination require a snapshot')
        # A shift from a read-only buffer is safe even across timesteps.
        collective = swap in shifted
        # Pointwise registers require all operands to share the write index.
        pointwise = not shifted
        source = self.emit(name, ctype(dtype), target, swap, expression,
                           collective, pointwise)
        return ArrayLoop(source, name, self.arrays, self.scalars,
                         (target, section), self.reads, swap, collective)

    def emit(self, name, typ, target, swap, expression, collective, pointwise):
        parameters = ['long long size', 'long long steps', 'long long start']
        for index in self.arrays:
            parameters += [f'{typ}* p{index}', f'long long stride{index}']
        parameters += [f'{ctype(np.dtype(typ))} s{i}'
                       for i, typ in self.scalars.items()]
        parameters += [f'long long start{i}' for i in range(len(self.reads))]
        loop = 'for (long long step = 0; step < steps; ++step)'
        lanes = 'for (long long i = rank; i < size; i += width)'
        reads = [f'const {typ} r{i} = p{slot}[(i + start{i}) * stride{slot}];'
                 for i, (slot, _) in enumerate(self.reads)]
        store = f'p{target}[(i + start) * stride{target}] = {expression};'
        if pointwise:
            # Keep loop-carried values in registers and write each buffer
            # at most once, including when the roles alternate.
            used = {slot for slot, _ in self.reads}
            local = [f'{typ} v{slot} = p{slot}[(i + start) * stride{slot}];'
                     for slot in sorted(used | ({swap} if swap is not None
                                                else set()))]
            if target not in used:
                local.append(f'{typ} v{target};')
            local_reads = [f'const {typ} r{i} = v{slot};'
                           for i, (slot, _) in enumerate(self.reads)]
            update = [f'v{target} = {expression};']
            stores = [f'p{target}[(i + start) * stride{target}] = v{target};']
            if swap is not None:
                update += [f'auto temp = v{target};', f'v{target} = v{swap};',
                           f'v{swap} = temp;']
                stores = [
                    f'p{target}[(i + start) * stride{target}] = '
                    f'(steps % 2) ? v{swap} : v{target};',
                    f'if (steps > 1) p{swap}[(i + start) * stride{swap}] = '
                    f'(steps % 2) ? v{target} : v{swap};']
            body = [lanes + ' {', *local, loop + ' {', *local_reads,
                    *self.computations,
                    *update, '}', *stores, '}']
        else:
            body = [loop + ' {', lanes + ' {', *reads,
                    *self.computations, store, '}']
            if collective:
                body.append('if (step + 1 < steps) phase_barrier();')
            if swap is not None:
                for field in ('p', 'stride'):
                    body += [f'auto {field}_temp = {field}{target};',
                             f'{field}{target} = {field}{swap};',
                             f'{field}{swap} = {field}_temp;']
            body.append('}')
        return '\n'.join([
            _PREAMBLE, f'extern "C" __global__ void {name}(',
            ', '.join(parameters) + ') {',
            'const auto rank = (long long)blockIdx.x * blockDim.x '
            '+ threadIdx.x;',
            'const auto width = (long long)blockDim.x * gridDim.x;',
            *body, '}'])


class ArrayLoop(Launcher):
    def __init__(self, source, name, arrays, scalars, write, reads, swap,
                 collective):
        super().__init__(source, name, collective=collective,
                         options=('--fmad=false',))
        self.arrays, self.scalars = arrays, scalars
        self.target, self.section = write
        self.reads, self.swap = reads, swap
        self.report = {'source': source, 'schedule': self.schedule,
                       'barrier': collective, 'kernel_launches': None}

    def prepare(self, state):
        size = state[self.target].size
        device = cp.cuda.runtime.getDevice()
        arrays = []
        for index, dtype in self.arrays.items():
            array = state[index]
            if (type(array) is not cp.ndarray or array.dtype != dtype
                    or array.shape != (size,) or array.device.id != device
                    or array.data.ptr % array.itemsize
                    or array.strides[0] % array.itemsize
                    or (size > 1 and array.strides[0] == 0)):
                return None
            arrays.append(array)
        if any(cp.may_share_memory(a, b) for a, b in combinations(arrays, 2)):
            return None
        if any(type(state[i]) is not typ for i, typ in self.scalars.items()):
            return None
        start, stop, _ = self.section.indices(size)
        count = max(0, stop - start)
        starts = []
        for _, view in self.reads:
            lo, hi, _ = view.indices(size)
            if max(0, hi - lo) != count:
                return None
            starts.append(lo)
        return count, start, arrays, starts

    def execute(self, steps, state):
        if steps <= 0:
            self.schedule.update(kind='empty', blocks=0, cooperative=False)
            self.report['kernel_launches'] = 0
            return state
        prepared = self.prepare(state)
        if prepared is None:
            self.schedule.update(kind='host_range', blocks=0,
                                 cooperative=False)
            self.report['kernel_launches'] = None
            return None
        count, start, arrays, starts = prepared
        if count:
            kernel, blocks = self._launch(count)
            # Spread small stencils over more lanes inside their one block.
            threads = (512 if self.collective and blocks == 1 and count > 256
                       else 256)
            args = [np.int64(count), np.int64(steps), np.int64(start)]
            for array in arrays:
                stride = np.int64(array.strides[0] // array.itemsize)
                args.extend((array, stride))
            args.extend(np.dtype(typ).type(state[i])
                        for i, typ in self.scalars.items())
            args.extend(map(np.int64, starts))
            kernel((blocks,), (threads,), tuple(args))
        else:
            self.schedule.update(kind='empty', blocks=0, cooperative=False)
        self.report['kernel_launches'] = int(bool(count))

        if self.swap is not None and steps % 2:
            state = list(state)
            state[self.target], state[self.swap] = (
                state[self.swap], state[self.target])
            return tuple(state)
        return state


def compile_array_loop(nodes, state, results, name):
    if cp.cuda.runtime.is_hip:
        return None
    try:
        return Compiler(state).build(nodes, state, results, name)
    except Unsupported:
        return None
