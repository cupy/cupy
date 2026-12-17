"""Translate typed scalar SSA into CuPy's kernel building blocks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import string

import cupy as cp
import numpy as np
from cupy._core import _routines_logic, _routines_math, _routines_statistics
from cupy._core import _scalar
from cupy._core._reduction import _get_axis, _get_out_shape

from ...execution import Call as Kernel
from ...ir import (
    Graph, HostScalarType, Instruction, OpTrait, Region, ScalarType,
    TensorType, Value,
)
from ...ir.operations import ConstantOp, IfOp


class _UnsupportedError(Exception):
    """Private unwind, caught at the attempted scalar-region boundary."""


def prepare_host_branches(graph):
    """Prepare scalar ABI conversions conditionally before array kernels."""
    def eligible(op):
        return (op.opcode == 'host.cast'
                and isinstance(op.inputs[0].type, HostScalarType)
                and isinstance(op.outputs[0].type, ScalarType)
                and any(op.inputs[0].type.python_type is kind
                        for kind in (bool, int, float, complex)))

    if not any(eligible(child) for op in graph.operations
               if op.annotations.get('predicate') == 'host'
               for region in op.regions for child in region.operations):
        return graph
    graph = Graph(graph.name, graph.inputs, graph.operations, graph.outputs,
                  runtime_bindings=graph.runtime_bindings)
    roots = {value.id for value in graph.inputs}
    values = chain(graph.inputs, graph.outputs,
                   (value for op in graph.walk_operations()
                    for value in (*op.inputs, *op.outputs,
                                  *(arg for region in op.regions
                                    for arg in region.arguments))))
    next_id = max((value.id for value in values), default=-1) + 1

    def new_value(kind):
        nonlocal next_id
        value = Value(next_id, kind)
        next_id += 1
        return value

    for op in tuple(graph.operations):
        if op.annotations.get('predicate') != 'host':
            continue
        for arm, region in enumerate(op.regions):
            for child in tuple(region.operations):
                if (not child.is_effect_free()
                        or child.has_trait(OpTrait.MAY_RAISE)):
                    break
                if eligible(child) and child.inputs[0].id in roots:
                    original = child.outputs[0]
                    result = new_value(original.type)
                    original.replace_all_uses_with(result)
                    zero = new_value(original.type)
                    constant = Instruction(ConstantOp(0, zero.type.dtype),
                                           (), (zero,))
                    selected = Region((), (child,), (original,))
                    other = Region((), (constant,), (zero,))
                    regions = ((selected, other) if arm == 0
                               else (other, selected))
                    prepare = Instruction(IfOp(), op.inputs, (result,),
                                          regions=regions,
                                          annotations={'predicate': 'host'})
                    graph.body.insert(graph.operations.index(op), prepare)
    return graph


def _private_array(value, branch):
    owner = value.owner
    if (not isinstance(owner, Instruction)
            or not owner.is_category('elementwise')
            or owner.opcode == 'elementwise.identity'
            or owner.opcode == 'elementwise.cast' and not owner.attrs['copy']
            or owner.attrs.get('has_where')
            or any(item is not None for item in owner.annotations.get(
                'output_buffers', ()))
            or owner.graph is None or value in owner.graph.outputs):
        return False

    def inside(user):
        while user is not branch:
            region = user.parent_region
            user = None if region is None else region.parent_operation
            if user is None:
                return False
        return True

    if any(not inside(use.user) for use in value.uses):
        return False
    for operation in owner.graph.walk_operations():
        if any(value in region.outputs for region in operation.regions):
            if not inside(operation):
                return False
    return True


def can_inline_host_if(op):
    if (op.opcode != 'control_flow.if'
            or op.annotations.get('predicate') != 'host'
            or len(op.outputs) != 1
            or not isinstance(op.outputs[0].type, TensorType)):
        return False
    for region in op.regions:
        local = {value.id: item for item in region.operations
                 for value in item.outputs}
        owner = local.get(region.outputs[0].id)
        if owner is None and not _private_array(region.outputs[0], op):
            return False
        if owner is not None and (owner.opcode == 'elementwise.identity'
                                  or owner.opcode == 'elementwise.cast'
                                  and not owner.attrs['copy']):
            return False  # Preserve the identity of returned inputs.
        for item in region.operations:
            if item.opcode == 'core.constant':
                continue
            if can_inline_host_if(item):
                continue
            if (not item.is_category('elementwise')
                    or not item.is_effect_free() or item.attrs.get('has_where')
                    or item.attrs.get('layout') == 'library'):
                return False
    return True


@dataclass
class _Reducer:
    namespace: str
    ctype: str
    identity: str
    mean: bool = False
    count_nonzero: bool = False

    def mapped(self, expression):
        if self.count_nonzero:
            expression = f'(({expression}) != 0)'
        return f'{self.namespace}::map({expression})'

    def combine(self, left, right):
        return f'{self.namespace}::combine({left}, {right})'

    def finish(self, state):
        if self.mean:
            divisor = '(reduction_size ? reduction_size : CUDART_NAN)'
            return (f'({state} / '
                    f'static_cast<{self.namespace}::Acc>({divisor}))')
        return f'{self.namespace}::finish({state})'


class Source:
    def __init__(self, producers):
        self.producers = dict(producers)
        pending = list(producers.values())
        while pending:
            operation = pending.pop()
            for region in operation.regions:
                for child in region.operations:
                    self.producers.update((value.id, child)
                                          for value in child.outputs)
                    pending.append(child)
        self.declarations = set()
        self.helpers = {}
        self.preambles = {}

    def ctype(self, dtype):
        return _scalar.get_typename(np.dtype(dtype), self.declarations)

    def cast(self, expression, source, target):
        source, target = np.dtype(source), np.dtype(target)
        if source.kind == 'c' and target.kind != 'c':
            expression = (f'({expression} != {self.ctype(source)}())'
                          if target.kind == 'b' else f'({expression}).real()')
        return f'static_cast<{self.ctype(target)}>({expression})'

    def emit(self, value, names, lines):
        if value.id in names:
            return names[value.id]
        op = self.producers[value.id]
        if op.opcode == 'core.constant':
            result = self.cast(
                _scalar._get_cuda_scalar_repr(
                    op.attrs['value'], op.outputs[0].type.numpy_dtype),
                value.type.numpy_dtype, value.type.numpy_dtype)
        elif can_inline_host_if(op):
            predicate = self.emit(op.inputs[0], names, lines)
            variable = f'v{value.id}'
            lines.append(f'{self.ctype(value.type.numpy_dtype)} {variable};')
            for index, region in enumerate(op.regions):
                lines.append(f'if (static_cast<bool>({predicate})) {{'
                             if index == 0 else '} else {')
                arm_lines = []
                result = self.emit(region.outputs[0], dict(names), arm_lines)
                lines.extend('  ' + line for line in arm_lines)
                lines.append(f'  {variable} = {result};')
            lines.append('}')
            result = variable
        elif op.is_category('elementwise'):
            args = [self.emit(v, names, lines) for v in op.inputs]
            name = op.function_name
            if op.attrs.get('has_where'):
                raise _UnsupportedError(
                    'masked stores require CuPy validation')
            if name in {'identity', 'cast'}:
                if op.attrs.get('layout') == 'library':
                    raise _UnsupportedError(
                        'cast requires CuPy layout semantics')
                result = self.cast(args[0], op.inputs[0].type.numpy_dtype,
                                   value.type.numpy_dtype)
            elif name == 'where':
                left = self.cast(args[1], op.inputs[1].type.numpy_dtype,
                                 value.type.numpy_dtype)
                right = self.cast(args[2], op.inputs[2].type.numpy_dtype,
                                  value.type.numpy_dtype)
                result = f'(static_cast<bool>({args[0]}) ? {left} : {right})'
            else:
                arguments = ', '.join((*args, 'i'))
                result = f'{self.scalar_function(op)}({arguments})'
            variable = f'v{value.id}'
            converted = self.cast(result, value.type.numpy_dtype,
                                  value.type.numpy_dtype)
            lines.append(f'{self.ctype(value.type.numpy_dtype)} {variable} = '
                         f'{converted};')
            result = variable
        else:
            raise _UnsupportedError(f'non-scalar producer {op.opcode}')
        names[value.id] = result
        return result

    def scalar_function(self, op):
        symbol = f'fusion_scalar_{op.outputs[0].id}'
        if symbol in self.helpers:
            return symbol
        if op.opcode == 'elementwise.custom_cuda':
            inputs = op.attrs['input_params']
            output = op.attrs['output_param']
            body = op.attrs['operation']
            aliases = op.attrs.get('type_aliases', ())
            preamble = op.attrs.get('preamble', '')
        else:
            ufunc = (_routines_math.clip if op.function_name == 'clip'
                     else getattr(cp, op.function_name))
            if not hasattr(ufunc, '_ops') or ufunc._loop_prep:
                raise _UnsupportedError(
                    'operation has no reusable scalar loop')
            examples = []
            for value in op.inputs:
                # A host scalar says for itself whether it is weak, so
                # the constant holding it is what the loop is guessed
                # from. Everything else is as strong as its dtype, and
                # the value no promotion reads can be anything.
                producer = self.producers.get(value.id)
                if producer is not None and producer.opcode == 'core.constant':
                    examples.append(producer.op.scalar())
                else:
                    examples.append(
                        _scalar.CScalar(0, value.type.numpy_dtype))
            loop = ufunc._ops.guess_routine(
                ufunc.name, {}, examples, op.attrs.get('dtype'),
                ufunc._out_ops)
            in_types, out_types = loop.resolve_dtypes(examples, [None])
            for value, dtype, example in zip(op.inputs, in_types, examples):
                producer = self.producers.get(value.id)
                if producer is not None and producer.opcode == 'core.constant':
                    # Use the same checked scalar conversion as a CuPy call.
                    example.apply_dtype(dtype)
            if not isinstance(loop.routine, str):
                raise _UnsupportedError('operation has no CUDA scalar body')
            inputs = tuple((f'in{n}', dtype)
                           for n, dtype in enumerate(in_types))
            output = ('out0', out_types[0])
            body, preamble = loop.routine, ufunc._preamble
            aliases = tuple((f'{name}_type', dtype)
                            for name, dtype in (*inputs, output))
        parameters = ', '.join((*[
            f'{self.ctype(value.type.numpy_dtype)} arg{n}'
            for n, value in enumerate(op.inputs)], 'ptrdiff_t i'))
        result_type = self.ctype(op.outputs[0].type.numpy_dtype)
        lines = [f'__device__ __forceinline__ {result_type} {symbol}('
                 f'{parameters}) {{']
        lines.extend(f'using {name} = {self.ctype(dtype)};'
                     for name, dtype in aliases)
        lines.extend(f'{self.ctype(dtype)} {name} = '
                     f'{self.cast(f"arg{n}", value.type.numpy_dtype, dtype)};'
                     for n, ((name, dtype), value)
                     in enumerate(zip(inputs, op.inputs)))
        lines.append(f'{self.ctype(output[1])} {output[0]};')
        lines.append(body.rstrip(';') + ';')
        converted = self.cast(output[0], output[1],
                              op.outputs[0].type.numpy_dtype)
        lines.append(f'return {converted};')
        lines.append('}')
        self.helpers[symbol] = '\n'.join(lines)
        self.preambles[preamble or ''] = None
        return symbol

    def preamble(self):
        return '\n'.join((
            '#include <cupy/math_constants.h>',
            '#include <cupy/float16.cuh>', '#include <cupy/complex.cuh>',
            _scalar.format_type_decls(self.declarations),
            *self.preambles, *self.helpers.values()))


def parameters(inputs, outputs):
    # Bind dtype objects through actual arguments; dtype names cannot
    # represent all registered/parametric NumPy dtypes.
    #
    # **Only an array input binds a letter**, because only the inputs are
    # certainly passed: a kernel called with its inputs alone allocates
    # its own outputs, which is what keeps a plan from being specialized
    # on extents, and a letter nothing binds is a KeyError at launch. So
    # an output dtype no input carries is named rather than bound, which
    # it can be -- a kernel output is an ordinary numeric array, and an
    # explicit destination is checked against the name instead of
    # silently defining it.
    dtypes = dict.fromkeys(v.type.numpy_dtype for v in (*inputs, *outputs))
    if len(dtypes) > len(string.ascii_uppercase):
        raise _UnsupportedError('too many distinct kernel parameter dtypes')
    types = dict(zip(dtypes, string.ascii_uppercase))
    bound = {v.type.numpy_dtype for v in inputs
             if isinstance(v.type, TensorType)}

    def parameter_type(value):
        dtype = value.type.numpy_dtype
        return types[dtype] if dtype in bound else dtype.name

    return (', '.join(
        f'{parameter_type(v)} in{n}'
        for n, v in enumerate(inputs)),
        ', '.join(f'{parameter_type(v)} out{n}'
                  for n, v in enumerate(outputs)))


class _ConstantExtent:
    """An elementwise kernel over no array at all, which CuPy cannot size.

    Every operand is a host number rendered into the source, so the loop
    has nothing to take its extent from and ``ElementwiseKernel``
    answers *Loop size is undecided*.  What such a kernel produces is
    settled by the call rather than by any array, the way a creation
    op's extents are, so these are the one buffered results whose
    extents may be remembered: the region key carries every constant by
    value, so nothing that could change them is outside it.
    """

    __slots__ = ('kernel', 'results')

    def __init__(self, kernel, results):
        self.kernel = kernel
        self.results = results

    def __call__(self, *args, **kwargs):
        if len(args) == self.kernel.nin:
            args += tuple(cp.empty(shape, dtype)
                          for shape, dtype in self.results)
        return self.kernel(*args, **kwargs)


def elementwise(name, producers, inputs, outputs, options):
    source = Source(producers)
    names = {v.id: f'in{n}' for n, v in enumerate(inputs)}
    lines = []
    for n, value in enumerate(outputs):
        result = source.emit(value, names, lines)
        lines.append(f'out{n} = {result};')
    operation = '\n'.join(lines)
    preamble = source.preamble()
    function = cp.ElementwiseKernel(
        *parameters(inputs, outputs), operation, name,
        preamble=preamble, options=options, return_tuple=True)
    if not any(isinstance(v.type, TensorType) for v in inputs):
        function = _ConstantExtent(
            function, tuple((v.type.shape, v.type.numpy_dtype)
                            for v in outputs))
    return Kernel(function, inputs, outputs, 'elementwise',
                  preamble + '\n' + operation, {})


_REDUCTIONS = {
    'sum': (_routines_math, 'sum_auto_dtype'),
    'prod': (_routines_math, 'prod_auto_dtype'),
    'nansum': (_routines_math, 'nansum_auto_dtype'),
    'nanprod': (_routines_math, 'nanprod_auto_dtype'),
    'min': (_routines_statistics, 'amin'),
    'max': (_routines_statistics, 'amax'),
    'nanmin': (_routines_statistics, 'nanmin'),
    'nanmax': (_routines_statistics, 'nanmax'),
    'all': (_routines_logic, 'all'),
    'any': (_routines_logic, 'any'),
}


class _EveryOutput:
    """A reduction that hands back all of its results, not just the first.

    ``ElementwiseKernel`` takes ``return_tuple`` and ``ReductionKernel``
    does not: it answers with ``out0`` whatever its arity, so a kernel
    with several results cannot be left to allocate them and then asked
    what it allocated.  Called with its inputs alone, this allocates
    them and answers with all of them, which is the convention the
    runner reads for every buffered call.

    The one shape they all have is the one CuPy would derive itself, so
    it is asked of CuPy's own rule rather than restated here -- and
    derived per call rather than remembered, because an extent a plan
    remembers is a plan per extent.
    """

    __slots__ = ('kernel', 'dtypes')

    def __init__(self, kernel, dtypes):
        self.kernel = kernel
        self.dtypes = dtypes

    def __call__(self, *args, **kwargs):
        if len(args) == self.kernel.nin:
            args += self._allocate(args, kwargs)
        self.kernel(*args, **kwargs)
        return args[self.kernel.nin:]

    def _allocate(self, args, kwargs):
        shape = cp.broadcast_shapes(*[item.shape for item in args
                                      if isinstance(item, cp.ndarray)])
        reduce_axis, out_axis = _get_axis(kwargs.get('axis'), len(shape))
        shape = tuple(_get_out_shape(shape, reduce_axis, out_axis,
                                     bool(kwargs.get('keepdims'))))
        return tuple(cp.empty(shape, dtype) for dtype in self.dtypes)


def can_reduce(op):
    return (op.function_name in {*_REDUCTIONS, 'mean', 'count_nonzero'}
            and not op.attrs.get('has_where')
            and not op.attrs.get('has_initial')
            and op.opcode != 'reduction.custom_cuda'
            and not (op.function_name == 'mean'
                     and op.inputs[0].type.numpy_dtype.kind == 'c'))


def reduction(name, producers, inputs, outputs, reductions, options):
    source = Source(producers)
    info = []
    for n, op in enumerate(reductions):
        operation = op.function_name
        result_dtype = np.dtype(op.attrs['result_dtype'])
        input_dtype = op.inputs[0].type.numpy_dtype
        key = 'sum' if operation in {'mean', 'count_nonzero'} else operation
        module, attr = _REDUCTIONS[key]
        primitive = getattr(module, attr)
        selection = (
            result_dtype if op.attrs.get('dtype') is not None
            or operation in {'mean', 'count_nonzero'} else input_dtype)
        loop = primitive._ops._guess_routine_from_in_types((selection,))
        if loop is None or loop.error_func is not None:
            raise _UnsupportedError('no reusable reduction loop')
        mapped, combine, finish, accumulator = loop.routine
        raw_in = source.ctype(selection)
        raw_out = source.ctype(result_dtype)
        accumulator = accumulator or raw_out
        aliases = (f'using type_in0_raw = {raw_in};\n'
                   f'using type_out0_raw = {raw_out};\n')
        source.preambles[primitive.preamble] = None
        # Keep each primitive's typedefs and reduction operator in its own
        # namespace. Its preamble and numerical behavior come from CuPy.
        namespace = f'fusion_reduction_{n}'
        lines = [f'namespace {namespace} {{', aliases,
                 f'using Acc = {accumulator};',
                 f'__device__ Acc map({source.ctype(input_dtype)} value) {{',
                 'type_in0_raw in0 = static_cast<type_in0_raw>(value);',
                 f'return {mapped};', '}',
                 '__device__ Acc combine(Acc a, Acc b) {',
                 f'return {combine};', '}',
                 '__device__ type_out0_raw finish(Acc a) {',
                 'type_out0_raw out0;', finish + ';', 'return out0;', '}', '}']
        source.helpers[namespace] = '\n'.join(lines)
        acc = f'{namespace}::Acc'
        identity = primitive.identity
        if identity in {None, ''}:
            identity = f'{acc}()'
        else:
            identity = f'static_cast<{acc}>({identity})'
        info.append(_Reducer(namespace, acc, identity,
                             operation == 'mean',
                             operation == 'count_nonzero'))
    combined = len(reductions) > 1
    has_mean = any(item.mean for item in info)
    acc_type = 'FusionState' if combined else info[0].ctype
    if combined:
        fields = ' '.join(f'{item.ctype} r{n};' for n, item in enumerate(info))
        source.helpers['state'] = f'struct FusionState {{ {fields} }};'
    combine_parts = [item.combine(f'a.r{n}', f'b.r{n}')
                     for n, item in enumerate(info)]
    combine_expr = ('FusionState{' + ', '.join(combine_parts) + '}'
                    if combined else info[0].combine('a', 'b'))
    identities = ', '.join(item.identity for item in info)
    identity = ('FusionState{' + identities + '}'
                if combined else info[0].identity)
    declarations = ', '.join(f'{source.ctype(v.type.numpy_dtype)} in{n}'
                             for n, v in enumerate(inputs))
    names = {v.id: f'in{n}' for n, v in enumerate(inputs)}
    pre_lines, cache, mapped = [], dict(names), []
    for op, item in zip(reductions, info):
        expression = source.emit(op.inputs[0], cache, pre_lines)
        mapped.append(item.mapped(expression))
    pre_lines.append('return ' + (
        'FusionState{' + ', '.join(mapped) + '}' if combined else mapped[0])
        + ';')
    source.helpers['premap'] = (
        f'__device__ {acc_type} fusion_map({declarations}, ptrdiff_t i) {{\n'
        + '\n'.join(pre_lines) + '\n}')
    post_lines = []
    for n, (op, item) in enumerate(zip(reductions, info)):
        state = f'a.r{n}' if combined else 'a'
        expression = item.finish(state)
        variable = f'v{op.outputs[0].id}'
        converted = source.cast(expression, op.attrs['result_dtype'],
                                op.outputs[0].type.numpy_dtype)
        post_lines.append(f'{source.ctype(op.outputs[0].type.numpy_dtype)} '
                          f'{variable} = {converted};')
        names[op.outputs[0].id] = variable
    for n, output in enumerate(outputs):
        expression = source.emit(output, names, post_lines)
        post_lines.append(f'out{n} = {expression};')
    in_params, out_params = parameters(inputs, outputs)
    map_arguments = ', '.join((*[f'in{n}' for n in range(len(inputs))], '_J'))
    map_expr = f'fusion_map({map_arguments})'
    # A final cast at every SSA boundary preserves intermediate rounding.
    scalar_inputs = [(n, value) for n, value in enumerate(inputs)
                     if not isinstance(value.type, TensorType)]
    post_parameters = ', '.join((
        f'{acc_type} a', 'ptrdiff_t i', 'ptrdiff_t reduction_size',
        *(f'{source.ctype(v.type.numpy_dtype)} in{n}'
          for n, v in scalar_inputs),
        *(f'{source.ctype(v.type.numpy_dtype)}& out{n}'
          for n, v in enumerate(outputs))))
    source.helpers['postmap'] = (
        f'__device__ void fusion_finish({post_parameters}) {{\n'
        + '\n'.join(post_lines) + '\n}')
    size = '_in_ind.size() / _out_ind.size()' if has_mean else '0'
    post_args = ', '.join(('a', '0', size,
                           *(f'in{n}' for n, _ in scalar_inputs),
                           *(f'out{n}' for n in range(len(outputs)))))
    post_map = f'fusion_finish({post_args})'
    preamble = source.preamble()
    if len(inputs) == len(outputs) == 1:
        # The existing CUB two-pass template names its raw boundary types.
        raw_in = source.ctype(inputs[0].type.numpy_dtype)
        raw_out = source.ctype(outputs[0].type.numpy_dtype)
        preamble += (f'\nusing type_in0_raw = {raw_in};'
                     f'\nusing type_out0_raw = {raw_out};')
    function = cp.ReductionKernel(
        in_params, out_params, map_expr, combine_expr, post_map,
        # CuPy's CUB adapter substitutes runtime indexer sizes for means
        # using the kernel name, for both segmented and two-pass reductions.
        identity, name + ('_mean' if has_mean else ''),
        reduce_type=acc_type, preamble=preamble,
        options=options, reduce_dims=False)
    if len(outputs) > 1:
        function = _EveryOutput(
            function, tuple(v.type.numpy_dtype for v in outputs))
    first = reductions[0]
    return Kernel(function, inputs, outputs, 'reduction',
                  preamble + '\n' + map_expr + '\n' + post_map,
                  {'axis': first.attrs['axes'],
                   'keepdims': first.attrs['keepdims']})
