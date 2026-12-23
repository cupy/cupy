from __future__ import annotations

import cupy
import pytest


_code_base = '''
#include <cuda_fp16.h>

#include <cupy/carray.cuh>
#include <cupy/complex.cuh>
#include <cupy/cuComplex_bridge.h>
#include <cupy/math_constants.h>
#include <cupy/atomics.cuh>
#include <cupy/hip_workaround.cuh>
'''

_code_nvcc = _code_base + '''
#include <cupy/type_dispatcher.cuh>

int main() {
    return 0;
}
'''

_code_nvrtc = _code_base + '''

__device__ void kernel() {
}
'''


@pytest.mark.skipif(cupy.cuda.runtime.is_hip, reason='for CUDA')
class TestIncludesCompileCUDA:
    def _get_cuda_archs(self):
        cuda_ver = cupy.cuda.runtime.runtimeGetVersion()
        to_exclude = set(int(a) for a in cupy.cuda.compiler._tegra_archs)
        if cuda_ver < 11000:
            # CUDA 10.2 (Tegra excluded)
            archs = (30, 35, 50, 52, 60, 61, 70, 75)
        elif cuda_ver < 11010:
            # CUDA 11.0
            archs = (35, 37, 50, 52, 53, 60, 61, 62, 70, 72, 75, 80)
        elif cuda_ver < 11020:
            # CUDA 11.1
            archs = (35, 37, 50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86)
        else:
            # CUDA 11.2+
            archs = cupy.cuda.nvrtc.getSupportedArchs()
            if cuda_ver == 11020 or cuda_ver >= 12000:
                to_exclude.add(69)
        archs = tuple(set(archs) - to_exclude)

        return archs

    def _get_options(self):
        from cuda.pathfinder import find_nvidia_header_directory
        include_dir = find_nvidia_header_directory('cudart')
        opts = [
            '-std=c++17',
            *cupy._core.core._get_cccl_include_options(),
            '-I{}'.format(cupy._core.core._get_header_dir_path()),
        ]
        if include_dir is not None:
            opts.append('-I{}'.format(include_dir))
        return tuple(opts)

    def test_nvcc(self, require_nvcc):
        options = self._get_options()
        for arch in self._get_cuda_archs():
            cupy.cuda.compiler.compile_using_nvcc(
                _code_nvcc, options=options, arch=arch)

    def test_nvrtc(self, monkeypatch):
        cuda_ver = cupy.cuda.runtime.runtimeGetVersion()
        options = self._get_options()
        for arch in self._get_cuda_archs():
            monkeypatch.setattr(
                cupy.cuda.compiler,
                "_get_arch_for_options_for_nvrtc",
                lambda _: (f'-arch=compute_{arch}', 'ptx'),
            )
            cupy.cuda.compiler.compile_using_nvrtc(
                _code_nvrtc, options=options)

            if cuda_ver >= 11010:
                monkeypatch.setattr(
                    cupy.cuda.compiler,
                    "_get_arch_for_options_for_nvrtc",
                    lambda _: (f'-arch=sm_{arch}', 'cubin'),
                )
                cupy.cuda.compiler.compile_using_nvrtc(
                    _code_nvrtc, options=options)
