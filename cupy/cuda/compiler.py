from __future__ import annotations

import copy
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import warnings

import cupy._core.core as _core  # for include-directory helpers
from cupy.cuda import device
from cupy.cuda import function
from cupy.cuda._compiler_cache import (
    DiskKernelCacheBackend as _DiskKernelCacheBackend,
    KernelCacheBackend as _KernelCacheBackend,
    _hash_hexdigest,
)
from cupy_backends.cuda.api import driver
from cupy_backends.cuda.api import runtime
from cupy_backends.cuda.libs import nvrtc
from cupy import _environment
from cupy import _util
from cupy._core import _header_cache_keys


_cuda_hip_version = driver.get_build_version()


_nvrtc_version = None


_win32 = sys.platform.startswith('win32')
_rdc_flags = ('--device-c', '-dc', '-rdc=true',
              '--relocatable-device-code=true')
_cudadevrt = None


# Global kernel cache backend instance
_kernel_cache_backend: _KernelCacheBackend = _DiskKernelCacheBackend()


def _set_kernel_cache_backend(backend: _KernelCacheBackend) -> None:
    """Set the global kernel cache backend.

    This is a private API to allow programmatically changing the cache backend.

    Args:
        backend: The kernel cache backend instance to use.
    """
    global _kernel_cache_backend
    _kernel_cache_backend = backend


class NVCCException(Exception):
    pass


class HIPCCException(Exception):
    pass


class JitifyException(Exception):
    pass


def _run_cc(cmd, cwd, backend, log_stream=None):
    # backend in ('nvcc', 'hipcc')
    try:
        # Inherit the environment variable as NVCC refers to PATH, TMPDIR/TMP,
        # NVCC_PREPEND_FLAGS, NVCC_APPEND_FLAGS.
        env = os.environ
        if _win32:
            # Adds the extra PATH for NVCC invocation.
            # When running NVCC, a host compiler must be available in PATH,
            # but this is not true in general Windows environment unless
            # running inside the SDK Tools command prompt.
            # To mitigate the situation CuPy automatically adds a path to
            # the VC++ compiler (cl.exe) found via setuptools, if it is not
            # on the PATH.
            extra_path = _get_extra_path_for_msvc()
            if extra_path is not None:
                path = extra_path + os.pathsep + os.environ.get('PATH', '')
                env = copy.deepcopy(env)
                env['PATH'] = path
        log = subprocess.check_output(
            cmd, cwd=cwd, env=env,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            creationflags=(subprocess.CREATE_NO_WINDOW if _win32 else 0))
        if log_stream is not None:
            log_stream.write(log)
        return log
    except subprocess.CalledProcessError as e:
        msg = ('`{}` command returns non-zero exit status. \n'
               'command: {}\n'
               'return-code: {}\n'
               'stdout/stderr: \n'
               '{}'.format(backend,
                           e.cmd,
                           e.returncode,
                           e.output))
        if backend == 'nvcc':
            raise NVCCException(msg)
        elif backend == 'hipcc':
            raise HIPCCException(msg)
        else:
            raise RuntimeError(msg)
    except OSError as e:
        msg = 'Failed to run `{0}` command. ' \
              'Check PATH environment variable: ' \
              + str(e)
        raise OSError(msg.format(backend))


@_util.memoize()
def _get_extra_path_for_msvc():
    cl_exe = shutil.which('cl.exe')
    if cl_exe:
        # The compiler is already on PATH, no extra path needed.
        return None

    cl_exe_dir = _get_cl_exe_dir()
    if cl_exe_dir:
        return cl_exe_dir

    cl_exe_dir = _get_cl_exe_dir_fallback()
    if cl_exe_dir:
        return cl_exe_dir

    return None


def _get_cl_exe_dir() -> str | None:
    try:
        try:
            # setuptools.msvc is missing in setuptools v74.0.0.
            # setuptools.msvc requires explicit import in setuptools v74.1.0+.
            import setuptools.msvc
        except Exception:
            return None
        vctools = setuptools.msvc.EnvironmentInfo(platform.machine()).VCTools
        for path in vctools:
            cl_exe = os.path.join(path, 'cl.exe')
            if os.path.exists(cl_exe):
                return path
        warnings.warn(f'cl.exe could not be found in {vctools}')
    except Exception as e:
        warnings.warn(
            f'Failed to find cl.exe with setuptools.msvc: {type(e)}: {e}')
    return None


def _get_cl_exe_dir_fallback() -> str | None:
    # Discover cl.exe without relying on undocumented setuptools.msvc API.
    # As of now this code path exists only for setuptools 74.0.0 (see #8583).
    # N.B. This takes few seconds as this incurs cmd.exe (vcvarsall.bat)
    # invocation.
    try:
        from setuptools import Distribution
        from setuptools.command.build_ext import build_ext
        ext = build_ext(Distribution({'name': 'cupy_cl_exe_discover'}))
        ext.setup_shlib_compiler()
        ext.shlib_compiler.initialize()  # MSVCCompiler only
        return os.path.dirname(ext.shlib_compiler.cc)
    except Exception as e:
        warnings.warn(
            f'Failed to find cl.exe with setuptools: {type(e)}: {e}')
    return None


def _get_nvrtc_version():
    global _nvrtc_version
    if _nvrtc_version is None:
        _nvrtc_version = nvrtc.getVersion()

    return _nvrtc_version


# Known archs for Tegra/Jetson/Xavier/etc
_tegra_archs = ('32', '53', '62', '72', '87')


@_util.memoize()
def _get_max_compute_capability():
    major, minor = _get_nvrtc_version()
    if (major == 12 and minor < 8):
        # 12.0 - 12.7
        nvrtc_max_compute_capability = '90'
    elif (major == 12 and minor == 8):
        # CUDA 12.8
        nvrtc_max_compute_capability = '120'
    else:
        # CUDA 12.9, CUDA 13.0+
        nvrtc_max_compute_capability = '121'

    return nvrtc_max_compute_capability


@_util.memoize(for_each_device=True)
def _get_arch():
    # See Supported Compile Options section of NVRTC User Guide for
    # the maximum value allowed for `--gpu-architecture`.
    nvrtc_max_compute_capability = _get_max_compute_capability()

    arch = device.Device().compute_capability
    if arch in _tegra_archs:
        return arch
    else:
        return min(arch, nvrtc_max_compute_capability, key=int)


@_util.memoize(for_each_device=True)
def _get_arch_for_options_for_nvrtc(arch=None):
    # NVRTC in CUDA 11.3+ generates PTX that cannot be run an earlier driver
    # version than the one included in the used CUDA version, as
    # documented in:
    # https://docs.nvidia.com/cuda/archive/11.3.0/nvrtc/index.html#versioning
    # Here we use `-arch=sm_*` instead of `-arch=compute_*` to directly
    # generate cubin (SASS) instead of PTX. See #5097 for details.
    if arch is None:
        arch = _get_arch()
    if (
        not _use_ptx
        and int(arch) <= int(_get_max_compute_capability())
    ):
        return f'-arch=sm_{arch}', 'cubin'
    return f'-arch=compute_{arch}', 'ptx'


def _is_cudadevrt_needed(options):
    return any(o for o in options if o in _rdc_flags)


def _get_cudadevrt_path():
    global _cudadevrt
    if _cudadevrt is not None:
        return _cudadevrt

    # defer import to here to avoid circular dependency
    from cupy.cuda import get_cuda_path
    global _win32

    cudadevrt = get_cuda_path()
    if cudadevrt is None:
        raise RuntimeError('CUDA is not found.')

    if _win32:
        # rely on os.altsep
        arch = (
            'arm64' if platform.machine().lower() in ('arm64', 'aarch64')
            else 'x64'
        )
        cudadevrt += f'/lib/{arch}/cudadevrt.lib'
    else:  # linux & osx: search twice as in cupy/install/build.py
        cudadevrt64 = cudadevrt + '/lib64/libcudadevrt.a'
        if not os.path.isfile(cudadevrt64):
            cudadevrt += '/lib/libcudadevrt.a'
        else:
            cudadevrt = cudadevrt64
    if not os.path.isfile(cudadevrt):
        raise RuntimeError(
            'Relocatable PTX code is requested, but cudadevrt '
            'is not found.')
    return cudadevrt


def _remove_rdc_option(options):
    return tuple(o for o in options if o not in _rdc_flags)


def _get_bool_env_variable(name, default):
    val = os.environ.get(name)
    if val is None or len(val) == 0:
        return default
    try:
        return int(val) == 1
    except ValueError:
        return False


_use_ptx = _get_bool_env_variable('CUPY_COMPILE_WITH_PTX', False)
_use_pch = _get_bool_env_variable('CUPY_NVRTC_USE_PCH', False)
_nvrtc_default_pch_heap_bytes = 256 * 1024 * 1024
_cupy_default_pch_heap_bytes = 512 * 1024 * 1024
_pch_heap_lock = threading.RLock()
_pch_heap_settled = False
_jitify_header_source_map_populated = False


def _has_explicit_pch_option(options) -> bool:
    return any(
        opt in ('--pch', '-pch')
        or opt.startswith((
            '--create-pch=', '-create-pch=',
            '--use-pch=', '-use-pch=',
        ))
        for opt in options
    )


def _has_explicit_auto_pch_option(options) -> bool:
    return any(opt in ('--pch', '-pch') for opt in options)


def _get_nvrtc_pch_heap_size() -> int:
    from cuda.bindings import nvrtc as _cb_nvrtc
    status, size = _cb_nvrtc.nvrtcGetPCHHeapSize()
    nvrtc.check_status(int(status))
    return int(size)


def _set_nvrtc_pch_heap_size(size: int) -> None:
    from cuda.bindings import nvrtc as _cb_nvrtc
    (status,) = _cb_nvrtc.nvrtcSetPCHHeapSize(size)
    nvrtc.check_status(int(status))


def _settle_pch_heap_size() -> None:
    global _pch_heap_settled
    if _pch_heap_settled:
        return
    with _pch_heap_lock:
        _pch_heap_settled = True


def _ensure_pch_heap_size() -> None:
    global _pch_heap_settled
    if _pch_heap_settled:
        return
    with _pch_heap_lock:
        if _pch_heap_settled:
            return
        try:
            if (
                'NVRTC_DISABLE_PCH' in os.environ
                or os.environ.get('NVRTC_PCH_HEAP_SIZE')
            ):
                return
            if _get_nvrtc_pch_heap_size() == _nvrtc_default_pch_heap_bytes:
                _set_nvrtc_pch_heap_size(_cupy_default_pch_heap_bytes)
        except Exception as e:
            warnings.warn(
                f'Failed to configure NVRTC PCH heap size: {e}',
                RuntimeWarning,
            )
        finally:
            _pch_heap_settled = True


def _jitify_prep(source, options, cu_path):
    from cupy.cuda import jitify

    # TODO(leofang): refactor this?
    global _jitify_header_source_map_populated
    if not _jitify_header_source_map_populated:
        jitify._init_module()
        jitify._add_sources(_core._get_header_source_map())
        _jitify_header_source_map_populated = True

    # jitify requires the 1st line to be the program name
    old_source = source
    source = cu_path + '\n' + source

    # Upon failure, in addition to throw an error Jitify also prints the log
    # to stdout. In principle we could intercept that by hijacking stdout's
    # file descriptor (tested locally), but the problem is pytest also does
    # the same thing internally, causing strange errors when running the tests.
    # As a result, we currently maintain Jitify's default behavior for easy
    # debugging, and wait for the upstream to address this issue
    # (NVIDIA/jitify#79).

    try:
        name, options, headers, include_names = jitify.jitify(source, options)
    except Exception as e:  # C++ could throw all kinds of errors
        cex = CompileException(str(e), old_source, cu_path, options, 'jitify')
        dump = _get_bool_env_variable(
            'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
        if dump:
            cex.dump(sys.stderr)
        raise JitifyException(str(cex)) from e
    assert name == cu_path

    return options, headers, include_names


def _jitify_deprecation_warning(jitify):
    if jitify:
        warnings.warn(
            'jitify=True is deprecated and its support is staged for '
            'removal in CuPy v15.0.\n'
            'Please try compiling without jitify using the CCCL headers '
            'as needed.\n'
            'Also see https://nvidia.github.io/cccl/python/ for e.g. '
            'Thrust/CUB algorithm exposure to Python.',
            DeprecationWarning, stacklevel=3)
    else:
        warnings.warn(
            'The jitify argument is deprecated and staged for '
            'removal in CuPy v15.0. '
            'Avoid passing `jitify=False` to silence this warning.',
            DeprecationWarning, stacklevel=3)


def _compile_using_nvrtc_no_warning(
    source, options=(), arch=None, filename='kern.cu',
    name_expressions=None, log_stream=None,
    cache_in_memory=False, jitify=None, method=None
):

    def _compile(
            source, options, cu_path, name_expressions, log_stream, jitify,
            method):

        if method is not None:
            assert method == "lto"
            options += (f'-arch=compute_{arch}',)
        elif not runtime.is_hip:
            arch_opt, method = _get_arch_for_options_for_nvrtc(arch)
            options += (arch_opt,)
        else:
            method = 'ptx'

        if jitify:
            options, headers, include_names = _jitify_prep(
                source, options, cu_path)
        else:
            # Some tests/kernels require the following option:
            if not runtime.is_hip:
                options += ('--device-as-default-execution-space',)

            headers = include_names = ()
            major_version, minor_version = _get_nvrtc_version()

            if (
                not runtime.is_hip
                and (major_version, minor_version) >= (12, 8)
            ):
                if _has_explicit_pch_option(options):
                    if _use_pch and _has_explicit_auto_pch_option(options):
                        _ensure_pch_heap_size()
                    else:
                        _settle_pch_heap_size()
                elif _use_pch:
                    _ensure_pch_heap_size()
                    options += ('--pch',)

        prog = _NVRTCProgram(source, cu_path, headers, include_names,
                             name_expressions=name_expressions, method=method)
        try:
            compiled_obj, mapping = prog.compile(options, log_stream)
        except CompileException as e:
            dump = _get_bool_env_variable(
                'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
            if dump:
                e.dump(sys.stderr)
            raise
        return compiled_obj, mapping

    if not cache_in_memory:
        with tempfile.TemporaryDirectory() as root_dir:
            cu_path = os.path.join(root_dir, filename)

            with open(cu_path, 'w') as cu_file:
                cu_file.write(source)
    else:
        cu_path = '' if not jitify else filename

    return _compile(source, options, cu_path, name_expressions,
                    log_stream, jitify, method)


def compile_using_nvrtc(
    source, options=(), arch=None, filename='kern.cu',
    name_expressions=None, log_stream=None,
    cache_in_memory=False, jitify=None, method=None
):
    if jitify is not None:
        _jitify_deprecation_warning(jitify)

    return _compile_using_nvrtc_no_warning(
        source, options, arch, filename, name_expressions, log_stream,
        cache_in_memory, jitify, method)


def compile_using_nvcc(source, options=(), arch=None,
                       filename='kern.cu', code_type='cubin',
                       separate_compilation=False, log_stream=None):
    # defer import to here to avoid circular dependency
    from cupy.cuda import get_nvcc_path

    if not arch:
        arch = _get_arch()

    if code_type not in ('cubin', 'ptx'):
        raise ValueError('Invalid code_type %s. Should be cubin or ptx')
    if code_type == 'ptx':
        assert not separate_compilation

    arch_str = '-gencode=arch=compute_{cc},code=sm_{cc}'.format(cc=arch)
    _nvcc = get_nvcc_path()
    # split() is needed because _nvcc could come from the env var NVCC
    cmd = _nvcc.split()
    cmd.append(arch_str)

    if _win32:
        # CCCL requires MSVC's standard-conforming preprocessor.
        cmd += ['-Xcompiler', '/Zc:preprocessor']

    with tempfile.TemporaryDirectory() as root_dir:
        first_part = filename.split('.')[0]

        path = os.path.join(root_dir, first_part)
        cu_path = '%s.cu' % path
        result_path = '%s.%s' % (path, code_type)

        with open(cu_path, 'w') as cu_file:
            cu_file.write(source)

        if not separate_compilation:  # majority cases
            cmd.append('--%s' % code_type)
            cmd += list(options)
            cmd.append(cu_path)

            try:
                _run_cc(cmd, root_dir, 'nvcc', log_stream)
            except NVCCException as e:
                cex = CompileException(str(e), source, cu_path, options,
                                       'nvcc')

                dump = _get_bool_env_variable(
                    'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
                if dump:
                    cex.dump(sys.stderr)

                raise cex
        else:  # two steps: compile to object and device-link
            cmd_partial = cmd.copy()
            cmd_partial.append('--cubin')

            obj = path + '.o'
            cmd += list(options + ('-o', obj))
            cmd.append(cu_path)

            try:
                _run_cc(cmd, root_dir, 'nvcc', log_stream)
            except NVCCException as e:
                cex = CompileException(str(e), source, cu_path, options,
                                       'nvcc')

                dump = _get_bool_env_variable(
                    'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
                if dump:
                    cex.dump(sys.stderr)

                raise cex

            options = _remove_rdc_option(options)
            options += ('--device-link', obj, '-o', path + '.cubin')
            cmd = cmd_partial + list(options)

            try:
                _run_cc(cmd, root_dir, 'nvcc', log_stream)
            except NVCCException as e:
                cex = CompileException(str(e), '', '', options, 'nvcc')
                raise cex

        if code_type == 'ptx':
            with open(result_path, 'rb') as ptx_file:
                return ptx_file.read()
        elif code_type == 'cubin':
            with open(result_path, 'rb') as bin_file:
                return bin_file.read()
        else:
            assert False, code_type


def _preprocess(source, options, arch, backend):
    if backend == 'nvrtc':
        # For the preprocess it is enough to use PTX method
        # we don't need to explicitly obtain a CUBIN file.
        options += ('-arch=compute_{}'.format(arch),)
        prog = _NVRTCProgram(source)
        try:
            result, _ = prog.compile(options)
        except CompileException as e:
            dump = _get_bool_env_variable(
                'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
            if dump:
                e.dump(sys.stderr)
            raise
    elif backend == 'nvcc':
        try:
            options = options + ('-o', 'preprocess.ptx')
            result = compile_using_nvcc(source, options, arch, 'preprocess.cu',
                                        code_type='ptx')
        except CompileException as e:
            dump = _get_bool_env_variable(
                'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
            if dump:
                e.dump(sys.stderr)
            raise
    else:
        raise ValueError('Invalid backend %s' % backend)

    assert isinstance(result, bytes)

    # Extract the part containing version information.
    return '\n'.join(
        x for x in result.decode().splitlines() if x.startswith('//'))


_empty_file_preprocess_cache: dict = {}


# Cache entries for modules built with ``name_expressions`` store the mangled
# names NVRTC produced ahead of the cubin.  Layout, little-endian::
#
#     magic   8 bytes    _cache_payload_magic
#     count   uint32     number of mangled names
#     names   count x (uint32 byte length + UTF-8 bytes)
#     cubin   remainder of the payload
#
# The names are ordered by ``sorted(name_expressions)``, which is the order
# the cache key is built from, so the association itself is not stored.  The
# leading byte is non-ASCII so the header cannot be mistaken for a cubin
# (ELF, ``\x7fELF``) or for PTX, which is stored as text.
#
# _cache_payload_version goes into the cache key, which keeps these entries
# in a keyspace of their own. Header keys do not otherwise track changes to
# the cache payload format:
# without the tag, a CuPy that predates this format could find a payload
# where it expects a bare cubin and fail with CUDA_ERROR_INVALID_IMAGE.
# Bump it whenever the layout above changes.
_cache_payload_magic = b'\x93CUPYNE\x00'
_cache_payload_version = 1


def _encode_cache_payload(mangled_names: list, cubin: bytes) -> bytes:
    """Prepend mangled names to a cubin for storage in the kernel cache.

    Args:
        mangled_names (list of str): Mangled names, ordered by the
            corresponding ``sorted(name_expressions)``.
        cubin (bytes): The compiled kernel binary data.

    Returns:
        bytes: The cache payload.
    """
    parts = [_cache_payload_magic, struct.pack('<I', len(mangled_names))]
    for mangled_name in mangled_names:
        encoded = mangled_name.encode('utf-8')
        parts.append(struct.pack('<I', len(encoded)))
        parts.append(encoded)
    parts.append(cubin)
    return b''.join(parts)


def _decode_cache_payload(payload: bytes, count: int):
    """Split a cache payload into its mangled names and the cubin.

    Args:
        payload (bytes): Bytes as returned by the cache backend.
        count (int): Number of mangled names expected, i.e. the length of
            the ``name_expressions`` being looked up.

    Returns:
        tuple or None: ``(mangled_names, cubin)``, or None if the payload
            is not in this format or does not hold exactly *count* names.
    """
    if not payload.startswith(_cache_payload_magic):
        return None
    pos = len(_cache_payload_magic)
    if len(payload) < pos + 4:
        return None
    stored_count = struct.unpack_from('<I', payload, pos)[0]
    pos += 4
    # A mismatch means the key collided with a different set of name
    # expressions; treat it as a miss rather than mapping them by position.
    if stored_count != count:
        return None
    mangled_names = []
    for _ in range(stored_count):
        if len(payload) < pos + 4:
            return None
        size = struct.unpack_from('<I', payload, pos)[0]
        pos += 4
        if len(payload) < pos + size:
            return None
        mangled_names.append(payload[pos:pos + size].decode('utf-8'))
        pos += size
    return mangled_names, payload[pos:]


def _compile_module_with_cache(
        source, options=(), *, arch=None,
        backend='nvrtc', enable_cooperative_groups=False,
        name_expressions=None, log_stream=None, jitify=False, to_ltoir=False,
        use_bundled_headers=False, use_toolkit_headers=False):

    if enable_cooperative_groups:
        if runtime.is_hip:
            raise ValueError(
                'Cooperative groups is not supported in HIP.')

    if name_expressions is not None and backend != 'nvrtc':
        raise NotImplementedError

    # We silently ignore CUPY_CACHE_IN_MEMORY if nvcc/hipcc are in use, because
    # they must dump files to disk.
    cache_in_memory = (
        _get_bool_env_variable('CUPY_CACHE_IN_MEMORY', False)
        and backend == 'nvrtc')

    if runtime.is_hip:
        backend = 'hiprtc' if backend == 'nvrtc' else 'hipcc'
        return _compile_with_cache_hip(
            source, options, arch, backend,
            name_expressions, log_stream, cache_in_memory,
            use_bundled_headers=use_bundled_headers,
            use_toolkit_headers=use_toolkit_headers)
    else:
        return _compile_with_cache_cuda(
            source, options, arch, backend,
            enable_cooperative_groups, name_expressions, log_stream,
            cache_in_memory, jitify, to_ltoir,
            use_bundled_headers=use_bundled_headers,
            use_toolkit_headers=use_toolkit_headers)


def _compile_with_cache_cuda(
        source, options, arch, backend='nvrtc',
        enable_cooperative_groups=False, name_expressions=None,
        log_stream=None, cache_in_memory=False, jitify=False, to_ltoir=False,
        *, use_bundled_headers=False, use_toolkit_headers=False):
    global _empty_file_preprocess_cache

    if arch is None:
        arch = _get_arch()

    is_jitify_requested = ('-DCUPY_USE_JITIFY' in options)
    if jitify and not is_jitify_requested:
        # jitify is set in RawKernel/RawModule, translate it to an option
        # that is useless to the compiler, but can be used as part of the
        # hash key
        options += ('-DCUPY_USE_JITIFY',)
    elif is_jitify_requested and not jitify:
        # jitify is requested internally, just set the flag
        jitify = True
    if jitify and backend != 'nvrtc':
        raise ValueError('jitify only works with NVRTC')

    header_cache_key = _header_cache_keys.get_cache_key(
        source, options, jitify=jitify)
    if use_toolkit_headers:
        options = _core.add_runtime_include_dirs(options)

    options += ('-ftz=true',)
    if to_ltoir:
        options += ('-dlto',)
    if _get_bool_env_variable('CUPY_CUDA_COMPILE_WITH_DEBUG', False):
        options += ('--device-debug', '--generate-line-info')

    # TODO(leofang): technically we shouldn't use _get_nvrtc_version here if
    # the backend is not nvrtc
    env = ((arch, options, _get_nvrtc_version(), backend, use_bundled_headers)
           + _get_arch_for_options_for_nvrtc(arch))
    # Bundled headers are content-hashed independently of their install path.
    if use_bundled_headers:
        options = _core.add_cupy_include_dirs(options)
    base = _empty_file_preprocess_cache.get(env, None)
    if base is None:
        # This is for checking NVRTC/NVCC compiler internal version
        base = _preprocess('', options, arch, backend)
        _empty_file_preprocess_cache[env] = base

    key_src = (str(env), base, header_cache_key, source)

    if name_expressions:
        # Include name_expressions in the cache key so different template
        # instantiations get separate cache entries.  The separator is NUL
        # rather than a comma because name expressions contain commas
        # themselves, e.g. "kernel<float, double>".  The version tag keeps
        # these entries disjoint from those of a CuPy that stores a bare
        # cubin here; see _cache_payload_version.
        key_src += ('ne%d' % _cache_payload_version,
                    *sorted(name_expressions))
    # In the case of generating LTO IRs, we pass them around as chunks of
    # bytes, so the filename extension is arbitrary
    name = _hash_hexdigest(*key_src) + ('.ltoir' if to_ltoir else '.cubin')

    if not to_ltoir:
        mod = function.Module()

    if not cache_in_memory:
        payload = _kernel_cache_backend.load(name)
        if payload is not None:
            if to_ltoir:
                return payload
            elif name_expressions:
                # Mangling erases typedefs and enumerator names, so the
                # user's name expressions cannot be recovered from the
                # cubin.  Use the mangled names recorded at compile time
                # instead, ordered like the sorted name expressions the
                # cache key was built from.
                decoded = _decode_cache_payload(
                    payload, len(name_expressions))
                if decoded is not None:
                    mangled_names, cubin = decoded
                    mod.load(cubin)
                    mod._set_mapping(
                        dict(zip(sorted(name_expressions), mangled_names)))
                    return mod
                # Not a payload we can use (e.g. written by an older
                # CuPy); fall through and recompile.
            else:
                mod.load(payload)
                return mod
    else:
        # Enforce compiling -- the resulting kernel will be cached elsewhere,
        # so we do nothing
        pass

    if backend == 'nvrtc':
        cu_name = '' if cache_in_memory else name + '.cu'
        ptx, mapping = _compile_using_nvrtc_no_warning(
            source, options, arch, cu_name, name_expressions,
            log_stream, cache_in_memory, jitify, 'lto' if to_ltoir else None)
        if _is_cudadevrt_needed(options) and not to_ltoir:
            # for separate compilation
            ls = function.LinkState()
            ls.add_ptr_data(ptx, 'cupy.ptx')
            _cudadevrt = _get_cudadevrt_path()
            ls.add_ptr_file(_cudadevrt)
            cubin = ls.complete()
        else:
            cubin = ptx
        if not to_ltoir:
            mod._set_mapping(mapping)
    elif backend == 'nvcc':
        if to_ltoir:
            # TODO(leofang): It's also possible to get LTO IR from nvcc
            raise NotImplementedError
        rdc = _is_cudadevrt_needed(options)
        cubin = compile_using_nvcc(source, options, arch,
                                   name + '.cu', code_type='cubin',
                                   separate_compilation=rdc,
                                   log_stream=log_stream)
    else:
        raise ValueError('Invalid backend %s' % backend)

    if not cache_in_memory:
        # Write to cache using global backend
        if name_expressions and not to_ltoir:
            payload = _encode_cache_payload(
                [mod.mapping[ne] for ne in sorted(name_expressions)], cubin)
        else:
            payload = cubin
        _kernel_cache_backend.save(name, payload, source)
    else:
        # we don't do any disk I/O
        pass

    if to_ltoir:
        return cubin
    else:
        mod.load(cubin)
        return mod


class CompileException(Exception):

    def __init__(self, msg, source, name, options, backend='nvrtc'):
        self._msg = msg
        self.source = source
        self.name = name
        self.options = options
        self.backend = backend
        super().__init__()

    def __reduce__(self):
        return (type(self), (self._msg, self.source, self.name,
                             self.options, self.backend))

    def __repr__(self):
        return str(self)

    def __str__(self):
        return self.get_message()

    def get_message(self):
        return self._msg

    def dump(self, f):
        lines = self.source.split('\n')
        digits = int(math.floor(math.log10(len(lines)))) + 1
        linum_fmt = '{{:0{}d}} '.format(digits)
        f.write('{} '.format(self.backend.upper()))
        f.write('compilation error: {}\n'.format(self))
        f.write('-----\n')
        f.write('Name: {}\n'.format(self.name))
        f.write('Options: {}\n'.format(' '.join(self.options)))
        f.write('CUDA source:\n')
        for i, line in enumerate(lines):
            f.write(linum_fmt.format(i + 1) + line.rstrip() + '\n')
        f.write('-----\n')
        f.flush()


class _NVRTCProgram:

    def __init__(self, src, name='default_program', headers=(),
                 include_names=(), name_expressions=None, method='ptx'):
        self.ptr = None

        if isinstance(src, bytes):
            src = src.decode('UTF-8')
        if isinstance(name, bytes):
            name = name.decode('UTF-8')

        self.src = src
        self.name = name
        self.ptr = nvrtc.createProgram(src, name, headers, include_names)
        self.name_expressions = name_expressions
        self.method = method

    def __del__(self, is_shutting_down=_util.is_shutting_down):
        if is_shutting_down():
            return
        if self.ptr:
            nvrtc.destroyProgram(self.ptr)

    def compile(self, options=(), log_stream=None):
        try:
            if self.name_expressions:
                for ker in self.name_expressions:
                    nvrtc.addNameExpression(self.ptr, ker)
            nvrtc.compileProgram(self.ptr, options)
            mapping = None
            if self.name_expressions:
                mapping = {}
                for ker in self.name_expressions:
                    mapping[ker] = nvrtc.getLoweredName(self.ptr, ker)
            if log_stream is not None:
                log_stream.write(nvrtc.getProgramLog(self.ptr))
            # This is to ensure backwards compatibility with nvrtc
            if self.method == 'cubin':
                return nvrtc.getCUBIN(self.ptr), mapping
            elif self.method == 'ptx':
                return nvrtc.getPTX(self.ptr), mapping
            elif self.method == 'lto':
                return nvrtc.getLTOIR(self.ptr), mapping
            else:
                raise RuntimeError('Unknown NVRTC compile method')
        except nvrtc.NVRTCError:
            log = nvrtc.getProgramLog(self.ptr)
            raise CompileException(log, self.src, self.name, options,
                                   'nvrtc' if not runtime.is_hip else 'hiprtc')


def is_valid_kernel_name(name):
    return re.match('^[a-zA-Z_][a-zA-Z_0-9]*$', name) is not None


def compile_using_hipcc(source, options, arch, log_stream=None):
    # As of ROCm 3.5.0 hiprtc/hipcc can automatically pick up the
    # right arch without setting HCC_AMDGPU_TARGET, so we don't need
    # to set arch here
    cmd = ['hipcc', '--genco'] + list(options)

    with tempfile.TemporaryDirectory() as root_dir:
        path = os.path.join(root_dir, 'kern')
        in_path = path + '.cpp'
        out_path = path + '.hsaco'

        with open(in_path, 'w') as f:
            f.write(source)

        cmd += [in_path, '-o', out_path]

        try:
            output = _run_cc(cmd, root_dir, 'hipcc', log_stream)
        except HIPCCException as e:
            cex = CompileException(str(e), source, in_path, options,
                                   'hipcc')

            dump = _get_bool_env_variable(
                'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
            if dump:
                cex.dump(sys.stderr)

            raise cex
        if not os.path.isfile(out_path):
            raise HIPCCException(
                '`hipcc` command does not generate output file. \n'
                'command: {}\n'
                'stdout/stderr: \n'
                '{}'.format(cmd, output))
        with open(out_path, 'rb') as f:
            return f.read()


# TODO(leofang): consider merge _preprocess_hipcc with _preprocess_hiprtc,
# perhaps also with _preprocess?
def _preprocess_hipcc(source, options):
    cmd = ['hipcc', '--preprocess'] + list(options)
    with tempfile.TemporaryDirectory() as root_dir:
        path = os.path.join(root_dir, 'kern')
        cu_path = '%s.cpp' % path

        with open(cu_path, 'w') as cu_file:
            cu_file.write(source)

        cmd.append(cu_path)
        pp_src = _run_cc(cmd, root_dir, 'hipcc')
        assert isinstance(pp_src, str)
        return re.sub('(?m)^#.*$', '', pp_src)


def _preprocess_hiprtc(source, options):
    # source is ignored
    if _cuda_hip_version >= 40400000:
        # HIP runtime headers can be no longer explicitly included on ROCm 4.5+
        code = '''
        // hiprtc segfaults if the input code is empty
        __global__ void _cupy_preprocess_dummy_kernel_() { }
        '''
    else:
        code = '''
        // hiprtc segfaults if the input code is empty
        #include <hip/hip_runtime.h>
        __global__ void _cupy_preprocess_dummy_kernel_() { }
        '''

    prog = _NVRTCProgram(code)
    try:
        result, _ = prog.compile(options)
    except CompileException as e:
        dump = _get_bool_env_variable(
            'CUPY_DUMP_CUDA_SOURCE_ON_ERROR', False)
        if dump:
            e.dump(sys.stderr)
        raise
    assert isinstance(result, bytes)
    return result


_hip_extra_source = None


def _convert_to_hip_source(source, is_hiprtc):
    if not is_hiprtc:
        return '#include <hip/hip_runtime.h>\n' + source
    if _cuda_hip_version >= 40400000:
        # HIP runtime headers can be no longer explicitly included on ROCm 4.5+
        return source
    if _cuda_hip_version >= 402:
        # "-I" is fixed on ROCm 4.2.0+
        return '#include <hip/hip_runtime.h>\n' + source

    # Workaround for hiprtc: it does not follow the -I option to search
    # headers (as of ROCm 3.5.0), so we must prepend all CuPy's headers
    global _hip_extra_source
    if _hip_extra_source is None:
        extra_source = _core._get_header_source().split('\n')
        extra_source = [line for line in extra_source if (
            not line.startswith('#include')
            and not line.startswith('#pragma once'))]
        _hip_extra_source = '\n'.join(extra_source)

    source = source.split('\n')
    source = [line for line in source if not line.startswith('#include')]
    source = ('#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>\n'
              + _hip_extra_source + '\n'.join(source))

    return source


# TODO(leofang): evaluate if this can be merged with _compile_with_cache_cuda()
def _compile_with_cache_hip(source, options, arch,
                            backend='hiprtc', name_expressions=None,
                            log_stream=None, cache_in_memory=False,
                            use_converter=True, *, use_bundled_headers=False,
                            use_toolkit_headers=False):
    global _empty_file_preprocess_cache

    header_cache_key = _header_cache_keys.get_cache_key(source, options)
    if use_toolkit_headers:
        options = _core.add_runtime_include_dirs(options)

    # TODO(leofang): this might be possible but is currently undocumented
    if _is_cudadevrt_needed(options):
        raise ValueError('separate compilation is not supported in HIP')

    # HIP's equivalent of -ftz=true, see ROCm-Developer-Tools/HIP#2252
    # Notes:
    # - For hipcc, this should just work, as invalid options would cause errors
    #   See https://clang.llvm.org/docs/ClangCommandLineReference.html.
    # - For hiprtc, this is a no-op until the compiler options like -D and -I
    #   are accepted, see ROCm-Developer-Tools/HIP#2182 and
    #   ROCm-Developer-Tools/HIP#2248
    options += ('-fcuda-flush-denormals-to-zero',)

    # hiprtc doesn't always include the correct include dirs, so we always
    # query hipcc to get them
    options += tuple(
        f"-I{include_dir}"
        for include_dir in _environment._get_hipcc_include_dirs()
    )

    # As of ROCm 3.5.0 hiprtc/hipcc can automatically pick up the
    # right arch without setting HCC_AMDGPU_TARGET, so we don't need
    # to tell the compiler which arch we are targeting. But, we still
    # need to know arch as part of the cache key:
    if arch is None:
        # On HIP, gcnArch is computed from "compute capability":
        # https://github.com/ROCm-Developer-Tools/HIP/blob/rocm-4.0.0/rocclr/hip_device.cpp#L202
        arch = device.Device().compute_capability
    if use_converter:
        source = _convert_to_hip_source(
            source, is_hiprtc=(backend == 'hiprtc'))

    env = (arch, options, _get_nvrtc_version(), backend, use_bundled_headers)
    if use_bundled_headers:
        options = _core.add_cupy_include_dirs(options)
    base = _empty_file_preprocess_cache.get(env, None)
    if base is None:
        # This is for checking HIPRTC/HIPCC compiler internal version
        if backend == 'hiprtc':
            base = _preprocess_hiprtc('', options)
        else:
            base = _preprocess_hipcc('', options)
        _empty_file_preprocess_cache[env] = base

    key_src = (str(env), base, header_cache_key, source)
    name = _hash_hexdigest(*key_src) + '.hsaco'

    mod = function.Module()

    if not cache_in_memory:
        # Read from cache using global backend
        # We force recompiling to retrieve C++ mangled names if so desired.
        if not name_expressions:
            binary = _kernel_cache_backend.load(name)
            if binary is not None:
                mod.load(binary)
                return mod
    else:
        # Enforce compiling -- the resulting kernel will be cached elsewhere,
        # so we do nothing
        pass

    if backend == 'hiprtc':
        # compile_using_nvrtc calls hiprtc for hip builds
        binary, mapping = compile_using_nvrtc(
            source, options, arch, name + '.cu', name_expressions,
            log_stream, cache_in_memory)
        mod._set_mapping(mapping)
    else:
        binary = compile_using_hipcc(source, options, arch, log_stream)

    if not cache_in_memory:
        # Write to cache using global backend
        _kernel_cache_backend.save(name, binary, source)
    else:
        # we don't do any disk I/O
        pass

    mod.load(binary)
    return mod
