# mypy: ignore-errors
from __future__ import annotations

import contextlib
import functools
import logging
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import cupy_builder
import cupy_builder.install_utils as utils
from cupy_builder import _environment
from cupy_builder._context import Context


if os.environ.get('CONDA_BUILD', '0') == '1':
    logging.basicConfig(level=logging.DEBUG)

PLATFORM_LINUX = sys.platform.startswith('linux')
PLATFORM_WIN32 = sys.platform.startswith('win32')

minimum_hip_version = 305  # for ROCm 3.5.0+
minimum_cann_version = 820 # CANN 8.2

_cuda_path = 'NOT_INITIALIZED'
_rocm_path = 'NOT_INITIALIZED'
_cann_path = 'NOT_INITIALIZED'
_compiler_base_options = None


def _get_win32_cuda_arch():
    if platform.machine().lower() in ('arm64', 'aarch64'):
        return 'arm64'
    return 'x64'


# Using tempfile.TemporaryDirectory would cause an error during cleanup
# due to a bug: https://bugs.python.org/issue26660
@contextlib.contextmanager
def _tempdir():
    temp_dir = tempfile.mkdtemp()
    try:
        yield temp_dir
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def get_rocm_path():
    global _rocm_path

    # Use a magic word to represent the cache not filled because None is a
    # valid return value.
    if _rocm_path != 'NOT_INITIALIZED':
        return _rocm_path

    _rocm_path = os.environ.get('ROCM_HOME', '')
    return _rocm_path


def get_cann_path():
    global _cann_path

    # Use a magic word to represent the cache not filled because None is a
    # valid return value.
    if _cann_path != 'NOT_INITIALIZED':
        return _cann_path

    _cann_path = os.environ.get('ASCEND_HOME_PATH', 'NOT_INITIALIZED')
    if _cann_path == 'NOT_INITIALIZED':
        logging.error("env var: ASCEND_HOME_PATH is not exported")
    return _cann_path


def get_cuda_path():
    global _cuda_path

    # Use a magic word to represent the cache not filled because None is a
    # valid return value.
    if _cuda_path != 'NOT_INITIALIZED':
        return _cuda_path

    nvcc_path = utils.search_on_path(('nvcc', 'nvcc.exe'))
    cuda_path_default = None
    if nvcc_path is not None:
        cuda_path_default = os.path.normpath(
            os.path.join(os.path.dirname(nvcc_path), '..'))

    cuda_path = os.environ.get('CUDA_PATH', '')  # Nvidia default on Windows
    if len(cuda_path) > 0 and cuda_path != cuda_path_default:
        utils.print_warning(
            'nvcc path != CUDA_PATH',
            'nvcc path: %s' % cuda_path_default,
            'CUDA_PATH: %s' % cuda_path)

    if os.path.exists(cuda_path):
        _cuda_path = cuda_path
    elif cuda_path_default is not None:
        _cuda_path = cuda_path_default
    elif os.path.exists('/usr/local/cuda'):
        _cuda_path = '/usr/local/cuda'
    else:
        _cuda_path = None

    return _cuda_path


def get_nvcc_path() -> list[str]:
    nvcc = os.environ.get('NVCC', None)
    if nvcc:
        return shlex.split(nvcc)

    cuda_path = get_cuda_path()
    if cuda_path is None:
        return None

    if PLATFORM_WIN32:
        nvcc_bin = 'bin/nvcc.exe'
    else:
        nvcc_bin = 'bin/nvcc'

    nvcc_path = os.path.join(cuda_path, nvcc_bin)
    if os.path.exists(nvcc_path):
        return [nvcc_path]
    else:
        return None


def get_hipcc_path() -> list[str]:
    hipcc = os.environ.get('HIPCC', None)
    if hipcc:
        return shlex.split(hipcc)

    rocm_path = get_rocm_path()
    if rocm_path is None:
        return None

    if PLATFORM_WIN32:
        hipcc_bin = 'bin/hipcc.exe'
    else:
        hipcc_bin = 'bin/hipcc'

    hipcc_path = os.path.join(rocm_path, hipcc_bin)
    if os.path.exists(hipcc_path):
        return [hipcc_path]
    else:
        return None

def get_ascendcc_path() -> list[str]:
    cann_path = get_cann_path()
    if cann_path is None:
        return None

    if PLATFORM_WIN32:
        basename = 'bisheng.exe'
    else:
        basename = 'bisheng'

    # The bisheng compiler moved between releases; probe all known layouts:
    #   - CANN <= 8.5:  compiler/ccec_compiler/bin/bisheng
    #   - CANN >= 9.0:  tools/bisheng_compiler/bin/bisheng
    candidates = [
        os.path.join(cann_path, 'compiler', 'ccec_compiler', 'bin', basename),
        os.path.join(cann_path, 'tools', 'bisheng_compiler', 'bin', basename),
    ]
    for ascendcc_bin in candidates:
        if os.path.exists(ascendcc_bin):
            return [ascendcc_bin]

    print("Warning: cann_path found, but compiler path not found "
          "(tried: %s)" % ', '.join(candidates))
    return None

def get_compiler_setting(ctx: Context, backend: str):
    """Build the per-module compiler settings dict.

    The backend-specific parts (SDK include/library dirs, extra compile flags)
    are delegated to the matching :class:`cupy_builder.backends.Backend`,
    keeping this function backend-agnostic.
    """
    # Imported lazily to avoid an import cycle at module load time
    # (`backends` imports `install_build` for the path probes).
    from cupy_builder.backends import get_backend_by_name

    backend_obj = get_backend_by_name(backend)

    include_dirs = ctx.include_dirs.copy()
    library_dirs = ctx.library_dirs.copy()
    define_macros = []
    extra_compile_args = []

    include_dirs += backend_obj.get_include_dirs(ctx)
    library_dirs += backend_obj.get_library_dirs(ctx)
    extra_compile_args += backend_obj.get_extra_compile_args()

    if PLATFORM_WIN32:
        nvtx_path = _environment.get_nvtx_path()
        if nvtx_path is not None and os.path.exists(nvtx_path):
            include_dirs.append(os.path.join(nvtx_path, 'include'))
        else:
            define_macros.append(('CUPY_NO_NVTX', '1'))

    # Backend-neutral headers (e.g. <cupy/dsfloat_types.h>, <cupy/complex.cuh>)
    # live under cupy/_core/include and are visible to every backend.
    cupy_header = os.path.join(
        cupy_builder.get_context().source_root, 'cupy/_core/include')
    include_dirs.insert(0, cupy_header)

    # For CUB, the search precedence is:
    #   - for CUDA: CuPy's CUB (and Thrust) bundle
    #   - for ROCm: built-in CUB
    # Note that starting CuPy v8 we no longer use CUB_PATH, and starting v13
    # we no longer use Thrust/CUB bundled in CUDA.
    #
    # Backends without a CUB/Thrust equivalent (e.g. Ascend) opt out via
    # `Backend.needs_cub_headers`.

    if backend_obj.needs_cub_headers:
        global _jitify_path
        _jitify_path = os.path.join(cupy_header, 'cupy/_jitify')
        global _cub_path
        if backend == 'rocm':
            rocm_path = backend_obj.get_sdk_path()
            _cub_path = os.path.join(rocm_path, 'include', 'hipcub')
            if not os.path.exists(_cub_path):
                raise Exception('Please install hipCUB and retry')
            _thrust_path = None
            _libcudacxx_path = None
        else:
            # all bundled together under cccl
            _cub_path = os.path.join(cupy_header, 'cupy/_cccl/cub')
            _thrust_path = os.path.join(cupy_header, 'cupy/_cccl/thrust')
            _libcudacxx_path = os.path.join(cupy_header, 'cupy/_cccl/libcudacxx')
        include_dirs.insert(0, _cub_path)
        if _thrust_path and _libcudacxx_path:
            include_dirs.insert(0, _thrust_path)
            include_dirs.insert(0, _libcudacxx_path)

    return {
        'include_dirs': include_dirs,
        'library_dirs': library_dirs,
        'define_macros': define_macros,
        'language': 'c++',
        'extra_compile_args': extra_compile_args,
    }


def _match_output_lines(output_lines, regexs):
    # Matches regular expressions `regexs` against `output_lines` and finds the
    # consecutive matching lines from `output_lines`.
    # `None` is returned if no match is found.
    if len(output_lines) < len(regexs):
        return None

    matches = [None] * len(regexs)
    for i in range(len(output_lines) - len(regexs)):
        for j in range(len(regexs)):
            m = re.match(regexs[j], output_lines[i + j])
            if not m:
                break
            matches[j] = m
        else:
            # Match found
            return matches

    # No match
    return None


def get_compiler_base_options(compiler_path: list[str]) -> list[str]:
    """Returns base options for nvcc compiler.

    """
    global _compiler_base_options
    if _compiler_base_options is None:
        _compiler_base_options = _get_compiler_base_options(compiler_path)
    return _compiler_base_options


def _get_compiler_base_options(compiler_path):
    # Try compiling a dummy code.
    # If the compilation fails, try to parse the output of compilation
    # and try to compose base options according to it.
    # compiler_path is the path to nvcc (CUDA) or hipcc (ROCm/HIP)
    with _tempdir() as temp_dir:
        test_cu_path = os.path.join(temp_dir, 'test.cu')
        test_out_path = os.path.join(temp_dir, 'test.out')
        with open(test_cu_path, 'w') as f:
            f.write('int main() { return 0; }')
        proc = subprocess.Popen(
            compiler_path + ['-o', test_out_path, test_cu_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        stdoutdata, stderrdata = proc.communicate()
        stderrlines = stderrdata.split(b'\n')
        if proc.returncode != 0:

            # No supported host compiler
            matches = _match_output_lines(
                stderrlines,
                [
                    b'^ERROR: No supported gcc/g\\+\\+ host compiler found, '
                    b'but .* is available.$',
                    b'^ *Use \'nvcc (.*)\' to use that instead.$',
                ])
            if matches is not None:
                base_opts = matches[1].group(1)
                base_opts = base_opts.decode('utf8').split(' ')
                return base_opts

            # Unknown error
            raise RuntimeError(
                'Encountered unknown error while testing nvcc:\n' +
                stderrdata.decode('utf8'))

    return []


_hip_version = None
_cann_version = None

_thrust_version = None
_nccl_version = None
_cutensor_version = None
_cub_path = None
_cub_version = None
_jitify_path = None
_jitify_version = None
_compute_capabilities = None
_cusparselt_version = None


def check_hip_version(compiler, settings):
    global _hip_version
    try:
        out = build_and_run(compiler, '''
        #include <hip/hip_version.h>
        #include <stdio.h>
        int main() {
          printf("%d", HIP_VERSION);
          return 0;
        }
        ''', include_dirs=settings['include_dirs'],
                            extra_compile_args=settings['extra_compile_args'])

    except Exception as e:
        utils.print_warning('Cannot check HIP version', str(e))
        return False

    _hip_version = int(out)

    if _hip_version < minimum_hip_version:
        utils.print_warning(
            'ROCm/HIP version is too old: %d' % _hip_version,
            'ROCm 3.5.0 or newer is required')
        return False

    return True


def get_hip_version(formatted: bool = False) -> int:
    """Return ROCm version cached in check_hip_version()."""
    global _hip_version
    if _hip_version is None:
        msg = 'check_hip_version() must be called first.'
        raise RuntimeError(msg)
    if formatted:
        return str(_hip_version)
    return _hip_version


def _find_cann_version_file(cann_path: str) -> str:
    """Locate the file that carries the CANN version string.

    The file name/layout changed across CANN releases, so probe all known
    locations instead of hardcoding a single one:

    * ``<cann>/version.cfg``          - CANN 8.2 and earlier
    * ``<cann>/compiler/version.info``- CANN 8.5+ (toolkit)
    * ``<cann>/opp/version.info``     - CANN 8.5+ (opp, fallback)
    """
    candidates = [
        os.path.join(cann_path, 'version.cfg'),
        os.path.join(cann_path, 'compiler', 'version.info'),
        os.path.join(cann_path, 'opp', 'version.info'),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return ''


#: CANN spells its version differently across releases; try each layout in
#: turn and use the first one that matches. Group 3 (patch) is absent for
#: versions whose third component is not numeric.
#:
#: * ``version=[8.2.0.0.0.201:xxx]`` / ``Version=8.5.1``   -> 8.2.0 / 8.5.1
#: * ``Version=8.2.T12.0.B077`` (8.2.RC1)                  -> 8.2.0
#: * ``runtime_running_version=[8.2.T12.0.B077:8.2.RC1]``  -> 8.2.0
_CANN_VERSION_PATTERNS = (
    r'(?i)version\s*=\s*\[?(\d+)\.(\d+)\.(\d+)',
    r'\[(\d+)\.(\d+)\.(\d+)',
    r'(?i)version\s*=\s*\[?(\d+)\.(\d+)\.[A-Za-z]',
    r'\[(\d+)\.(\d+)\.[A-Za-z]',
)


def _match_cann_version(content: str):
    """Return the first regex match identifying a CANN version in `content`."""
    for pattern in _CANN_VERSION_PATTERNS:
        match = re.search(pattern, content)
        if match:
            return match
    return None


#: CANN ships its own machine-readable version header (CANN 8.x+):
#:
#:   include/version/cann_version.h
#:     #define CANN_VERSION_STR "9.0.1"
#:     #define CANN_MAJOR 9 / CANN_MINOR 0 / CANN_PATCH 1
#:     #define CANN_VERSION_NUM ((9 * 10000000) + (0 * 100000) + (1 * 1000))
#:
#: This is what the compiler itself sees, so it is authoritative and stable --
#: prefer it over the version.cfg / version.info text files, whose layout keeps
#: changing between releases. (``include/version/runtime_version.h`` carries the
#: same RUNTIME_* set for the runtime package.)
_CANN_VERSION_HEADER = os.path.join('include', 'version', 'cann_version.h')

_CANN_HDR_PART_RE = re.compile(r'#define\s+CANN_(MAJOR|MINOR|PATCH)\s+(\d+)')
_CANN_HDR_STR_RE = re.compile(r'#define\s+CANN_VERSION_STR\s+"([^"]+)"')
#: CANN_VERSION_NUM = major*10000000 + minor*100000 + patch*1000
_CANN_HDR_NUM_RE = re.compile(
    r'#define\s+CANN_VERSION_NUM\s+'
    r'\(\((\d+)\s*\*\s*10000000\)\s*\+\s*\((\d+)\s*\*\s*100000\)'
    r'\s*\+\s*\((\d+)\s*\*\s*1000\)\)')


def _cann_version_from_header(cann_path: str) -> int:
    """Read the CANN version from ``include/version/cann_version.h``.

    Returns the ``major * 100 + minor * 10 + patch`` encoding used by
    ``CUPY_CANN_VERSION``, or ``-1`` when the header is missing/unparsable
    (CANN older than 8.x). ``CANN_PATCH``/patch digit is treated as 0 when
    absent, matching the version.info path.
    """
    try:
        with open(os.path.join(cann_path, _CANN_VERSION_HEADER), 'r') as f:
            content = f.read()
    except OSError:
        return -1

    # Preferred: the explicit parts.
    parts = {name: int(value)
             for name, value in _CANN_HDR_PART_RE.findall(content)}
    if 'MAJOR' in parts and 'MINOR' in parts:
        return parts['MAJOR'] * 100 + parts['MINOR'] * 10 + parts.get(
            'PATCH', 0)

    # Fallback 1: decode CANN_VERSION_NUM (major*1e7 + minor*1e5 + patch*1e3).
    match = _CANN_HDR_NUM_RE.search(content)
    if match:
        major, minor, patch = (int(g) for g in match.groups())
        return major * 100 + minor * 10 + patch

    # Fallback 2: parse CANN_VERSION_STR (e.g. "9.0.1").
    match = _CANN_HDR_STR_RE.search(content)
    if match:
        return _encode_cann_version_str(match.group(1))

    return -1


def _encode_cann_version_str(version: str) -> int:
    """Encode ``"major.minor[.patch]"`` as ``major*100 + minor*10 + patch``."""
    match = re.match(r'\s*(\d+)\.(\d+)(?:\.(\d+))?', version)
    if not match:
        return -1
    major, minor, patch = match.groups()
    return int(major) * 100 + int(minor) * 10 + (
        int(patch) if patch is not None else 0)


def check_cann_version(compiler, settings):
    """Detect the installed CANN version and cache it in ``_cann_version``.

    The value is encoded as ``major * 100 + minor * 10 + patch`` so that
    comparisons such as ``>= 850`` work for versions 8.2 / 8.5 / 9.0.

    Returns:
        bool: True when a supported CANN version was detected.
    """
    global _cann_version

    cann_path = _cann_path
    if not cann_path or cann_path == 'NOT_INITIALIZED':
        # `check_cann_version` may be called directly (e.g. from
        # `CUPY_ascend.__init__`) without `get_cann_path()` being called first.
        cann_path = get_cann_path()

    # Prefer the toolkit's own version header: it is what the compiler sees and
    # its format is stable (see _cann_version_from_header).
    detected = _cann_version_from_header(cann_path)
    if detected >= 0:
        _cann_version = detected
    else:
        info_file_path = _find_cann_version_file(cann_path)
        if not info_file_path:
            utils.print_warning(
                "CANN version not found (tried include/version/"
                "cann_version.h, version.cfg, compiler/version.info, "
                "opp/version.info) under: %s" % cann_path)
            return False

        try:
            with open(info_file_path, 'r') as f:
                content = f.read()
            match = _match_cann_version(content)
            if match:
                groups = match.groups()
                major = int(groups[0])
                minor = int(groups[1])
                # Group 3 (patch) is absent when the third component is not
                # numeric (e.g. `8.2.T12.0.B077`); such a version counts as `.0`.
                patch = groups[2] if len(groups) > 2 else None
                _cann_version = major * 100 + minor * 10 + (
                    int(patch) if patch is not None and patch.isdigit() else 0)
            else:
                utils.print_warning(
                    "CANN version file found but version string not matched: %s"
                    % info_file_path)
                return False
        except OSError as e:
            utils.print_warning(f"Error reading CANN version file: {e}")
            return False

    if _cann_version < minimum_cann_version:
        utils.print_warning(
            'CANN version %d is too old: %d or newer is required'
            % (_cann_version, minimum_cann_version))
        return False

    return True


def get_cann_version(formatted: bool = False) -> int:
    """Return the CANN version cached in check_cann_version().

    If detection has not run (or failed) fall back to the minimum supported
    version rather than a hardcoded, possibly-wrong number.
    """
    global _cann_version
    if _cann_version is None:
        utils.print_warning(
            'check_cann_version() must be called first; '
            'assuming minimum CANN version %d' % minimum_cann_version)
        _cann_version = minimum_cann_version
    if formatted:
        return str(_cann_version)
    return _cann_version


def format_cann_version(version: int) -> str:
    """Render an encoded CANN version as a human-readable string.

    The encoding is ``major * 100 + minor * 10 + patch``, so ``851`` becomes
    ``'8.5.1'`` and ``900`` becomes ``'9.0.0'``. ``-1`` (not detected) renders
    as ``'unknown'``.
    """
    if version is None or version < 0:
        return 'unknown'
    major, rest = divmod(version, 100)
    minor, patch = divmod(rest, 10)
    return f'{major}.{minor}.{patch}'


def check_compute_capabilities(compiler, settings):
    """Return CUDA compute capabilities of the installed devices."""
    global _compute_capabilities
    try:
        src = '''
        #include <cuda_runtime_api.h>
        #include <stdio.h>
        #define CHECK_CUDART(x) { if ((x) != cudaSuccess) return 1; }

        int main() {
          int device_count;
          CHECK_CUDART(cudaGetDeviceCount(&device_count));
          for (int i = 0; i < device_count; i++) {
              cudaDeviceProp prop;
              CHECK_CUDART(cudaGetDeviceProperties(&prop, i));
              printf("%d%d ", prop.major, prop.minor);
          }
          return 0;
        }
        '''
        out = build_and_run(
            compiler, src,
            include_dirs=settings['include_dirs'],
            libraries=('cudart',),
            library_dirs=settings['library_dirs'],
            extra_compile_args=settings['extra_compile_args'])
        _compute_capabilities = set([int(o) for o in out.split()])
    except Exception as e:
        utils.print_warning('Cannot check compute capability\n{}'.format(e))
        return False

    return True


def get_compute_capabilities(formatted: bool = False) -> set[int]:
    return _compute_capabilities


def check_thrust_version(compiler, settings):
    global _thrust_version

    try:
        out = build_and_run(compiler, '''
        #include <thrust/version.h>
        #include <stdio.h>

        int main() {
          printf("%d", THRUST_VERSION);
          return 0;
        }
        ''', include_dirs=settings['include_dirs'],
                            extra_compile_args=settings['extra_compile_args'])
    except Exception as e:
        utils.print_warning('Cannot check Thrust version\n{}'.format(e))
        return False

    _thrust_version = int(out)

    return True


def get_thrust_version(formatted=False):
    """Return Thrust version cached in check_thrust_version()."""
    global _thrust_version
    if _thrust_version is None:
        msg = 'check_thrust_version() must be called first.'
        raise RuntimeError(msg)
    if formatted:
        return str(_thrust_version)
    return _thrust_version


def check_nccl_version(compiler, settings):
    global _nccl_version

    # NCCL 1.x does not provide version information.
    try:
        out = build_and_run(compiler,
                            '''
                            #ifndef CUPY_USE_HIP
                            #include <nccl.h>
                            #else
                            #include <rccl.h>
                            #endif
                            #include <stdio.h>
                            #ifdef NCCL_MAJOR
                            #ifndef NCCL_VERSION_CODE
                            #  define NCCL_VERSION_CODE \
                            (NCCL_MAJOR * 1000 + NCCL_MINOR * 100 + NCCL_PATCH)
                            #endif
                            #else
                            #  define NCCL_VERSION_CODE 0
                            #endif
                            int main() {
                              printf("%d", NCCL_VERSION_CODE);
                              return 0;
                            }
                            ''',
                            include_dirs=settings['include_dirs'],
                            define_macros=settings['define_macros'],
                            extra_compile_args=settings['extra_compile_args'])

    except Exception as e:
        utils.print_warning('Cannot include NCCL\n{}'.format(e))
        return False

    _nccl_version = int(out)

    return True


def get_nccl_version(formatted=False):
    """Return NCCL version cached in check_nccl_version()."""
    global _nccl_version
    if _nccl_version is None:
        msg = 'check_nccl_version() must be called first.'
        raise RuntimeError(msg)
    if formatted:
        if _nccl_version == 0:
            return '1.x'
        return str(_nccl_version)
    return _nccl_version


def check_nvtx(compiler, settings):
    if PLATFORM_WIN32:
        if _environment.get_nvtx_path() is None:
            utils.print_warning('NVTX unavailable')
            return False
    return True


def check_cub_version(compiler, settings):
    global _cub_version
    global _cub_path

    # This is guaranteed to work for any CUB source because the search
    # precedence follows that of include paths.
    # - On CUDA, CUB < 1.9.9 does not provide version.cuh and would error out
    # - On ROCm, hipCUB has the same version as rocPRIM (as of ROCm 3.5.0)
    try:
        out = build_and_run(compiler,
                            '''
                            #ifndef CUPY_USE_HIP
                            #include <cub/version.cuh>
                            #else
                            #include <hipcub/hipcub_version.hpp>
                            #endif
                            #include <stdio.h>

                            int main() {
                              #ifndef CUPY_USE_HIP
                              printf("%d", CUB_VERSION);
                              #else
                              printf("%d", HIPCUB_VERSION);
                              #endif
                              return 0;
                            }''',
                            include_dirs=settings['include_dirs'],
                            define_macros=settings['define_macros'],
                            extra_compile_args=settings['extra_compile_args'])
    except Exception as e:
        # could be in a git submodule?
        try:
            # CuPy's bundle
            cupy_cub_include = os.path.join(
                cupy_builder.get_context().source_root,
                "third_party/cccl")
            a = subprocess.run(
                " ".join(["git", "describe", "--tags"]),
                capture_output=True,
                shell=True,
                cwd=cupy_cub_include,
            )
            if a.returncode == 0:
                tag = a.stdout.decode()[:-1]

                # CUB's tag convention changed after 1.8.0: "v1.9.0" -> "1.9.0"
                # In any case, we normalize it to be in line with CUB_VERSION
                if tag.startswith('v'):
                    tag = tag[1:]
                tag = tag.split('.')
                out = int(tag[0]) * 100000 + int(tag[1]) * 100
                try:
                    out += int(tag[2])
                except ValueError:
                    # there're local commits so tag is like 1.8.0-1-gdcbb288f,
                    # we add the number of commits to the version
                    local_patch = tag[2].split('-')
                    out += int(local_patch[0]) + int(local_patch[1])
            else:
                raise RuntimeError('Cannot determine CUB version from git tag'
                                   '\n{}'.format(e))
        except Exception as e:
            utils.print_warning('Cannot determine CUB version\n{}'.format(e))
            # 0: CUB is not built (makes no sense), -1: built with unknown ver
            out = -1

    _cub_version = int(out)
    settings['define_macros'].append(('CUPY_CUB_VERSION_CODE', _cub_version))
    return True  # we always build CUB


def get_cub_version(formatted=False):
    """Return CUB version cached in check_cub_version()."""
    global _cub_version
    if _cub_version is None:
        msg = 'check_cub_version() must be called first.'
        raise RuntimeError(msg)
    if formatted:
        if _cub_version == -1:
            return '<unknown>'
        return str(_cub_version)
    return _cub_version


def check_jitify_version(compiler, settings):
    global _jitify_version

    try:
        cupy_jitify_include = os.path.join(
            cupy_builder.get_context().source_root,
            "third_party/jitify")
        # Unfortunately Jitify does not have any identifiable name (branch,
        # tag, etc), so we must use the commit here
        a = subprocess.run(
            " ".join(["git", "rev-parse", "--short", "HEAD"]),
            capture_output=True,
            shell=True,
            cwd=cupy_jitify_include,
        )
        if a.returncode == 0:
            out = a.stdout.decode()[:-1]  # unlike elsewhere, out is a str here
        else:
            raise RuntimeError('Cannot determine Jitify version from git')
    except Exception as e:
        utils.print_warning('Cannot determine Jitify version\n{}'.format(e))
        # 0: Jitify is not built (makes no sense), -1: built with unknown ver
        out = -1

    _jitify_version = out
    settings['define_macros'].append(('CUPY_JITIFY_VERSION_CODE',
                                      _jitify_version))
    return True  # we always build Jitify


def get_jitify_version(formatted=True):
    """Return Jitify version cached in check_jitify_version()."""
    global _jitify_version
    if _jitify_version is None:
        msg = 'check_jitify_version() must be called first.'
        raise RuntimeError(msg)
    if formatted:
        if _jitify_version == -1:
            return '<unknown>'
        return _jitify_version
    raise RuntimeError('Jitify version is a commit string')


def check_cutensor_version(compiler, settings):
    global _cutensor_version
    try:
        out = build_and_run(compiler, '''
        #include <cutensor.h>
        #include <stdio.h>
        #ifdef CUTENSOR_MAJOR
        #ifndef CUTENSOR_VERSION
        #define CUTENSOR_VERSION \
                (CUTENSOR_MAJOR * 1000 + CUTENSOR_MINOR * 100 + CUTENSOR_PATCH)
        #endif
        #else
        #  define CUTENSOR_VERSION 0
        #endif
        int main(int argc, char* argv[]) {
          printf("%d", CUTENSOR_VERSION);
          return 0;
        }
        ''', include_dirs=settings['include_dirs'],
                            extra_compile_args=settings['extra_compile_args'])
    except Exception as e:
        utils.print_warning('Cannot check cuTENSOR version\n{}'.format(e))
        return False

    _cutensor_version = int(out)

    if _cutensor_version < 2000:
        utils.print_warning(
            'Unsupported cuTENSOR version: {}'.format(_cutensor_version)
        )
        return False

    return True


def get_cutensor_version(formatted=False):
    """Return cuTENSOR version cached in check_cutensor_version()."""
    global _cutensor_version
    if _cutensor_version is None:
        msg = 'check_cutensor_version() must be called first.'
        raise RuntimeError(msg)
    return _cutensor_version


def check_cusparselt_version(compiler, settings):
    global _cusparselt_version
    try:
        out = build_and_run(compiler, '''
        #include <cusparseLt.h>
        #include <stdio.h>
        #ifndef CUSPARSELT_VERSION
        #define CUSPARSELT_VERSION 0
        #endif
        int main(int argc, char* argv[]) {
          printf("%d", CUSPARSELT_VERSION);
          return 0;
        }
        ''', include_dirs=settings['include_dirs'],
                            extra_compile_args=settings['extra_compile_args'])
    except Exception as e:
        utils.print_warning('Cannot check cuSPARSELt version\n{}'.format(e))
        return False

    _cusparselt_version = int(out)
    return True


def get_cusparselt_version(formatted=False):
    """Return cuSPARSELt version cached in check_cusparselt_version()."""
    global _cusparselt_version
    if _cusparselt_version is None:
        msg = 'check_cusparselt_version() must be called first.'
        raise RuntimeError(msg)
    return _cusparselt_version


def conda_get_target_name():
    out = None
    if PLATFORM_LINUX:
        plat = platform.machine()
        if plat == "aarch64":
            out = "sbsa-linux"
        else:
            out = f"{plat}-linux"
    elif PLATFORM_WIN32:
        out = 'x64'
    else:
        assert False
    logging.debug(f"{out=}")
    return out


@functools.cache
def is_conda_cross_compiling() -> bool:
    is_cross_compiling = os.environ.get('CONDA_BUILD_CROSS_COMPILATION', '0')
    # Recent conda compilers might set CONDA_BUILD_CROSS_COMPILATION to empty.
    if is_cross_compiling == '':
        is_cross_compiling = '0'
    return (int(is_cross_compiling, 0) == 1)


def conda_update_dirs(include_dirs, library_dirs):
    # Note: These hacks are needed for the dependency detection stage to
    # function, because we create a fresh compiler instance that does not
    # honor CFLAGS etc set in the conda-build environment.
    include_dirs = list(include_dirs)
    library_dirs = list(library_dirs)

    if is_conda_cross_compiling():
        # If we're cross compiling, we need to generate stub files that are
        # executable in the build environment, not the target environment.
        # This assumes, however, that the build/host environments see the same
        # CUDA Toolkit.
        if os.environ.get('CONDA_OVERRIDE_CUDA', '0').startswith(('12', '13')):
            include_dirs.insert(
                0,
                f'{os.environ["BUILD_PREFIX"]}/targets/x86_64-linux/include')
            library_dirs.insert(
                0, f'{os.environ["BUILD_PREFIX"]}/targets/x86_64-linux/lib')
            library_dirs.insert(0, f'{os.environ["BUILD_PREFIX"]}/lib/stubs')
        elif os.environ.get('CONDA_OVERRIDE_CUDA', '0').startswith('11'):
            include_dirs.append('/usr/local/cuda/include')
            library_dirs.append('/usr/local/cuda/lib64/stubs')

        # for optional dependencies
        include_dirs.append(f'{os.environ["BUILD_PREFIX"]}/include')
        library_dirs.append(f'{os.environ["BUILD_PREFIX"]}/lib')

    if os.environ.get('CONDA_OVERRIDE_CUDA', '0').startswith(('12', '13')):
        if PLATFORM_LINUX:
            include_dirs.append(
                f'{os.environ["BUILD_PREFIX"]}/targets/'
                f'{conda_get_target_name()}/include')  # for crt headers
            library_dirs.append(f'{os.environ["PREFIX"]}/lib/stubs')
            # for optional dependencies
            include_dirs.append(f'{os.environ["PREFIX"]}/include')
            library_dirs.append(f'{os.environ["PREFIX"]}/lib')
        else:
            # there seems to be no stubs for windows
            # for optional dependencies
            include_dirs.append(
                f'{os.environ["LIBRARY_INC"]}')  # $PREFIX/Library/include
            library_dirs.append(
                f'{os.environ["LIBRARY_LIB"]}')  # $PREFIX/Library/lib

    return include_dirs, library_dirs


def build_shlib(compiler, source, libraries=(),
                include_dirs=(), library_dirs=(), define_macros=None,
                extra_compile_args=()):
    include_dirs, library_dirs = conda_update_dirs(include_dirs, library_dirs)
    logging.debug(include_dirs)

    with _tempdir() as temp_dir:
        fname = os.path.join(temp_dir, 'a.cpp')
        with open(fname, 'w') as f:
            f.write(source)
        objects = compiler.compile([fname], output_dir=temp_dir,
                                   include_dirs=include_dirs,
                                   macros=define_macros,
                                   extra_postargs=list(extra_compile_args))

        try:
            postargs = ['/MANIFEST'] if PLATFORM_WIN32 else []
            compiler.link_shared_lib(objects,
                                     os.path.join(temp_dir, 'a'),
                                     libraries=libraries,
                                     library_dirs=library_dirs,
                                     extra_postargs=postargs,
                                     target_lang='c++')
        except Exception as e:
            msg = 'Cannot build a stub file.\nOriginal error: {}'.format(e)
            raise Exception(msg)


def build_and_run(compiler, source, libraries=(),
                  include_dirs=(), library_dirs=(), define_macros=None,
                  extra_compile_args=()):
    include_dirs, library_dirs = conda_update_dirs(include_dirs, library_dirs)
    logging.debug(include_dirs)

    with _tempdir() as temp_dir:
        fname = os.path.join(temp_dir, 'a.cpp')
        with open(fname, 'w') as f:
            f.write(source)

        objects = compiler.compile([fname], output_dir=temp_dir,
                                   include_dirs=include_dirs,
                                   macros=define_macros,
                                   extra_postargs=list(extra_compile_args))

        try:
            postargs = ['/MANIFEST'] if PLATFORM_WIN32 else []
            compiler.link_executable(objects,
                                     os.path.join(temp_dir, 'a'),
                                     libraries=libraries,
                                     library_dirs=library_dirs,
                                     extra_postargs=postargs,
                                     target_lang='c++')
        except Exception as e:
            msg = 'Cannot build a stub file.\nOriginal error: {}'.format(e)
            raise Exception(msg)

        try:
            out = subprocess.check_output(os.path.join(temp_dir, 'a'))
            return out

        except Exception as e:
            msg = 'Cannot execute a stub file.\nOriginal error: {}'.format(e)
            raise Exception(msg)
