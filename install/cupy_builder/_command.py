from __future__ import annotations

import itertools
import json
import multiprocessing
import os
import os.path
import shutil
import subprocess
import sys
from typing import Any

import setuptools
import setuptools.command.build_ext

# _build_shared.py: verbatim copy from NVIDIA/cuda-python; keep it identical.
from _build_shared import configure_msvc_for_sccache
from _build_shared import drop_empty_venv_include_dir
import build_hooks
import cupy_builder
import cupy_builder.install_build as build
from cupy_builder._context import Context
from cupy_builder._compiler import DeviceCompilerUnix, DeviceCompilerWin32


def filter_files_by_extension(
        sources: list[str],
        extension: str,
) -> tuple[list[str], list[str]]:
    sources_selected = []
    sources_others = []
    for src in sources:
        if os.path.splitext(src)[1] == extension:
            sources_selected.append(src)
        else:
            sources_others.append(src)
    return sources_selected, sources_others


def compile_device_code(
        ctx: Context,
        ext: setuptools.Extension,
        force: bool = False,
) -> tuple[list[str], list[str]]:
    """Compiles device code ("*.cu").

    This method invokes the device compiler (nvcc/hipcc) to build object
    files from device code, then returns the tuple of:
    - list of remaining (non-device) source files ("*.cpp")
    - list of compiled object files for device code ("*.o")

    With ``force``, cached object files are rebuilt even if up to date.
    """
    sources = [os.fspath(src) for src in ext.sources]
    sources_cu, sources_cpp = filter_files_by_extension(sources, ".cu")
    if len(sources_cu) == 0:
        # No device code used in this extension.
        return sources, []

    if sys.platform == 'win32':
        compiler = DeviceCompilerWin32(ctx)
    else:
        compiler = DeviceCompilerUnix(ctx)

    objects = []
    for src in sources_cu:
        print(f'{ext.name}: Device code: {src}')
        obj_ext = 'obj' if sys.platform == 'win32' else 'o'
        # TODO(kmaehashi): embed CUDA version in path
        obj = f'build/temp.device_objects/{src}.{obj_ext}'
        if (not force and os.path.exists(obj)
                and _get_timestamp(src) < _get_timestamp(obj)):
            print(f'{ext.name}: Reusing cached object file: {obj}')
        else:
            os.makedirs(os.path.dirname(obj), exist_ok=True)
            print(f'{ext.name}: Building: {obj}')
            compiler.compile(obj, src, ext)
        objects.append(obj)

    return sources_cpp, objects


def _get_timestamp(path: str | os.PathLike[str]) -> float:
    stat = os.lstat(path)
    return max(stat.st_atime, stat.st_mtime, stat.st_ctime)


def dumpbin_dependents(dumpbin: str, path: str) -> list[str]:
    args = [dumpbin, '/nologo', '/dependents', path]
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE)
    except FileNotFoundError:
        print(f'*** DUMPBIN not found: {args}')
        return []
    if p.returncode != 0:
        print(f'*** DUMPBIN failed ({p.returncode}): {args}')
        return []
    sections = p.stdout.decode().split('\r\n\r\n')
    for num, section in enumerate(sections):
        if 'Image has the following dependencies:' in section:
            return [line.strip() for line in sections[num+1].splitlines()]
    print(f'*** DUMPBIN output could not be parsed: {args}')
    return []


class custom_build_ext(setuptools.command.build_ext.build_ext):

    """Custom `build_ext` command to include CUDA C source files."""

    # Lines matching any of these substrings are excluded from the
    # Pyx_WriteUnraisable check in `_check_noexcept`. Cython emits a
    # Pyx_WriteUnraisable call site whenever a cdef function marked
    # `noexcept` has a code path that could raise -- these particular
    # patterns correspond to functions where raising cannot be avoided
    # (dunder deallocators, Python/CUDA C-API callbacks) and where
    # swallowing the exception is intentional.
    _NOEXCEPT_EXCLUDES = (
        '__dealloc__',
        'const char *name',
        'pycapsule_deleter',
        'cupy.cuda.thrust.cupy_malloc',
        '._streamCallbackFunc',
        '._HostFnFunc',
    )

    def finalize_options(self) -> None:
        super().finalize_options()
        # A per-build venv path on every -I line defeats sccache's
        # preprocessor cache; see _build_shared.drop_empty_venv_include_dir().
        self.include_dirs = drop_empty_venv_include_dir(self.include_dirs)
        # A stale .so from a previous build configuration (CUDA version,
        # CUDA Python, toolchain, debug/coverage) looks perfectly fresh; see
        # build_hooks._check_build_config().
        if build_hooks.force_build_ext:
            self.force = True

    def _cythonize(self, nthreads: int) -> None:
        # Defer importing Cython as it may be installed via setup_requires if
        # the user does not have Cython installed.
        import Cython.Build

        ctx = cupy_builder.get_context()
        compiler_directives = {
            'linetrace': ctx.linetrace,
            'profile': ctx.profile,
            # Embed signatures for Sphinx documentation.
            'embedsignature': True,
            # Allow not implementing reversed method
            # https://github.com/cupy/cupy/issues/5893#issuecomment-944909015
            'c_api_binop_methods': True,
            # Keep the behavior same as Cython 0.29.x.
            # https://github.com/cupy/cupy/pull/8457#issuecomment-2656568499
            'binding': False,
            'warn.deprecated.IF': False,   # suppress IF deprecation warning
            'freethreading_compatible': True,
        }

        # Compile-time constants to be used in Cython code
        compile_time_env: dict[str, Any] = {}

        # Enable CUDA Python.
        use_cuda_python = ctx.use_cuda_python
        compile_time_env['CUPY_USE_CUDA_PYTHON'] = use_cuda_python
        compile_time_env['CUPY_CUDA_BINDINGS_VERSION'] = ''
        compile_time_env['CUPY_NVMATH_VERSION'] = ''
        if use_cuda_python:
            print('Using CUDA Python')
            import cuda.bindings
            import nvmath
            compile_time_env['CUPY_CUDA_BINDINGS_VERSION'] = (
                cuda.bindings.__version__)
            compile_time_env['CUPY_NVMATH_VERSION'] = nvmath.__version__

        compile_time_env['CUPY_CUFFT_STATIC'] = False
        compile_time_env['CUPY_CYTHON_VERSION'] = Cython.__version__
        if ctx.use_hip:  # on ROCm/HIP
            compile_time_env['CUPY_CUDA_VERSION'] = 0
            compile_time_env['CUPY_HIP_VERSION'] = build.get_hip_version()
        else:  # on CUDA
            compile_time_env['CUPY_CUDA_VERSION'] = (
                ctx.features['cuda'].get_version())
            compile_time_env['CUPY_HIP_VERSION'] = 0

        print('Compile-time constants: ' +
              json.dumps(compile_time_env, indent=4))

        if sys.platform == 'win32':
            # Disable multiprocessing on Windows (spawn)
            nthreads = 0

        if ctx.werror:
            import Cython.Compiler.Options
            Cython.Compiler.Options.warning_errors = True
        # cythonize's workers only inherit Options when forked; the Linux
        # default is forkserver since Python 3.14.
        force_fork = bool(ctx.werror and nthreads)
        if force_fork:
            start_method = multiprocessing.get_start_method(allow_none=True)
            multiprocessing.set_start_method('fork', force=True)
        try:
            # Cython's up-to-date check ignores compile_time_env, so a forced
            # build regenerates the C++ too.
            Cython.Build.cythonize(
                self.extensions, verbose=True, nthreads=nthreads,
                language_level=3, compiler_directives=compiler_directives,
                annotate=ctx.annotate, compile_time_env=compile_time_env,
                force=self.force)
        finally:
            if force_fork:
                multiprocessing.set_start_method(start_method, force=True)

        if os.environ.get('CUPY_TEST_CYTHON_NOEXCEPT'):
            self._check_noexcept()

    def _check_noexcept(self) -> None:
        """Grep cython-generated .cpp for Pyx_WriteUnraisable call sites that
        don't match the known-safe exclusion list. Runs here (immediately
        after cythonize) so the generated .cpp are produced from the exact
        compiler directives + compile-time env above -- no duplicate dicts
        to drift. Opt-in via CUPY_TEST_CYTHON_NOEXCEPT=1 so local
        `pip install -e .` is unaffected; CI enables it in build-wheel.yml.
        """
        violations: list[str] = []
        for ext in self.extensions:
            for src in ext.sources:
                if not src.endswith('.pyx'):
                    continue
                cpp = src[:-4] + '.cpp'
                if not os.path.exists(cpp):
                    continue
                with open(cpp) as f:
                    for lineno, line in enumerate(f, 1):
                        if 'Pyx_WriteUnraisable' not in line:
                            continue
                        if any(ex in line for ex in self._NOEXCEPT_EXCLUDES):
                            continue
                        violations.append(f'{cpp}:{lineno}: {line.strip()}')
        if violations:
            raise RuntimeError(
                'Possibly noexcept-violating functions found:\n'
                + '\n'.join(violations)
                + '\n\nIf these functions can raise, remove the noexcept '
                'annotation. If they cannot, extend '
                'custom_build_ext._NOEXCEPT_EXCLUDES.')

    def build_extensions(self) -> None:
        ctx = cupy_builder.get_context()
        num_jobs = int(os.environ.get('CUPY_NUM_BUILD_JOBS', '4'))
        if num_jobs > 1:
            self.parallel = num_jobs

        if (sys.platform == 'win32' and
                hasattr(self.compiler, 'initialize')):  # i.e., MSVCCompiler
            # Initialize to get path to the host compiler (cl.exe).
            # This also workarounds a bug in setuptools/distutils on Windows by
            # initializing the compiler before starting a thread.
            # By default, MSVCCompiler performs initialization in the
            # first compilation. However, in parallel compilation mode,
            # the init code runs in each thread and messes up the internal
            # state as the init code is not locked and is not idempotent.
            # https://github.com/pypa/setuptools/blob/v60.0.0/setuptools/_distutils/_msvccompiler.py#L322-L327
            self.compiler.initialize()
            configure_msvc_for_sccache(self.compiler)
            if hasattr(self.compiler, 'cc'):
                cc = self.compiler.cc
                print(f'Detected host compiler: {cc}')
                ctx.win32_cl_exe_path = cc

        # Compile "*.pyx" files into "*.cpp" files.
        print('Cythonizing...')
        self._cythonize(num_jobs)

        # Change an extension in each source filenames from "*.pyx" to "*.cpp".
        # c.f. `Cython.Distutils.old_build_ext`
        for ext in self.extensions:
            sources_pyx, sources_others = filter_files_by_extension(
                ext.sources, '.pyx')
            sources_cpp = ['{}.cpp'.format(os.path.splitext(src)[0])
                           for src in sources_pyx]
            ext.sources = sources_cpp + sources_others
            for src in ext.sources:
                if not os.path.isfile(src):
                    raise RuntimeError(f'Fatal error: missing file: {src}')

        print('Building extensions...')
        super().build_extensions()

        if sys.platform == 'win32':
            print('Generating DLL dependency list...')

            # Find "dumpbin.exe" next to "lib.exe".
            dumpbin = os.path.join(
                os.path.dirname(self.compiler.lib), 'dumpbin.exe')

            # Save list of dependent DLLs for all extension modules.
            depends = sorted(set(sum([
                dumpbin_dependents(dumpbin, f) for f in self.get_outputs()
            ], [])))

            depends_json = os.path.join(
                self.build_lib, 'cupy', '.data', '_depends.json')
            os.makedirs(os.path.dirname(depends_json), exist_ok=True)
            with open(depends_json, 'w') as f:
                json.dump({'depends': depends}, f)

    def build_extension(self, ext: setuptools.Extension) -> None:
        ctx = cupy_builder.get_context()

        # The setuptools always uses temp dir for PEP 660 builds, which means
        # incremental compilation is not possible. Here we workaround that by
        # manually checking if the build can be skipped. See also:
        # https://github.com/pypa/setuptools/blob/v78.1.0/setuptools/command/editable_wheel.py#L333-L334
        # https://github.com/pypa/setuptools/blob/v78.1.0/setuptools/_distutils/command/build_ext.py#L532-L538
        if ctx.setup_command == 'editable_wheel' and not self.force:
            ext_build_lib = self.get_ext_fullpath(ext.name)
            ext_inplace = os.path.relpath(ext_build_lib, self.build_lib)
            if (os.path.exists(ext_inplace) and
                    max(_get_timestamp(f) for f in itertools.chain(
                        ext.sources, ext.depends,
                    ))
                    < _get_timestamp(ext_inplace)):
                print(f'skip building \'{ext.name}\' extension (up-to-date)')
                # Pretend as if it was just built.
                os.makedirs(os.path.dirname(ext_build_lib), exist_ok=True)
                shutil.copy2(ext_inplace, ext_build_lib)
                return

        # Compile "*.cu" files into object files.
        sources_cpp, extra_objects = compile_device_code(
            ctx, ext, force=bool(self.force))

        # Remove device code from list of sources, and instead add compiled
        # object files to link.
        ext.sources = sources_cpp
        ext.extra_objects = extra_objects + ext.extra_objects

        # Let setuptools do the rest of the build process, i.e., compile
        # "*.cpp" files and link object files generated from "*.cu".
        super().build_extension(ext)
