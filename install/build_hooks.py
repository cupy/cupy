# This module implements basic PEP 517 backend support, see e.g.
# - https://peps.python.org/pep-0517/
# - https://setuptools.pypa.io/en/latest/build_meta.html#dynamic-build-dependencies-and-other-build-meta-tweaks
# Specifically, there are 5 APIs required to create a proper build backend, see below.

import functools
import glob
import importlib.util
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import Cython as _Cython
from Cython.Build import cythonize
from Cython.Compiler import Options as _CythonOptions
from setuptools import Extension
from setuptools import build_meta as _build_meta

import _build_shared
from _build_shared import (
    _BUILD_DIR,
    _abi_stamp_path,
    _check_toolchain_available,
    _cython_cache_path,
    _get_cuda_path,
    _stable_cython_alias,
    check_build_key,
    record_build_key,
    resolve_toolchain,
)

prepare_metadata_for_build_editable = _build_meta.prepare_metadata_for_build_editable
prepare_metadata_for_build_wheel = _build_meta.prepare_metadata_for_build_wheel
build_sdist = _build_meta.build_sdist
get_requires_for_build_sdist = _build_meta.get_requires_for_build_sdist


def __getattr__(name):
    # setup.py reads ``build_hooks.force_build_ext``; the flag itself lives in
    # _build_shared, where check_build_key() sets it.
    if name == "force_build_ext":
        return _build_shared.force_build_ext
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Note: There is no support guarantee for environment variables like CUDA_PYTHON_COVERAGE,
# CUDA_PYTHON_TOOLCHAIN, CUDA_PYTHON_CYTHON_CACHE_DIR, etc. They may be removed
# or changed in the future.
COMPILE_FOR_COVERAGE = bool(int(os.environ.get("CUDA_PYTHON_COVERAGE", "0")))
# CUDA_PYTHON_WERROR=1 turns C/C++ compiler warnings into errors. CI sets it
# for the wheel builds; it is off by default because source builds run on
# compilers we do not control. Meant for optimized builds: a debug build
# (-O0) trips the _FORTIFY_SOURCE "#warning" on glibc toolchains.
WARNINGS_AS_ERRORS = bool(int(os.environ.get("CUDA_PYTHON_WERROR", "0")))
# CUDA_PYTHON_SKIP_CLANG_TIDY=1 skips the clang-tidy check of the handwritten
# C++ sources (see check_with_clang_tidy). It is read when the check runs.


def _import_cuda_bindings():
    """Import cuda.bindings and work around PEP 517 namespace shadowing.

    The problem and the repair are the same as in _build_shared._import_get_cuda_path_or_home().
    See https://github.com/NVIDIA/cuda-python/issues/1824. In an isolated build,
    the project's own ``cuda/`` directory is the whole ``cuda`` namespace. The
    cuda-bindings that pip installed into the build environment is not importable
    until this function adds its ``cuda/`` directory to the namespace path.
    Raises ModuleNotFoundError when no cuda-bindings is installed.

    importlib.metadata is no alternative: pip's in-process hook runner forwards
    ``find_distributions`` without the requested name, so it reports this
    project's own metadata for any name.
    """
    try:
        import cuda.bindings
    except ModuleNotFoundError as exc:
        if exc.name not in ("cuda", "cuda.bindings"):
            raise
        import cuda

        for p in sys.path:
            sp_cuda = Path(p) / "cuda"
            if (sp_cuda / "bindings").is_dir():
                cuda.__path__ = list(cuda.__path__) + [str(sp_cuda)]
                break
        else:
            raise
        import cuda.bindings
    return cuda.bindings


def _installed_cuda_bindings() -> tuple:
    """(version string, CUDA_VERSION) of the cuda-bindings in the build environment.

    ``cuda.bindings.driver.CUDA_VERSION`` is the ``CUDA_VERSION`` macro of the
    ``cuda.h`` that the installed cuda-bindings was generated from, for example
    13040. The header rule compares against it because it is exact. The version
    string is not exact: a development build inherits it from the previous
    release's tag. Raises ModuleNotFoundError when no cuda-bindings is installed.
    """
    bindings = _import_cuda_bindings()
    driver = importlib.import_module("cuda.bindings.driver")
    return bindings.__version__, int(driver.CUDA_VERSION)


_PACKAGE_DIR = Path(__file__).parent / "cuda" / "core"
_PYPROJECT_PATH = Path(__file__).parent / "pyproject.toml"


@functools.cache
def _load_bindings_floor():
    """Load cuda/core/_bindings_floor.py, the module that reads, formats and checks the floor.

    The load is by file path: the package that this backend builds is not
    importable during its own build. The module deliberately uses the standard
    library only.
    """
    path = _PACKAGE_DIR / "_bindings_floor.py"
    spec = importlib.util.spec_from_file_location("_cuda_core_bindings_floor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def _bindings_floors() -> dict:
    """The cuda-bindings floor per CUDA major, from the cu<major> extras of pyproject.toml.

    The extras are the single place that declares the floors. The build, the
    import-time check, the docs and CI all derive from them. See
    cuda/core/_bindings_floor.py. A malformed extra fails the build here.
    """
    import tomllib

    with open(_PYPROJECT_PATH, "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]
    try:
        return _load_bindings_floor().floors_from_extras(extras)
    except ValueError as exc:
        raise RuntimeError(f"{_PYPROJECT_PATH}: {exc}") from exc


def _floor_for(cuda_major) -> tuple:
    """The floor of `cuda_major`, or a build error that names the supported majors."""
    floors = _bindings_floors()
    major = int(cuda_major)
    if major not in floors:
        raise RuntimeError(
            f"cuda.core does not support CUDA {major}. The supported CUDA major versions are "
            f"{', '.join(str(m) for m in floors)}."
        )
    return floors[major]


def _cuda_h_path(cuda_path: str) -> str:
    """The cuda.h under cuda_path, with symlinks such as /usr/local/cuda resolved for messages."""
    return os.path.realpath(os.path.join(cuda_path, "include", "cuda.h"))


def _read_cuda_h_version(cuda_path: str) -> int:
    """The CUDA_VERSION macro of the cuda.h under cuda_path, for example 13040 for 13.4."""
    cuda_h = _cuda_h_path(cuda_path)
    try:
        with open(cuda_h, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^#\s*define\s+CUDA_VERSION\s+(\d+)\s*$", line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    raise RuntimeError(
        f"Cannot read CUDA_VERSION from {cuda_h}. "
        "Ensure CUDA_PATH or CUDA_HOME points to a CUDA Toolkit with include/cuda.h."
    )


def _cccl_toolchain_flags(name, compile_args, link_args):
    if name == "msvc":
        # CCCL headers require the conforming MSVC preprocessor.
        compile_args.append("/Zc:preprocessor")
    return compile_args, link_args


def _resolve_toolchain(debug=False, compile_for_coverage=False):
    """Resolve the C/C++ toolchain from CUDA_PYTHON_TOOLCHAIN (cuda.core flags).

    See _build_shared.resolve_toolchain() for the return value and the
    environment handling. What is specific to cuda.core is declared here.
    """
    return resolve_toolchain(
        # c++17: required by structured bindings and if constexpr in cuda/core/_cpp/.
        cxx_std=17,
        debug=debug,
        compile_for_coverage=compile_for_coverage,
        warnings_as_errors=WARNINGS_AS_ERRORS,
        tweak=_cccl_toolchain_flags,
    )


@functools.cache
def _determine_cuda_major_version() -> str:
    """Determine the CUDA major version for building cuda.core.

    This version is used for two purposes:
    1. Determining which cuda-bindings version to install as a build dependency
    2. Setting CUDA_CORE_BUILD_MAJOR for Cython compile-time conditionals

    The version is derived from (in order of priority):
    1. CUDA_CORE_BUILD_MAJOR environment variable (explicit override, e.g. in CI)
    2. CUDA_VERSION macro in cuda.h from CUDA_PATH or CUDA_HOME

    Since CUDA_PATH or CUDA_HOME is required for the build (to provide include
    directories), the cuda.h header should always be available. The override
    only skips this detection. _check_build_configuration() still reads the
    header and rejects one whose major disagrees.
    """
    # Explicit override, e.g. in CI.
    cuda_major = os.environ.get("CUDA_CORE_BUILD_MAJOR")
    if cuda_major is not None:
        print("CUDA MAJOR VERSION:", cuda_major)
        return cuda_major

    # Derive from the CUDA headers (the authoritative source for what we compile against).
    try:
        cuda_version = _read_cuda_h_version(_get_cuda_path())
    except RuntimeError as exc:
        # CUDA_PATH or CUDA_HOME is required for the build, so we should not reach
        # here in normal circumstances. Raise an error to make the issue clear.
        raise RuntimeError(
            "Cannot determine CUDA major version. "
            "Set CUDA_CORE_BUILD_MAJOR environment variable, or ensure CUDA_PATH or CUDA_HOME "
            "points to a valid CUDA installation with include/cuda.h."
        ) from exc
    # CUDA_VERSION is e.g. 12020 for 12.2.
    cuda_major = str(cuda_version // 1000)
    print("CUDA MAJOR VERSION:", cuda_major)
    return cuda_major


def _check_build_configuration(cuda_path: str, cuda_major: str) -> int:
    """Reject build configurations that cuda.core does not support.

    Returns the ``CUDA_VERSION`` of the header that the installed cuda-bindings
    was generated from, for _build_define_macros().

    cuda.core supports one configuration per CUDA major series. The installed
    cuda-bindings is at least the floor of the series, the cu<major> extra in
    pyproject.toml. The cuda.h that it compiles against has the major.minor of
    the header that cuda-bindings was generated from, its driver.CUDA_VERSION.
    The pip build requirement in get_requires_for_build_* states both, but
    conda-forge, pixi and --no-build-isolation installs bypass it. The check
    therefore lives here, where every build path passes.

    Without this check, a too-old cuda-bindings surfaces late as an ImportError
    at module init or as a feature that is silently compiled out. A mismatched
    header surfaces as an unclear Cython error. See
    https://github.com/NVIDIA/cuda-python/issues/2783.
    """
    floor = _load_bindings_floor()
    major = int(cuda_major)
    floor_triple = _floor_for(major)
    requirement = floor.bindings_requirement(floor_triple)

    try:
        bindings_version, bindings_cuda_version = _installed_cuda_bindings()
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "cuda.core requires cuda-bindings to build. Isolated builds install it automatically. "
            f"For other builds, install '{requirement}'."
        ) from exc
    bindings = floor.release_triple(bindings_version)
    if bindings is None:
        raise RuntimeError(
            f"Cannot parse the installed cuda-bindings version {bindings_version!r}. "
            "A shallow git clone of cuda-bindings reports a bogus version. See CONTRIBUTING.md."
        )
    if bindings[0] != major:
        raise RuntimeError(
            f"This cuda.core build is for CUDA {major}, but the installed cuda-bindings is "
            f"{bindings_version}. Install '{requirement}'."
        )
    if bindings < floor_triple:
        raise RuntimeError(
            f"cuda.core requires cuda-bindings >= {floor.format_version(floor_triple)} "
            f"for CUDA {major}, but {bindings_version} is installed. Install '{requirement}'."
        )

    cuda_version = _read_cuda_h_version(cuda_path)
    header = floor.header_minor(cuda_version)
    generated_from = floor.header_minor(bindings_cuda_version)
    if header != generated_from:
        needed, found = f"{generated_from[0]}.{generated_from[1]}", f"{header[0]}.{header[1]}"
        raise RuntimeError(
            f"cuda.core needs CUDA {needed} headers to build with the installed cuda-bindings {bindings_version}, "
            f"but {_cuda_h_path(cuda_path)} is CUDA {found}. This is a build-time requirement only: at run time "
            f"cuda.core supports older CUDA {major}.x drivers and toolkits, see {floor.SUPPORT_URL}. Point "
            f"CUDA_PATH or CUDA_HOME at a CUDA {needed} toolkit, or install cuda-bindings {found}.x. For an "
            "isolated build, constrain cuda-bindings with PIP_CONSTRAINT or build with --no-build-isolation."
        )
    print(f"Build configuration: CUDA {header[0]}.{header[1]} headers, cuda-bindings {bindings_version}")
    return bindings_cuda_version


def _build_define_macros(cuda_major: str, bindings_cuda_version: int | None = None) -> list:
    """Preprocessor macros that carry the build decision into the C++. See _cpp/rt/versions.hpp.

    ``bindings_cuda_version`` is the header that the installed cuda-bindings was
    generated from, as _check_build_configuration() returns it. versions.hpp
    fails the compile unless the ``cuda.h`` the compiler resolved has the same
    major.minor, so the Python read of ``cuda.h`` can never silently disagree
    with the compiler's.
    """
    major = int(cuda_major)
    macros = [
        ("CUDA_CORE_BUILD_MAJOR", str(major)),
        ("CUDA_CORE_MIN_CUDA_VERSION", str(_load_bindings_floor().cuda_version_of(_floor_for(major)))),
    ]
    if bindings_cuda_version is not None:
        macros.append(("CUDA_CORE_BINDINGS_CUDA_VERSION", str(bindings_cuda_version)))
    return macros


# used later by setup()
_extensions = None

# Keep the pinned CCCL checkout inside cuda_core so it also travels into
# cibuildwheel's Linux container, which copies only this package directory.
_CCCL_SUBMODULE_DIR = Path(__file__).resolve().parent / "third_party" / "cccl"

# Records the build configuration (CUDA major, toolchain, debug/coverage) of
# the last completed build for this extension ABI, so setup.py can force
# build_ext when it changes. Written by record_build_config() after the
# PEP 517 backend succeeds.
_BUILD_CONFIG_STAMP = _abi_stamp_path(".build-config")


def _build_config_key(cuda_major, toolchain, debug, coverage):
    """Return a stable string key for the build configuration."""
    return f"cu{cuda_major}-{toolchain}-{'debug' if debug else 'opt'}{'-cov' if coverage else ''}"


def _check_build_config(toolchain, debug, coverage):
    """Return (cuda_major, config_key), and force a rebuild when the config changed.

    Cython's up-to-date check does not hash ``compile_time_env`` or the
    extension flags, so generated sources and compiled extensions from a
    previous configuration would otherwise be reused. Keying the generated-
    source directory fixes the generated C++, but not the compiled
    extension: in an editable install it lands in the source tree under a
    name keyed by the Python ABI tag alone. The build configuration (CUDA
    major, toolchain, debug/coverage) is therefore stamped and build_ext
    forced whenever it changes, so a stale .so is never packaged.
    """
    cuda_major = _determine_cuda_major_version()
    key = _build_config_key(cuda_major, toolchain, debug, coverage)
    check_build_key(_BUILD_CONFIG_STAMP, key, "Build config")

    return cuda_major, key


def record_build_config(key) -> None:
    """Stamp the exact configuration that `_build_cuda_core()` prepared.

    The PEP 517 hooks call this after the wheel or editable build succeeds,
    passing the key already checked rather than re-deriving from ambient
    state (setuptools' `build_ext.debug` is not `config_settings["debug"]`).
    """
    record_build_key(_BUILD_CONFIG_STAMP, key)


def _relativize_extension_sources(extensions) -> None:
    """Keep absolute source paths out of setuptools' temporary build tree."""
    for extension in extensions:
        extension.sources = [
            os.path.relpath(source, start=Path.cwd()) if os.path.isabs(source) else source
            for source in extension.sources
        ]


def _extension_sources(mod_name):
    """The module's .pyx plus its C++, if any: every .cpp under
    cuda/core/_cpp/<stem>/, or the single legacy file cuda/core/_cpp/<stem>.cpp.
    Example: _rt.pyx compiles every .cpp under _cpp/rt/."""
    sources = [f"cuda/core/{mod_name}.pyx"]
    cpp_stem = Path("cuda", "core", "_cpp", mod_name.lstrip("_"))
    if cpp_stem.is_dir():
        cpp_sources = sorted(str(path) for path in cpp_stem.rglob("*.cpp"))
        if not cpp_sources:
            raise RuntimeError(f"{cpp_stem}/ exists but contains no .cpp files")
        sources.extend(cpp_sources)
    elif cpp_stem.with_suffix(".cpp").is_file():
        sources.append(str(cpp_stem.with_suffix(".cpp")))
    return sources


def _extension_depends():
    """Headers whose edits must rebuild an extension: every header under a
    directory-form module's cuda/core/_cpp/<stem>/ (a single-file module has
    none).

    The same list serves every extension. A module that cimports a
    directory-form module compiles against the header its .pxd names, and
    cythonize copies each `depends` entry into its build directory before
    compiling, so the copied header finds its sibling includes beside it
    (quoted includes resolve next to the copy, not in the source tree).
    Listing the whole directory keeps the rule free of include parsing; the
    cost is that every extension rebuilds when any of these headers changes,
    exactly as editing the one monolithic header did before the split."""
    cpp = Path("cuda", "core", "_cpp")
    return sorted(
        str(path)
        for module_dir in cpp.iterdir()
        if module_dir.is_dir()
        for path in module_dir.rglob("*")
        if path.suffix in (".h", ".hpp")
    )


@functools.cache
def _get_cccl_include_dirs() -> list[str]:
    """Return the include dirs providing the CCCL headers to compile against.

    Always the pinned submodule, never the CTK's CCCL: cuda.core's feature set
    must not vary with whatever the build environment happens to ship, so a
    missing submodule is a build error rather than a fallback.

    Only libcu++ is listed: a CCCL checkout keeps one include root per
    component (see the "GitHub" section of CCCL's README) and cuda.core
    includes nothing from cub or thrust.
    """
    libcudacxx_include = _CCCL_SUBMODULE_DIR / "libcudacxx" / "include"

    # <cuda/tma> is where _tensor_map.pyx gets cuda::make_tma_descriptor, and
    # it postdates the rest of the layout, so it doubles as the version check.
    if not (libcudacxx_include / "cuda" / "tma").is_file():
        raise RuntimeError(
            f"The CCCL submodule at {_CCCL_SUBMODULE_DIR} is missing or not initialized. Run\n"
            "    git submodule update --init cuda_core/third_party/cccl"
        )

    return [str(libcudacxx_include)]


def _build_cuda_core(debug=False):
    # Customizing the build hooks is needed because we must defer cythonization until cuda-bindings,
    # now a required build-time dependency that's dynamically installed via the other hook below,
    # is installed. Otherwise, cimport any cuda.bindings modules would fail!
    #
    # This function populates "_extensions".
    global _extensions

    # Resolve CUDA first so the pathfinder import repairs PEP 517 namespace shadowing before importing bindings.
    cuda_path = _get_cuda_path()

    # Add cuda-bindings to sys.path so Cython can find .pxd files
    # This is needed for editable installs where meta path finders don't work for Cython
    # We need to add the directory containing the 'cuda' package so Cython can resolve
    # "from cuda.bindings cimport cydriver"
    cuda_package_dir = None
    try:
        cuda_bindings = _import_cuda_bindings()

        bindings_path = Path(cuda_bindings.__file__).parent  # .../cuda/bindings/
        print(f"Using cuda-bindings {cuda_bindings.__version__} from {bindings_path}", file=sys.stderr)
        cuda_package_dir = bindings_path.parent.parent  # .../cuda_bindings_13/ (contains cuda/)
        if str(cuda_package_dir) not in sys.path:
            sys.path.insert(0, str(cuda_package_dir))
            print(f"Added cuda-bindings parent path for Cython: {cuda_package_dir}", file=sys.stderr)
    except ImportError:
        # cuda-bindings not available in editable mode, will use installed version
        pass

    _posix_only_modules = frozenset(
        {
            "_utils/_wsl_locale",
        }
    )

    # It seems setuptools' wildcard support has problems for namespace packages,
    # so we explicitly spell out all Extension instances.
    def module_names():
        root_path = os.path.sep.join(["cuda", "core", ""])
        for filename in glob.glob(f"{root_path}/**/*.pyx", recursive=True):
            mod = filename[len(root_path) : -4]
            if sys.platform == "win32" and mod.replace(os.path.sep, "/") in _posix_only_modules:
                continue
            yield mod

    # The pinned CCCL must precede the toolkit's bundled headers.
    all_include_dirs = [*_get_cccl_include_dirs(), os.path.join(cuda_path, "include")]

    # Resolve the C/C++ toolchain (CUDA_PYTHON_TOOLCHAIN). The default (gnu on
    # Linux, msvc on Windows) reproduces the previous build behavior and does
    # not touch CC/CXX, so an externally-set compiler (e.g. sccache) survives.
    toolchain, _cc, _cxx, extra_compile_args, extra_link_args = _resolve_toolchain(
        debug=debug, compile_for_coverage=COMPILE_FOR_COVERAGE
    )
    _check_toolchain_available(toolchain)
    extra_cythonize_kwargs = {}
    if debug and sys.platform != "win32":
        extra_cythonize_kwargs["gdb_debug"] = True

    # Deliberately after the cuda.bindings import above: this re-enters
    # _get_cuda_path() and reads cuda.h, which must not run before the
    # pathfinder import has repaired PEP 517 namespace shadowing.
    cuda_major, config_key = _check_build_config(toolchain, debug, COMPILE_FOR_COVERAGE)
    bindings_cuda_version = _check_build_configuration(cuda_path, cuda_major)

    depends = _extension_depends()
    ext_modules = tuple(
        Extension(
            f"cuda.core.{mod.replace(os.path.sep, '.')}",
            sources=_extension_sources(mod),
            depends=depends,
            include_dirs=[
                "cuda/core/_include",
                "cuda/core/_cpp",
            ]
            + all_include_dirs,
            # The C++ branches on the CUDA major series only. _cpp/rt/versions.hpp
            # checks the cuda.h the compiler resolved against these macros.
            define_macros=_build_define_macros(cuda_major, bindings_cuda_version),
            language="c++",
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
        for mod in module_names()
    )

    nthreads = int(os.environ.get("CUDA_PYTHON_PARALLEL_LEVEL", os.cpu_count() // 2))
    # cuda/core/_build_info.pyx records both, next to the CUDA_VERSION of the
    # cuda.h the compiler resolved; cuda/core/__init__.py reads them at import.
    compile_time_env = {
        "CUDA_CORE_BUILD_MAJOR": int(cuda_major),
        "CUDA_CORE_BINDINGS_FLOOR": tuple(_floor_for(cuda_major)),
    }
    compiler_directives = {
        "embedsignature": True,
        "warn.deprecated.IF": False,
        "freethreading_compatible": True,
        "annotation_typing": False,
    }
    _CythonOptions.warning_errors = True
    if COMPILE_FOR_COVERAGE:
        compiler_directives["linetrace"] = True
    cache_path = _cython_cache_path(
        "cuda-core",
        compiler_directives=compiler_directives,
        compile_time_env=compile_time_env,
        language_level=3,
        cplus=True,
        debug=debug,
        cuda_major=cuda_major,
    )

    def _do_cythonize(cython_include_path):
        global _extensions
        _extensions = cythonize(
            ext_modules,
            verbose=True,
            language_level=3,
            # CUDA_PYTHON_COVERAGE deliberately generates in-tree so the sources can
            # be packaged; every other build gets its own per-configuration cache,
            # anchored alongside the stamp so both resolve the same from any cwd.
            # Cython also copies each extension's extern headers and `depends` under
            # this directory and compiles against the copies. Copies are refreshed by
            # mtime and never deleted, so remove build/ after renaming or deleting a
            # header under _cpp/.
            build_dir="." if COMPILE_FOR_COVERAGE else str(_BUILD_DIR / "cython" / config_key),
            nthreads=nthreads,
            compiler_directives=compiler_directives,
            compile_time_env=compile_time_env,
            include_path=cython_include_path,
            cache=cache_path,
            **extra_cythonize_kwargs,
        )

    if cache_path is not None:
        # Alias both Cython's bundled .pxd declarations and cuda.bindings declarations
        # under stable worktree-relative paths so Cython's cache fingerprint stays
        # stable across PEP 517 builds (which install deps under randomized prefixes).
        stdlib_target = Path(_Cython.__file__).parent / "Includes"
        stdlib_alias = Path(__file__).parent / ".cython-stdlib"
        bindings_alias = Path(__file__).parent / ".cython-bindings"

        with _stable_cython_alias(stdlib_target, stdlib_alias) as rel_stdlib:
            if cuda_package_dir is not None:
                with _stable_cython_alias(cuda_package_dir, bindings_alias) as rel_bindings:
                    _do_cythonize([".", rel_bindings, rel_stdlib])
            else:
                _do_cythonize([".", rel_stdlib])
    else:
        _do_cythonize(["."])
    # Cython returns generated sources under the absolute build_dir above.
    # setuptools mirrors absolute source paths into build/temp, which can push
    # MSVC linker output paths past MAX_PATH in deeper Windows checkouts.
    _relativize_extension_sources(_extensions)

    return config_key


def _add_cython_include_paths_to_pth(wheel_path: str) -> None:
    """
    Modify the .pth file in an editable install wheel to add Cython include paths.

    This is needed because Cython cannot find .pxd files through meta path finders,
    it only looks in sys.path directories. By adding direct paths to the .pth file,
    we enable Cython to find .pxd files from editable-installed cuda-bindings.

    See: https://github.com/scikit-build/scikit-build-core/pull/516
    See: https://github.com/cython/cython/issues/7326
    """
    # Find cuda-bindings location
    # When building with pixi path dependencies, cuda-bindings should be importable
    try:
        import cuda.bindings

        bindings_path = Path(cuda.bindings.__file__).parent  # .../cuda/bindings/
        # We need the directory containing the 'cuda' package for Cython imports
        cuda_package_dir = bindings_path.parent.parent  # .../cuda_bindings_13/ (contains cuda/)
        print(f"Found cuda-bindings at: {bindings_path}", file=sys.stderr)
        print(f"Will add to .pth for Cython: {cuda_package_dir}", file=sys.stderr)
    except ImportError:
        # If cuda-bindings isn't available yet, we can't add the path
        # This might happen in some build scenarios, but it's okay - the
        # wildcard dependency will work in those cases
        print("cuda-bindings not found in current environment, skipping .pth modification")
        return

    # Create a temporary directory for wheel manipulation
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        wheel_file = Path(wheel_path)

        # Extract the wheel
        extract_dir = tmpdir_path / "extracted"
        with zipfile.ZipFile(wheel_file, "r") as zf:
            zf.extractall(extract_dir)

        # Find the .pth file (should be named something like __editable___cuda_core-*.pth)
        pth_files = list(extract_dir.glob("**/*.pth"))
        if not pth_files:
            print("Warning: No .pth file found in editable wheel", file=sys.stderr)
            return

        # Modify each .pth file (usually just one)
        for pth_file in pth_files:
            print(f"Modifying {pth_file.name} to add Cython include paths", file=sys.stderr)

            # Read existing content
            content = pth_file.read_text()

            # Add the cuda-bindings source path to sys.path for Cython
            # This allows Cython to find .pxd files via direct path lookup
            # The path must be the directory containing the 'cuda' package
            path_to_add = str(cuda_package_dir.absolute())

            # Ensure content ends with newline before adding path
            if not content.endswith("\n"):
                content += "\n"

            # Append to the .pth file (after the import hook line)
            if path_to_add not in content:
                pth_file.write_text(content + path_to_add + "\n")
                print(f"Added Cython include path: {cuda_package_dir}", file=sys.stderr)

        # Repackage the wheel
        # Remove the old wheel first
        wheel_file.unlink()

        # Create new wheel with same name
        with zipfile.ZipFile(wheel_file, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in extract_dir.rglob("*"):
                if file_path.is_file():
                    arcname = file_path.relative_to(extract_dir)
                    zf.write(file_path, arcname)

        print(f"Successfully patched {wheel_file.name}", file=sys.stderr)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    debug_default = sys.platform != "win32"  # Debug builds not supported on Windows
    debug = config_settings.get("debug", debug_default) if config_settings else debug_default
    config_key = _build_cuda_core(debug=debug)
    wheel_name = _build_meta.build_editable(wheel_directory, config_settings, metadata_directory)

    # Patch the .pth file to add Cython include paths
    wheel_path = os.path.join(wheel_directory, wheel_name)
    _add_cython_include_paths_to_pth(wheel_path)
    record_build_config(config_key)

    return wheel_name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    debug = config_settings.get("debug", False) if config_settings else False
    config_key = _build_cuda_core(debug=debug)
    wheel_name = _build_meta.build_wheel(wheel_directory, config_settings, metadata_directory)
    record_build_config(config_key)
    return wheel_name


def _partition_handwritten_cpp_files(args: Sequence[str]) -> tuple[list[Path], list[str]]:
    """Split compiler arguments into the handwritten C++ sources and the other arguments.

    Cython-generated sources are not handwritten, so they stay among the other
    arguments.
    """
    handwritten_dir = (_PACKAGE_DIR / "_cpp").resolve()
    sources: list[Path] = []
    other_args: list[str] = []
    for arg in args:
        path = Path(arg)
        if path.suffix == ".cpp" and path.resolve().is_relative_to(handwritten_dir):
            sources.append(path)
        else:
            other_args.append(arg)
    return sources, other_args


def _split_compile_command(compile_command: Sequence[str]) -> tuple[tuple[str, ...], list[str]]:
    """Split a compiler command line into the compiler and its arguments.

    The compiler is the leading words that are not options: a compiler launcher
    such as sccache or ccache, if any, and the compiler. MSVC options start with
    "/", like paths, so there the compiler is the first word only.
    """
    n = 1
    if sys.platform != "win32":
        while n < len(compile_command) and not compile_command[n].startswith("-"):
            n += 1
    return tuple(compile_command[:n]), list(compile_command[n:])


@functools.cache
def _get_implicit_include_dirs(compiler: tuple[str, ...]) -> list[str]:
    """The include directories that a GCC-style compiler searches without being told.

    They are built into the compiler, so they are not on the command line that
    setuptools runs, and clang-tidy cannot find them for a toolchain such as the
    conda cross-compiler, whose layout it does not know. Examples are the C++
    standard library and the compiler's own limits.h. They are returned in
    search order. Raises RuntimeError when the compiler does not list them.
    """
    # MSVC's include directories come from the INCLUDE environment variable,
    # which clang-tidy reads in its MSVC mode. Elsewhere clang-tidy needs the
    # include directories that the compiler has built in.
    if sys.platform == "win32":
        return []

    result = subprocess.run(  # noqa: S603
        [*compiler, "-E", "-x", "c++", "-", "-v"],
        input="",
        capture_output=True,
        text=True,
    )
    dirs: list[str] = []
    in_list = False
    for line in result.stderr.splitlines():
        if line.startswith("#include <...> search starts here:"):
            in_list = True
        elif line.startswith("End of search list."):
            break
        elif in_list and not line.endswith("(framework directory)"):
            dirs.append(line.strip())
    if result.returncode != 0 or not dirs:
        raise RuntimeError(
            f"Failed to query the implicit include directories of {' '.join(compiler)}:\n{result.stderr}"
        )
    return dirs


class ClangTidyError(RuntimeError):
    """clang-tidy reported errors in a handwritten source."""


def get_clang_tidy() -> str | None:
    """The clang-tidy executable to check the build with, or None to skip the check.

    Call this once, before the compiles start: it warns prominently when
    clang-tidy is not installed. Setting CUDA_PYTHON_SKIP_CLANG_TIDY=1 skips
    the check silently.

    Isolated builds install the clang-tidy wheel that pyproject.toml requires.
    It is located through the wheel's ``clang_tidy`` package. The pixi build
    uses the ``clang-tools`` conda package, which puts the executable in a
    different location. PATH is never searched, so a system clang-tidy cannot
    be picked up.
    """
    if bool(int(os.environ.get("CUDA_PYTHON_SKIP_CLANG_TIDY", "0"))):
        return None
    exe = f"clang-tidy{sysconfig.get_config_var('EXE')}"
    if sys.platform == "win32":
        conda_dir = Path("Library") / "bin"
    else:
        conda_dir = "bin"
    candidates = [Path(sys.prefix) / conda_dir / exe]
    spec = importlib.util.find_spec("clang_tidy")
    if spec is not None and spec.submodule_search_locations is not None:
        wheel_candidates = [Path(base) / "data" / "bin" / exe for base in spec.submodule_search_locations]
        candidates = wheel_candidates + candidates
    clang_tidy = None
    for candidate in candidates:
        if candidate.is_file():
            clang_tidy = str(candidate)
            break
    if clang_tidy is None:
        banner = "!" * 78
        print(
            f"\n{banner}\n"
            "WARNING: clang-tidy is not installed in the build environment, so the clang-tidy\n"
            "checks of the handwritten C++ sources will NOT run.\n"
            "Isolated builds install the clang-tidy wheel automatically. For other builds,\n"
            "install the version that pyproject.toml pins, as the wheel or as the conda-forge\n"
            "clang-tools package. The wheel does not exist on Windows ARM64.\n"
            f"{banner}\n",
            file=sys.stderr,
            flush=True,
        )
    return clang_tidy


def check_with_clang_tidy(clang_tidy: str, compile_command: Sequence[str]) -> None:
    """Run clang-tidy on the handwritten .cpp that a compiler command line compiles.

    ``clang_tidy`` is the executable from get_clang_tidy().
    ``compile_command`` is the exact command that setuptools is about to spawn,
    so clang-tidy sees the same compiler, include directories, macros and
    flags as the build. Commands that do not compile a handwritten source are
    ignored. The configuration is cuda_core/.clang-tidy, which turns every
    finding into an error. Raises ClangTidyError with the findings.
    """
    compiler, args = _split_compile_command(compile_command)
    # MSVC passes each C++ source as /Tp<path>.
    args = [arg.removeprefix("/Tp") for arg in args]
    sources, args = _partition_handwritten_cpp_files(args)
    if not sources:
        return
    (source,) = sources
    config = Path(__file__).resolve().parent / ".clang-tidy"
    if sys.platform == "win32":
        # Without this clang-tidy reads the MSVC options, such as /std:c++17,
        # as file names. It does not use some of them, such as /c and /GL, and
        # reports each unused option as an error.
        args.insert(0, "--driver-mode=cl")
        args.append("-Wno-unused-command-line-argument")
    for include_dir in _get_implicit_include_dirs(compiler):
        args.extend(["-isystem", include_dir])
    result = subprocess.run(  # noqa: S603
        [clang_tidy, f"--config-file={config}", "--quiet", source, "--", *args],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ClangTidyError(f"clang-tidy reported errors in {source}:\n{result.stdout}{result.stderr}")


def _get_cuda_bindings_require():
    """The cuda-bindings build requirement for isolated builds.

    The requirement is the floor of the CUDA major that the build targets,
    capped at the minor of the header when cuda.h is readable. Without the cap,
    pip installs the newest cuda-bindings of the major. A newer minor on PyPI
    then causes a header mismatch that an isolated build cannot fix from the
    outside. The cap is not a pin: a cuda-bindings built from main right after
    a toolkit bump carries the previous release's version string, such as
    13.4.3.devN, with the new header. The header rule in
    _check_build_configuration() judges it, not pip.

    When the minor of the header is below the minor of the floor, the
    requirement is the floor alone, so that the configuration check reports the
    mismatch in its own words. Only isolated builds honor the requirement. The
    configuration check covers every build path.
    """
    floor = _load_bindings_floor()
    floor_triple = _floor_for(_determine_cuda_major_version())
    try:
        header = floor.header_minor(_read_cuda_h_version(_get_cuda_path()))
    except RuntimeError:
        return [floor.bindings_requirement(floor_triple)]
    if header[0] != floor_triple[0] or header[1] < floor_triple[1]:
        return [floor.bindings_requirement(floor_triple)]
    return [floor.bindings_requirement(floor_triple, below=(header[0], header[1] + 1))]


def get_requires_for_build_editable(config_settings=None):
    return _build_meta.get_requires_for_build_editable(config_settings) + _get_cuda_bindings_require()


def get_requires_for_build_wheel(config_settings=None):
    return _build_meta.get_requires_for_build_wheel(config_settings) + _get_cuda_bindings_require()
