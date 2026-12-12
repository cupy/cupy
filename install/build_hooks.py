# This module implements basic PEP 517 backend support, see e.g.
# - https://peps.python.org/pep-0517/
# - https://setuptools.pypa.io/en/latest/build_meta.html#dynamic-build-dependencies-and-other-build-meta-tweaks
# Specifically, there are 5 APIs required to create a proper build backend, see below.
#
# Ported from NVIDIA/cuda-python's cuda_core/build_hooks.py. Keep the divergence
# small; the comments marked "CuPy:" explain it. setup.py and cupy_builder
# configure, cythonize and compile the extensions.

import functools
import importlib
import os
import re
import sys
from pathlib import Path

from setuptools import build_meta as _build_meta

import _build_shared
from _build_shared import (
    _abi_stamp_path,
    _check_toolchain_available,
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


# Note: There is no support guarantee for environment variables like
# CUDA_PYTHON_TOOLCHAIN, CUDA_PYTHON_CYTHON_CACHE_DIR, etc. They may be removed
# or changed in the future.
# CuPy: coverage and warnings-as-errors use CuPy's variables, read the way
# cupy_builder.Context reads them (any value but "0" is true).
COMPILE_FOR_COVERAGE = os.environ.get("CUPY_INSTALL_CYTHON_COVERAGE", "0") != "0"
# CUPY_BUILD_WERROR=1 turns C/C++ compiler warnings into errors. CI sets it
# for the wheel builds; it is off by default because source builds run on
# compilers we do not control. Meant for optimized builds: a debug build
# (-O0) trips the _FORTIFY_SOURCE "#warning" on glibc toolchains.
WARNINGS_AS_ERRORS = os.environ.get("CUPY_BUILD_WERROR", "0") != "0"


def use_hip() -> bool:
    """CuPy: whether this is a ROCm/HIP build (CUPY_INSTALL_USE_HIP), as cupy_builder.Context decides it."""
    return os.environ.get("CUPY_INSTALL_USE_HIP", "0") != "0"


def use_cuda_python() -> bool:
    """CuPy: whether this build uses CUDA Python, as cupy_builder.Context decides it.

    CUDA builds use CUDA Python unless CUPY_USE_CUDA_PYTHON=0; HIP builds never
    do. Builds without CUDA Python neither request nor check cuda-bindings and
    nvmath-python, and do not look up CUDA through cuda.pathfinder.
    """
    if use_hip():
        return False
    return os.environ.get("CUPY_USE_CUDA_PYTHON", "1") != "0"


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


def _installed_nvmath() -> str:
    """CuPy: the version of the nvmath-python in the build environment.

    CuPy cimports from nvmath.bindings. Raises ModuleNotFoundError when no
    nvmath-python is installed.
    """
    nvmath = importlib.import_module("nvmath")
    importlib.import_module("nvmath.bindings")
    return nvmath.__version__


# CuPy: this backend lives in install/ (backend-path), next to cupy_builder.
_PYPROJECT_PATH = Path(__file__).parent.parent / "pyproject.toml"


# CuPy: the helpers that cuda.core keeps in cuda/core/_bindings_floor.py, inlined.

_RELEASE_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")


def release_triple(version: str) -> tuple[int, int, int] | None:
    """The leading ``major.minor.patch`` of a version string, or None.

    The function ignores pre-release and development suffixes, so ``13.4.1``,
    ``13.4.1a0`` and ``13.4.2.dev249+gabcdef`` yield (13, 4, 1), (13, 4, 1)
    and (13, 4, 2). A string without three leading integers yields None, for
    example the ``0.1.dev1`` that setuptools-scm reports for a shallow clone.
    """
    m = _RELEASE_RE.match(version.strip())
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def format_version(triple: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in triple)


def bindings_requirement(floor: tuple[int, int, int], below: tuple[int, ...] | None = None) -> str:
    """The pip requirement for cuda-bindings at or above ``floor`` and below ``below``, without extras.

    ``below`` defaults to the next major: ``(13, 4, 1)`` gives ``cuda-bindings>=13.4.1,<14``.
    With ``below=(13, 5)`` it gives ``cuda-bindings>=13.4.1,<13.5``.
    """
    upper = format_version(below) if below is not None else str(floor[0] + 1)
    return f"cuda-bindings>={format_version(floor)},<{upper}"


def header_minor(cuda_version: int) -> tuple[int, int]:
    """The (major, minor) of a ``CUDA_VERSION`` macro value: 13040 -> (13, 4)."""
    return cuda_version // 1000, cuda_version // 10 % 100


@functools.cache
def _cuda_python_table() -> dict:
    """CuPy: the [tool.cupy.cuda-python] table of pyproject.toml.

    The table is the single place that declares the floors: the minimum
    nvmath-python, and the minimum cuda-bindings per CUDA major. The build
    requirements, this backend's check and setup.py's run-time dependencies
    derive from it, as does ci/tools/prepare_wheel_build.py.
    """
    import tomllib

    with open(_PYPROJECT_PATH, "rb") as f:
        return tomllib.load(f)["tool"]["cupy"]["cuda-python"]


@functools.cache
def _bindings_floors() -> dict:
    """The cuda-bindings floor per CUDA major, from [tool.cupy.cuda-python] of pyproject.toml.

    CuPy: cuda.core reads them from its cu<major> extras, but CuPy's
    optional-dependencies are dynamic. A malformed entry fails the build here.
    """
    floors = {}
    for major, version in _cuda_python_table()["cuda-bindings"].items():
        triple = release_triple(version)
        if triple is None or format_version(triple) != version or str(triple[0]) != major:
            raise RuntimeError(
                f"{_PYPROJECT_PATH}: [tool.cupy.cuda-python] must pin cuda-bindings for CUDA {major} "
                f"as '{major}.<minor>.<patch>', but it lists {version!r}"
            )
        floors[int(major)] = triple
    return dict(sorted(floors.items()))


@functools.cache
def _nvmath_floor() -> tuple:
    """CuPy: the nvmath-python floor, from [tool.cupy.cuda-python] of pyproject.toml."""
    version = _cuda_python_table()["nvmath-python"]
    triple = release_triple(version)
    if triple is None or format_version(triple) != version:
        raise RuntimeError(
            f"{_PYPROJECT_PATH}: [tool.cupy.cuda-python] must pin nvmath-python as "
            f"'<major>.<minor>.<patch>', but it lists {version!r}"
        )
    return triple


def nvmath_requirement() -> str:
    """CuPy: the pip requirement for nvmath-python at or above its floor, within its major."""
    floor = _nvmath_floor()
    return f"nvmath-python>={format_version(floor)},<{floor[0] + 1}"


def _floor_for(cuda_major) -> tuple:
    """The floor of `cuda_major`, or a build error that names the supported majors."""
    floors = _bindings_floors()
    major = int(cuda_major)
    if major not in floors:
        raise RuntimeError(
            f"CuPy does not support CUDA {major}. The supported CUDA major versions are "
            f"{', '.join(str(m) for m in floors)}."
        )
    return floors[major]


def _install_build():
    """CuPy: cupy_builder.install_build, which finds the CUDA Toolkit and its headers.

    Imported on use: install_build imports this module.
    """
    from cupy_builder import install_build

    return install_build


def _get_cuda_path() -> str:
    """CuPy: the CUDA Toolkit that cupy_builder compiles against.

    cupy_builder.install_build.get_cuda_path() tries CUDA_PATH and CUDA_HOME
    through _build_shared._get_cuda_path() first, then nvcc on PATH and
    /usr/local/cuda. cuda.core uses _build_shared._get_cuda_path() alone.
    """
    cuda_path = _install_build().get_cuda_path()
    if not cuda_path:
        raise RuntimeError("Cannot find the CUDA Toolkit. Set CUDA_PATH or CUDA_HOME.")
    return cuda_path


def _cuda_h_path(cuda_path: str) -> str:
    """The cuda.h under cuda_path, with symlinks such as /usr/local/cuda resolved for messages.

    CuPy: the cuda.h the compiler finds first, from CUPY_INCLUDE_PATH, cuda_path or conda's include directories.
    """
    cuda_h = _install_build().find_cuda_h(cuda_path) or os.path.join(cuda_path, "include", "cuda.h")
    return os.path.realpath(cuda_h)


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


def _tweak_flags(name, compile_args, link_args):
    """CuPy: cuda.core's CCCL flags, with -pedantic findings kept as warnings.

    Cython compares the function pointer that SoftLink.get() returns with
    (void *)NULL, which ISO C++ forbids; CuPy's sources cannot avoid it.
    """
    compile_args, link_args = _cccl_toolchain_flags(name, compile_args, link_args)
    if name == "gnu":
        compile_args = [*compile_args, "-Wno-error=pedantic"]
    return compile_args, link_args


def _resolve_toolchain(debug=False, compile_for_coverage=False, warnings_as_errors=None):
    """Resolve the C/C++ toolchain from CUDA_PYTHON_TOOLCHAIN (CuPy flags).

    See _build_shared.resolve_toolchain() for the return value and the
    environment handling. What is specific to CuPy is declared here.

    CuPy: ``warnings_as_errors`` defaults to WARNINGS_AS_ERRORS; the feature
    probes pass False, so that they do not fail on warnings.
    """
    return resolve_toolchain(
        # c++17: CCCL 3.x requires it. ROCm 5.3 and above require c++14.
        cxx_std=14 if use_hip() else 17,
        debug=debug,
        compile_for_coverage=compile_for_coverage,
        warnings_as_errors=WARNINGS_AS_ERRORS if warnings_as_errors is None else warnings_as_errors,
        tweak=_tweak_flags,
    )


# CuPy: the debug setting of the PEP 517 hook that is building, for
# get_toolchain_flags(). setuptools runs setup.py in the process of the hook.
_debug = False


def get_toolchain_flags(warnings_as_errors=None) -> tuple[list, list]:
    """CuPy: (extra_compile_args, extra_link_args) for the host compiles.

    cupy_builder calls this from setup.py: with ``warnings_as_errors=False``
    for the feature probes, and with the default for the extensions.
    """
    _name, _cc, _cxx, extra_compile_args, extra_link_args = _resolve_toolchain(
        debug=_debug, compile_for_coverage=COMPILE_FOR_COVERAGE, warnings_as_errors=warnings_as_errors
    )
    return extra_compile_args, extra_link_args


@functools.cache
def _determine_cuda_major_version() -> str | None:
    """Determine the CUDA major version for building CuPy with CUDA Python.

    This version determines which cuda-bindings version to install as a
    build dependency and to check the installed one against.

    CuPy: returns None for builds that do not use CUDA Python, which need
    neither. The version is derived from the CUDA_VERSION macro in cuda.h of
    the CUDA Toolkit that _get_cuda_path() finds. cuda.core also accepts a
    CUDA_CORE_BUILD_MAJOR override.
    """
    if not use_cuda_python():
        return None

    # Derive from the CUDA headers (the authoritative source for what we compile against).
    try:
        cuda_version = _read_cuda_h_version(_get_cuda_path())
    except RuntimeError as exc:
        raise RuntimeError(
            "Cannot determine CUDA major version. "
            "Ensure CUDA_PATH or CUDA_HOME points to a valid CUDA installation with include/cuda.h."
        ) from exc
    # CUDA_VERSION is e.g. 12020 for 12.2.
    cuda_major = str(cuda_version // 1000)
    print("CUDA MAJOR VERSION:", cuda_major)
    return cuda_major


def _check_build_configuration(cuda_path: str, cuda_major: str) -> tuple:
    """Reject build configurations that CuPy does not support.

    Returns the installed versions of nvmath-python and cuda-bindings, without
    local version labels, for setup.py's run-time dependencies.

    CuPy supports, per CUDA major series, any cuda-bindings at least the
    floor of the series in [tool.cupy.cuda-python] of pyproject.toml, with a
    cuda.h at least as new as the header that cuda-bindings was generated
    from, its driver.CUDA_VERSION: CuPy compiles against cydriver.pxd, which
    declares what that header declares. nvmath-python must be at least its
    floor. The pip build requirement in get_requires_for_build_* states this,
    but conda-forge, pixi and --no-build-isolation installs bypass it. The
    check therefore lives here, where every build path passes.

    Without this check, a too-old cuda-bindings or nvmath-python surfaces
    late as an ImportError, and an older header surfaces deep in the C++
    compile. cuda.core instead requires the same major.minor as the header
    that cuda-bindings was generated from. See
    https://github.com/NVIDIA/cuda-python/issues/2783.
    """
    major = int(cuda_major)
    floor_triple = _floor_for(major)
    requirement = bindings_requirement(floor_triple)

    try:
        bindings_version, bindings_cuda_version = _installed_cuda_bindings()
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "CuPy requires cuda-bindings to build. Isolated builds install it automatically. "
            f"For other builds, install '{requirement}'."
        ) from exc
    bindings = release_triple(bindings_version)
    if bindings is None:
        raise RuntimeError(
            f"Cannot parse the installed cuda-bindings version {bindings_version!r}. "
            "A shallow git clone of cuda-bindings reports a bogus version."
        )
    if bindings[0] != major:
        raise RuntimeError(
            f"This CuPy build is for CUDA {major}, but the installed cuda-bindings is "
            f"{bindings_version}. Install '{requirement}'."
        )
    if bindings < floor_triple:
        raise RuntimeError(
            f"CuPy requires cuda-bindings >= {format_version(floor_triple)} "
            f"for CUDA {major}, but {bindings_version} is installed. Install '{requirement}'."
        )

    cuda_version = _read_cuda_h_version(cuda_path)
    header = header_minor(cuda_version)
    generated_from = header_minor(bindings_cuda_version)
    if header < generated_from:
        needed, found = f"{generated_from[0]}.{generated_from[1]}", f"{header[0]}.{header[1]}"
        raise RuntimeError(
            f"CuPy needs CUDA {needed} or newer headers to build with the installed cuda-bindings "
            f"{bindings_version}, but {_cuda_h_path(cuda_path)} is CUDA {found}. This is a build-time "
            f"requirement only. Point CUDA_PATH or CUDA_HOME at a CUDA {needed} or newer toolkit, or "
            f"install cuda-bindings {found}.x. For an isolated build, constrain cuda-bindings with "
            "PIP_CONSTRAINT or build with --no-build-isolation."
        )

    # CuPy: nvmath-python, which CuPy also cimports from.
    nvmath_req = nvmath_requirement()
    try:
        nvmath_version = _installed_nvmath()
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "CuPy requires nvmath-python to build. Isolated builds install it automatically. "
            f"For other builds, install '{nvmath_req}'."
        ) from exc
    nvmath = release_triple(nvmath_version)
    nvmath_floor = _nvmath_floor()
    if nvmath is None or nvmath < nvmath_floor or nvmath[0] != nvmath_floor[0]:
        raise RuntimeError(
            f"CuPy requires {nvmath_req}, but nvmath-python {nvmath_version} is installed. Install '{nvmath_req}'."
        )

    print(
        f"Build configuration: CUDA {header[0]}.{header[1]} headers, cuda-bindings {bindings_version}, "
        f"nvmath-python {nvmath_version}"
    )
    # Local version labels (e.g., `+g1234abc`) are not allowed in `>=`.
    return nvmath_version.split("+")[0], bindings_version.split("+")[0]


@functools.cache
def cuda_python_versions() -> tuple | None:
    """CuPy: (nvmath-python, cuda-bindings) versions that _check_build_configuration() accepted.

    None when the build does not use CUDA Python. Cached, so that the check
    runs once per process: the PEP 517 hooks run it before setuptools runs
    setup.py in the same process, and setup.py calls it for its run-time
    dependencies.
    """
    cuda_major = _determine_cuda_major_version()
    if cuda_major is None:
        return None
    return _check_build_configuration(_get_cuda_path(), cuda_major)


# Records the build configuration (CUDA version, CUDA Python, toolchain,
# debug/coverage) of the last completed build for this extension ABI, so
# setup.py can force build_ext when it changes. Written by
# record_build_config() after the PEP 517 backend succeeds.
_BUILD_CONFIG_STAMP = _abi_stamp_path(".build-config")


def _build_target() -> str:
    """CuPy: what the generated code depends on besides the toolchain, for the build config key.

    CuPy's Cython code embeds the full CUDA_VERSION (CUPY_CUDA_VERSION), and
    with CUDA Python the cuda-bindings and nvmath-python versions it was
    built with. ROCm builds are keyed as "hip".
    """
    if use_hip():
        return "hip"
    try:
        target = f"cu{_read_cuda_h_version(_get_cuda_path())}"
    except RuntimeError:
        # Only builds without CUDA Python get here; cupy_builder reports it.
        target = "cu"
    versions = cuda_python_versions()
    if versions is None:
        return f"{target}-nocudapython"
    nvmath_version, bindings_version = versions
    return f"{target}-bindings{bindings_version}-nvmath{nvmath_version}"


def _build_config_key(target, toolchain, debug, coverage):
    """Return a stable string key for the build configuration."""
    return f"{target}-{toolchain}-{'debug' if debug else 'opt'}{'-cov' if coverage else ''}"


def _check_build_config(toolchain, debug, coverage):
    """Return (cuda_major, config_key), and force a rebuild when the config changed.

    Cython's up-to-date check does not hash ``compile_time_env`` or the
    extension flags, so generated sources and compiled extensions from a
    previous configuration would otherwise be reused. In an editable install
    the compiled extension lands in the source tree under a name keyed by the
    Python ABI tag alone. The build configuration is therefore stamped and
    build_ext forced whenever it changes, so a stale .so is never packaged.
    CuPy: cupy_builder also regenerates the C++ and recompiles device code
    when build_ext is forced.
    """
    cuda_major = _determine_cuda_major_version()
    key = _build_config_key(_build_target(), toolchain, debug, coverage)
    check_build_key(_BUILD_CONFIG_STAMP, key, "Build config")

    return cuda_major, key


def record_build_config(key) -> None:
    """Stamp the exact configuration that `_build_cupy()` prepared.

    The PEP 517 hooks call this after the wheel or editable build succeeds,
    passing the key already checked rather than re-deriving from ambient
    state (setuptools' `build_ext.debug` is not `config_settings["debug"]`).
    """
    record_build_key(_BUILD_CONFIG_STAMP, key)


def _build_cupy(debug=False):
    # Customizing the build hooks is needed because the build configuration
    # must be checked once cuda-bindings and nvmath-python, required build-time
    # dependencies that are dynamically installed via the other hook below, are
    # installed, on every build path. setup.py (cupy_builder) then configures,
    # cythonizes and compiles the extensions in this process.
    global _debug
    _debug = debug

    # Resolve the C/C++ toolchain (CUDA_PYTHON_TOOLCHAIN). The default (gnu on
    # Linux, msvc on Windows) reproduces the previous build behavior and does
    # not touch CC/CXX, so an externally-set compiler (e.g. sccache) survives.
    toolchain, _cc, _cxx, _extra_compile_args, _extra_link_args = _resolve_toolchain(
        debug=debug, compile_for_coverage=COMPILE_FOR_COVERAGE
    )
    _check_toolchain_available(toolchain)

    # Before the build config key, which records the versions the check accepted.
    cuda_python_versions()
    _cuda_major, config_key = _check_build_config(toolchain, debug, COMPILE_FOR_COVERAGE)
    return config_key


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    # CuPy: no debug default; cuda.core builds editable installs with debug on Linux.
    debug = config_settings.get("debug", False) if config_settings else False
    config_key = _build_cupy(debug=debug)
    wheel_name = _build_meta.build_editable(wheel_directory, config_settings, metadata_directory)
    record_build_config(config_key)

    return wheel_name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    debug = config_settings.get("debug", False) if config_settings else False
    config_key = _build_cupy(debug=debug)
    wheel_name = _build_meta.build_wheel(wheel_directory, config_settings, metadata_directory)
    record_build_config(config_key)
    return wheel_name


def _get_cuda_bindings_require():
    """The cuda-bindings and nvmath-python build requirements for isolated builds.

    The cuda-bindings requirement is the floor of the CUDA major that the
    build targets, capped at the minor of the header when cuda.h is readable.
    Without the cap, pip installs the newest cuda-bindings of the major. A
    newer minor on PyPI then causes a header mismatch that an isolated build
    cannot fix from the outside. The cap is not a pin: older minors down to
    the floor also build. The header rule in _check_build_configuration()
    judges what is installed, not pip.

    When the minor of the header is below the minor of the floor, the
    requirement is the floor alone, so that the configuration check reports the
    mismatch in its own words. Only isolated builds honor the requirement. The
    configuration check covers every build path.

    CuPy: also requests nvmath-python, and cuda-core with the extra that
    declares its own cuda-bindings floor (cuda-core is a dependency of
    nvmath-python). Builds without CUDA Python request nothing.
    """
    cuda_major = _determine_cuda_major_version()
    if cuda_major is None:
        return []
    floor_triple = _floor_for(cuda_major)
    extra = [nvmath_requirement(), f"cuda-core[minimal-sysctk{cuda_major}]"]
    try:
        header = header_minor(_read_cuda_h_version(_get_cuda_path()))
    except RuntimeError:
        return [bindings_requirement(floor_triple), *extra]
    if header[0] != floor_triple[0] or header[1] < floor_triple[1]:
        return [bindings_requirement(floor_triple), *extra]
    return [bindings_requirement(floor_triple, below=(header[0], header[1] + 1)), *extra]


def get_requires_for_build_editable(config_settings=None):
    return _build_meta.get_requires_for_build_editable(config_settings) + _get_cuda_bindings_require()


def get_requires_for_build_wheel(config_settings=None):
    return _build_meta.get_requires_for_build_wheel(config_settings) + _get_cuda_bindings_require()
