# ComputeCapacity and driver

Status: **design (方案), 2026-10-29 — no code written yet.**

Scope: (a) how to identify the NPU model / capacity at runtime from CANN, (b) how to
expose it as a CuPy-shaped `ComputeCapacity`, (c) how to use it for dynamic
NPU-vs-CPU-fallback decisions, (d) what to do with `driver.pyx`.

All CANN facts below were verified against the installed toolkit
(`$ASCEND_HOME_PATH` = CANN 9.0.1): headers under `include/acl/`,
`include/aclnn/opdev/`, `include/platform/`, exported symbols in
`x86_64-linux/devlib/linux/x86_64/libascendcl.so` and `libnnopbase.so`, and the
pyACL extension `python/site-packages/acl.so`.

---

## 0. TL;DR — answers to the original questions

| Question | Answer |
|---|---|
| Can the driver tell us the NPU model? | **Yes.** `aclrtGetSocName()` → `"Ascend910B4"`, `"Ascend910_9362"`, `"Ascend950PR"`, … |
| Can it give arch220 / arch350? | **Not as a public C enum.** Closest: C++ `op::GetCurrentPlatformInfo().GetCurNpuArch()` → `NpuArch::DAV_2201`(910B) / `DAV_3510`(950), exported by `libnnopbase.so`. Otherwise derive `arch family` from the SoC-name string with a table. |
| Memory size, core counts, UB size, … | **Yes**, `aclrtGetDeviceInfo(devId, aclrtDevAttr, &int64)` + `aclrtGetMemInfo(attr, &free, &total)`. No `aclrtGetDeviceProperties` struct exists in CANN — there is **no** one-shot `cudaDeviceProp` equivalent. |
| Official Python API? | **Yes** — pyACL (`acl.so`): `acl.get_soc_name()`, `acl.rt.get_device_info()`, `acl.rt.get_mem_info()`, `acl.get_cann_attribute()`, `acl.get_cann_version()`. Usable as an *optional cross-check*, never as the primary source (extra package, second ACL runtime instance, no versioned contract). |
| Is `driver.pyx` worth porting? | **No.** Ascend has no module loading / kernel launch / occupancy analogue. Keep the thin subset, add a *semantic* home for capacity instead (§5). |

---

## 1. Facts: the CANN runtime API surface we can use

### 1.1 Model identity

| Source | Call | Returns |
|---|---|---|
| C | `const char *aclrtGetSocName()` (`include/acl/acl_base_rt.h:368`, symbol present in `libascendcl.so`) | SoC name string, `nullptr` on failure |
| C++ | `op::GetCurrentPlatformInfo().GetSocVersion()` (`include/aclnn/opdev/platform.h`) | `op::SocVersion` enum: `ASCEND910`, `ASCEND910B`, `ASCEND910_93`, `ASCEND910_95` (=`ASCEND950`), `ASCEND310P`, `ASCEND310B`, … |
| C++ | `…GetCurNpuArch()` (`include/platform/soc_spec.h:17`) | `NpuArch::DAV_1001…DAV_2201…DAV_3510…DAV_9301` — this is the "arch220 / arch350" number |
| C | `aclError aclrtCheckArchCompatibility(const char *socVersion, int32_t *ok)` (`acl_rt.h:4653`) | **`1` = the given (build-time) SoC name is compatible with the current device.** Exactly what we need to validate AOT fatbins. |
| Python | `acl.get_soc_name()` | `str` or `None` |

`aclrtGetSocName()` is *not* guaranteed to be the plain platform name: on some
parts/driver versions it carries a chip suffix (`Ascend910_9362`). It also
returns `None`/`nullptr` before a device is bound. Both cases are handled by the
normalization + `aclrtCheckArchCompatibility` design in §4.

### 1.2 Static hardware attributes — `aclrtGetDeviceInfo`

`aclError aclrtGetDeviceInfo(uint32_t deviceId, aclrtDevAttr attr, int64_t *value)`
(`acl_rt.h:3394`). The `aclrtDevAttr` enum (`acl_rt.h:510-537`) is sparse and
grouped by numeric block:

| attr | value | meaning | CUDA analogue |
|---|---|---|---|
| `ACL_DEV_ATTR_AICPU_CORE_NUM` | 1 | # AI-CPU cores | — |
| `ACL_DEV_ATTR_AICORE_CORE_NUM` | 101 | # AI cores (cube+vector slice) | `MULTIPROCESSOR_COUNT` |
| `ACL_DEV_ATTR_CUBE_CORE_NUM` | 102 | # cube cores | — |
| `ACL_DEV_ATTR_VECTOR_CORE_NUM` | 201 | # vector cores | — |
| `ACL_DEV_ATTR_WARP_SIZE` | 202 | threads per warp | `WARP_SIZE` |
| `ACL_DEV_ATTR_MAX_THREAD_PER_VECTOR_CORE` | 203 | max concurrent threads | `MAX_THREADS_PER_MULTIPROCESSOR` |
| `ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE` | 204 | UB bytes per vector core | `MAX_SHARED_MEMORY_PER_BLOCK` |
| `ACL_DEV_ATTR_TOTAL_GLOBAL_MEM_SIZE` | 301 | device global memory, bytes | `TOTAL_GLOBAL_MEM` |
| `ACL_DEV_ATTR_L2_CACHE_SIZE` | 302 | L2 bytes | `L2_CACHE_SIZE` |
| `ACL_DEV_ATTR_SMP_ID` / `PHY_CHIP_ID` / `SUPER_POD_*` / `MAINBOARD_ID` | 401-407 | topology | `PCI_BUS_ID`-ish |
| `ACL_DEV_ATTR_IS_VIRTUAL` | 501 | compute-power-splitting (vNPU) mode | — |

Note `ACL_DEV_ATTR_TOTAL_GLOBAL_MEM_SIZE` returns *total*, not free — free comes
from `aclrtGetMemInfo`.

### 1.3 Dynamic memory — `aclrtGetMemInfo`

`aclError aclrtGetMemInfo(aclrtMemAttr attr, size_t *free, size_t *total)`,
attr ∈ `{ACL_HBM_MEM, ACL_DDR_MEM, ACL_HBM_MEM_HUGE, …}`.

**Existing bug the design must fix first** — `cupy/backends/ascend/cupy_ascend_runtime.h:252`:

```cpp
aclrtGetMemInfo(ACL_DDR_MEM, &free_ddr, &total_ddr);
aclrtGetMemInfo(ACL_HBM_MEM, &free_hbm, &total_hbm);
*free  = std::max(free_ddr,  free_hbm);   // DDR-only parts (310P) → HBM err clobbers ret
```

`ret` is overwritten by the second call, so a DDR-only part can report an HBM
error even though DDR succeeded, and the `max()` silently mixes two pools that
are *not* interchangeable. Capacity-aware pooling cannot be built on this.

### 1.4 CANN-level (not device-level) capability flags

```c
aclError aclGetCannAttribute(aclCannAttr attr, int32_t *value);        // acl_base_rt.h:396
aclError aclGetCannAttributeList(const aclCannAttr **list, size_t *n); // acl_base_rt.h:383
/* aclCannAttr: ACL_CANN_ATTR_INF_NAN=0, ACL_CANN_ATTR_BF16=1, ACL_CANN_ATTR_JIT_COMPILE=2 */
```

Process-wide (not per-device) but cheap, needs no device context, and directly
answers "does this CANN support bf16 / inf-nan". Both symbols are exported by
`libascendcl.so`. Python: `acl.get_cann_attribute(attr)`, `acl.get_cann_attribute_list()`.

### 1.5 Instruction-level capability (the real "compute capability")

`op::PlatformInfo::CheckSupport(op::SocSpec, op::SocSpecAbility)`
(`include/aclnn/opdev/platform.h:80`) with
`SocSpec::INST_MMAD` and abilities
`INST_MMAD_F16F16F16 / F32F16F16 / F162F32 / F322F32 / S32S8S8 / S32U8S8 / U32U8U8 / F16F16U2 / …`.

This is the closest Ascend analogue to CUDA's compute-capability-gated tensor
core / `mma` support: it says whether *this* silicon has the cube instruction
for a given matmul dtype combination. Only available through the C++ `aclnn`
`opdev` layer (`libnnopbase.so`, exported `op::GetCurrentPlatformInfo`), i.e. an
optional provider, not a hard dependency.

Also on `PlatformInfo`: `GetCubeCoreNum()`, `GetVectorCoreNum()`, `GetBlockSize()`,
`GetFftsPlusMode()`, `GetPlatformInfos()` (fe::PlatFormInfos: `SoCInfo` /
`AICoreSpec` maps, `ai_core_cnt`, `vector_core_cnt`, `ub_size`, `l2_size`,
`support_bf16`, `support_inf_nan`, `cube_m/n/k_size`, … — same data as the
`$ASCEND_HOME_PATH/x86_64-linux/data/platform_config/<soc>.ini` files).

### 1.6 Versions — three *different* number spaces, do not mix

| Space | Source | CANN 9.0.1 value |
|---|---|---|
| CANN toolkit package | `include/version/cann_version.h`: `CANN_VERSION_STR`, `CANN_MAJOR/MINOR/PATCH`, `CANN_VERSION_NUM` (= `major*1e7 + minor*1e5 + patch*1e3`) | `"9.0.1"`, `9/0/1`, `90001000` |
| CANN runtime package | `include/version/runtime_version.h`: `RUNTIME_*`, `RUNTIME_VERSION_NUM` (same shape) | `9.0.1` |
| ACL interface | `acl/acl_rt.h:25-27` `ACL_MAJOR/MINOR/PATCH_VERSION`, i.e. what `aclrtGetVersion()` returns | **`1.17.0`** |
| Ascend **driver** package | not exposed by AscendCL at all: `npu-smi info`, `/usr/local/Ascend/driver/version.info` (`Version=25.3.rc1`), or DCMI `dcmi_get_driver_version()` in `libdcmi.so` | `25.3.rc1` |

Consequences baked into the code:

- `cudaRuntimeGetVersion()` → CANN runtime version from `version/runtime_version.h`
  (CUDA-style `major*1000 + minor*10 + patch` → `9001`).
- `cudaDriverGetVersion()` → **`ACL_ERROR_FEATURE_UNSUPPORTED`**: the driver
  package version has no AscendCL query, and neither the CANN number nor
  `aclrtGetVersion()`'s `1.17.0` may be passed off as it.
- `acl/acl.h` does **not** include the version headers; they must be included
  explicitly (`cupy_ascend_common.h` does, behind `__has_include`, exposing
  `CUPY_ASCEND_CANN_{MAJOR,MINOR,PATCH}` / `CUPY_ASCEND_CANN_VERSION` /
  `CUPY_ASCEND_RUNTIME_*`).
- Build side: `install/cupy_builder/install_build.py:_cann_version_from_header()`
  reads `include/version/cann_version.h` first and only falls back to parsing
  `version.cfg` / `*.version.info`.

**编码刻度对照（重要，不要跨刻度比较）**

| 名字 | CANN 9.0.1 | 公式 | 谁在用 |
|---|---|---|---|
| `CUPY_CANN_VERSION`（本 fork 自己的） | `901` | `major*100 + minor*10 + patch` | 构建器注入的 `-D`，配合全部既有 `#if CUPY_CANN_VERSION >= 850` 门控 |
| `CUPY_ASCEND_CANN_VERSION` | `901` | 同上，但由工具包版本头导出 | 新的 `#if` 判定（与上面可互换） |
| `CANN_VERSION_NUM`（CANN 自带） | `90001000` | `major*1e7 + minor*1e5 + patch*1e3` | 工具包/wheel 元数据、需要细粒度时 |
| `CUPY_ASCEND_CANN_VERSION_NUM` | `90001000` | `= CANN_VERSION_NUM` | 同上，带命名空间前缀 |
| `aclrtGetVersion()` | `1.17.0` | ACL **接口**版本 | 与 CANN 发布号无关，不得比较 |

换算：`CANN_VERSION_NUM = (v/100)*1e7 + ((v%100)/10)*1e5 + (v%10)*1e3`，
其中 `v = CUPY_ASCEND_CANN_VERSION`。注释同步维护在
`cupy/backends/ascend/cupy_ascend_common.h` 头部。

Still open: `aclsysGetVersionStr/Num(pkgName, …)` would give the *installed*
version at runtime (the macro path reports the build-time one), but `pkgName`
is an undocumented string — needs an NPU to pin down before use.
`aclsysGetCANNVersion` is deprecated in 9.0.

### 1.7 Verified pyACL surface (`dir(acl)` on CANN 9.0.1)

Relevant: `get_soc_name`, `get_cann_version`, `get_cann_attribute(_list)`,
`get_version`, `rt.get_device_info`, `rt.get_mem_info`, `rt.get_device_capability`,
`rt.query_device_status`, `rt.get_device_utilization_rate`, `rt.get_run_mode`,
`rt.get_sys_param_opt`, `rt.get_device_sat_mode`, `rt.get_devices_topo`.

⚠️ `acl.rt.get_device_capability` is **not** compute capability — it wraps
`aclrtGetDeviceCapability(int32_t devId, aclrtDevFeatureType, int32_t*)` whose
feature enum only has `ACL_FEATURE_TSCPU_TASK_UPDATE_SUPPORT_AIC_AIV` and
`ACL_FEATURE_SYSTEM_MEMQ_EVENT_CROSS_DEV`. Do not use it for model detection.

### 1.8 What does NOT exist (don't design around it)

- No `aclrtGetDeviceProperties`, no `cudaDeviceProp` struct, no single call returning everything.
- No public C API returning the DAV arch number; no C API for SoC spec/`CheckSupport` (C++ only, `aclnn`).
- No occupancy API, no `cuModuleLoad`, no PTX/SASS-equivalent JIT (bisheng AOT only, `--cce-soc-version=<soc>`).
- No `cudaMemPool*`, no managed memory (already known: `not_supported_api.h`).

---

## 2. Why we need it — the six existing ragged seams

Today "does this device support X?" is answered in six unconnected places:

| # | Seam | File |
|---|---|---|
| 1 | compile-time backend switch | `IF CUPY_CANN_VERSION` everywhere |
| 2 | module-constant backend id | `cupy/backends/backend/api/runtime.pyx:125` (`is_ascend`), used at ~93 sites |
| 3 | hard-coded dtype→ACL table | `cupy/backends/ascend/api/acl_utils.pyx:109` (`numpy_dtype_to_acl_dtype`, with ad-hoc `is_half_allowed` / `is_double_supported` bools) |
| 4 | host-op registry | `cupy/_core/_ascend/cpu_fallback.py:117` (`FALLBACKS`), gate `active()` = `is_ascend and not CUPY_ASCEND_DISABLE_CPU_FALLBACK` |
| 5 | f64 three-state mode | `cpu_fallback.py:346-410` (`CUPY_ASCEND_FLOAT64_MODE`) |
| 6 | weak-symbol probing | `acl_sparse.pyx:409-460` (`_aclsparse_optional_available`), `py_is_acl_ufunc_registered` |

Plus two outright lies/placeholders that this design removes:

- `cupy/xpu/device.pyx:222` — `compute_capability` returns **hard-coded `82`** on Ascend (`# TODO: ASCEND not yet impl`).
- `cupy/xpu/device.pyx:120` — `Device.attributes` returns `{}` because `deviceGetAttribute`/`getDeviceProperties` are compiled out under `IF CUPY_CANN_VERSION <= 0` (`runtime.pyx:250,257`).
- `cupy/backends/ascend/bisheng.py:126` — `default_soc()` = `os.environ.get('CUPY_ASCEND_SOC', 'Ascend910B4')`, i.e. **every AOT kernel is assumed to target 910B4** unless the user overrides. This is the single most consequential place where the missing capacity probe bites.

---

## 3. The `ComputeCapacity` object

### 3.1 Layers

Four layers, deliberately separated by *cost* and *lifetime*:

**L0 — identity (once per process, no device context needed)**

```
soc_name            str      raw aclrtGetSocName(), e.g. "Ascend910B4", "Ascend910_9362"
soc_name_norm       str      normalized platform name, e.g. "Ascend910B4"
soc_version         enum     op::SocVersion if libnnopbase present, else derived from table
npu_arch            int      DAV_xxxx (2201, 3510, …) or None if unknown
arch_family         str      "arch220" | "arch350" | "arch310" | "unknown"
cann_version        tuple    (major, minor, patch)
driver_version      tuple    aclrtGetVersion()
built_for_cann      tuple    from cupy/.data/_wheel.json (existing)
```

**L1 — static hardware (once per device, needs the device bound)**

`ai_core_cnt`, `cube_core_cnt`, `vector_core_cnt`, `ai_cpu_cnt`, `warp_size`,
`max_thread_per_vector_core`, `ubuf_per_vector_core`, `l2_cache_size`,
`total_global_mem`, `is_virtual`, `ffts_plus`, `smp_id`, `phy_chip_id`,
`super_pod_device_id` (only the first five are stable across driver versions —
the rest degrade to `None`).

**L2 — capability tri-state matrix** (see §3.2)

**L3 — dynamic (never cached, queried on demand)**

`mem_free(attr)`, `mem_total(attr)`, `utilization`, `device_status`.

### 3.2 Tri-state capabilities — the core idea

Every capability is `True | False | Unknown`, keyed by a **string in one flat
namespace**:

```
dtype.bfloat16            True    (aclGetCannAttribute(BF16) and SoC supports it)
dtype.float64             False   (no hardware path; policy may map to f32/host)
dtype.complex128          False
dtype.float16             True
arch.ffts_plus            True/False/Unknown
inst.mmad.F16F16F16       True    (from op::CheckSupport, else per-arch table)
inst.mmad.F322F32         Unknown (libnnopbase absent → not probed)
op.sparse.csr_matmul      True    (from weak-symbol probe, folded in)
op.fft.c2c                Unknown
```

Resolution of `Unknown` is **policy**, not capability:

```python
class Policy(Enum):
    STRICT   = "strict"    # Unknown/False → raise (fail loud)
    FALLBACK = "fallback"  # Unknown/False → try CPU (default for op-level)
    OPTIMISTIC = "optimistic"  # Unknown → try device (default for dtype-level)
```

`cap.supports(key, policy=None) -> bool` is a dict lookup + at most one enum
branch: O(1), safe on the dispatch hot path. It must **never** call `aclrt*`.

### 3.3 Sketched Python API (signatures only — not to be implemented yet)

```python
# cupy/backends/ascend/capacity.py

class ComputeCapacity:              # frozen dataclass, one instance per (device)
    soc_name: str
    soc_name_norm: str
    npu_arch: int | None
    arch_family: str
    attrs: Mapping[str, int | None]     # L1, camelCase keys mirroring cudaDeviceProp
    caps: Mapping[str, bool | None]     # L2, string keys
    is_virtual: bool

    def supports(self, key: str, policy: Policy | None = None) -> bool: ...
    def mem_info(self, kind: str = 'hbm') -> tuple[int, int]: ...
    def as_dict(self) -> dict[str, Any]: ...      # json-able, for -m / logs

def get_capacity(device_id: int | None = None) -> ComputeCapacity: ...   # cached
def current_capacity() -> ComputeCapacity: ...                          # current device
def invalidate(device_id: int | None = None) -> None: ...               # after soc reset
def provider(name: str) -> None: ...        # 'acl' | 'opdev' | 'json:<path>' | 'env'
```

### 3.4 Wiring into existing CuPy idioms

| CuPy API | Ascend behaviour after this design |
|---|---|
| `cupy.cuda.Device.compute_capability` | `None` never; instead returns the **DAV number** (e.g. `2201`) documented as "Ascend arch id, not a CUDA CC", and `get_compute_capability()` returns `"arch220"`. Removing the `82` lie is mandatory; keeping a *tuple* shape is optional (see risk R3). |
| `cupy.cuda.Device.attributes` | populated dict from L1, keyed by the existing `cudaDevAttr*` names that have ACL counterparts (`MULTIPROCESSOR_COUNT`, `MAX_THREADS_PER_MULTIPROCESSOR`, `MAX_SHARED_MEMORY_PER_BLOCK`, `WARP_SIZE`, `L2_CACHE_SIZE`, `TOTAL_CONSTANT_MEMORY`→absent). Unmappable keys are simply absent — callers already use `.get()` or are CUDA-only code paths. |
| `runtime.deviceGetAttribute(attrib, dev)` | compiled on Ascend again, but a **reduced** enum: map CUDA attr → `aclrtDevAttr`, unknown → `CUDARuntimeError(ACL_ERROR_FEATURE_UNSUPPORTED)`. This replaces the current "symbol doesn't exist" failure mode, which is the worst possible one (AttributeError inside `IF`-guarded user code). |
| `cupy.show_config()` | add a `ComputeCapacity` section |
| `cupy.cuda.runtime.deviceGetName` etc. | derive from `soc_name` |

---

## 4. Identity → build compatibility (the part that actually matters)

AOT fatbins are SoC-specific and their filename embeds the SoC
(`bisheng.compiled_path` → `…/<stem>_<soc>.o`). Today `soc` comes from
`CUPY_ASCEND_SOC` (default `Ascend910B4`). Consequences: a wheel built on a
910B dev box silently ships 910B fatbins, and on a 950 the first custom kernel
either fails to load or hits `undefined symbol` (the diagnostic already exists at
`cupyx/_cusparse_backend.py:54` — it should become a *capability* error instead).

Design:

1. **Order of resolution for "which SoC am I?"**
   `CUPY_ASCEND_SOC` (explicit override, keeps CI/debug working)
   → `aclrtGetSocName()` (runtime truth)
   → `op::GetCurrentPlatformInfo().GetSocVersion()` (only if the string is unusable)
   → `"unknown"` (never guess a default model).

2. **Normalization.** `soc_name` is matched against a small table
   (`Ascend910*` → `arch220`, `Ascend950*`/`Ascend910_95*` → `arch350`,
   `Ascend310P*`/`310B*` → `arch310`), stripping any `_NNNN` chip suffix and
   `PremiumA/ProB` SKU suffix. The table is data, in one place, unit-tested
   offline. **Ambiguity is resolved by `aclrtCheckArchCompatibility`, which is
   the authoritative answer** ("will an artifact built for X run here?").

3. **Fatbin selection at load time** (replaces "assume 910B4"):
   - exact `soc_name_norm` match → use it;
   - else scan the kernel dir for other `_<soc>.o` siblings and accept the first
     one for which `aclrtCheckArchCompatibility(soc, &ok)` returns `ok == 1`;
   - else raise a *capability* error naming the device, the artifact, and
     `CUPY_ASCEND_SOC` as the fix. Never fall back to a wrong fatbin.

4. **Build-time metadata** in `cupy/.data/_wheel.json`: add `soc_name` per fatbin
   (already implied by filename) so `check_cann_version`-style advisory warnings
   can also report "this wheel carries no kernel for your 950" once at import
   (same template as `cupy/backends/ascend/__init__.py:112-157`: warn once,
   `CUPY_ASCEND_SKIP_VERSION_CHECK`-style escape hatch).

5. **`CheckSupport` for matmul-class ops.** When `libnnopbase` is loadable
   (weak `dlsym` on `op::GetCurrentPlatformInfo`, mirroring the existing
   `dlsym`-based `libopapi` dispatch and the `libmsprofiler.so` pattern in
   `cupy_ascend_profiler.h:92`), populate `inst.mmad.*` from it; otherwise fill
   from a static per-arch table. Anything not covered stays `Unknown`, which
   under `FALLBACK` policy routes to host rather than crashing in tiling.

---

## 5. `driver.pyx` — recommendation

Three options considered:

| Option | Verdict |
|---|---|
| **A. Port the real driver API** | **Rejected.** `cuModuleLoad*`/`cuLaunchKernel`/`cuOccupancy*`/`cuFuncSetAttribute` have no Ascend counterpart (no host-side module loading; bisheng AOT + `aclrtLaunchKernel` only, and `funcGetAttribute`-style introspection is absent). A fake would be worse than an honest absence. |
| **B. Keep the thin subset, make absence explicit** | **Adopt as the floor.** Today the missing symbols produce `AttributeError`; they should produce `CUDADriverError(CUDA_ERROR_NOT_SUPPORTED)` with a message naming the Ascend replacement. Cheap, honest, no new concepts. |
| **C. Add a semantic home for capacity** | **Adopt as the real work.** Capacity lives in `cupy/backends/ascend/capacity.py` + a C shim, *not* in `driver`, because Ascend's "driver" has no property struct. `cupy.cuda.driver` then only forwards the handful of attributes that genuinely map (§3.4). |

Rationale for C over "just implement `getDeviceProperties`": a `cudaDeviceProp`-shaped
struct forces us to invent values for ~60 fields we cannot populate
(`major`/`minor`, `sharedMemPerMultiprocessor`, `maxGridSize`, `regsPerBlock`,
`clockRate`, `memoryClockRate`, `pciBusID`, …). Every invented field becomes a
future silent bug like the `82`. A **sparse, tri-state, string-keyed** capacity
is the honest shape, and it degrades gracefully across 310P/910B/950 and across
CANN 8.5 / 9.0 / 9.1.

Concretely, `driver.pyx` gets exactly three kinds of change:
1. the already-compiled subset stays;
2. `IF CUPY_CANN_VERSION <= 0` guards around `funcGetAttribute` /
   `occupancy*` / `moduleLoad*` are replaced by Ascend stubs raising
   `CUDADriverError` (so `try/except CUDADriverError`-style upstream code and
   `hasattr` probing both behave sanely);
3. `get_build_version()` returns `(12, 0)`-style neutral value only if some
   upstream path truly needs an int — otherwise keep `0` and let
   `_is_cuda_python == False` be the discriminator (current behaviour).

---

## 6. Dynamic NPU / CPU-fallback policy

Current: `cpu_fallback.active()` is a single process-wide bool and `FALLBACKS`
is a name→numpy dict consulted by each op's explicit wiring.

Proposed resolution order **per op invocation**, cheapest first:

```
1. explicit wiring          op calls cpu_fallback.call(...)  → host      (unchanged, 0 cost)
2. env hard switch          CUPY_ASCEND_DISABLE_CPU_FALLBACK=1 → device/raise
3. explicit op policy       CUPY_ASCEND_FALLBACK_POLICY = off | on | auto
                              on   = host
                              off  = device path; if unsupported → raise
                              auto = device if cap.supports(op_key) else host   (default)
4. dtype capability         cap.supports('dtype.'+dtype, OPTIMISTIC) == False → host
5. size/budget heuristic    only on alloc failure / >X% of free mem → host   (default: disabled)
```

Design constraints:

- **No `aclrt*` on the hot path.** Steps 3-4 are dict lookups; step 5 only runs
  inside an exception handler for `ACL_ERROR_OUT_OF_MEMORY`-class errors.
- **`CUPY_ASCEND_FLOAT64_MODE` stays as-is** (it is a *numeric semantics*
  choice, not a capability choice) but is re-expressed as one of the policies so
  there is a single precedence table documented in one place.
- **Warn-once** for any policy-mediated diversion, `RuntimeWarning`, keyed by
  `(op, reason)`; silenced by `CUPY_ASCEND_CAPACITY_QUIET=1`.
- **Never divert silently inside a fused/reduction kernel** — the existing
  `_REDUCTION_HOST_MAP` mechanism already covers that; the policy layer must not
  try to be clever there (correctness over speed).

---

## 7. Capability key namespace (single registry)

| prefix | populated from | consumers |
|---|---|---|
| `dtype.<name>` | `aclGetCannAttribute(BF16/INF_NAN)` + static ACL dtype table + `numpy_dtype_to_acl_dtype` | `acl_utils`, `_kernel.pyx`, `_reduction.pyx` |
| `arch.<feature>` | SoC-name table, `aclrtDevAttr`, `CheckSupport` | bisheng selection, raw kernel dispatch |
| `inst.mmad.<F16F16F16|…>` | `op::CheckSupport` or static table | future matmul path selection |
| `op.<module>.<name>` | explicit registrations (weak-symbol probe, `FALLBACKS`, `_SCIPY_SPARSE_HOST_OPS`) | `cpu_fallback`, public API guards |

`numpy_dtype_to_acl_dtype(is_half_allowed=..., is_double_supported=...)` is
refactored to take the capacity object (or read it internally); the two bools
become `cap.supports('dtype.float16')` / `cap.supports('dtype.float64')`.

---

## 8. Memory: fixing `memGetInfo` before building on it

1. Query `ACL_DEV_ATTR_TOTAL_GLOBAL_MEM_SIZE` for total (authoritative, no pool ambiguity).
2. For free: try HBM, then DDR, **keeping each `ret` separately**; 310P (DDR-only)
   must succeed via DDR and report `kind='ddr'`.
3. Expose `mem_info(kind)` with `kind ∈ {'hbm','ddr','best'}`; `Device.mem_info`
   keeps the CUDA 2-tuple contract via `'best'` (largest pool that answered).
4. MemoryPool sizing (`cupy/xpu/memory.pyx:1502,2013`) should prefer
   `TOTAL_GLOBAL_MEM_SIZE` over `memGetInfo().total` — the latter is a snapshot
   and shrinks as other processes allocate.
5. `ACL_DEV_ATTR_IS_VIRTUAL == 1` (vNPU / compute-power splitting) makes all
   sizing numbers unreliable → record it, and have the pool refuse to autotune.

---

## 9. Observability

- `python -m cupy.backends.ascend.capacity` → prints the L0/L1/L2 JSON for all devices
  (works in the no-NPU dev env by falling back to the `json:` provider).
- `cupy.show_config()` gains a one-screen capacity summary.
- Import-time single-line debug print when `CUPY_ASCEND_CAPACITY_DEBUG=1`.
- `npu-smi info` is **not** a runtime source (subprocess + unstable text format);
  it may be *suggested* in the error message when `aclrtGetSocName()` fails.

---

## 10. Providers (this is what makes it testable without an NPU)

| provider | availability | gives |
|---|---|---|
| `acl` (C shim → `aclrtGetSocName`, `aclrtGetDeviceInfo`, `aclrtGetMemInfo`, `aclGetCannAttribute`, `aclrtGetVersion`) | always, CANN present | L0 (string), L1, L3 |
| `opdev` (C++ `op::GetCurrentPlatformInfo`, weak `dlsym` on `libnnopbase.so`) | usually, but version-fragile | `SocVersion`, `NpuArch`, `CheckSupport`, core counts |
| `json:<path>` (`CUPY_ASCEND_CAPACITY_JSON`) | always | full record — **the test/dev path** |
| `env` (`CUPY_ASCEND_SOC`) | always | L0 override only, lowest priority for capability |

The `json:` provider is not a toy: this repo's dev environment has CANN 9.0.1 but
no NPU, so **all** policy/normalization/selection logic must be testable from
recorded JSON of 910B4 / 310P / 950 (captured once on real hardware, checked
into `tests/data/capacity/`).

Provider chain is ordered and each failure is recorded in `cap.provider_log` for
diagnostics; `acl` failing is fatal-ish (warn once, degrade to `unknown`
capability everywhere), `opdev` failing is normal.

---

## 11. Test plan

**Offline (this machine)**
- normalization table: `Ascend910_9362 → Ascend910B4/arch220`,
  `Ascend950PR → arch350`, `Ascend310P3 → arch310`, garbage → `unknown`;
- tri-state resolution under all three policies, incl. `Unknown` never becoming
  `True` under `FALLBACK`;
- `ComputeCapacity.supports` is O(1) dict lookup and never touches `aclrt*`
  (assert via a poisoned provider);
- fatbin selection: exact match / sibling compatible / nothing → capability
  error, using fake `aclrtCheckArchCompatibility` results;
- `memGetInfo` policy with `hbm=err, ddr=ok` (310P record) → succeeds with `kind='ddr'`.

**On NPU (910B, and ideally one 310P + one 950)**
- `soc_name`, `arch_family`, all L1 attrs against `npu-smi info` and
  `data/platform_config/<soc>.ini`;
- `dtype.bfloat16` matches `support_bf16` in the .ini;
- `total_global_mem` from attr 301 == `memGetInfo().total` (sanity);
- a fatbin built for another arch is rejected with the capability error, not
  `undefined symbol`;
- AOT kernel compile path uses the probed SoC with `CUPY_ASCEND_SOC` unset.

**Regression**
- `cupy.cuda.Device.compute_capability` no longer `82`;
- `deviceGetAttribute` exists and raises `CUDARuntimeError(ACL_ERROR_FEATURE_UNSUPPORTED)`
  for unmapped attributes;
- existing f64-mode and `FALLBACKS` behaviour unchanged when
  `CUPY_ASCEND_FALLBACK_POLICY` is unset (default `auto` reproduces today's
  effective behaviour for already-wired ops).

---

## 12. Implementation phases (P0 is unblocking, P4 is optional)

| phase | content | files | acceptance |
|---|---|---|---|
| **P0** | fix `cudaMemGetInfo` error handling + DDR/HBM split; add `mem_info(kind)` | `cupy/backends/ascend/cupy_ascend_runtime.h`, `backend/api/runtime.pyx`, `xpu/device.pyx`, `xpu/memory.pyx` | 310P-like record no longer errors; no behaviour change on 910B |
| **P1** | C shim `cupy_ascend_capacity.h`: `aclrtGetSocName`, `aclrtGetDeviceInfo`, `aclGetCannAttribute`, `aclrtCheckArchCompatibility`, version; all `dlsym`/weak-guarded so CANN 8.5 still links | new header + `capacity.pyx` | import works with and without each symbol |
| **P2** | `capacity.py`: L0/L1, table, tri-state, providers (`acl`, `json`, `env`), caching, `as_dict` | new module + `cupy/backends/ascend/__init__.py` warning hook | offline unit tests green; `python -m …capacity` prints a 910B4 record from JSON |
| **P3** | wire into `xpu/device.pyx` (`compute_capability`, `attributes`), re-enable a *reduced* `deviceGetAttribute`/`getDeviceProperties` in `runtime.pyx`, `driver.pyx` explicit-unsupported stubs | `xpu/device.pyx`, `backend/api/runtime.pyx`, `driver.pyx` | no `82`; `attributes` non-empty on NPU; `hasattr`-style probes sane |
| **P4** | bisheng `default_soc()` → probed SoC; fatbin sibling/cross-arch selection via `aclrtCheckArchCompatibility`; wheel metadata + advisory warning | `bisheng.py`, `install/cupy_builder/backends/ascend.py`, `_wheel.json` | cross-SoC artifact rejected with a capability error |
| **P5** | `opdev` provider (`CheckSupport`, `NpuArch`), `inst.mmad.*` keys | `capacity.pyx` (weak `dlsym`) | `Unknown` when `libnnopbase.so` absent; `True/False` when present |
| **P6** | fallback policy (`CUPY_ASCEND_FALLBACK_POLICY`, precedence table, warn-once) | `cpu_fallback.py` | default `auto` is behaviour-preserving; `on`/`off` tested |

P0-P3 are the minimum that removes the three lies (`82`, empty `attributes`,
"assume 910B4"). P4 is where the design pays for itself. P5-P6 are additive.

---

## 13. Risks / open questions

- **R1 — `aclrtGetDeviceInfo` per-attr support is driver-version dependent.** Some
  attrs (401-407, 501) are recent; unmapped/unsupported must degrade to `None`,
  never to a default. Mitigation: probe-and-record at first use, treat any
  non-zero `ret` as `Unknown`.
- **R2 — `aclrtGetSocName` requires a bound device** and returns `nullptr`
  otherwise (confirmed here: `acl.get_soc_name() → None` on a no-NPU box).
  So L0 "no device context needed" is only true for the CANN-attribute part.
  Design must not call it at import time on an NPU-less machine, and must not
  let a `None` propagate into `default_soc()`.
- **R3 — `Device.compute_capability` shape.** Returning `2201` (int) keeps a few
  upstream call sites happy, but several are genuinely CUDA-only
  (`_cuda_compute_common.pyx:88`, `_cuda_compute_scan.pyx:56`,
  `fft/_callback.pyx:410`, `cusolver`/`cutensor` gating) and would now *pass* a
  truthiness check they used to pass with `82` too — i.e. we are not making
  those worse, but we are not fixing them either. Decision needed: raise
  `RuntimeError` from those CUDA-only call sites on Ascend (cleanest) vs. leave
  them (status quo). Recommend the former, tracked separately.
- **R4 — `opdev`/`libnnopbase.so` ABI.** It is a C++ library with `std::string`
  in its API and no ABI stability promise; a version mismatch could crash
  instead of returning an error. Mitigation: only ever call it behind
  `dlsym`, guard by CANN version, and treat *any* exception/abort risk as
  "provider disabled" (never required).
- **R5 — pyACL (`acl.so`) is a second ACL runtime instance.** Calling
  `acl.init()` from a process that already has an ACL context can change
  global state. Therefore: pyACL is **not** in the provider chain; it stays a
  documented user-facing alternative only.
- **R6 — Do we cache capacity to disk?** No. Driver/CANN upgrades, vNPU
  re-slicing, and hot-reset all invalidate it silently. In-process memoization
  per `(device_id, process)` only, plus explicit `invalidate()`.
- **R7 — 950 (`arch350`) is unvalidated.** Every `arch220`-derived assumption
  (kernel set, dtype table, tiling) must be marked `Unknown` there rather than
  assumed, until real hardware runs the suite.
- **R8 — index drift.** This file is not yet listed in
  [Readme.md](Readme.md); add it under §2.2 (构建/运行时) once P0 lands.
