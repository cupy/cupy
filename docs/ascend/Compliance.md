# Compliance — 发布物里的 CUDA 资产：审计、政策与处置

> **状态**：活跃（2026-10-29，新增 §9 字符串红线）。政策 + 审计快照 + 已落地改动。
> 审计对象：本仓库源码树、`dist/wheelhouse/*.whl`、`dist/*.tar.gz`。
> 复现命令见 §6；数字来自 2026-10-18 实测，改动后请重跑。

---

## 0. 一句话

**资产层面唯一不能带的是 NVIDIA 专有的 CUDA Toolkit 头文件**（`cuda_fp16.h/.hpp`）；
它们已从版本控制移除，改为「CUDA 后端在构建/运行前从本机 toolkit 复制」，
并且 `setup.py` + `MANIFEST.in` 会把它从**所有** wheel/sdist 里过滤掉。

另一条独立红线是**文案层面**的：`cupy/backends/ascend/**` 里任何会显示给用户的
错误/提示字符串不得出现 `cuda`/`CUDA` 字样（§9）—— 既会误导用户，也是对外的
能力/依赖描述失真。
其余 CUDA 相关文件要么是**自研 shim（只引用）**，要么是**开源许可的第三方代码**（可再分发，需 LICENSE），
Ascend 侧额外把 CCCL / jitify / `*.cuh` / PBA 内核从发布物里剔除（纯减重，不影响功能）。

---

## 1. 政策（红线）

| # | 规则 | 说明 |
|---|---|---|
P1 | 仓库（git 跟踪内容）不得包含任何第三方 CUDA **专有**源码/头文件 | 只能引用（`#include <cuda_runtime.h>` 或 submodule 指针） |
P2 | sdist / wheel **不得**包含 CUDA Toolkit 头文件 | 即使是本地临时复制出来的，也必须在打包前过滤 |
P3 | 开源许可的 CUDA 代码（CCCL/jitify/PBA/`cupy/complex`）允许分发，但必须随附 LICENSE/NOTICE | Ascend 发布物**不需要**它们，直接剔除 |
P4 | 获取第三方 CUDA 资产的唯一方式是「本机已有 → 复制」或「submodule 指针」 | 禁止把厂商文件提交入库；脚本不联网下载 |
P5 | `cupy/backends/ascend/**` 中**面向用户的字符串**（异常/警告/日志/打印/用户可见 docstring）不得包含 `cuda`/`CUDA` 字样 | 误导用户 + 对外能力描述失真；细则、例外与改写对照见 §9 |

判定依据：NVIDIA CUDA Toolkit EULA 明确禁止未经书面同意的再分发；
而 CCCL/jitify/dlpack/PBA 分别以 Apache-2.0(+LLVM exception)/BSD-3/Apache-2.0/MIT 授权。

---

## 2. 审计结果：逐项定性

### 2.1 `cupy/backends/**` —— 合规（自研 shim，只引用）

| 文件 | 性质 | 判定 |
|---|---|---|
`cupy/backends/cuda/cupy_cuda.h:4` | 6 行，仅 `#include <cuda.h>  // for CUDA_VERSION` | ✅ 引用 |
`cupy/backends/cuda/cupy_cuda_runtime.h:4-5` | `#include <cuda.h>` / `<cuda_runtime.h>` | ✅ 引用 |
`cupy/backends/cuda/cupy_{cublas,cusolver,cusparse,nccl,cutensor,cuda_profiler_api}.h` | 同名 API 的转发/补丁层 | ✅ 自研 |
`cupy/backends/cupy_{blas,sparse,rand,lapack,tx,xccl,complex}.h` | 按 `CUPY_USE_HIP` / `CUPY_USE_ASCEND` / `CUPY_NO_CUDA` 分发 | ✅ 自研 |
`cupy/backends/stub/*.h` | 4167 行手写桩（`// This file is a stub header file of cuda for Read the Docs.`） | ✅ 自研 |
`cupy/backends/ascend/*.h` | 只 `#include "acl/acl.h"` 等 CANN 头 | ✅ 无关 CUDA |

Ascend 构建链里没有任何文件包含 CUDA 头（全仓仅 `cupy/cuda/jitify.pyx:138,146` 含 `<cuda_fp16.h>`，该文件在 Ascend 上不编译）。

### 2.2 `cupy/_core/include/cupy/**` —— 混合（关键区）

| 路径 | 版权/许可 | git 跟踪方式 | 判定 |
|---|---|---|---|
`_cuda/cuda-11/cuda_fp16.{h,hpp}`、`_cuda/cuda-12/cuda_fp16.{h,hpp}` | **NVIDIA 专有**（`Copyright 1993-2021 NVIDIA`，`PROPRIETARY AND CONFIDENTIAL`，禁止再分发） | **曾是实体文件** | ❌ **硬违规 → 已删除（2026-10-18）** |
`_cccl/{cub,libcudacxx,LICENSE}` | NVIDIA CCCL，Apache-2.0 + LLVM exception | **symlink → `third_party/cccl`**（submodule，只存指针） | ✅ 仓库内合规；Ascend 发布物剔除 |
`_jitify/jitify.hpp` + `LICENSE` | jitify，BSD-3 | symlink → `third_party/jitify` | ✅ 同上 |
`_xsf` → `third_party/xsf` | scipy xsf，Boost | symlink | ✅ 非 CUDA |
`_dlpack/dlpack.h` | DLPack，Apache-2.0 | 实体副本（LICENSE 为 symlink） | ✅ 非 CUDA |
`complex/*.h{,pp}` | `Copyright 2008-2013 NVIDIA`，**Apache-2.0**（CuPy 维护的派生） | 实体文件 | ✅ 可再分发（建议补 NOTICE） |

`_cuda/README.md`（上游）自称 *"copied from CUDA Toolkit Distribution and redistributed under
the NVIDIA CUDA Toolkit License Agreement"* —— 这是上游的自我解释，**不满足 P1/P2**，已重写为
「不 vendored、用 `tools/fetch_cuda_fp16_headers.py` 本地复制」。

### 2.3 其他 CUDA 源码（项目自有，授权上无问题）

| 文件 | 许可 | 说明 |
|---|---|---|
`cupy/cuda/cupy_{thrust,cub,cufftXt}.{h,cu}`、`cupy/cuda/cupy_thrust.h` | 项目 Apache-2.0 | 自研 CUDA 包装（`thrust.h` 本就是 `.gitignore` 的生成物） |
`cupy/random/cupy_distributions.{cu,cuh}` | 项目 Apache-2.0 | 自研 device 代码 |
`cupyx/scipy/ndimage/cuda/pba_kernels_{2,3}d.h` + `LICENSE` | MIT（NUS PBA） | 已带 LICENSE |

按 P1 只针对**第三方专有**资产，这些不需要删除；若政策升级为"零 CUDA 源码"，见 §5 的可选清理。

### 2.4 发布物实测（改动前）

| 产物 | 头文件数 | 体积（未压缩） | 其中 CUDA 相关 |
|---|---|---|---|
`dist/wheelhouse/numpy_ascend_cann90-14.0.0a1-...whl`（Ascend） | 1593 | 13.85 MB（压缩后 2.79 / 7.05 MB ≈ **40 %**） | `_cccl` 1442 个 11.19 MB、`_cuda` 4 个 0.47 MB、`_jitify` 0.17 MB、`complex` 0.15 MB、PBA 0.03 MB |
`dist/cupy-14.0.0a1.tar.gz`（sdist） | 1672 | — | 含 `cuda_fp16.h` 本体（**违反 P2**） |

LICENSE 归属：`_cccl/LICENSE`、`_dlpack/LICENSE`、`_jitify/LICENSE`、`cuda/LICENSE`(PBA) 均在 wheel 内；
`xsf` 的 Boost LICENSE 缺失（非 CUDA，低优先，见 §5）。

---

## 3. 已落地改动（2026-10-18）

| # | 改动 | 文件 |
|---|---|---|
1 | **删除** 4 个 NVIDIA 专有头（`git rm`），保留并重写目录 README | `cupy/_core/include/cupy/_cuda/cuda-{11,12}/cuda_fp16.{h,hpp}` |
2 | 复制目录加入 `.gitignore` | `.gitignore` |
3 | **本地获取脚本**（只复制、不联网） | `tools/fetch_cuda_fp16_headers.py` |
4 | **打包过滤**（唯一权威实现）：`is_cuda_toolkit_header()` / `is_cuda_only_file()` / `strip_cuda_headers()`；CUDA 专有头**所有后端都剔除**，CCCL/jitify/`*.cuh`/PBA **仅 Ascend 剔除** | `install/cupy_builder/cupy_setup_build.py` |
5 | `package_data` 应用上述过滤（wheel） | `setup.py` |
6 | 新增 `sdist` cmdclass：Ascend 打 sdist 时过滤 CUDA-only 源 | `setup.py` |
7 | `prune _cuda/cuda-11|cuda-12`（sdist 兜底，跨后端无条件） | `MANIFEST.in` |
8 | NVRTC 不再假定 bundled 目录存在；目录缺失时回退 toolkit/wheel 头，否则给带指引的 `RuntimeError` | `cupy/_core/_gpu/_compile_with_cache.pyx:194-211` |
9 | `build_py` 子类：打包后 prune `build/lib` 里历史残留的 CUDA-only 文件与 Ascend 剔除包（`build_py` 只增不删，否则过滤会被旧产物绕过） | `setup.py` |

### 3.1 CUDA 后端的获取路径（P4）

```
cupy/_core/_gpu/_compile_with_cache.pyx 查找顺序
  ① cupy/_core/include/cupy/_cuda/cuda-{11,12}/     ← 本机复制的副本（gitignored）
  ② $CUDA_PATH/include（或自动探测的 toolkit）
  ③ conda / nvidia-cuda-runtime-* wheel 提供的 include
  ④ 都没有 → RuntimeError（提示跑 tools/fetch_cuda_fp16_headers.py）
```

按 NVRTC 版本决定是否需要 bundled 副本（与上游一致）：CUDA 11.x → `cuda-11`；12.0–12.1 → `cuda-12`；
**12.2+ 不使用 bundled 副本**（`cuda_fp16.h` 依赖无法打包的 `vector_types.h`）。

脚本行为：`--list` 列候选与版本；`--include-dir` 指定；`--target` 强制目录；`--dry-run` 试跑；
`--force` 覆盖；**不发起任何网络请求**。

### 3.2 Ascend 不受影响（已核）

- `cupy/_core/_gpu/_compile_with_cache.pyx`、`cupy/cuda/jitify.pyx`、`cufft` 在
  `install/cupy_builder/features/ascend.py` 的编译清单里都不存在；
- Ascend 头文件只 include CANN（`acl/acl.h`）；
- `_CUPYX_EXCLUDED_ON_ASCEND`（Ascend wheel 剔除的 `cupyx` 子包）与本改动互不重叠。

---

## 4. 验收标准

| # | 检查 | 期望 |
|---|---|---|
A1 | `git ls-files cupy/_core/include/cupy/_cuda/` | 只剩 `README.md` |
A2 | `git ls-files \| grep -i cuda_fp16` | 空 |
A3 | `CUPY_INSTALL_USE_ASCEND=1 python setup.py sdist` 后扫 tarball | 无 `_cuda/`、`_cccl/`、`_jitify/`、`*.cuh`、`pba_kernels_*` |
A4 | 普通（CUDA）`python setup.py sdist` | 无 `_cuda/cuda-1*`；`_cccl`/`_jitify` 保留（NVRTC JIT 需要） |
A5 | Ascend wheel | 头文件体积从 13.85 MB → ~1.8 MB（仅 `xsf`） |
A6 | 本地跑过 `fetch_cuda_fp16_headers.py` 后再打包 | 依然不含 `_cuda/*`（过滤是双保险） |
A7 | `python tools/fetch_cuda_fp16_headers.py --list`（无 CUDA 机器） | 打印"未找到"+ 安装提示，exit 1，不报 traceback |
A8 | §9.5 的字符串扫描器 | `verdict: 0`（运行时消息里没有 `cuda`/`CUDA`） |

---

## 5. 后续（可选，按政策强度决定）

| 优先级 | 项 | 说明 |
|---|---|---|
P1 | ✅ `cupy/_core/include/cupy/complex/*` 补 NOTICE | 已完成（2026-10-24）：根目录 `NOTICE` 统一列出上游 MIT 部分与 Apache-2.0/BSD-3/BSL-1.0 第三方的版权行、许可证位置、修改声明与商标声明；`pyproject.toml` 的 `license-files` 与 `MANIFEST.in` 保证其进入 wheel/sdist |
P2 | `xsf` 的 Boost LICENSE 未进 wheel | 加 `_core/include/cupy/xsf/LICENSE` symlink 到 `third_party/xsf/LICENSE` |
P2 | Ascend 发布物连 `xsf` 也剔除 | 无 `cupyx.scipy.special` 的 C++ 实现需求（kernel 路径在 Ascend 不可用），可再省 1.79 MB |
P3 | 若"零 CUDA 源码"成为硬政策 | `cupy/cuda/*.cu{c,h}`、`cupy_distributions.cu{c,h}`、`pba_kernels_*.h` 也改为构建期从 cccl / 独立仓库获取 |
P3 | sdist 全面 Ascend-only 化 | 需要 CI 分两条流水线（CUDA sdist 与 Ascend sdist 各自发布） |

---

## 6. 复现命令

```sh
# 1) 仓库里还有没有厂商头
git ls-files | grep -iE 'cuda_fp16|_cuda/' 

# 2) 本地获取脚本（不联网）
python tools/fetch_cuda_fp16_headers.py --list
python tools/fetch_cuda_fp16_headers.py --dry-run

# 3) 打 Ascend sdist 并检查
CUPY_INSTALL_USE_ASCEND=1 python setup.py sdist --dist-dir /tmp/sd
tar tzf /tmp/sd/*.tar.gz | grep -E '_cuda/|_cccl/|_jitify/|\.cuh$|pba_kernels'   # 期望空

# 4) 检查已有 wheel
python - <<'EOF'
import zipfile, sys
z = zipfile.ZipFile(sys.argv[1])
h = [n for n in z.namelist() if n.endswith(('.h', '.hpp', '.cuh'))]
print(len(h), 'headers', sum(z.getinfo(n).file_size for n in h) / 1e6, 'MB')
print([n for n in h if '_cuda/' in n or '_cccl/' in n or '_jitify/' in n])
EOF

# 5) 过滤器单测（无需构建）
python - <<'EOF'
import sys; sys.path.insert(0, 'install')
from cupy_builder.cupy_setup_build import strip_cuda_headers
xs = ['cupy/_core/include/cupy/_cuda/cuda-11/cuda_fp16.h',
      'cupy/_core/include/cupy/_cccl/cub/cub/a.cuh',
      'cupy/_core/include/cupy/xsf/gamma.h',
      'cupyx/scipy/ndimage/cuda/pba_kernels_2d.h']
print(strip_cuda_headers(xs, include_cccl=False))  # 只掉 cuda_fp16
print(strip_cuda_headers(xs, include_cccl=True))   # 掉 3 个
EOF
```

---

## 7. 参考

- 打包权威文档：[Package.md](Package.md)、[GithubPackagingAndPypi.md](GithubPackagingAndPypi.md)
- CUDA 编译 + Ascend wheel 端到端验证：[../CudaBuild.md](../CudaBuild.md)
- 上游合并口径：[UpstreamTrackingStrategy.md](UpstreamTrackingStrategy.md)（本组改动用 `_ascend_build` / 环境变量门控，保持 diff 最小）
- 代码：`install/cupy_builder/cupy_setup_build.py`（过滤器）、`setup.py`（package_data + sdist cmdclass）、
  `MANIFEST.in`（prune 兜底）、`tools/fetch_cuda_fp16_headers.py`、
  `cupy/_core/_gpu/_compile_with_cache.pyx`（运行时查找顺序）

---

## 8. 命名与商标（`numpy_xpu` / `cupy`）

**版权与名称无关，商标才与名称有关。** 版权保护代码表达，不保护目录名/包名；
CuPy 根许可是 MIT（另含 Apache-2.0/BSD-3/BSL-1.0 的第三方部分），义务是
"保留版权与许可声明" —— 与目录是否叫 `cupy` 无关。

| 项 | 风险 | 现状 |
|---|---|---|
| 目录名 `cupy` | 无（版权不覆盖名称；改不改名义务相同） | 保留原目录名，避免改上千个 `.pyx/.pxd` 中的 `cimport cupy` 与扩展模块路径 |
| 分发名 | 中：不能以 "CuPy" 为产品名 | `numpy-ascend`（`ASCEND_DISTRIBUTION_NAME`），PyPI 与 wheel 名一致 |
| 导入名 | 中：`import cupy` 占坑易被误认为官方包 | 对外主名 `numpy_xpu`（`numpy_xpu/__init__.py` 经 `sys.modules` 别名到 `cupy`，同一模块对象）；`cupy` 保留为兼容层 |
| 元数据 | 高：上游维护者邮箱/姓名写成包作者属不实陈述 | 已改为本 fork 维护者；上游作者仅在 `NOTICE` 以版权行署名 |
| 声明 | 高：缺 NOTICE → Apache-2.0 §4 / MIT 义务不完整 | 根目录 `NOTICE`（衍生作品、修改声明、商标声明），`license-files` + `MANIFEST.in` 保证随包分发 |

商标合规的判定标准是**是否造成来源混淆**，而不是目录名。因此：
不要使用 CuPy 的 logo/品牌做产品名；README 顶部保留 "Unofficial fork / 非官方衍生版本"
声明；"CuPy-compatible" 属描述性使用（nominative use），可以继续用。

长期（2.0 目标）：发布物只提供 `numpy_xpu`，`cupy` 通过可选 extra 或
`.pth`/别名包反向提供，彻底消除 `import cupy` 占坑问题。

---

## 9. 面向用户的字符串：不得出现 CUDA 字样（P5）

**状态**：活跃（2026-10-29）。适用范围 `cupy/backends/ascend/**`。

### 9.1 为什么

1. **误导**：在 Ascend 后端上告诉用户 `cudaMallocAsync() is not supported`，用户
   手里既没有这个 API，也不知道该改什么。消息必须点出**他实际调用的 CuPy API 名**
   和**替代做法**，而不是沿用 shim 内部的 C 函数名。
2. **合规**：异常/警告/日志会进入用户终端、日志文件、issue 与技术支持记录。把
   CUDA 当作本产品的运行前提来陈述，属于对外能力/依赖描述失真（与 §8
   "不得造成来源混淆"同一条线）。

### 9.2 适用范围

**必须改**（会显示给用户）：

| 形式 | 例子 |
|---|---|
| C++ 抛异常 / 打印 | `throw std::runtime_error("...")`、`printf` / `fprintf` |
| Python 异常与告警 | `raise XxxError(...)`、`warnings.warn(...)`、`print(...)`、`logging.*` |
| 用户可见 docstring | `help()` / Sphinx 会渲染的模块、类、函数说明 |

**不必改**（不属于"字符串"或不进入用户视野）：

- 内部 shim 的 **C 标识符**：`cudaMalloc`、`cudaError_t`、`cudaStream_t` …（编译期适配层
  函数名，必须保留才能让 `cupy` 核心代码编过）；
- 代码注释 `//`、`/* */`、`#`（仅开发者可见，移植对照需要引用 CUDA API）；
- Cython 生成物 `cupy/backends/ascend/api/*.cpp`（不要手改）。

### 9.3 例外（允许出现，且必须保留）

| 例外 | 例子 | 原因 |
|---|---|---|
| 上游环境变量名 | `CUPY_CACHE_SAVE_CUDA_SOURCE`、`CUPY_DUMP_CUDA_SOURCE_ON_ERROR`、`CUDA_PATH` | 上游契约，改名即破坏兼容 |
| 兼容模块路径的交叉引用 | docstring 里的 ``cupy.cuda.compiler._compile_module_with_cache`` | 该模块在本仓库真实存在（`cupy/cuda/__init__.py` 的别名），是**路径**不是能力声明 |
| 公开异常类名 | `CuFFTError`、`CuSparseError` | 上游 API 的一部分（`except cupy.cuda.cufft.CuFFTError`），是类型名不是文案 |
| 移植对照注释 | `// CUDA: NVRTC in-process; Ascend: spawn bisheng` | 只出现在注释里 |
| 私有 helper 的 docstring | `acl_utils.pyx` 中 `_no_ascend_impl_msg` 的说明里出现 "their CUDA body" | `cdef`/私有函数，不进公开 `help()` 主路径；属移植对照说明 |

判据一句话：**"用户看到后会不会以为自己在用 CUDA / 需要装 CUDA"**。
会 → 违规；不会（类型名、路径、环境变量名、注释）→ 例外。

### 9.4 写法对照

| 不要写 | 改写为 |
|---|---|
| `"cudaMallocAsync() is not supported on ASCEND"` | `"mallocAsync() is not supported on Ascend: use the cupy memory pool"` |
| `"cudaMallocManaged() is not supported on ASCEND"` | `"mallocManaged() is not supported on Ascend: managed/unified memory has no ACL equivalent"` |
| `"cudaMemAdvise() is not supported on ASCEND"` | `"memAdvise() is not supported on Ascend: memory access advice has no ACL equivalent"` |

两条附加约定：

- **说 CuPy 的名字**（`mallocAsync` / `mallocManaged` / `memAdvise`），不照抄 shim 的
  `cuda*` 前缀；
- **产品名写 `Ascend`**；全大写 `ASCEND` 只保留在枚举/宏/环境变量里
  （现存 26 处 `on ASCEND910` 之类多为注释，改代码时顺手统一）。

### 9.5 审计（§4 A8）

```sh
# 扫描器：剥掉 C/C++ 注释后提取所有字符串字面量（多行安全），按
# MUST-FIX（raise/throw/printf/PyErr_/warn/print/logging 上下文）与
# REVIEW（docstring 等，人工对照 §9.3）分桶；verdict = MUST-FIX 数量。
cd /path/to/numpy-ascend && python - <<'EOF'
import re, pathlib
root = pathlib.Path('cupy/backends/ascend')
MSG = re.compile(
    r'\b(raise|throw|PyErr_\w+|printf|fprintf|snprintf'
    r'|warnings\.warn|print|logging\.\w+)\s*[\( ]')
def strip_comments(s):
    out, i, n, st = [], 0, len(s), None
    while i < n:
        c = s[i]
        if st is None:
            if s.startswith('//', i):
                j = s.find('\n', i); i = n if j < 0 else j; continue
            if s.startswith('/*', i):
                j = s.find('*/', i); i = n if j < 0 else j + 2; continue
            if c in '"\'':
                st = c; out.append(c); i += 1; continue
            out.append(c); i += 1
        else:
            if c == '\\' and i + 1 < n:
                out.append(s[i:i+2]); i += 2; continue
            out.append(c)
            if c == st: st = None
            i += 1
    return ''.join(out)
lit = re.compile(r'("""|\'\'\')(.*?)\1|"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\'', re.S)
must, review = [], []
for p in sorted(root.rglob('*')):
    if p.is_dir() or p.suffix not in ('.h', '.py', '.pyx', '.pxd', '.pyi'):
        continue
    s = p.read_text(errors='replace')
    s = s if p.suffix in ('.py', '.pyx') else strip_comments(s)
    for m in lit.finditer(s):
        t = m.group(2) or m.group(3) or m.group(4) or ''
        if not re.search(r'cuda', t, re.I):
            continue
        ln = s[:m.start()].count('\n') + 1
        head = '\n'.join(s.splitlines()[max(0, ln - 4):ln])
        rec = (str(p), ln, ' '.join(t.split())[:110])
        (review if (m.group(2) or not MSG.search(head)) else must).append(rec)
print('MUST-FIX:', len(must))
for r in must:
    print('  !', '%s:%d: %s' % r)
print('REVIEW:', len(review))
for r in review:
    print('  ?', '%s:%d: %s' % r)
print('verdict:', len(must))
EOF
```

快速粗筛（会把注释和 C 标识符也算进来，只用于定位，不用于判定）：

```sh
grep -rniE '(raise|throw|printf|warn|print\()[^\n]*cuda' \
    --include='*.h' --include='*.py' --include='*.pyx' cupy/backends/ascend/
```

**2026-10-29 首轮结果**：

- `MUST-FIX` 修复前 3 处，全部在 `cupy/backends/ascend/cupy_ascend_runtime.h`
  （`cudaMallocAsync` / `cudaMallocManaged` / `cudaMemAdvise` 的
  `throw std::runtime_error`），已按 §9.4 改写；重跑 `MUST-FIX: 0` / `verdict: 0`。
- `REVIEW` 12 处，逐条对照后**全部落在 §9.3 例外**：
  `bisheng.py` 6（4 处 ``cupy.cuda.*`` 路径引用 + 2 处环境变量名）、
  `acl_sparse.pyx` 2 与 `aclfft.pyx` 2（模块/函数 docstring 里的
  ``cupy.cuda.cusparse`` / ``cupy.cuda.cufft`` 路径引用）、
  `acl_utils.pyx` 2（私有 helper docstring 的移植对照说明）。
- 不计入：`CuFFTError` / `CuSparseError` 类名（类型名，非文案）、
  shim 的 `cudaMalloc` 等 C 标识符、`api/*.cpp` 生成物。

### 9.6 后续（可选）

- 把 §9.5 扫描器接进 CI（`pre-commit` 或 `tools/` 单文件脚本），失败即 `exit 1`；
  当前用文档内嵌脚本，避免多一个需要维护的入口。
- 同理外扩到 `cupy/_core/_ascend/**`、`cupy/xpu/**`（同一类文案风险，但不在本次 P5 范围）。
