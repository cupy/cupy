# dsfloat64 构建与运行指南

本文说明如何在两种模式下使用 dsfloat64：

1. **非安装 / embed 开发模式**：不安装 `custom_opp_*.run`，直接用
   `multiprecision_ascend/dsfloat64_ops/dist/` 中的头文件与 `.so` 构建、
   导入、注册和 CPU golden 验证。
2. **OPP 安装模式**：把自定义算子包安装到 CANN 的 vendor 目录，在真机上
   执行 `aclnnDsfloat64*` 算子。

同时说明 CPU `float64` 与设备侧 dsfloat64 之间正确的转换边界。

---

## 0. 关键事实

- `dsfloat64` 在 CuPy 中是结构化 dtype：`(hi, lo)` 两个 little-endian
  `float32`，`itemsize == 8`，带 `metadata={'dsdtype': 'dsfloat64', 'lanes': 2}`。
  定义见 `cupy/_core/_dtype.pyx`。
- CANN 没有自定义 dtype。算子层看到的是 `ACL_FLOAT`、`ACL_FORMAT_ND`
  张量，末尾多一维 lane（长度 2），即 AoS 交错的 `(hi, lo)`。转换见
  `cupy_dsfloat_array_to_acl_tensor()` in
  `cupy/backends/ascend/api/acl_utils.pyx`。
- `libdsfloat64_ops.so` **不参与构建期链接**。它在运行时由 `dlopen/dlsym`
  加载；符号表驱动的注册代码在
  `cupy/backends/ascend/acl_dsfloat64_ops.h`，注册发生在
  `py_load_dsfloat64_ops()` 成功后。
- 真机执行算子需要两样东西：
  1. `libdsfloat64_ops.so`：提供 `aclnnDsfloat64*` API 符号；
  2. OPP vendor 包：提供 tiling / proto / AI Core kernel 二进制。
  
  **只把 `.so` 放到搜索路径并不能替代 OPP 包**。非安装模式适合编译、
  导入、registry 检查和 CPU golden；真机算子数值验证请走 OPP 安装模式。

---

## 1. CPU 与设备之间的转换契约

### 1.1 不要再写一个 Python `f64_to_dsfloat64(a)`

本仓库已自带 C++ 实现：后端无关的
`cupy/_core/include/cupy/dsfloat_types.h`，其中 `dsfloat64_t` 是类似
`std::complex<>` 的 `(hi, lo)` 值类型。代码复制自
`multiprecision_ascend/dsfloat64_ops/op_kernel/ds_common.h` 的
`DsFromDouble` / `DsToDouble`，语义与 `csrc/ds_ref.hpp::ref_from_double`
一致，但不再依赖 `multiprecision_ascend` 源码树或 `libtwofloat`。

语义：

- `double -> (hi, lo)`：`hi = fl32(x)`，`lo = fl32(x - hi)`，再做
  FastTwoSum 归一化，保证 `|lo| <= 0.5 * ulp(hi)`；
- 非有限值：`hi` 携带 IEEE 特殊值，`lo = 0`；
- `(hi, lo) -> double`：有限时返回 `(double)hi + (double)lo`，非有限时返回
  `(double)hi`。

Cython 侧入口是 `cupy/_core/_dtype.pyx` 的
`double_array_to_dsfloat64()` / `dsfloat64_array_to_double()`。

### 1.2 正确的数据流

```text
CPU float64
   |  double_array_to_dsfloat64()  <-- H2D 之前（显式 dtype=dsfloat64）
   v
dsfloat64 结构化数组 (hi, lo)
   |  H2D memcpy
   v
NPU ACL_FLOAT AoS tensor (..., 2)

NPU 输出 ACL_FLOAT AoS tensor
   |  D2H memcpy
   v
dsfloat64 结构化数组 (hi, lo)
   |  dsfloat64_array_to_double()  <-- D2H 之后（asnumpy/get）
   v
CPU float64
```

`cupy.asarray(host_double, dtype=cupy.dsfloat64)` 会自动执行入口转换；
`cupy.asnumpy(device_dsfloat)` 自动执行出口转换。若 host 数组本身已经是
`cupy.dsfloat64` 结构化 dtype，则按“显式 bits”原样 H2D，不重复转换。

### 1.3 NPU 上的 Cast

NPU 上 int / float32 与 dsfloat64 之间的转换走原生 `aclnnCast`
（`ascend_cast`，见 `cupy/backends/ascend/api/acl_utils.pyx`）。
FP64 算术在 AI Core 上不可用，所以 `float64 <-> dsfloat64` 的入口/出口
转换保持在 host 侧，由 `cupy/_core/include/cupy/dsfloat_types.h` 负责。

dsfloat64 的 `sum/max/min` 归约走独立 `REDUCTION_OP` 通道；加载 `.so` 后会解析
`aclnnDsfloat64*` reduction 符号并通过
`py_dsfloat64_reduction_op()` 注册。当前 vendored `.so` 尚未导出这些符号，
候选名可由 `py_list_dsfloat_reduction_candidates()` 查看。

---

## 2. 构建 numpy-ascend

两种方式均可：

```sh
cd /home/qingfeng/numpy-ascend
export CUPY_INSTALL_USE_ASCEND=1
python setup.py develop --inplace
# 或迭代单个模块：
python setup.py build_ext --inplace
```

构建器会检测
`multiprecision_ascend/dsfloat64_ops/dist/*/include/aclnn_dsfloat64_cos.h`，
自动定义 `CUPY_BUILD_DSFLOAT64_OPS=1`。也可强制指定：

```sh
export CUPY_BUILD_DSFLOAT64_OPS=1   # 完整 op 表
export CUPY_BUILD_DSFLOAT64_OPS=0   # 空表；缺少 dist 树时也能编译
```

注意：只改头文件不会触发 Cython 重编。若改过
`cupy/backends/ascend/acl_dsfloat64_ops.h`，删除对应 `.so` 后重建：

```sh
rm -f cupy/backends/ascend/api/acl_utils*.so \
      build/lib.linux-*/cupy/backends/ascend/api/acl_utils*.so
python setup.py build_ext --inplace
```

---

## 3. 构建自定义算子包

前置条件：

```sh
source "$ASCEND_HOME_PATH/set_env.sh"
echo "$ASCEND_HOME_PATH"   # 必须非空
```

构建脚本：

```sh
cd multiprecision_ascend/dsfloat64_ops
bash build.sh --soc=ascend910b -j8
```

支持的 `--soc`：`ascend910b`、`ascend910_93`、`ascend950`。
可选参数包括 `--make_clean`、`-u/--ut`、`-s/--st`、`-e/--example`、
`--eager-inf`。详见 `multiprecision_ascend/dsfloat64_ops/build.sh`。

输出位于 `dist/ascend910b/`：

```text
dist/ascend910b/
├── include/aclnn_dsfloat64_*.h
├── lib/
│   ├── libdsfloat64_ops.so          # aclnn API，CuPy 运行时 dlopen 这个
│   ├── libdsfloat64_ops_proto.so
│   └── libdsfloat64_ops_tiling.so
└── custom_opp_ubuntu_x86_64.run     # aarch64 上为 ..._aarch64.run
```

---

## 4. 模式 A：非安装 / embed 开发模式

适用场景：本地/CI 编译、`import cupy`、registry 自检、CPU golden
对照。**不执行 OPP `.run` 安装**。

### 4.1 构建与加载

```sh
cd /home/qingfeng/numpy-ascend
export CUPY_INSTALL_USE_ASCEND=1
export CUPY_BUILD_DSFLOAT64_OPS=1    # 若 dist 树存在可省略
python setup.py build_ext --inplace

export CUPY_ASCEND_DSFLOAT64_OPS=1
export CUPY_ASCEND_DSFLOAT64_OPS_DIR="$PWD/multiprecision_ascend/dsfloat64_ops/dist/ascend910b/lib"
```

也可以直接指定单个文件：

```sh
export CUPY_ASCEND_DSFLOAT64_OPS_SO="$PWD/multiprecision_ascend/dsfloat64_ops/dist/ascend910b/lib/libdsfloat64_ops.so"
```

搜索顺序（`cupy/backends/ascend/__init__.py:207-234`）：

1. `CUPY_ASCEND_DSFLOAT64_OPS_SO`（精确路径）
2. `CUPY_ASCEND_DSFLOAT64_OPS_DIR/libdsfloat64_ops.so`
3. `cupy/backends/ascend/lib/libdsfloat64_ops.so`
4. `$ASCEND_HOME_PATH/opp/vendors/dsfloat64_mul_custom/op_api/lib/libdsfloat64_ops.so`
5. `multiprecision_ascend/dsfloat64_ops/dist/*/lib/libdsfloat64_ops.so`

把 `.so` 复制到 `cupy/backends/ascend/lib/` 也是一种非安装方式，便于随
构建产物分发。

### 4.2 自检

```sh
python - <<'PY'
import cupy
from cupy.backends.ascend.api import acl_utils
print('available =', acl_utils.py_dsfloat_ops_available())
ops = [n for n, _ in acl_utils.py_list_acl_ufuncs()
       if n.endswith('_dsfloat64')]
print('dsfloat ops =', len(ops))
print('routes =', len(acl_utils.py_list_dsfloat_routes()))
PY
```

期望：`available = True`，`dsfloat ops = 73`，`routes = 67`。

### 4.3 CPU golden 测试

不依赖 NPU：

```sh
cmake -S multiprecision_ascend/csrc \
      -B multiprecision_ascend/csrc/build \
      -DTWOFLOAT_INCLUDE="$HOME/repos/twofloat/include"
cmake --build multiprecision_ascend/csrc/build --target all
multiprecision_ascend/csrc/build/golden_generator --n 128
multiprecision_ascend/csrc/build/test_nonfinite
```

`test_nonfinite` 的 A/B 模式可再配置一次 `-DDS_NONFINITE=ON`。

---

## 5. 模式 B：OPP run 安装模式（真机推荐）

### 5.1 安装 OPP 包

```sh
source "$ASCEND_HOME_PATH/set_env.sh"
cd multiprecision_ascend/dsfloat64_ops
bash build.sh --soc=ascend910b -j8

# x86_64
./dist/ascend910b/custom_opp_ubuntu_x86_64.run
# aarch64
# ./dist/ascend910b/custom_opp_ubuntu_aarch64.run
```

`build.sh -s` 会自动执行 `.run` 并运行 ST：

```sh
bash build.sh --soc=ascend910b -s
```

安装后关键路径：

```text
$ASCEND_HOME_PATH/opp/vendors/dsfloat64_mul_custom/
├── op_api/include/aclnn_dsfloat64_*.h
├── op_api/lib/libdsfloat64_ops.so
├── op_proto/lib/
└── op_impl/ai_core/tbe/
    ├── config/
    ├── kernel/
    └── op_tiling/
```

### 5.2 运行时设置

```sh
source "$ASCEND_HOME_PATH/set_env.sh"

export CUPY_INSTALL_USE_ASCEND=1
export CUPY_ASCEND_DSFLOAT64_OPS=1

# 通常可省略：加载器会自动查 OPP vendor 目录。
# 若需要显式指定：
export CUPY_ASCEND_DSFLOAT64_OPS_SO="$ASCEND_HOME_PATH/opp/vendors/dsfloat64_mul_custom/op_api/lib/libdsfloat64_ops.so"

# 如果 CANN 依赖库不在默认路径：
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/runtime/lib64:$LD_LIBRARY_PATH"
```

若 `import cupy` 报
`libop_common.so: undefined symbol: ...GetViewErrorCodeStr`，按项目环境
约定预载匹配的 `liboptiling.so`；例如 legacy CANN 8.5.1：

```sh
export LD_PRELOAD="$HOME/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/liboptiling.so"
```

`py_load_dsfloat64_ops()` 会先以 `RTLD_GLOBAL` 预载
`$ASCEND_HOME_PATH/lib64/libopapi.so`，解决自定义库对 `l0op::Contiguous`
等符号的隐式依赖。

### 5.3 真机数值验证

```sh
python - <<'PY'
import numpy as np
import cupy as cp

host = np.linspace(-1, 1, 1024, dtype=np.float64)

# H2D 前由 C++ 转换拆成 (hi, lo)，D2H 后由 C++ 转换还原为 float64。
x = cp.asarray(host, dtype=cp.dsfloat64)
y = cp.cos(x)

yh = cp.asnumpy(y)                     # native float64
golden = np.cos(host)
print('max_abs_err =', np.max(np.abs(yh - golden)))
PY
```

覆盖矩阵建议：

- `out=` 显式输出；
- 非连续输入 / 切片视图；
- NaN / Inf / subnormal-lo；
- 不同 shape（0-d、1-d、2-d）；
- `cupy.cos`、`cupy.sin`、`cupy.add` 等至少各一个用例。

测试日志按项目约定写入：

```sh
tests/logs/<test-date>-logs/<pytest_name>.log
```

---

## 6. 测试矩阵

| 层级 | 命令 | 说明 |
|---|---|---|
| L1 编译 | `CUPY_INSTALL_USE_ASCEND=1 python setup.py build_ext --inplace` | Cython/C++ 编译、链接 |
| L1 空表 | `CUPY_BUILD_DSFLOAT64_OPS=0 python setup.py build_ext --inplace` | 无 dist 树也能编译 |
| L3 dtype/registry | `python -m pytest tests/ascend/test_dsfloat64_dtype.py -q` | 无 NPU 可跑 |
| CPU golden | `multiprecision_ascend/csrc/build/golden_generator --n 128` | 复用 `ref_from_double` |
| OPP UT | `bash build.sh --soc=ascend910b -u` | host UT |
| OPP ST (mock) | `cd .../tests/st && bash ./run.sh --mock` | CPU golden |
| OPP ST (real) | `bash build.sh --soc=ascend910b -s` | 真机 NPU |
| OPP example | `bash build.sh --soc=ascend910b -e` | aclnn 两段式调用示例 |
| npusim | `sim/run_sim.sh <build> <golden> 8192 "add sub mul div"` | 研发仿真 |

---

## 7. 环境变量速查

| 变量 | 阶段 | 作用 |
|---|---|---|
| `CUPY_INSTALL_USE_ASCEND=1` | 构建 | 选择 Ascend 后端 |
| `CUPY_BUILD_DSFLOAT64_OPS=0/1` | 构建 | 强制空表 / 完整表；默认自动检测 dist 头文件 |
| `CUPY_ASCEND_DSFLOAT64_OPS=1` | 运行 | 总开关；不设置则完全不加载、不注册 |
| `CUPY_ASCEND_DSFLOAT64_OPS_SO=<file>` | 运行 | 精确指定 `libdsfloat64_ops.so`；路径错误不会回退 |
| `CUPY_ASCEND_DSFLOAT64_OPS_DIR=<dir>` | 运行 | 从目录查找 `libdsfloat64_ops.so` |
| `ASCEND_HOME_PATH` | 构建/运行 | CANN 根目录；用于 `set_env.sh`、`libopapi.so`、OPP vendor 路径 |
| `LD_LIBRARY_PATH` | 运行 | CANN / vendor 依赖库搜索路径 |
| `LD_PRELOAD` | 运行（按需） | 旧 CANN 上规避 `libop_common.so` 未定义符号 |

---

## 8. 常见问题

- **`dsfloat ops = 0`**：检查是否设置了 `CUPY_ASCEND_DSFLOAT64_OPS=1`，
  以及构建时 `CUPY_BUILD_DSFLOAT64_OPS` 是否为 `1`。
- **`dlopen failed: undefined symbol: l0op::Contiguous`**：
  `ASCEND_HOME_PATH` 未设置或指向错误 CANN；确认
  `$ASCEND_HOME_PATH/lib64/libopapi.so` 存在。
- **`library not found`**：用 `CUPY_ASCEND_DSFLOAT64_OPS_SO` 指定绝对
  路径；注意它优先级最高，填错会直接禁用加载。
- **注册成功但算子执行失败**：通常是只放了 `.so` 而没有安装 OPP 包，
  tiling/kernel 不可用；按模式 B 安装 `.run`。
- **`.astype('dsfloat64')` 报错或结果不对**：NumPy 结构化 `astype` /
  `.view()` 不会做数值转换；使用
  `cupy.asarray(host_double_array, dtype=cupy.dsfloat64)` 走 host C++ bridge。
