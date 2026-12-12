#ifndef CUPY_ASCEND_DSFLOAT64_OPS_HEADER
#define CUPY_ASCEND_DSFLOAT64_OPS_HEADER

// Runtime-loaded registry for the optional dsfloat64 custom aclnn ops.
//
// The library is never linked at build time: source trees without
// multiprecision_ascend/dsfloat64_ops/dist still compile.  When
// CUPY_BUILD_DSFLOAT64_OPS is set, an X-macro list generates one trampoline
// per op with the same signature as the native FuncPtrUnion slots.  The
// symbols themselves are resolved with dlsym after dlopen.  Registration is
// performed from Python only after a successful load, so a platform without
// the .so has no dsfloat64 operators in the registry at all.

#include <dlfcn.h>
#include <unistd.h>

#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>

#include "acl/acl.h"
#include "aclnn/opdev/common_types.h"
#include "acl_op_template.h"

// CamelCase aclnn suffix, CuPy ufunc suffix, whether to install a dtype route.
// Sort (multi-output) is intentionally absent.  Around/Round/NanToNum take
// extra host parameters in CuPy and are not routed by the generic ufunc path;
// Divide/Mul/Mod are aliases whose route is owned by their canonical sibling.
#if CUPY_BUILD_DSFLOAT64_OPS
#define CUPY_DSFLOAT64_UNARY_OPS(X) \
    X(Absolute,   absolute,   1) \
    X(Acos,       arccos,     1) \
    X(Acosh,      arccosh,    1) \
    X(Around,     around,     0) \
    X(Asin,       arcsin,     1) \
    X(Asinh,      arcsinh,    1) \
    X(Atan,       arctan,     1) \
    X(Atanh,      arctanh,    1) \
    X(Cbrt,       cbrt,       1) \
    X(Ceil,       ceil,       1) \
    X(Cos,        cos,        1) \
    X(Cosh,       cosh,       1) \
    X(Exp,        exp,        1) \
    X(Exp2,       exp2,       1) \
    X(Expm1,      expm1,      1) \
    X(Fabs,       fabs,       1) \
    X(Fix,        fix,        1) \
    X(Floor,      floor,      1) \
    X(I0,         i0,         1) \
    X(Log,        log,        1) \
    X(Log10,      log10,      1) \
    X(Log1p,      log1p,      1) \
    X(Log2,       log2,       1) \
    X(NanToNum,   nan_to_num, 0) \
    X(Negative,   negative,   1) \
    X(Positive,   positive,   1) \
    X(Reciprocal, reciprocal, 1) \
    X(Rint,       rint,       1) \
    X(Round,      round,      0) \
    X(Sign,       sign,       1) \
    X(Sin,        sin,        1) \
    X(Sinc,       sinc,       1) \
    X(Sinh,       sinh,       1) \
    X(Sqrt,       sqrt,       1) \
    X(Square,     square,     1) \
    X(Tan,        tan,        1) \
    X(Tanh,       tanh,       1) \
    X(Trunc,      trunc,      1)

#define CUPY_DSFLOAT64_BINARY_OPS(X) \
    X(Add,          add,           1) \
    X(Atan2,        arctan2,       1) \
    X(Copysign,     copysign,      1) \
    X(Divide,       divide,        0) \
    X(FloatPower,   float_power,   1) \
    X(FloorDivide,  floor_divide,  1) \
    X(Fmax,         fmax,          1) \
    X(Fmin,         fmin,          1) \
    X(Fmod,         fmod,          1) \
    X(Hypot,        hypot,         1) \
    X(Logaddexp,    logaddexp,     1) \
    X(Logaddexp2,   logaddexp2,    1) \
    X(Maximum,      maximum,       1) \
    X(Minimum,      minimum,       1) \
    X(Mod,          mod,           0) \
    X(Mul,          mul,           0) \
    X(Multiply,     multiply,      1) \
    X(Power,        power,         1) \
    X(Remainder,    remainder,     1) \
    X(Subtract,     subtract,      1) \
    X(TrueDivide,   true_divide,   1)

// Bool-output ufuncs are kept in dedicated lists: their kernels write one
// uint8 per logical element into the ACL_FLOAT AoS output buffer, so the
// dispatch layer must allocate a dsfloat64 scratch output and convert those
// bytes into a real bool array.  The bool_out flag on the entry marks them.
#define CUPY_DSFLOAT64_BOOL_UNARY_OPS(X) \
    X(Isfinite,    isfinite,    1) \
    X(Isinf,       isinf,       1) \
    X(Isnan,       isnan,       1) \
    X(LogicalNot,  logical_not, 1) \
    X(Signbit,     signbit,     1)

#define CUPY_DSFLOAT64_BOOL_BINARY_OPS(X) \
    X(Equal,        equal,         1) \
    X(Greater,      greater,       1) \
    X(GreaterEqual, greater_equal, 1) \
    X(Less,         less,          1) \
    X(LessEqual,    less_equal,    1) \
    X(LogicalAnd,   logical_and,   1) \
    X(LogicalOr,    logical_or,    1) \
    X(LogicalXor,   logical_xor,   1) \
    X(NotEqual,     not_equal,     1)

// Reduction ops use the native ReductionOpFunc signature
// (self, dim, keepdim, out, kwargs, stream).  Multiple aclnn spellings are
// listed as aliases: only symbols actually exported by the loaded .so are
// registered, and all aliases install the same CuPy dtype route.
#define CUPY_DSFLOAT64_REDUCTION_OPS(X) \
    X(ReduceSum, sum, 1) \
    X(ReduceMax, max, 1) \
    X(ReduceMin, min, 1) \
    X(Sum,       sum, 1) \
    X(Max,       max, 1) \
    X(Min,       min, 1) \
    X(Amax,      max, 1) \
    X(Amin,      min, 1)
#endif  // CUPY_BUILD_DSFLOAT64_OPS

using Dsfloat64UnaryWsFunc = aclnnStatus (*)(
    const aclTensor* a, const aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);
using Dsfloat64BinaryWsFunc = aclnnStatus (*)(
    const aclTensor* a, const aclTensor* b, const aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);
using Dsfloat64ReductionWsFunc = aclnnStatus (*)(
    const aclTensor* self, const aclIntArray* dim, bool keepdim,
    const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);

inline aclError dsfloat64_load_ops(const char* so_path);

struct Dsfloat64UnaryEntry {
    const char* cupy_name;   // "ascend_cos_dsfloat64"
    const char* base_name;   // "ascend_cos"
    const char* aclnn_name;  // "aclnnDsfloat64Cos"
    int route;               // install dtype route from base_name
    int bool_out;            // 1: kernel writes uint8 mask into AoS scratch
    aclError (*func)(const aclTensor*, aclTensor*, aclrtStream);
};

struct Dsfloat64BinaryEntry {
    const char* cupy_name;
    const char* base_name;
    const char* aclnn_name;
    int route;
    int bool_out;            // 1: kernel writes uint8 mask into AoS scratch
    aclError (*func)(const aclTensor*, const aclTensor*, aclTensor*, aclrtStream);
};

struct Dsfloat64ReductionEntry {
    const char* cupy_name;
    const char* base_name;
    const char* aclnn_name;
    int route;
    aclError (*func)(const aclTensor*, const aclIntArray*, bool, aclTensor*,
                     const KwargsType&, aclrtStream);
};

namespace dsfloat64_detail {

struct UnaryFns {
    Dsfloat64UnaryWsFunc ws = nullptr;
    AclnnKernelFunc run = nullptr;
};

struct BinaryFns {
    Dsfloat64BinaryWsFunc ws = nullptr;
    AclnnKernelFunc run = nullptr;
};

inline std::mutex& mutex() {
    static std::mutex m;
    return m;
}

inline void*& library_handle() {
    static void* handle = nullptr;
    return handle;
}

inline std::unordered_map<std::string, UnaryFns>& unary_symbols() {
    static std::unordered_map<std::string, UnaryFns> symbols;
    return symbols;
}

inline std::unordered_map<std::string, BinaryFns>& binary_symbols() {
    static std::unordered_map<std::string, BinaryFns> symbols;
    return symbols;
}

struct ReductionFns {
    Dsfloat64ReductionWsFunc ws = nullptr;
    AclnnKernelFunc run = nullptr;
};

inline std::unordered_map<std::string, ReductionFns>& reduction_symbols() {
    static std::unordered_map<std::string, ReductionFns> symbols;
    return symbols;
}

inline std::string default_so_path() {
    const char* env_path = std::getenv("CUPY_ASCEND_DSFLOAT64_OPS_SO");
    if (env_path != nullptr && *env_path != '\0') {
        return env_path;
    }
    const char* env_dir = std::getenv("CUPY_ASCEND_DSFLOAT64_OPS_DIR");
    if (env_dir != nullptr && *env_dir != '\0') {
        return std::string(env_dir) + "/libdsfloat64_ops.so";
    }
    const char* ascend_home = std::getenv("ASCEND_HOME_PATH");
    if (ascend_home != nullptr && *ascend_home != '\0') {
        return std::string(ascend_home) +
            "/opp/vendors/dsfloat64_mul_custom/op_api/lib/libdsfloat64_ops.so";
    }
    return std::string();
}

// libdsfloat64_ops.so references l0op::* from libopapi.so but does not declare
// it as DT_NEEDED.  The Python entry point performs the authoritative global
// preload; this C++ fallback is for direct C/C++ callers.
inline void preload_runtime_deps() {
    const char* ascend_home = std::getenv("ASCEND_HOME_PATH");
    if (ascend_home != nullptr && *ascend_home != '\0') {
        std::string path = std::string(ascend_home) + "/lib64/libopapi.so";
        if (dlopen(path.c_str(), RTLD_LAZY | RTLD_GLOBAL) != nullptr) {
            return;
        }
    }
    dlopen("libopapi.so", RTLD_LAZY | RTLD_GLOBAL);
}

inline bool validate_aos_tensors(const aclTensor* self, const aclTensor* out) {
    if (self == nullptr || out == nullptr) {
        return false;
    }
    aclDataType self_dtype = ACL_DT_UNDEFINED;
    aclDataType out_dtype = ACL_DT_UNDEFINED;
    return aclGetDataType(self, &self_dtype) == ACL_SUCCESS &&
           aclGetDataType(out, &out_dtype) == ACL_SUCCESS &&
           self_dtype == ACL_FLOAT && out_dtype == ACL_FLOAT;
}

inline aclError run_unary(
    const char* name, const aclTensor* self, aclTensor* out, aclrtStream stream) {
    aclError ret = dsfloat64_load_ops(nullptr);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    if (!validate_aos_tensors(self, out)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto it = unary_symbols().find(name);
    if (it == unary_symbols().end()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return aclUnaryOpRun(self, out, it->second.ws, it->second.run, stream, false);
}

inline aclError run_binary(
    const char* name, const aclTensor* self, const aclTensor* other,
    aclTensor* out, aclrtStream stream) {
    aclError ret = dsfloat64_load_ops(nullptr);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    if (!validate_aos_tensors(self, out) || !validate_aos_tensors(other, out)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto it = binary_symbols().find(name);
    if (it == binary_symbols().end()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return aclBinaryOpRun(
        self, other, out, it->second.ws, it->second.run, stream, false);
}

inline aclError run_reduction(
    const char* name, const aclTensor* self, const aclIntArray* dim,
    bool keepdim, aclTensor* out, const KwargsType& kwargs, aclrtStream stream) {
    (void)kwargs;
    aclError ret = dsfloat64_load_ops(nullptr);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    if (!validate_aos_tensors(self, out)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto it = reduction_symbols().find(name);
    if (it == reduction_symbols().end()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return aclReductionOpRun(
        self, out, it->second.ws, it->second.run, stream, dim, keepdim);
}

#if CUPY_BUILD_DSFLOAT64_OPS
#define DEFINE_UNARY_TRAMPOLINE(Camel, snake, route) \
static aclError trampoline_##Camel( \
        const aclTensor* self, aclTensor* out, aclrtStream stream) { \
    return run_unary("aclnnDsfloat64" #Camel, self, out, stream); \
}
CUPY_DSFLOAT64_UNARY_OPS(DEFINE_UNARY_TRAMPOLINE)
#undef DEFINE_UNARY_TRAMPOLINE

#define DEFINE_BINARY_TRAMPOLINE(Camel, snake, route) \
static aclError trampoline_##Camel( \
        const aclTensor* self, const aclTensor* other, \
        aclTensor* out, aclrtStream stream) { \
    return run_binary("aclnnDsfloat64" #Camel, self, other, out, stream); \
}
CUPY_DSFLOAT64_BINARY_OPS(DEFINE_BINARY_TRAMPOLINE)
#undef DEFINE_BINARY_TRAMPOLINE

#define DEFINE_BOOL_UNARY_TRAMPOLINE(Camel, snake, route) \
static aclError trampoline_bool_##Camel( \
        const aclTensor* self, aclTensor* out, aclrtStream stream) { \
    return run_unary("aclnnDsfloat64" #Camel, self, out, stream); \
}
CUPY_DSFLOAT64_BOOL_UNARY_OPS(DEFINE_BOOL_UNARY_TRAMPOLINE)
#undef DEFINE_BOOL_UNARY_TRAMPOLINE

#define DEFINE_BOOL_BINARY_TRAMPOLINE(Camel, snake, route) \
static aclError trampoline_bool_##Camel( \
        const aclTensor* self, const aclTensor* other, \
        aclTensor* out, aclrtStream stream) { \
    return run_binary("aclnnDsfloat64" #Camel, self, other, out, stream); \
}
CUPY_DSFLOAT64_BOOL_BINARY_OPS(DEFINE_BOOL_BINARY_TRAMPOLINE)
#undef DEFINE_BOOL_BINARY_TRAMPOLINE

#define DEFINE_REDUCTION_TRAMPOLINE(Camel, snake, route) \
static aclError trampoline_reduce_##Camel( \
        const aclTensor* self, const aclIntArray* dim, bool keepdim, \
        aclTensor* out, const KwargsType& kwargs, aclrtStream stream) { \
    return run_reduction("aclnnDsfloat64" #Camel, self, dim, keepdim, \
                         out, kwargs, stream); \
}
CUPY_DSFLOAT64_REDUCTION_OPS(DEFINE_REDUCTION_TRAMPOLINE)
#undef DEFINE_REDUCTION_TRAMPOLINE
#endif  // CUPY_BUILD_DSFLOAT64_OPS

}  // namespace dsfloat64_detail

#if CUPY_BUILD_DSFLOAT64_OPS
#define INIT_UNARY_ENTRY(Camel, snake, route) \
    {"ascend_" #snake "_dsfloat64", "ascend_" #snake, \
     "aclnnDsfloat64" #Camel, route, 0, \
     &dsfloat64_detail::trampoline_##Camel},
static const Dsfloat64UnaryEntry g_dsfloat64_unary_entries[] = {
    CUPY_DSFLOAT64_UNARY_OPS(INIT_UNARY_ENTRY)
};

#define INIT_BINARY_ENTRY(Camel, snake, route) \
    {"ascend_" #snake "_dsfloat64", "ascend_" #snake, \
     "aclnnDsfloat64" #Camel, route, 0, \
     &dsfloat64_detail::trampoline_##Camel},
static const Dsfloat64BinaryEntry g_dsfloat64_binary_entries[] = {
    CUPY_DSFLOAT64_BINARY_OPS(INIT_BINARY_ENTRY)
};

#define INIT_BOOL_UNARY_ENTRY(Camel, snake, route) \
    {"ascend_" #snake "_dsfloat64", "ascend_" #snake, \
     "aclnnDsfloat64" #Camel, route, 1, \
     &dsfloat64_detail::trampoline_bool_##Camel},
static const Dsfloat64UnaryEntry g_dsfloat64_bool_unary_entries[] = {
    CUPY_DSFLOAT64_BOOL_UNARY_OPS(INIT_BOOL_UNARY_ENTRY)
};

#define INIT_BOOL_BINARY_ENTRY(Camel, snake, route) \
    {"ascend_" #snake "_dsfloat64", "ascend_" #snake, \
     "aclnnDsfloat64" #Camel, route, 1, \
     &dsfloat64_detail::trampoline_bool_##Camel},
static const Dsfloat64BinaryEntry g_dsfloat64_bool_binary_entries[] = {
    CUPY_DSFLOAT64_BOOL_BINARY_OPS(INIT_BOOL_BINARY_ENTRY)
};

#define INIT_REDUCTION_ENTRY(Camel, snake, route) \
    {"ascend_" #snake "_dsfloat64", "ascend_" #snake, \
     "aclnnDsfloat64" #Camel, route, \
     &dsfloat64_detail::trampoline_reduce_##Camel},
static const Dsfloat64ReductionEntry g_dsfloat64_reduction_entries[] = {
    CUPY_DSFLOAT64_REDUCTION_OPS(INIT_REDUCTION_ENTRY)
};
#else
static const Dsfloat64UnaryEntry* g_dsfloat64_unary_entries = nullptr;
static const Dsfloat64BinaryEntry* g_dsfloat64_binary_entries = nullptr;
static const Dsfloat64UnaryEntry* g_dsfloat64_bool_unary_entries = nullptr;
static const Dsfloat64BinaryEntry* g_dsfloat64_bool_binary_entries = nullptr;
static const Dsfloat64ReductionEntry* g_dsfloat64_reduction_entries = nullptr;
#endif  // CUPY_BUILD_DSFLOAT64_OPS

inline size_t dsfloat64_unary_count() {
#if CUPY_BUILD_DSFLOAT64_OPS
    return sizeof(g_dsfloat64_unary_entries) /
           sizeof(g_dsfloat64_unary_entries[0]);
#else
    return 0;
#endif
}

inline const Dsfloat64UnaryEntry* dsfloat64_unary_at(size_t index) {
    return g_dsfloat64_unary_entries + index;
}

inline size_t dsfloat64_binary_count() {
#if CUPY_BUILD_DSFLOAT64_OPS
    return sizeof(g_dsfloat64_binary_entries) /
           sizeof(g_dsfloat64_binary_entries[0]);
#else
    return 0;
#endif
}

inline const Dsfloat64BinaryEntry* dsfloat64_binary_at(size_t index) {
    return g_dsfloat64_binary_entries + index;
}

inline int dsfloat64_unary_available(size_t index) {
#if CUPY_BUILD_DSFLOAT64_OPS
    return dsfloat64_detail::unary_symbols().count(
        g_dsfloat64_unary_entries[index].aclnn_name) != 0;
#else
    return 0;
#endif
}

inline int dsfloat64_binary_available(size_t index) {
#if CUPY_BUILD_DSFLOAT64_OPS
    return dsfloat64_detail::binary_symbols().count(
        g_dsfloat64_binary_entries[index].aclnn_name) != 0;
#else
    return 0;
#endif
}

inline size_t dsfloat64_bool_unary_count() {
#if CUPY_BUILD_DSFLOAT64_OPS
    return sizeof(g_dsfloat64_bool_unary_entries) /
           sizeof(g_dsfloat64_bool_unary_entries[0]);
#else
    return 0;
#endif
}

inline const Dsfloat64UnaryEntry* dsfloat64_bool_unary_at(size_t index) {
    return g_dsfloat64_bool_unary_entries + index;
}

inline int dsfloat64_bool_unary_available(size_t index) {
#if CUPY_BUILD_DSFLOAT64_OPS
    return dsfloat64_detail::unary_symbols().count(
        g_dsfloat64_bool_unary_entries[index].aclnn_name) != 0;
#else
    return 0;
#endif
}

inline size_t dsfloat64_bool_binary_count() {
#if CUPY_BUILD_DSFLOAT64_OPS
    return sizeof(g_dsfloat64_bool_binary_entries) /
           sizeof(g_dsfloat64_bool_binary_entries[0]);
#else
    return 0;
#endif
}

inline const Dsfloat64BinaryEntry* dsfloat64_bool_binary_at(size_t index) {
    return g_dsfloat64_bool_binary_entries + index;
}

inline int dsfloat64_bool_binary_available(size_t index) {
#if CUPY_BUILD_DSFLOAT64_OPS
    return dsfloat64_detail::binary_symbols().count(
        g_dsfloat64_bool_binary_entries[index].aclnn_name) != 0;
#else
    return 0;
#endif
}

inline size_t dsfloat64_reduction_count() {
#if CUPY_BUILD_DSFLOAT64_OPS
    return sizeof(g_dsfloat64_reduction_entries) /
           sizeof(g_dsfloat64_reduction_entries[0]);
#else
    return 0;
#endif
}

inline const Dsfloat64ReductionEntry* dsfloat64_reduction_at(size_t index) {
    return g_dsfloat64_reduction_entries + index;
}

inline int dsfloat64_reduction_available(size_t index) {
#if CUPY_BUILD_DSFLOAT64_OPS
    return dsfloat64_detail::reduction_symbols().count(
        g_dsfloat64_reduction_entries[index].aclnn_name) != 0;
#else
    return 0;
#endif
}

inline aclError dsfloat64_load_ops(const char* so_path) {
    std::lock_guard<std::mutex> lock(dsfloat64_detail::mutex());
    if (!dsfloat64_detail::unary_symbols().empty() ||
            !dsfloat64_detail::binary_symbols().empty() ||
            !dsfloat64_detail::reduction_symbols().empty()) {
        return ACL_SUCCESS;
    }
#if !CUPY_BUILD_DSFLOAT64_OPS
    std::cerr << "dsfloat64 custom ops: built without CUPY_BUILD_DSFLOAT64_OPS"
              << std::endl;
    return ACL_ERROR_RT_FAILURE;
#else
    std::string path = (so_path != nullptr) ? so_path : dsfloat64_detail::default_so_path();
    if (path.empty() || access(path.c_str(), R_OK) != 0) {
        std::cerr << "dsfloat64 custom ops: library not found: "
                  << (path.empty() ? "<unset>" : path) << std::endl;
        return ACL_ERROR_RT_FAILURE;
    }

    dsfloat64_detail::preload_runtime_deps();
    void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    if (handle == nullptr) {
        std::cerr << "dsfloat64 custom ops: dlopen failed: " << dlerror()
                  << std::endl;
        return ACL_ERROR_RT_FAILURE;
    }

    size_t resolved = 0;
    for (size_t i = 0; i < dsfloat64_unary_count(); ++i) {
        const auto& entry = g_dsfloat64_unary_entries[i];
        std::string ws_name = std::string(entry.aclnn_name) + "GetWorkspaceSize";
        auto ws = reinterpret_cast<Dsfloat64UnaryWsFunc>(
            dlsym(handle, ws_name.c_str()));
        auto run = reinterpret_cast<AclnnKernelFunc>(
            dlsym(handle, entry.aclnn_name));
        if (ws != nullptr && run != nullptr) {
            dsfloat64_detail::unary_symbols()[entry.aclnn_name] = {ws, run};
            ++resolved;
        }
    }
    for (size_t i = 0; i < dsfloat64_binary_count(); ++i) {
        const auto& entry = g_dsfloat64_binary_entries[i];
        std::string ws_name = std::string(entry.aclnn_name) + "GetWorkspaceSize";
        auto ws = reinterpret_cast<Dsfloat64BinaryWsFunc>(
            dlsym(handle, ws_name.c_str()));
        auto run = reinterpret_cast<AclnnKernelFunc>(
            dlsym(handle, entry.aclnn_name));
        if (ws != nullptr && run != nullptr) {
            dsfloat64_detail::binary_symbols()[entry.aclnn_name] = {ws, run};
            ++resolved;
        }
    }
    for (size_t i = 0; i < dsfloat64_bool_unary_count(); ++i) {
        const auto& entry = g_dsfloat64_bool_unary_entries[i];
        std::string ws_name = std::string(entry.aclnn_name) + "GetWorkspaceSize";
        auto ws = reinterpret_cast<Dsfloat64UnaryWsFunc>(
            dlsym(handle, ws_name.c_str()));
        auto run = reinterpret_cast<AclnnKernelFunc>(
            dlsym(handle, entry.aclnn_name));
        if (ws != nullptr && run != nullptr) {
            dsfloat64_detail::unary_symbols()[entry.aclnn_name] = {ws, run};
            ++resolved;
        }
    }
    for (size_t i = 0; i < dsfloat64_bool_binary_count(); ++i) {
        const auto& entry = g_dsfloat64_bool_binary_entries[i];
        std::string ws_name = std::string(entry.aclnn_name) + "GetWorkspaceSize";
        auto ws = reinterpret_cast<Dsfloat64BinaryWsFunc>(
            dlsym(handle, ws_name.c_str()));
        auto run = reinterpret_cast<AclnnKernelFunc>(
            dlsym(handle, entry.aclnn_name));
        if (ws != nullptr && run != nullptr) {
            dsfloat64_detail::binary_symbols()[entry.aclnn_name] = {ws, run};
            ++resolved;
        }
    }
    for (size_t i = 0; i < dsfloat64_reduction_count(); ++i) {
        const auto& entry = g_dsfloat64_reduction_entries[i];
        std::string ws_name = std::string(entry.aclnn_name) + "GetWorkspaceSize";
        auto ws = reinterpret_cast<Dsfloat64ReductionWsFunc>(
            dlsym(handle, ws_name.c_str()));
        auto run = reinterpret_cast<AclnnKernelFunc>(
            dlsym(handle, entry.aclnn_name));
        if (ws != nullptr && run != nullptr) {
            dsfloat64_detail::reduction_symbols()[entry.aclnn_name] = {ws, run};
            ++resolved;
        }
    }

    if (resolved == 0) {
        std::cerr << "dsfloat64 custom ops: no aclnn symbols found in "
                  << path << std::endl;
        dlclose(handle);
        return ACL_ERROR_RT_FAILURE;
    }
    dsfloat64_detail::library_handle() = handle;
    return ACL_SUCCESS;
#endif  // CUPY_BUILD_DSFLOAT64_OPS
}

#endif  // CUPY_ASCEND_DSFLOAT64_OPS_HEADER
