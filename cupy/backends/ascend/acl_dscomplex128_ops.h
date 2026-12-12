#ifndef CUPY_ASCEND_DSCOMPLEX128_OPS_HEADER
#define CUPY_ASCEND_DSCOMPLEX128_OPS_HEADER

// Runtime-loaded registry for the optional dscomplex128 custom aclnn ops
// (libcomplex_ops.so, multiprecision_ascend/complex_ops OPP package).
//
// Mirrors acl_dsfloat64_ops.h: the library is never linked at build time, the
// X-macro list generates one trampoline per op with the same signature as the
// native FuncPtrUnion slots, symbols are resolved with dlsym after dlopen,
// and registration happens from Python only after a successful load.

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
// First batch: arithmetic core + exp/sqrt (complex in / complex out).  Bool /
// real-output ufuncs (abs/angle/comparisons) need a different GM output ABI
// and are intentionally absent; Divide is kept (it is the canonical
// true_divide sibling for dscomplex128).
#if CUPY_BUILD_DSCOMPLEX128_OPS
#define CUPY_DSCOMPLEX128_UNARY_OPS(X) \
    X(Acos,       arccos,     1) \
    X(Acosh,      arccosh,    1) \
    X(Asin,       arcsin,     1) \
    X(Asinh,      arcsinh,    1) \
    X(Atan,       arctan,     1) \
    X(Atanh,      arctanh,    1) \
    X(Conjugate,  conjugate,  1) \
    X(Cos,        cos,        1) \
    X(Cosh,       cosh,       1) \
    X(Exp,        exp,        1) \
    X(Exp2,       exp2,       1) \
    X(Expm1,      expm1,      1) \
    X(Log,        log,        1) \
    X(Log10,      log10,      1) \
    X(Log1p,      log1p,      1) \
    X(Log2,       log2,       1) \
    X(Negative,   negative,   1) \
    X(Positive,   positive,   1) \
    X(Reciprocal, reciprocal, 1) \
    X(Rint,       rint,       1) \
    X(Sign,       sign,       1) \
    X(Sin,        sin,        1) \
    X(Sinh,       sinh,       1) \
    X(Sqrt,       sqrt,       1) \
    X(Square,     square,     1) \
    X(Tan,        tan,        1) \
    X(Tanh,       tanh,       1)

#define CUPY_DSCOMPLEX128_BINARY_OPS(X) \
    X(Add,      add,      1) \
    X(Divide,   divide,   0) \
    X(Fmax,     fmax,     1) \
    X(Fmin,     fmin,     1) \
    X(Maximum,  maximum,  1) \
    X(Minimum,  minimum,  1) \
    X(Multiply, multiply, 1) \
    X(Power,    power,    1) \
    X(Subtract, subtract, 1)
#endif  // CUPY_BUILD_DSCOMPLEX128_OPS

using Dscomplex128UnaryWsFunc = aclnnStatus (*)(
    const aclTensor* a, const aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);
using Dscomplex128BinaryWsFunc = aclnnStatus (*)(
    const aclTensor* a, const aclTensor* b, const aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);

inline aclError dscomplex128_load_ops(const char* so_path);

struct Dscomplex128UnaryEntry {
    const char* cupy_name;   // "ascend_exp_dscomplex128"
    const char* base_name;   // "ascend_exp"
    const char* aclnn_name;  // "aclnnDscomplex128Exp"
    int route;               // install dtype route from base_name
    aclError (*func)(const aclTensor*, aclTensor*, aclrtStream);
};

struct Dscomplex128BinaryEntry {
    const char* cupy_name;
    const char* base_name;
    const char* aclnn_name;
    int route;
    aclError (*func)(const aclTensor*, const aclTensor*, aclTensor*, aclrtStream);
};

namespace dscomplex128_detail {

struct UnaryFns {
    Dscomplex128UnaryWsFunc ws = nullptr;
    AclnnKernelFunc run = nullptr;
};

struct BinaryFns {
    Dscomplex128BinaryWsFunc ws = nullptr;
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

inline std::string default_so_path() {
    const char* env_path = std::getenv("CUPY_ASCEND_DSCOMPLEX128_OPS_SO");
    if (env_path != nullptr && *env_path != '\0') {
        return env_path;
    }
    const char* env_dir = std::getenv("CUPY_ASCEND_DSCOMPLEX128_OPS_DIR");
    if (env_dir != nullptr && *env_dir != '\0') {
        return std::string(env_dir) + "/libcomplex_ops.so";
    }
    const char* ascend_home = std::getenv("ASCEND_HOME_PATH");
    if (ascend_home != nullptr && *ascend_home != '\0') {
        return std::string(ascend_home) +
            "/opp/vendors/complex_ops_custom/op_api/lib/libcomplex_ops.so";
    }
    return std::string();
}

// libcomplex_ops.so references l0op::* from libopapi.so but does not declare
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
    aclError ret = dscomplex128_load_ops(nullptr);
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
    aclError ret = dscomplex128_load_ops(nullptr);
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

#if CUPY_BUILD_DSCOMPLEX128_OPS
#define DEFINE_UNARY_TRAMPOLINE(Camel, snake, route) \
static aclError trampoline_##Camel( \
        const aclTensor* self, aclTensor* out, aclrtStream stream) { \
    return run_unary("aclnnDscomplex128" #Camel, self, out, stream); \
}
CUPY_DSCOMPLEX128_UNARY_OPS(DEFINE_UNARY_TRAMPOLINE)
#undef DEFINE_UNARY_TRAMPOLINE

#define DEFINE_BINARY_TRAMPOLINE(Camel, snake, route) \
static aclError trampoline_##Camel( \
        const aclTensor* self, const aclTensor* other, \
        aclTensor* out, aclrtStream stream) { \
    return run_binary("aclnnDscomplex128" #Camel, self, other, out, stream); \
}
CUPY_DSCOMPLEX128_BINARY_OPS(DEFINE_BINARY_TRAMPOLINE)
#undef DEFINE_BINARY_TRAMPOLINE
#endif  // CUPY_BUILD_DSCOMPLEX128_OPS

}  // namespace dscomplex128_detail

#if CUPY_BUILD_DSCOMPLEX128_OPS
#define INIT_UNARY_ENTRY(Camel, snake, route) \
    {"ascend_" #snake "_dscomplex128", "ascend_" #snake, \
     "aclnnDscomplex128" #Camel, route, \
     &dscomplex128_detail::trampoline_##Camel},
static const Dscomplex128UnaryEntry g_dscomplex128_unary_entries[] = {
    CUPY_DSCOMPLEX128_UNARY_OPS(INIT_UNARY_ENTRY)
};

#define INIT_BINARY_ENTRY(Camel, snake, route) \
    {"ascend_" #snake "_dscomplex128", "ascend_" #snake, \
     "aclnnDscomplex128" #Camel, route, \
     &dscomplex128_detail::trampoline_##Camel},
static const Dscomplex128BinaryEntry g_dscomplex128_binary_entries[] = {
    CUPY_DSCOMPLEX128_BINARY_OPS(INIT_BINARY_ENTRY)
};
#else
static const Dscomplex128UnaryEntry* g_dscomplex128_unary_entries = nullptr;
static const Dscomplex128BinaryEntry* g_dscomplex128_binary_entries = nullptr;
#endif  // CUPY_BUILD_DSCOMPLEX128_OPS

inline size_t dscomplex128_unary_count() {
#if CUPY_BUILD_DSCOMPLEX128_OPS
    return sizeof(g_dscomplex128_unary_entries) /
           sizeof(g_dscomplex128_unary_entries[0]);
#else
    return 0;
#endif
}

inline const Dscomplex128UnaryEntry* dscomplex128_unary_at(size_t index) {
    return g_dscomplex128_unary_entries + index;
}

inline size_t dscomplex128_binary_count() {
#if CUPY_BUILD_DSCOMPLEX128_OPS
    return sizeof(g_dscomplex128_binary_entries) /
           sizeof(g_dscomplex128_binary_entries[0]);
#else
    return 0;
#endif
}

inline const Dscomplex128BinaryEntry* dscomplex128_binary_at(size_t index) {
    return g_dscomplex128_binary_entries + index;
}

inline int dscomplex128_unary_available(size_t index) {
#if CUPY_BUILD_DSCOMPLEX128_OPS
    return dscomplex128_detail::unary_symbols().count(
        g_dscomplex128_unary_entries[index].aclnn_name) != 0;
#else
    return 0;
#endif
}

inline int dscomplex128_binary_available(size_t index) {
#if CUPY_BUILD_DSCOMPLEX128_OPS
    return dscomplex128_detail::binary_symbols().count(
        g_dscomplex128_binary_entries[index].aclnn_name) != 0;
#else
    return 0;
#endif
}

inline aclError dscomplex128_load_ops(const char* so_path) {
    std::lock_guard<std::mutex> lock(dscomplex128_detail::mutex());
    if (!dscomplex128_detail::unary_symbols().empty() ||
            !dscomplex128_detail::binary_symbols().empty()) {
        return ACL_SUCCESS;
    }
#if !CUPY_BUILD_DSCOMPLEX128_OPS
    std::cerr << "dscomplex128 custom ops: built without "
                 "CUPY_BUILD_DSCOMPLEX128_OPS" << std::endl;
    return ACL_ERROR_RT_FAILURE;
#else
    std::string path = (so_path != nullptr) ? so_path : dscomplex128_detail::default_so_path();
    if (path.empty() || access(path.c_str(), R_OK) != 0) {
        std::cerr << "dscomplex128 custom ops: library not found: "
                  << (path.empty() ? "<unset>" : path) << std::endl;
        return ACL_ERROR_RT_FAILURE;
    }

    dscomplex128_detail::preload_runtime_deps();
    void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    if (handle == nullptr) {
        std::cerr << "dscomplex128 custom ops: dlopen failed: " << dlerror()
                  << std::endl;
        return ACL_ERROR_RT_FAILURE;
    }

    size_t resolved = 0;
    for (size_t i = 0; i < dscomplex128_unary_count(); ++i) {
        const auto& entry = g_dscomplex128_unary_entries[i];
        std::string ws_name = std::string(entry.aclnn_name) + "GetWorkspaceSize";
        auto ws = reinterpret_cast<Dscomplex128UnaryWsFunc>(
            dlsym(handle, ws_name.c_str()));
        auto run = reinterpret_cast<AclnnKernelFunc>(
            dlsym(handle, entry.aclnn_name));
        if (ws != nullptr && run != nullptr) {
            dscomplex128_detail::unary_symbols()[entry.aclnn_name] = {ws, run};
            ++resolved;
        }
    }
    for (size_t i = 0; i < dscomplex128_binary_count(); ++i) {
        const auto& entry = g_dscomplex128_binary_entries[i];
        std::string ws_name = std::string(entry.aclnn_name) + "GetWorkspaceSize";
        auto ws = reinterpret_cast<Dscomplex128BinaryWsFunc>(
            dlsym(handle, ws_name.c_str()));
        auto run = reinterpret_cast<AclnnKernelFunc>(
            dlsym(handle, entry.aclnn_name));
        if (ws != nullptr && run != nullptr) {
            dscomplex128_detail::binary_symbols()[entry.aclnn_name] = {ws, run};
            ++resolved;
        }
    }

    if (resolved == 0) {
        std::cerr << "dscomplex128 custom ops: no aclnn symbols found in "
                  << path << std::endl;
        dlclose(handle);
        return ACL_ERROR_RT_FAILURE;
    }
    dscomplex128_detail::library_handle() = handle;
    return ACL_SUCCESS;
#endif  // CUPY_BUILD_DSCOMPLEX128_OPS
}

#endif  // CUPY_ASCEND_DSCOMPLEX128_OPS_HEADER
