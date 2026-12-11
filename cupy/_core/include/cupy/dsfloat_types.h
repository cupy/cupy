// Backend-neutral dsfloat64 value type and host-side conversion helpers.
//
// dsfloat64_t is a plain two-float value type, analogous to std::complex<T>:
// it carries a normalized (hi, lo) double-word and can be converted to/from
// native double.  The conversion is host-only because AI Core has no FP64
// arithmetic.  The algorithm is copied from
// multiprecision_ascend/dsfloat64_ops/op_kernel/ds_common.h
// (DsFromDouble / DsToDouble) and matches csrc/ds_ref.hpp::ref_from_double.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

struct dsfloat64_t {
    float hi;
    float lo;

    dsfloat64_t() noexcept : hi(0.0f), lo(0.0f) {}
    dsfloat64_t(float hi_, float lo_) noexcept : hi(hi_), lo(lo_) {}
};

static_assert(sizeof(dsfloat64_t) == 2 * sizeof(float),
              "dsfloat64_t must be exactly two float32 lanes");

// hi = fl32(x), lo = fl32(x - hi), then FastTwoSum renormalization so that
// |lo| <= 0.5 * ulp(hi).  Non-finite values carry their IEEE value in hi.
inline dsfloat64_t dsfloat64_from_double(double x) noexcept
{
    if (!std::isfinite(x)) {
        return dsfloat64_t(static_cast<float>(x), 0.0f);
    }

    float hi = static_cast<float>(x);
    float lo = static_cast<float>(x - static_cast<double>(hi));
    float s = hi + lo;
    float z = s - hi;
    return dsfloat64_t(s, lo - z);
}

inline double dsfloat64_to_double(const dsfloat64_t& v) noexcept
{
    if (!std::isfinite(v.hi)) {
        return static_cast<double>(v.hi);
    }
    return static_cast<double>(v.hi) + static_cast<double>(v.lo);
}

// Bit-level helpers for the Cython bridge: numpy.ravel() of a structured
// dtype's field copies data, so the bridge writes raw uint32 lanes instead.
// Low 32 bits = hi, high 32 bits = lo (little-endian f32 layout).
inline uint64_t dsfloat64_to_bits(const dsfloat64_t& v) noexcept
{
    uint32_t hi_bits = 0;
    uint32_t lo_bits = 0;
    std::memcpy(&hi_bits, &v.hi, sizeof(hi_bits));
    std::memcpy(&lo_bits, &v.lo, sizeof(lo_bits));
    return static_cast<uint64_t>(hi_bits) |
           (static_cast<uint64_t>(lo_bits) << 32);
}

inline dsfloat64_t dsfloat64_from_bits(uint32_t hi_bits, uint32_t lo_bits) noexcept
{
    float hi = 0.0f;
    float lo = 0.0f;
    std::memcpy(&hi, &hi_bits, sizeof(hi));
    std::memcpy(&lo, &lo_bits, sizeof(lo));
    return dsfloat64_t(hi, lo);
}

inline uint64_t dsfloat64_from_double_bits(double x) noexcept
{
    return dsfloat64_to_bits(dsfloat64_from_double(x));
}

inline double dsfloat64_to_double_bits(uint32_t hi_bits, uint32_t lo_bits) noexcept
{
    return dsfloat64_to_double(dsfloat64_from_bits(hi_bits, lo_bits));
}

// SIMD batch entry points used by the dsfloat64 dtype bridge.  Kept in a
// separate header so the scalar value type stays readable; the vector paths
// call the helpers above for tails and non-finite values.
#include "cupy/dsfloat_types_simd.h"
