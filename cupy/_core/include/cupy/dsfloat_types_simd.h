// SIMD batch conversion between native float64 and dsfloat64 (hi, lo) lanes.
//
// Included at the end of dsfloat_types.h.  The scalar helpers there remain the
// semantic reference: every vector path writes the same bit pattern, including
// the non-finite convention (hi carries the IEEE value, lo = 0).  Special
// values are repaired with the scalar path per vector, so SIMD conversion never
// changes NaN payload handling.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define DSFLOAT64_TARGET_AVX __attribute__((target("avx")))
#else
#define DSFLOAT64_TARGET_AVX
#endif

inline void dsfloat64_scalar_from_double_batch(
    const double* src, uint32_t* dst, std::size_t n) noexcept
{
    for (std::size_t i = 0; i < n; ++i) {
        const uint64_t bits = dsfloat64_from_double_bits(src[i]);
        dst[2 * i] = static_cast<uint32_t>(bits);
        dst[2 * i + 1] = static_cast<uint32_t>(bits >> 32);
    }
}

inline void dsfloat64_scalar_to_double_batch(
    const uint32_t* packed, double* dst, std::size_t n) noexcept
{
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = dsfloat64_to_double_bits(packed[2 * i], packed[2 * i + 1]);
    }
}

inline void dsfloat64_repair_from_double(
    const double* src, uint32_t* dst, std::size_t begin, std::size_t count) noexcept
{
    // Used for tails and for whole SIMD vectors containing a special value: the
    // scalar path is the only place that reproduces the exact NaN payload and
    // the overflow-to-NaN hi convention.  Write all lanes, not just specials.
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t i = begin + k;
        const uint64_t bits = dsfloat64_from_double_bits(src[i]);
        dst[2 * i] = static_cast<uint32_t>(bits);
        dst[2 * i + 1] = static_cast<uint32_t>(bits >> 32);
    }
}

inline void dsfloat64_repair_to_double(
    const uint32_t* packed, double* dst, std::size_t begin, std::size_t count) noexcept
{
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t i = begin + k;
        float hi = 0.0f;
        std::memcpy(&hi, &packed[2 * i], sizeof(hi));
        if (!std::isfinite(hi)) {
            dst[i] = dsfloat64_to_double_bits(packed[2 * i], packed[2 * i + 1]);
        }
    }
}

inline void dsfloat64_scalar_to_double_range(
    const uint32_t* packed, double* dst, std::size_t begin, std::size_t count) noexcept
{
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t i = begin + k;
        dst[i] = dsfloat64_to_double_bits(packed[2 * i], packed[2 * i + 1]);
    }
}

inline bool dsfloat64_stored_hi_finite(
    const uint32_t* dst, std::size_t begin, std::size_t count) noexcept
{
    // Also catches finite doubles that overflow f32: the scalar reference
    // renormalizes inf + (-inf) to NaN in hi, so those vectors need repair too.
    for (std::size_t k = 0; k < count; ++k) {
        float hi = 0.0f;
        std::memcpy(&hi, &dst[2 * (begin + k)], sizeof(hi));
        if (!std::isfinite(hi)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// x64: SSE2 baseline (2 doubles / iteration), AVX fast path (4 doubles).
// All loads/stores are unaligned: NumPy/CuPy host buffers are contiguous but
// not guaranteed to be 16/32-byte aligned after slicing/views.
// ---------------------------------------------------------------------------
#if defined(__x86_64__) || defined(_M_X64)
inline void dsfloat64_from_double_batch_sse2(
    const double* src, uint32_t* dst, std::size_t n) noexcept
{
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const __m128d x = _mm_loadu_pd(src + i);
        const __m128 hi = _mm_cvtpd_ps(x);
        const __m128d diff = _mm_sub_pd(x, _mm_cvtps_pd(hi));
        __m128 lo = _mm_cvtpd_ps(diff);
        const __m128 s = _mm_add_ps(hi, lo);
        const __m128 z = _mm_sub_ps(s, hi);
        lo = _mm_sub_ps(lo, z); // FastTwoSum renormalization
        const __m128i packed = _mm_unpacklo_epi32(
            _mm_castps_si128(s), _mm_castps_si128(lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2 * i), packed);
        if (!dsfloat64_stored_hi_finite(dst, i, 2)) {
            dsfloat64_repair_from_double(src, dst, i, 2);
        }
    }
    for (; i < n; ++i) {
        dsfloat64_repair_from_double(src, dst, i, 1);
    }
}

inline void dsfloat64_to_double_batch_sse2(
    const uint32_t* packed, double* dst, std::size_t n) noexcept
{
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const __m128i p = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(packed + 2 * i));
        // [h0,l0,h1,l1] -> [h0,h1,?,?] and [l0,l1,?,?].
        const __m128 hi_f = _mm_castsi128_ps(_mm_shuffle_epi32(p, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m128 lo_f = _mm_castsi128_ps(_mm_shuffle_epi32(p, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m128d r = _mm_add_pd(_mm_cvtps_pd(hi_f), _mm_cvtps_pd(lo_f));
        double tmp[2];
        _mm_storeu_pd(tmp, r);
        for (std::size_t k = 0; k < 2; ++k) {
            float hi = 0.0f;
            std::memcpy(&hi, &packed[2 * (i + k)], sizeof(hi));
            if (!std::isfinite(hi)) {
                tmp[k] = dsfloat64_to_double_bits(
                    packed[2 * (i + k)], packed[2 * (i + k) + 1]);
            }
        }
        _mm_storeu_pd(dst + i, _mm_loadu_pd(tmp));
    }
    dsfloat64_scalar_to_double_range(packed, dst, i, n - i);
}

DSFLOAT64_TARGET_AVX inline void dsfloat64_from_double_batch_avx(
    const double* src, uint32_t* dst, std::size_t n) noexcept
{
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d x = _mm256_loadu_pd(src + i);
        const __m128 hi = _mm256_cvtpd_ps(x);
        const __m256d diff = _mm256_sub_pd(x, _mm256_cvtps_pd(hi));
        __m128 lo = _mm256_cvtpd_ps(diff);
        const __m128 s = _mm_add_ps(hi, lo);
        const __m128 z = _mm_sub_ps(s, hi);
        lo = _mm_sub_ps(lo, z);
        const __m128i hib = _mm_castps_si128(s);
        const __m128i lob = _mm_castps_si128(lo);
        // AVX1-only: two unaligned 128-bit stores, no AVX2 permutes needed.
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + 2 * i),
            _mm_unpacklo_epi32(hib, lob));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + 2 * i + 4),
            _mm_unpackhi_epi32(hib, lob));
        if (!dsfloat64_stored_hi_finite(dst, i, 4)) {
            dsfloat64_repair_from_double(src, dst, i, 4);
        }
    }
    dsfloat64_from_double_batch_sse2(src + i, dst + 2 * i, n - i);
}

DSFLOAT64_TARGET_AVX inline void dsfloat64_to_double_batch_avx(
    const uint32_t* packed, double* dst, std::size_t n) noexcept
{
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256i p = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(packed + 2 * i));
        // AVX1: split the 256-bit pair stream into two 128-bit halves, then
        // de-interleave within each half and recombine the hi/lo float lanes.
        const __m128i plo = _mm256_castsi256_si128(p);
        const __m128i phi = _mm256_extractf128_si256(p, 1);
        const __m128 hi0 = _mm_castsi128_ps(_mm_shuffle_epi32(plo, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m128 lo0 = _mm_castsi128_ps(_mm_shuffle_epi32(plo, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m128 hi1 = _mm_castsi128_ps(_mm_shuffle_epi32(phi, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m128 lo1 = _mm_castsi128_ps(_mm_shuffle_epi32(phi, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m128 hi_f = _mm_movelh_ps(hi0, hi1);
        const __m128 lo_f = _mm_movelh_ps(lo0, lo1);
        const __m256d hi = _mm256_cvtps_pd(hi_f);
        const __m256d lo = _mm256_cvtps_pd(lo_f);
        const __m256d r = _mm256_add_pd(hi, lo);
        _mm256_storeu_pd(dst + i, r);
        dsfloat64_repair_to_double(packed, dst, i, 4);
    }
    dsfloat64_to_double_batch_sse2(packed + 2 * i, dst + i, n - i);
}
#endif // x64

// ---------------------------------------------------------------------------
// AArch64: NEON (baseline) and SVE/SVE2 (compiled in with +sve / +sve2).
// SVE2 needs no extra instructions for these casts; the SVE path is reused.
// ---------------------------------------------------------------------------
#if defined(__aarch64__)
inline void dsfloat64_from_double_batch_neon(
    const double* src, uint32_t* dst, std::size_t n) noexcept
{
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float64x2_t x = vld1q_f64(src + i);
        const float32x2_t hi = vcvt_f32_f64(x);
        const float64x2_t diff = vsubq_f64(x, vcvt_f64_f32(hi));
        float32x2_t lo = vcvt_f32_f64(diff);
        const float32x2_t s = vadd_f32(hi, lo);
        const float32x2_t z = vsub_f32(s, hi);
        lo = vsub_f32(lo, z);
        uint32x2x2_t packed;
        packed.val[0] = vreinterpret_u32_f32(s);
        packed.val[1] = vreinterpret_u32_f32(lo);
        vst2_u32(dst + 2 * i, packed); // interleaves to [hi0, lo0, hi1, lo1]
        if (!dsfloat64_stored_hi_finite(dst, i, 2)) {
            dsfloat64_repair_from_double(src, dst, i, 2);
        }
    }
    for (; i < n; ++i) {
        dsfloat64_repair_from_double(src, dst, i, 1);
    }
}

inline void dsfloat64_to_double_batch_neon(
    const uint32_t* packed, double* dst, std::size_t n) noexcept
{
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const uint32x2x2_t p = vld2_u32(packed + 2 * i);
        const float32x2_t hi = vreinterpret_f32_u32(p.val[0]);
        const float32x2_t lo = vreinterpret_f32_u32(p.val[1]);
        const float64x2_t r = vaddq_f64(vcvt_f64_f32(hi), vcvt_f64_f32(lo));
        vst1q_f64(dst + i, r);
        dsfloat64_repair_to_double(packed, dst, i, 2);
    }
    dsfloat64_scalar_to_double_range(packed, dst, i, n - i);
}

#if defined(__ARM_FEATURE_SVE)
// f64->f32 conversion deposits values in EVEN f32 lanes; f32->f64 reads EVEN
// f32 lanes.  tbl with index 2*i compacts the sparse lanes into the low half,
// and tbl with index i/2 expands them again before the widening conversion.
inline svfloat32_t dsf_sve_compact_f32(svfloat32_t v) noexcept
{
    return svtbl_f32(v, svindex_u32(0, 2));
}

inline svfloat64_t dsf_sve_f32_to_f64(svbool_t pg32, svfloat32_t v) noexcept
{
    const svuint32_t expand =
        svlsr_u32_x(svptrue_b32(), svindex_u32(0, 1), svdup_n_u32(1));
    return svcvt_f64_f32_x(pg32, svtbl_f32(v, expand));
}

inline void dsfloat64_from_double_batch_sve(
    const double* src, uint32_t* dst, std::size_t n) noexcept
{
    const uint64_t count = static_cast<uint64_t>(n);
    for (uint64_t i = 0; i < count; i += static_cast<uint64_t>(svcntd())) {
        const svbool_t pg64 = svwhilelt_b64(i, count);
        const svbool_t pg32 = svwhilelt_b32(
            static_cast<uint32_t>(i), static_cast<uint32_t>(count));
        const svfloat64_t x = svld1_f64(pg64, src + i);
        const svfloat32_t hi = dsf_sve_compact_f32(svcvt_f32_f64_x(pg64, x));
        const svfloat64_t diff =
            svsub_f64_x(pg64, x, dsf_sve_f32_to_f64(pg32, hi));
        svfloat32_t lo = dsf_sve_compact_f32(svcvt_f32_f64_x(pg64, diff));
        const svfloat32_t s = svadd_f32_x(pg32, hi, lo);
        const svfloat32_t z = svsub_f32_x(pg32, s, hi);
        lo = svsub_f32_x(pg32, lo, z);
        const svuint32x2_t packed = svcreate2_u32(
            svreinterpret_u32_f32(s), svreinterpret_u32_f32(lo));
        svst2_u32(pg32, dst + 2 * i, packed);
        const uint64_t end = i + static_cast<uint64_t>(svcntd());
        const std::size_t active = static_cast<std::size_t>(end < count ? end - i : count - i);
        if (!dsfloat64_stored_hi_finite(dst, static_cast<std::size_t>(i), active)) {
            dsfloat64_repair_from_double(src, dst, static_cast<std::size_t>(i), active);
        }
    }
}

// DS->double stays on NEON even in SVE/SVE2 builds: SVE's widening f32->f64
// conversion has differing lane-placement semantics across ACLE implementations,
// while NEON's vcvt_f64_f32 is exact and available on every SVE-capable core.
#endif // SVE
#endif // AArch64

inline void dsfloat64_from_double_batch(
    const double* src, uint32_t* dst, std::size_t n) noexcept
{
#if defined(__ARM_FEATURE_SVE)
    dsfloat64_from_double_batch_sve(src, dst, n);
#elif defined(__aarch64__)
    dsfloat64_from_double_batch_neon(src, dst, n);
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_cpu_supports("avx")) {
        dsfloat64_from_double_batch_avx(src, dst, n);
        return;
    }
#endif
    dsfloat64_from_double_batch_sse2(src, dst, n);
#else
    dsfloat64_scalar_from_double_batch(src, dst, n);
#endif
}

inline void dsfloat64_to_double_batch(
    const uint32_t* packed, double* dst, std::size_t n) noexcept
{
#if defined(__aarch64__)
    dsfloat64_to_double_batch_neon(packed, dst, n);
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_cpu_supports("avx")) {
        dsfloat64_to_double_batch_avx(packed, dst, n);
        return;
    }
#endif
    dsfloat64_to_double_batch_sse2(packed, dst, n);
#else
    dsfloat64_scalar_to_double_batch(packed, dst, n);
#endif
}

#undef DSFLOAT64_TARGET_AVX
