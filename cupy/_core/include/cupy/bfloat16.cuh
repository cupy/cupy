#pragma once

#include "cupy/carray.cuh"

#if defined(__HIPCC_RTC__) || defined(__HIPCC__)

#include <hip/hip_bf16.h>
#include "cupy/hip_bfloat16_rounding.cuh"
#define __nv_bfloat16 __hip_bfloat16

#else

#include <cuda_bf16.h>

#endif


class bfloat16 {
private:
  __nv_bfloat16 data_;
public:
  typedef __nv_bfloat16 native_type;
  // Default constructor
  __device__ bfloat16() : data_() {}
  __device__ bfloat16(const __nv_bfloat16 &v) : data_(v) {}
  __device__ bfloat16(float v) : data_(v) {}

  // Explicit constructors from other numeric types
  explicit __device__ bfloat16(bool v) : data_(float(v)) {}

#if defined(__HIPCC_RTC__) || defined(__HIPCC__)
  // Compatibility fallback: released ROCm lacks 64-bit integer constructors
  // and some HIP toolchains truncate the native float -> bfloat16 narrowing,
  // so round to nearest even directly with integer arithmetic.
  explicit __device__ bfloat16(double v)
      : data_(__ushort_as_bfloat16(double_to_bfloat16_round_to_neven(v))) {}
  explicit __device__ bfloat16(int v)
      : data_(__ushort_as_bfloat16(
            integer_to_bfloat16_round_to_neven(static_cast<long long>(v)))) {}
  explicit __device__ bfloat16(unsigned int v)
      : data_(__ushort_as_bfloat16(
            integer_to_bfloat16_round_to_neven(
                static_cast<unsigned long long>(v)))) {}
  explicit __device__ bfloat16(long long v)
      : data_(__ushort_as_bfloat16(integer_to_bfloat16_round_to_neven(v))) {}
  explicit __device__ bfloat16(unsigned long long v)
      : data_(__ushort_as_bfloat16(integer_to_bfloat16_round_to_neven(v))) {}
#else
  explicit __device__ bfloat16(double v) : data_(v) {}
  explicit __device__ bfloat16(int v) : data_(v) {}
  explicit __device__ bfloat16(unsigned int v) : data_(v) {}
  explicit __device__ bfloat16(long long v) : data_(v) {}
  explicit __device__ bfloat16(unsigned long long v) : data_(v) {}
#endif

  __device__ operator float() const {return float(data_);}
  __device__ native_type _as_native() const { return data_; }

  // From float16: using template so it's ok if float16 is undefined
  template<typename T,
    typename = typename cupy::type_traits::enable_if<
    cupy::type_traits::is_same<T, float16>::value>::type>
  explicit __device__ bfloat16(T v) : data_(float(v)) {}

  // Generally allow assignments if explicit conversion is available
  // We may want a better solution for this (e.g. fix kernels to explicitly
  // convert)
  bfloat16& operator=(const bfloat16&) = default;

  __device__ bfloat16& operator+=(const bfloat16 &rhs) {
    data_ += rhs.data_;
    return *this;
  }

  __device__ bfloat16& operator-=(const bfloat16 &rhs) {
    data_ -= rhs.data_;
    return *this;
  }

  __device__ bfloat16& operator*=(const bfloat16 &rhs) {
    data_ *= rhs.data_;
    return *this;
  }

  __device__ bfloat16& operator/=(const bfloat16 &rhs) {
    data_ /= rhs.data_;
    return *this;
  }

  template <typename T>
  __device__ bfloat16& operator=(const T &rhs) {
    *this = static_cast<bfloat16>(rhs);
    return *this;
  }

#if !defined(__HIPCC_RTC__) && !defined(__HIPCC__)
  // CUDA selects the comparison for the underlying type. Mixed comparisons
  // go through operator float().
#define CUPY_BFLOAT16_COMPARE(op)                                            \
  template <typename T,                                                      \
    typename = typename cupy::type_traits::enable_if<                        \
      cupy::type_traits::is_same<T, bfloat16>::value>::type>                 \
  __device__ bool operator op(const T& rhs) const {                          \
    return data_ op rhs.data_;                                               \
  }
  CUPY_BFLOAT16_COMPARE(==)
  CUPY_BFLOAT16_COMPARE(!=)
  CUPY_BFLOAT16_COMPARE(<)
  CUPY_BFLOAT16_COMPARE(<=)
  CUPY_BFLOAT16_COMPARE(>)
  CUPY_BFLOAT16_COMPARE(>=)
#undef CUPY_BFLOAT16_COMPARE
#endif

  // Bit conversions
  __device__ unsigned short to_bits() const {
    return __bfloat16_as_ushort(data_);
  }

  __device__ static bfloat16 from_bits(unsigned short v) {
    return bfloat16(__ushort_as_bfloat16(v));
  }

  // Special value checking methods
  __device__ int iszero() const {
    return data_ == __nv_bfloat16(0.0f);
  }

  __device__ int isnan() const {
    return __hisnan(data_);
  }

  __device__ int isinf() const {
    return __hisinf(data_);
  }

  __device__ int isfinite() const {
    return !__hisnan(data_) && !__hisinf(data_);
  }
};

// Min/max functions
__device__ bfloat16 min(bfloat16 x, bfloat16 y) {
  return bfloat16(min(float(x), float(y)));
}

__device__ bfloat16 max(bfloat16 x, bfloat16 y) {
  return bfloat16(max(float(x), float(y)));
}

__device__ bfloat16 fmin(bfloat16 x, bfloat16 y) {
  return bfloat16(fmin(float(x), float(y)));
}

__device__ bfloat16 fmax(bfloat16 x, bfloat16 y) {
  return bfloat16(fmax(float(x), float(y)));
}

// Special value checking functions (free functions for compatibility)
__device__ int iszero(bfloat16 x) {
  return x.iszero();
}

__device__ int isnan(bfloat16 x) {
  return x.isnan();
}

__device__ int isinf(bfloat16 x) {
  return x.isinf();
}

__device__ int isfinite(bfloat16 x) {
  return x.isfinite();
}

__device__ int signbit(bfloat16 x) {
  return (x.to_bits() & 0x8000u) != 0;
}

__device__ bfloat16 _floor_divide(bfloat16 x, bfloat16 y) {
  // Used for floor_divide and remainder ufuncs (a bit unclear what
  // the computation type should be for this and the rest/return).
  return bfloat16(floor(float(x) / float(y)));
}

__device__ bfloat16 nextafter(bfloat16 x, bfloat16 y) {
  unsigned short x_raw = x.to_bits();
  unsigned short y_raw = y.to_bits();
  unsigned short ret_raw;

  if (x.isnan() || y.isnan()) {
    ret_raw = 0x7fc0u;  // NaN
  } else if (x_raw == y_raw || ((x_raw | y_raw) & 0x7fffu) == 0) {
    ret_raw = x_raw;
  } else if (isinf(x)) {
    // maximum finite value plus sign bit
    ret_raw = 0x7f7fu | (x_raw & 0x8000u);
  } else if ((x_raw & 0x7fffu) == 0) {
    ret_raw = (y_raw & 0x8000u) + 1;
  } else if (!(x_raw & 0x8000u)) {
    if (static_cast<signed short>(x_raw) > static_cast<signed short>(y_raw)) {
      ret_raw = x_raw - 1;
    } else {
      ret_raw = x_raw + 1;
    }
  } else if (!(y_raw & 0x8000u) || (x_raw & 0x7fffu) > (y_raw & 0x7fffu)) {
    ret_raw = x_raw - 1;
  } else {
    ret_raw = x_raw + 1;
  }

  return *reinterpret_cast<bfloat16*>(&ret_raw);
}
