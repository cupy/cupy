#pragma once

#include "cupy/carray.cuh"

#ifdef __HIPCC_RTC__

#include <hip/hip_version.h>

#if HIP_VERSION < 40400000
#include <hip/hip_fp16.h>
#endif  // #if HIP_VERSION < 40400000

#elif __HIPCC__

#include <hip/hip_fp16.h>

#elif __CUDACC_VER_MAJOR__ >= 9

#include <cuda_fp16.h>

// Require numeric half arithmetic, rather than legacy storage-only semantics.
static_assert(cupy::type_traits::is_same<
                  decltype(half() + half()), half>::value,
              "CuPy requires numeric CUDA half operators");

#endif


class float16 {
private:
  half  data_;
public:
  typedef half native_type;
  __device__ float16() {}
  __device__ float16(float v) : data_(v) {}

  explicit __device__ float16(bool v) : data_(float(v)) {}
  explicit __device__ float16(double v) : data_(v) {}
  explicit __device__ float16(int v) : data_(v) {}
  explicit __device__ float16(unsigned int v) : data_(v) {}
  explicit __device__ float16(long long v) : data_(v) {}
  explicit __device__ float16(unsigned long long v) : data_(v) {}

  explicit __device__ float16(const half &v) : data_(v) {}
  explicit __device__ float16(const __half_raw &v) : data_(v) {}

  __device__ operator float() const {return float(data_);}
  __device__ native_type _as_native() const { return data_; }

  // To float16: using template so it's ok if float16 is undefined
  template<typename T, 
    typename = typename cupy::type_traits::enable_if<
      cupy::type_traits::is_same<T, bfloat16>::value>::type>
  explicit __device__ float16(T v) : data_(float(v)) {}

  // Generally allow assignments if explicit conversion is available
  // We may want a better solution for this (e.g. fix kernels to explicitly
  // convert)
  float16& operator=(const float16&) = default;

  template <typename T>
  __device__ float16& operator=(const T &rhs) {
    *this = static_cast<float16>(rhs);
    return *this;
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
#define CUPY_FLOAT16_COMPARE_IMPL(op, func, lhs, rhs) \
  func((lhs).data_, (rhs).data_)
#else
#define CUPY_FLOAT16_COMPARE_IMPL(op, func, lhs, rhs) \
  (float(lhs) op float(rhs))
#endif

  // Mixed comparisons go through operator float().
#define CUPY_FLOAT16_COMPARE(op, func)                                       \
  template <typename T,                                                      \
    typename = typename cupy::type_traits::enable_if<                        \
      cupy::type_traits::is_same<T, float16>::value>::type>                  \
  __device__ bool operator op(const T& rhs) const {                          \
    return CUPY_FLOAT16_COMPARE_IMPL(op, func, *this, rhs);                  \
  }
  CUPY_FLOAT16_COMPARE(==, __heq)
  CUPY_FLOAT16_COMPARE(!=, __hneu)  // unordered: true if either is NaN
  CUPY_FLOAT16_COMPARE(<, __hlt)
  CUPY_FLOAT16_COMPARE(<=, __hle)
  CUPY_FLOAT16_COMPARE(>, __hgt)
  CUPY_FLOAT16_COMPARE(>=, __hge)
#undef CUPY_FLOAT16_COMPARE
#undef CUPY_FLOAT16_COMPARE_IMPL

  static const unsigned short nan = 0x7e00u;

  // Bit conversions. TODO(seberg): Some of raw_ code could use this instead.
  __device__ unsigned short to_bits() const {
    return __half_as_ushort(data_);
  }

  __device__ static float16 from_bits(unsigned short v) {
    return float16(__ushort_as_half(v));
  }

  __device__ int iszero() const {
    return (__half_raw(data_).x & 0x7fffu) == 0;
  }

  __device__ int isnan() const {
    __half_raw raw_ = __half_raw(data_);
    return (raw_.x & 0x7c00u) == 0x7c00u && (raw_.x & 0x03ffu) != 0x0000u;
  }

  __device__ int isinf() const {
    return (__half_raw(data_).x & 0x7fffu) == 0x7c00u;
  }

  __device__ int isfinite() const {
    return (__half_raw(data_).x & 0x7c00u) != 0x7c00u;
  }

  __device__ int signbit() const {
    return (__half_raw(data_).x & 0x8000u) != 0;
  }

#ifdef __HIPCC__

__device__ float16 operator-() {
  return float16(-data_);
}

#endif

  template<typename T>
  inline __device__ float16& operator+=(const T& rhs) {
    *this = *this + rhs;
    return *this;
  }

  template<typename T>
  inline __device__ float16& operator-=(const T& rhs) {
    *this = *this - rhs;
    return *this;
  }

  template<typename T>
  inline __device__ float16& operator*=(const T& rhs) {
    *this = *this * rhs;
    return *this;
  }

  template<typename T>
  inline __device__ float16& operator/=(const T& rhs) {
    *this = *this / rhs;
    return *this;
  }

  friend __device__ float16 copysign(float16 x, float16 y) {
    __half_raw x_raw_ = __half_raw(x.data_);
    __half_raw y_raw_ = __half_raw(y.data_);
    __half_raw ret_raw_;
    ret_raw_.x = (x_raw_.x & 0x7fffu) | (y_raw_.x & 0x8000u);
    return float16(ret_raw_);
  }

  // TODO(seberg): This is subtly off for infs, see also bfloat16 version.
  friend __device__ float16 nextafter(float16 x, float16 y) {
    __half_raw x_raw_ = __half_raw(x.data_);
    __half_raw y_raw_ = __half_raw(y.data_);
    __half_raw ret_raw_;
    if (!x.isfinite() || y.isnan()) {
      ret_raw_.x = nan;
    } else if (eq_nonan(x, y)) {
      ret_raw_.x = x_raw_.x;
    } else if (x.iszero()) {
      ret_raw_.x = (y_raw_.x & 0x8000u) + 1;
    } else if (!(x_raw_.x & 0x8000u)) {
      if (static_cast<signed short>(x_raw_.x) > static_cast<signed short>(y_raw_.x)) {
        ret_raw_.x = x_raw_.x - 1;
      } else {
        ret_raw_.x = x_raw_.x + 1;
      }
    } else if(!(y_raw_.x & 0x8000u) || (x_raw_.x & 0x7fffu) > (y_raw_.x & 0x7fffu)) {
      ret_raw_.x = x_raw_.x - 1;
    } else {
      ret_raw_.x = x_raw_.x + 1;
    }
    return float16(ret_raw_);
  }

private:
  static __device__ int eq_nonan(const float16 x, const float16 y) {
    __half_raw x_raw_ = __half_raw(x.data_);
    __half_raw y_raw_ = __half_raw(y.data_);
    return (x_raw_.x == y_raw_.x || ((x_raw_.x | y_raw_.x) & 0x7fff) == 0);
  }
};


__device__ float16 min(float16 x, float16 y) {
  return float16(min(float(x), float(y)));
}
__device__ float16 max(float16 x, float16 y) {
  return float16(max(float(x), float(y)));
}
__device__ float16 fmin(float16 x, float16 y) {
  return float16(fmin(float(x), float(y)));
}
__device__ float16 fmax(float16 x, float16 y) {
  return float16(fmax(float(x), float(y)));
}
__device__ int iszero(float16 x) {return x.iszero();}
__device__ int isnan(float16 x) {return x.isnan();}
__device__ int isinf(float16 x) {return x.isinf();}
__device__ int isfinite(float16 x) {return x.isfinite();}
__device__ int signbit(float16 x) {return x.signbit();}
