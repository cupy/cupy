#pragma once

#include "cupy/carray.cuh"
#include "cupy/cast.cuh"
#include "cupy/complex.cuh"
#include "cupy/float16.cuh"
#include "cupy/bfloat16.cuh"

#if defined(__HIPCC_RTC__) || defined(__HIPCC__)
#if !__has_include(<cuda/std/complex>)
#error "complex32 and bcomplex32 require installed libhipcxx headers on HIP."
#endif
#endif
#include <cuda/std/complex>

namespace cupy {
// Narrow through the real wrappers to share their rounding and HIP fallbacks.
template <typename From>
struct cast_impl<half, From> {
  __device__ static half apply(const From& v) {
    return cast<float16>(v)._as_native();
  }
};
template <typename From>
struct cast_impl<__nv_bfloat16, From> {
  __device__ static __nv_bfloat16 apply(const From& v) {
    return cast<bfloat16>(v)._as_native();
  }
};
template <>
struct cast_impl<float16, __nv_bfloat16> {
  __device__ static float16 apply(__nv_bfloat16 v) { return float16(float(v)); }
};
template <>
struct cast_impl<bfloat16, half> {
  __device__ static bfloat16 apply(half v) { return bfloat16(float(v)); }
};
template <typename T, typename From>
struct cast_impl<cuda::std::complex<T>, From> {
  __device__ static cuda::std::complex<T> apply(const From& v) {
    return cuda::std::complex<T>(cast<T>(v), T(0.0f));
  }
};
template <typename T, typename U>
struct cast_impl<cuda::std::complex<T>, thrust::complex<U>> {
  __device__ static cuda::std::complex<T> apply(const thrust::complex<U>& v) {
    return cuda::std::complex<T>(cast<T>(v.real()), cast<T>(v.imag()));
  }
};
template <typename T, typename U>
struct cast_impl<cuda::std::complex<T>, cuda::std::complex<U>> {
  __device__ static cuda::std::complex<T> apply(const cuda::std::complex<U>& v) {
    return cuda::std::complex<T>(cast<T>(v.real()), cast<T>(v.imag()));
  }
};
template <typename T, typename U>
struct cast_impl<thrust::complex<T>, cuda::std::complex<U>> {
  __device__ static thrust::complex<T> apply(const cuda::std::complex<U>& v) {
    return thrust::complex<T>(T(v.real()), T(v.imag()));
  }
};
// Keep the compiler workaround local to CuPy's conjugation call sites.
template <typename T>
__device__ cuda::std::complex<T> conj(const cuda::std::complex<T>& z) {
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1305)
  return cuda::std::complex<T>(T(float(z.real())), T(-float(z.imag())));
#else
  return cuda::std::conj(z);
#endif
}
}  // namespace cupy

// CuPy-specific math helpers; standard complex math is provided by CCCL/ADL.
#define CUPY_NARROW_COMPLEX_HELPER(NAME) \
  template <typename T> \
  __device__ cuda::std::complex<T> NAME(const cuda::std::complex<T>& z) { \
    return cupy::cast<cuda::std::complex<T>>( \
        ::NAME(cupy::cast<thrust::complex<float>>(z))); \
  }
CUPY_NARROW_COMPLEX_HELPER(log1p)
CUPY_NARROW_COMPLEX_HELPER(log2)
CUPY_NARROW_COMPLEX_HELPER(expm1)
CUPY_NARROW_COMPLEX_HELPER(rint)
#undef CUPY_NARROW_COMPLEX_HELPER

#define CUPY_NARROW_COMPLEX_MINMAX(NAME) \
  template <typename T> \
  __device__ cuda::std::complex<T> NAME( \
      const cuda::std::complex<T>& a, const cuda::std::complex<T>& b) { \
    return cupy::cast<cuda::std::complex<T>>(::NAME( \
        cupy::cast<thrust::complex<float>>(a), \
        cupy::cast<thrust::complex<float>>(b))); \
  }
CUPY_NARROW_COMPLEX_MINMAX(min)
CUPY_NARROW_COMPLEX_MINMAX(max)
#undef CUPY_NARROW_COMPLEX_MINMAX

template <typename T>
__device__ bool isnan(const cuda::std::complex<T>& z) {
  return isnan(float(z.real())) || isnan(float(z.imag()));
}
template <typename T>
__device__ bool isinf(const cuda::std::complex<T>& z) {
  return isinf(float(z.real())) || isinf(float(z.imag()));
}
template <typename T>
__device__ bool isfinite(const cuda::std::complex<T>& z) {
  return isfinite(float(z.real())) && isfinite(float(z.imag()));
}
template <typename T>
__device__ bool iszero(const cuda::std::complex<T>& z) {
  return z == cuda::std::complex<T>();
}
