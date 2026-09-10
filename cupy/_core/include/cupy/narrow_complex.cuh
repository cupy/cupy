#pragma once

#include "cupy/carray.cuh"
#include "cupy/complex.cuh"

#if defined(__HIPCC_RTC__) || defined(__HIPCC__)
#if !__has_include(<cuda/std/complex>)
#error "complex32 and bcomplex32 require installed libhipcxx headers on HIP; <cuda/std/complex> was not found."
#endif
#endif
#include <cuda/std/complex>
#include <cuda/std/type_traits>

// Shared implementation of the narrow complex types (`complex32` and
// `bcomplex32`, see complex32.cuh and bcomplex32.cuh). CCCL owns the native
// narrow representation and chooses the arithmetic precision for its math.

namespace cupy {

template <typename T>
class alignas(2 * sizeof(T)) narrow_complex {
public:
  typedef T value_type;
  typedef typename T::native_type native_type;
  typedef cuda::std::complex<native_type> complex_type;

private:
  complex_type value_;

public:
  // Note that this zeroes: `narrow_complex<T>()` is used as the zero value
  // when casting to bool (see `fix_cast_expr` in _kernel.pyx).
  __device__ narrow_complex() : value_(native_type(0.0f), native_type(0.0f)) {}
  __device__ narrow_complex(float re)
      : value_(native_type(re), native_type(0.0f)) {}
  __device__ narrow_complex(float re, float im)
      : value_(native_type(re), native_type(im)) {}
  __device__ narrow_complex(const complex_type &z) : value_(z) {}
  __device__ narrow_complex(const thrust::complex<float> &z)
      : narrow_complex(z.real(), z.imag()) {}
  __device__ narrow_complex(const cuda::std::complex<float> &z)
      : value_(z) {}

  // Use the component constructors to preserve their rounding, including
  // the HIP bfloat16 fallback, without an intermediate float conversion.
  // Explicit constructors from other numeric types
  template <typename U>
  explicit __device__ narrow_complex(const narrow_complex<U> &z)
      : narrow_complex(z.real(), z.imag()) {}

  explicit __device__ narrow_complex(bool v) : narrow_complex(float(v)) {}
  explicit __device__ narrow_complex(double v)
      : value_(T(v)._as_native(), native_type(0.0f)) {}
  explicit __device__ narrow_complex(int v)
      : value_(T(v)._as_native(), native_type(0.0f)) {}
  explicit __device__ narrow_complex(unsigned int v)
      : value_(T(v)._as_native(), native_type(0.0f)) {}
  explicit __device__ narrow_complex(long long v)
      : value_(T(v)._as_native(), native_type(0.0f)) {}
  explicit __device__ narrow_complex(unsigned long long v)
      : value_(T(v)._as_native(), native_type(0.0f)) {}
  explicit __device__ narrow_complex(const thrust::complex<double> &z)
      : value_(T(z.real())._as_native(), T(z.imag())._as_native()) {}

  __device__ operator thrust::complex<float>() const {
    return thrust::complex<float>(real(), imag());
  }

  // `thrust::complex<double>` can only be reached via a second user defined
  // conversion, which C++ does not do, so provide it directly.
  __device__ operator thrust::complex<double>() const {
    return thrust::complex<double>(real(), imag());
  }

  // Spelled out version of the above for use where an implicit conversion
  // would be ambiguous or is not considered at all.
  __device__ cuda::std::complex<float> as_complex() const {
    return cuda::std::complex<float>(value_);
  }

  __device__ const complex_type& _as_native() const { return value_; }

  __device__ T real() const { return T(value_.real()); }
  __device__ T imag() const { return T(value_.imag()); }

  // Generally allow assignments if explicit conversion is available
  // We may want a better solution for this (e.g. fix kernels to explicitly
  // convert)
  narrow_complex& operator=(const narrow_complex&) = default;

  template <typename U>
  __device__ narrow_complex& operator=(const U &rhs) {
    *this = static_cast<narrow_complex>(rhs);
    return *this;
  }

  template <typename U>
  __device__ narrow_complex& operator+=(const U &rhs) {
    *this = *this + rhs;
    return *this;
  }

  template <typename U>
  __device__ narrow_complex& operator-=(const U &rhs) {
    *this = *this - rhs;
    return *this;
  }

  template <typename U>
  __device__ narrow_complex& operator*=(const U &rhs) {
    *this = *this * rhs;
    return *this;
  }

  template <typename U>
  __device__ narrow_complex& operator/=(const U &rhs) {
    *this = *this / rhs;
    return *this;
  }

  // Special value checking methods
  __device__ int iszero() const {
    return T(value_.real()).iszero() && T(value_.imag()).iszero();
  }
  __device__ int isnan() const {
    return T(value_.real()).isnan() || T(value_.imag()).isnan();
  }
  __device__ int isinf() const {
    return T(value_.real()).isinf() || T(value_.imag()).isinf();
  }
  __device__ int isfinite() const {
    return T(value_.real()).isfinite() && T(value_.imag()).isfinite();
  }
};


template <typename T>
__device__ narrow_complex<T> operator+(const narrow_complex<T> &z) {
  return z;
}

template <typename T>
__device__ narrow_complex<T> operator-(const narrow_complex<T> &z) {
  return narrow_complex<T>(-z._as_native());
}

// The backend complex operators are templates, so they are never found for
// a `narrow_complex` operand (no implicit conversion happens during template
// argument deduction).  Spell out the overloads we need instead.
#define CUPY_NARROW_COMPLEX_BINARY_OP(OP)                                  \
  template <typename T>                                                    \
  __device__ narrow_complex<T> operator OP(                                \
      const narrow_complex<T> &a, const narrow_complex<T> &b) {            \
    return narrow_complex<T>(                                              \
        a._as_native() OP b._as_native());                                 \
  }                                                                        \
  template <typename T>                                                    \
  __device__ narrow_complex<T> operator OP(                                \
      const narrow_complex<T> &a, const thrust::complex<float> &b) {       \
    return narrow_complex<T>(a.as_complex() OP                             \
        cuda::std::complex<float>(b.real(), b.imag()));                    \
  }                                                                        \
  template <typename T>                                                    \
  __device__ narrow_complex<T> operator OP(                                \
      const thrust::complex<float> &a, const narrow_complex<T> &b) {       \
    return narrow_complex<T>(                                              \
        cuda::std::complex<float>(a.real(), a.imag()) OP b.as_complex());  \
  }                                                                        \
  template <typename T>                                                    \
  __device__ narrow_complex<T> operator OP(                                \
      const narrow_complex<T> &a, float b) {                               \
    return narrow_complex<T>(                                              \
        a.as_complex() OP cuda::std::complex<float>(b));                   \
  }                                                                        \
  template <typename T>                                                    \
  __device__ narrow_complex<T> operator OP(                                \
      float a, const narrow_complex<T> &b) {                               \
    return narrow_complex<T>(                                              \
        cuda::std::complex<float>(a) OP b.as_complex());                   \
  }

CUPY_NARROW_COMPLEX_BINARY_OP(+)
CUPY_NARROW_COMPLEX_BINARY_OP(-)
CUPY_NARROW_COMPLEX_BINARY_OP(*)
CUPY_NARROW_COMPLEX_BINARY_OP(/)

#undef CUPY_NARROW_COMPLEX_BINARY_OP

// Delegate matching types to native complex equality. Mixed comparisons
// retain the precision of the other operand.
#define CUPY_NARROW_COMPLEX_EQUALITY_OP(OP, NEGATE)                        \
  template <typename T>                                                    \
  __device__ bool operator OP(                                             \
      const narrow_complex<T> &a, const narrow_complex<T> &b) {            \
    return NEGATE(a._as_native() == b._as_native());                       \
  }                                                                        \
  template <typename T, typename U>                                        \
  __device__ bool operator OP(                                             \
      const narrow_complex<T> &a, const thrust::complex<U> &b) {           \
    return NEGATE(a.real() == b.real() && a.imag() == b.imag());           \
  }                                                                        \
  template <typename T, typename U>                                        \
  __device__ bool operator OP(                                             \
      const thrust::complex<U> &a, const narrow_complex<T> &b) {           \
    return NEGATE(a.real() == b.real() && a.imag() == b.imag());           \
  }                                                                        \
  template <typename T, typename U,                                        \
      typename = typename cuda::std::enable_if<                            \
          cuda::std::is_convertible<U, double>::value>::type>              \
  __device__ bool operator OP(const narrow_complex<T> &a, U b) {           \
    return NEGATE(a.real() == b && a.imag() == 0.0f);                      \
  }                                                                        \
  template <typename T, typename U,                                        \
      typename = typename cuda::std::enable_if<                            \
          cuda::std::is_convertible<U, double>::value>::type>              \
  __device__ bool operator OP(U a, const narrow_complex<T> &b) {           \
    return NEGATE(a == b.real() && b.imag() == 0.0f);                      \
  }

CUPY_NARROW_COMPLEX_EQUALITY_OP(==, )
CUPY_NARROW_COMPLEX_EQUALITY_OP(!=, !)

#undef CUPY_NARROW_COMPLEX_EQUALITY_OP

template <typename T>
__device__ T real(const narrow_complex<T> &z) {
  return z.real();
}

template <typename T>
__device__ T imag(const narrow_complex<T> &z) {
  return z.imag();
}

template <typename T>
__device__ float abs(const narrow_complex<T> &z) {
  // Keep real-valued helpers in float32: callers such as sign() use the
  // magnitude as an intermediate that need not fit in the component type.
  return cuda::std::abs(z.as_complex());
}

template <typename T>
__device__ float arg(const narrow_complex<T> &z) {
  return cuda::std::arg(z.as_complex());
}

template <typename T>
__device__ float norm(const narrow_complex<T> &z) {
  return cuda::std::norm(z.as_complex());
}

template <typename T>
__device__ narrow_complex<T> conj(const narrow_complex<T> &z) {
#if defined(__CUDACC_VER_MAJOR__) &&                                       \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1305)
  // Some older CUDA versions might drop component negation before packed
  // multiplication. Conservatively use this workaround before CUDA 13.5.
  // Negating the float component is exact and avoids the issue in fusion.
  return narrow_complex<T>(z.real(), -z.imag());
#else
  return narrow_complex<T>(cuda::std::conj(z._as_native()));
#endif
}

// Elementwise functions use CCCL's native narrow complex overloads.
#define CUPY_NARROW_COMPLEX_UNARY_FUNC(NAME)                               \
  template <typename T>                                                    \
  __device__ narrow_complex<T> NAME(const narrow_complex<T> &z) {          \
    return narrow_complex<T>(cuda::std::NAME(z._as_native()));             \
  }

CUPY_NARROW_COMPLEX_UNARY_FUNC(sqrt)
CUPY_NARROW_COMPLEX_UNARY_FUNC(exp)
CUPY_NARROW_COMPLEX_UNARY_FUNC(log)
CUPY_NARROW_COMPLEX_UNARY_FUNC(log10)
CUPY_NARROW_COMPLEX_UNARY_FUNC(sin)
CUPY_NARROW_COMPLEX_UNARY_FUNC(cos)
CUPY_NARROW_COMPLEX_UNARY_FUNC(tan)
CUPY_NARROW_COMPLEX_UNARY_FUNC(sinh)
CUPY_NARROW_COMPLEX_UNARY_FUNC(cosh)
CUPY_NARROW_COMPLEX_UNARY_FUNC(tanh)
CUPY_NARROW_COMPLEX_UNARY_FUNC(asin)
CUPY_NARROW_COMPLEX_UNARY_FUNC(acos)
CUPY_NARROW_COMPLEX_UNARY_FUNC(atan)
CUPY_NARROW_COMPLEX_UNARY_FUNC(asinh)
CUPY_NARROW_COMPLEX_UNARY_FUNC(acosh)
CUPY_NARROW_COMPLEX_UNARY_FUNC(atanh)

#undef CUPY_NARROW_COMPLEX_UNARY_FUNC

// CuPy's helpers still operate on its legacy complex type.
#define CUPY_NARROW_COMPLEX_UNARY_CUPY_FUNC(NAME)                          \
  template <typename T>                                                    \
  __device__ narrow_complex<T> NAME(const narrow_complex<T> &z) {          \
    return narrow_complex<T>(::NAME(                                       \
        static_cast<thrust::complex<float>>(z)));                          \
  }

CUPY_NARROW_COMPLEX_UNARY_CUPY_FUNC(log1p)
CUPY_NARROW_COMPLEX_UNARY_CUPY_FUNC(log2)
CUPY_NARROW_COMPLEX_UNARY_CUPY_FUNC(expm1)
CUPY_NARROW_COMPLEX_UNARY_CUPY_FUNC(rint)

#undef CUPY_NARROW_COMPLEX_UNARY_CUPY_FUNC

template <typename T>
__device__ narrow_complex<T> pow(
    const narrow_complex<T> &x, const narrow_complex<T> &y) {
  return narrow_complex<T>(cuda::std::pow(
      x._as_native(), y._as_native()));
}

template <typename T>
__device__ narrow_complex<T> pow(const narrow_complex<T> &x, float y) {
  return narrow_complex<T>(cuda::std::pow(x.as_complex(), y));
}

template <typename T>
__device__ narrow_complex<T> pow(float x, const narrow_complex<T> &y) {
  return narrow_complex<T>(cuda::std::pow(x, y.as_complex()));
}

// Lexicographic min/max with NumPy's NaN handling, see cupy/complex.cuh
template <typename T>
__device__ narrow_complex<T> min(
    const narrow_complex<T> &x, const narrow_complex<T> &y) {
  return narrow_complex<T>(::min(static_cast<thrust::complex<float>>(x),
                                static_cast<thrust::complex<float>>(y)));
}

template <typename T>
__device__ narrow_complex<T> max(
    const narrow_complex<T> &x, const narrow_complex<T> &y) {
  return narrow_complex<T>(::max(static_cast<thrust::complex<float>>(x),
                                static_cast<thrust::complex<float>>(y)));
}

// Special value checking functions (free functions for compatibility)
template <typename T>
__device__ int iszero(const narrow_complex<T> &z) {
  return z.iszero();
}

template <typename T>
__device__ int isnan(const narrow_complex<T> &z) {
  return z.isnan();
}

template <typename T>
__device__ int isinf(const narrow_complex<T> &z) {
  return z.isinf();
}

template <typename T>
__device__ int isfinite(const narrow_complex<T> &z) {
  return z.isfinite();
}

}  // namespace cupy
