#include "cupy_thrust.h"
#include <cupy/type_dispatcher.cuh>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>
#include <thrust/execution_policy.h>
#include <new>
#include <memory>
#include <type_traits>

#if defined(CUPY_USE_HIP)
#include <thrust/functional.h>
#include <hip/hip_bf16.h>
namespace cupy_thrust_cmp = thrust;
using thrust_bfloat16 = __hip_bfloat16;
#else
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda_bf16.h>
namespace cupy_thrust_cmp = ::cuda::std;
using thrust_bfloat16 = __nv_bfloat16;
#endif

#if !defined(CUPY_USE_HIP)
#include <cub/block/radix_rank_sort_operations.cuh>

// CUB's radix sort ranks NaNs by their bits, so NaNs with the sign bit set would sort first;
// NumPy puts every NaN last. CUB already folds -0.0 onto +0.0 when extracting digits; this also
// folds every NaN onto the largest key (rank only, bits kept). Ascending only: descending sorts
// pad partial tiles with the smallest key, which this would fold onto the largest, so descending
// float sorts flip sign bits and sort ascending instead (see flip_sign_bit).
#if CCCL_VERSION != 3005000
#error "Revalidate the NaN-last radix-sort digit extractor for this CCCL version"
#endif
CUB_NAMESPACE_BEGIN
#define CUPY_NAN_LAST_DIGIT_EXTRACTOR(T, INF_BITS)                                         \
template <>                                                                                \
struct BaseDigitExtractor<T, true> {                                                       \
    using TraitsT = Traits<T>;                                                             \
    using UnsignedBits = typename TraitsT::UnsignedBits;                                   \
    static _CCCL_HOST_DEVICE _CCCL_FORCEINLINE UnsignedBits ProcessFloatMinusZero(UnsignedBits key) { \
        constexpr UnsignedBits sign = UnsignedBits(1) << (8 * sizeof(UnsignedBits) - 1);  \
        const UnsignedBits pos_inf = TraitsT::TwiddleIn(UnsignedBits(INF_BITS));           \
        const UnsignedBits neg_inf = TraitsT::TwiddleIn(UnsignedBits(INF_BITS) | sign);    \
        if (key > pos_inf || key < neg_inf) {                                              \
            return ~UnsignedBits(0);                                                       \
        }                                                                                  \
        return key == TraitsT::TwiddleIn(sign) ? TraitsT::TwiddleIn(0) : key;              \
    }                                                                                      \
};
CUPY_NAN_LAST_DIGIT_EXTRACTOR(float, 0x7f800000u)
CUPY_NAN_LAST_DIGIT_EXTRACTOR(double, 0x7ff0000000000000ull)
#undef CUPY_NAN_LAST_DIGIT_EXTRACTOR
CUB_NAMESPACE_END
#endif  // !defined(CUPY_USE_HIP)

// Keep bfloat16 instantiations local to Thrust: dtype_dispatcher is also
// used by CUB operations that do not yet support this dtype.
template <class functor_t, typename... Ts>
void thrust_dtype_dispatcher(int dtype_id, functor_t f, Ts&&... args) {
    if (dtype_id == CUPY_TYPE_BFLOAT16) {
        return f.template operator()<thrust_bfloat16>(std::forward<Ts>(args)...);
    }
    return dtype_dispatcher(dtype_id, f, std::forward<Ts>(args)...);
}


#if CUPY_USE_HIP
typedef hipStream_t cudaStream_t;
namespace cuda {
    using thrust::hip::par_nosync;
}
#else // #if CUPY_USE_HIP
namespace cuda {
    using thrust::cuda::par_nosync;
}
#endif // #if CUPY_USE_HIP


extern "C" char *cupy_malloc(void *, size_t);
extern "C" int cupy_free(void *, char *);


class cupy_allocator {
private:
    void* memory;

public:
    typedef char value_type;

    cupy_allocator(void* memory) : memory(memory) {}

    char *allocate(size_t num_bytes) {
        if (num_bytes == 0) return nullptr;
        // cupy_malloc returns NULL on out-of-memory (see thrust.pyx).
        // Without this check thrust would sort into a NULL workspace
        // and produce corrupt results (cupy/cupy#9894).
        char *ptr = cupy_malloc(memory, num_bytes);
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        return ptr;
    }

    void deallocate(char *ptr, size_t n) {
        cupy_free(memory, ptr);
    }
};


/*
 * ------------------------------------- Minimum boilerplate for NumPy compatibility --------------------------------------
 * We need a specialized operator< here in order to match the NumPy behavior:
 * "The sort order for complex numbers is lexicographic. If both the real and imaginary parts are non-nan then the order is
 * determined by the real parts except when they are equal, in which case the order is determined by the imaginary parts.
 *
 * In numpy versions >= 1.4.0 nan values are sorted to the end. The extended sort order is:
 *     Real: [R, nan]
 *     Complex: [R + Rj, R + nanj, nan + Rj, nan + nanj]
 * where R is a non-nan real value. Complex values with the same nan placements are sorted according to the non-nan part if
 * it exists. Non-nan values are sorted as before."
 * Ref: https://numpy.org/doc/stable/reference/generated/numpy.sort.html
 *
 * NumPy sorts NaN to the end for both directions, so descending flips only the comparison
 * between two non-NaN values and reuses all of the NaN placement above.
 */

#if ((__CUDACC_VER_MAJOR__ > 9 || (__CUDACC_VER_MAJOR__ == 9 && __CUDACC_VER_MINOR__ == 2)) \
&& (__CUDA_ARCH__ >= 530 || !defined(__CUDA_ARCH__))) || (defined(__HIPCC__) || defined(CUPY_USE_HIP))
    #define ENABLE_HALF
#endif

#ifdef ENABLE_HALF
__host__ __device__ __forceinline__ bool isnan(const __half& x) {
    #if (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))
    return __hisnan(x);
    #else
    return false;  // This will never be called on the host
    #endif
}
#endif // ENABLE_HALF

__host__ __device__ __forceinline__ bool isnan(const thrust_bfloat16& x) {
    return __hisnan(x);
}

template <bool Descending, typename T>
__host__ __device__ __forceinline__ constexpr
static bool real_cmp(const T& lhs, const T& rhs) {
#if  (defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))
    if (isnan(lhs)) {
        return false;
    } else if (isnan(rhs)) {
        return true;
    } else {
        return Descending ? (rhs < lhs) : (lhs < rhs);
    }
#else
    return false;  // This will be never executed in the host
#endif
}

template <bool Descending, typename T>
__host__ __device__ __forceinline__ constexpr
static bool tuple_cmp(const thrust::tuple<size_t, T>& lhs,
		 const thrust::tuple<size_t, T>& rhs) {
    const size_t& lhs_k = thrust::get<0>(lhs);
    const size_t& rhs_k = thrust::get<0>(rhs);
    const T& lhs_v = thrust::get<1>(lhs);
    const T& rhs_v = thrust::get<1>(rhs);

    // tuple's comparison rule: compare the 1st member, then 2nd, then 3rd, ...,
    // which should be respected. The segment key (row index) always sorts
    // ascending to keep rows grouped correctly; only the within-row value
    // comparison flips with Descending.
    if (lhs_k < rhs_k) {
        return true;
    } else if (lhs_k == rhs_k) {
        // same key, compare values
        // note that we can't rely on native operator< due to NaN, so we rely on our custom comparison object
        return real_cmp<Descending>(lhs_v, rhs_v);
    } else {
        return false;
    }
}

/*
 * ********** complex numbers **********
 * We need a custom comparator because we can't overload operator< for complex numbers...
 */

template <bool Descending, typename T>
__host__ __device__ __forceinline__ constexpr
static bool complex_cmp(const T& lhs, const T& rhs) {
    const bool lhsRe = isnan(lhs.real());
    const bool lhsIm = isnan(lhs.imag());
    const bool rhsRe = isnan(rhs.real());
    const bool rhsIm = isnan(rhs.imag());

    // neither side has nan
    if (!lhsRe && !lhsIm && !rhsRe && !rhsIm) {
        return Descending ? (rhs < lhs) : (lhs < rhs);
    }

    // one side has nan, and the other does not: nan placement is the same
    // regardless of sort direction
    if (!lhsRe && !lhsIm && (rhsRe || rhsIm)) {
        return true;
    }
    if ((lhsRe || lhsIm) && !rhsRe && !rhsIm) {
        return false;
    }

    // pick 2 from 3 possibilities (R + nanj, nan + Rj, nan + nanj): same
    // relative ordering regardless of sort direction
    if (lhsRe && !rhsRe) {
        return false;
    }
    if (!lhsRe && rhsRe) {
        return true;
    }
    if (lhsIm && !rhsIm) {
        return false;
    }
    if (!lhsIm && rhsIm) {
        return true;
    }

    // pick 1 from 3 and compare the numerical values (nan+nan*I compares to itself as false)
    if (Descending) {
        return (((lhsIm && rhsIm) && (rhs.real() < lhs.real())) || ((lhsRe && rhsRe) && (rhs.imag() < lhs.imag())));
    } else {
        return (((lhsIm && rhsIm) && (lhs.real() < rhs.real())) || ((lhsRe && rhsRe) && (lhs.imag() < rhs.imag())));
    }
}

// Comparison operator for the requested direction. Types whose order depends on NaN placement
// are specialized below, everything else uses the backend's less/greater functors.
template <typename T, bool Descending>
struct select_cmp {
    using type = std::conditional_t<Descending, cupy_thrust_cmp::greater<T>, cupy_thrust_cmp::less<T>>;
};

// We use tuple_desc_cmp for multi-dimensional sorts where the first entry is the row index.
// So even for a descending sort, the row index is still compared first and ascending.
// (For NaN-aware types, we have specializations below.)
template <typename T>
struct tuple_desc_cmp {
    __host__ __device__ __forceinline__ constexpr
    bool operator() (
        const thrust::tuple<size_t, T>& lhs, const thrust::tuple<size_t, T>& rhs) const {
        const size_t& lhs_k = thrust::get<0>(lhs);
        const size_t& rhs_k = thrust::get<0>(rhs);
        if (lhs_k != rhs_k) {
            return lhs_k < rhs_k;
        }
        return thrust::get<1>(rhs) < thrust::get<1>(lhs);
    }
};

// Tuple sorts cannot use greater for descending: that would also reverse
// the segment-key order and scramble rows. Keep keys ascending; flip values only.
template <typename T, bool Descending>
struct select_cmp<thrust::tuple<size_t, T>, Descending> {
    using type = std::conditional_t<Descending, tuple_desc_cmp<T>,
                                    cupy_thrust_cmp::less<thrust::tuple<size_t, T>>>;
};

// complex numbers

template <bool Descending>
struct select_cmp<complex<float>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const complex<float>& lhs, const complex<float>& rhs) const {
            return complex_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<complex<double>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const complex<double>& lhs, const complex<double>& rhs) const {
            return complex_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<thrust::tuple<size_t, complex<float>>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const thrust::tuple<size_t, complex<float>>& lhs, const thrust::tuple<size_t, complex<float>>& rhs) const {
            return tuple_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<thrust::tuple<size_t, complex<double>>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const thrust::tuple<size_t, complex<double>>& lhs, const thrust::tuple<size_t, complex<double>>& rhs) const {
            return tuple_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<thrust::tuple<size_t, float>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const thrust::tuple<size_t, float>& lhs, const thrust::tuple<size_t, float>& rhs) const {
            return tuple_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<thrust::tuple<size_t, double>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const thrust::tuple<size_t, double>& lhs, const thrust::tuple<size_t, double>& rhs) const {
            return tuple_cmp<Descending>(lhs, rhs);
        }
    };
};

// floating points

template <bool Descending>
struct select_cmp<float, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (const float& lhs, const float& rhs) const {
            return real_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<double, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (const double& lhs, const double& rhs) const {
            return real_cmp<Descending>(lhs, rhs);
        }
    };
};

#ifdef ENABLE_HALF
template <bool Descending>
struct select_cmp<__half, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (const __half& lhs, const __half& rhs) const {
            return real_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<thrust::tuple<size_t, __half>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const thrust::tuple<size_t, __half>& lhs, const thrust::tuple<size_t, __half>& rhs) const {

            return tuple_cmp<Descending>(lhs, rhs);
        }
    };
};
#endif  // ENABLE_HALF

template <bool Descending>
struct select_cmp<thrust_bfloat16, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (const thrust_bfloat16& lhs,
                         const thrust_bfloat16& rhs) const {
            return real_cmp<Descending>(lhs, rhs);
        }
    };
};

template <bool Descending>
struct select_cmp<thrust::tuple<size_t, thrust_bfloat16>, Descending> {
    struct type {
        __host__ __device__ __forceinline__ constexpr
        bool operator() (
            const thrust::tuple<size_t, thrust_bfloat16>& lhs,
            const thrust::tuple<size_t, thrust_bfloat16>& rhs) const {
            return tuple_cmp<Descending>(lhs, rhs);
        }
    };
};

/*
 * -------------------------------------------------- end of boilerplate --------------------------------------------------
 */


// Comparator for a 1-D sort. Ascending floats use the backend's less to allow radix sort, which
// puts every NaN last through the digit extractor above. This only holds when thrust sorts the
// values themselves; a comparison sort needs the NaN aware select_cmp. On CUDA, descending
// float sorts do not use this; they go through flip_sign_bit below.
template <typename T, bool Descending>
using direct_cmp_t = std::conditional_t<
    !Descending && std::is_floating_point<T>::value,
    cupy_thrust_cmp::less<T>,
    typename select_cmp<T, Descending>::type>;

// Comparator for a segmented (multi-dimensional) sort, which zips a row index onto each value.
template <typename T, bool Descending>
using segment_cmp_t = typename select_cmp<thrust::tuple<size_t, T>, Descending>::type;


#if !defined(CUPY_USE_HIP)
template <bool Descending>
struct bfloat16_sort_key {
    __device__ __forceinline__
    unsigned short operator()(const thrust_bfloat16& value) const {
        unsigned short bits = __bfloat16_as_ushort(value);
        unsigned short magnitude = bits & 0x7fff;
        // All NaNs compare equal and sort last in either direction.
        if (magnitude > 0x7f80) {
            return 0xffff;
        }
        // Both zeros compare equal. Sort keys only: retain original value bits.
        unsigned short key = magnitude == 0 ? 0x8000 :
                             (bits & 0x8000) ? static_cast<unsigned short>(~bits) :
                                               bits ^ 0x8000;
        return Descending ? static_cast<unsigned short>(~key) : key;
    }
};

// Generate radix-sortable keys while retaining stable NaN/zero ordering and
// original bf16 payloads. Values are either the original elements or indices.
template <bool Descending, typename ValuesIterator>
void bfloat16_radix_sort(thrust::device_ptr<thrust_bfloat16> data_first,
                        ValuesIterator values_first, ptrdiff_t size,
                        cudaStream_t stream, cupy_allocator& alloc) {
    if (size <= 1) {
        return;
    }
    size_t bytes = static_cast<size_t>(size) * sizeof(unsigned short);
    auto release = [&](char* ptr) { alloc.deallocate(ptr, bytes); };
    std::unique_ptr<char, decltype(release)> storage(alloc.allocate(bytes), release);
    auto keys_first = thrust::device_pointer_cast(
        reinterpret_cast<unsigned short*>(storage.get()));
    auto policy = cuda::par_nosync(alloc).on(stream);
    thrust::transform(policy, data_first, data_first + size, keys_first,
                      bfloat16_sort_key<Descending>{});
    thrust::stable_sort_by_key(policy, keys_first, keys_first + size,
                               values_first, cupy_thrust_cmp::less<unsigned short>{});
}

// A descending float sort is an ascending one on sign-flipped values: ties keep their input
// order and NaNs stay NaNs, so the radix sort above still puts them last. Flip the bits rather
// than negate, since negation may not preserve NaN sign or payload on the GPU.
struct flip_sign_bit {
    __device__ __forceinline__ float operator()(float x) const {
        return __uint_as_float(__float_as_uint(x) ^ 0x80000000u);
    }
    __device__ __forceinline__ double operator()(double x) const {
        return __longlong_as_double(
            __double_as_longlong(x) ^ static_cast<long long>(0x8000000000000000ull));
    }
};
#endif


/*
 * sort
 */

template <bool Descending>
struct _sort {
    template <typename T>
    __forceinline__ void operator()(void *data_start, size_t *keys_start,
                                    const std::vector<ptrdiff_t>& shape, intptr_t stream,
                                    void* memory) {
        size_t ndim = shape.size();
        ptrdiff_t size;
        thrust::device_ptr<T> dp_data_first, dp_data_last;
        thrust::device_ptr<size_t> dp_keys_first, dp_keys_last;
        cudaStream_t stream_ = (cudaStream_t)stream;
        cupy_allocator alloc(memory);

        // Compute the total size of the array.
        size = shape[0];
        for (size_t i = 1; i < ndim; ++i) {
            size *= shape[i];
        }

        dp_data_first = thrust::device_pointer_cast(static_cast<T*>(data_start));
        dp_data_last  = thrust::device_pointer_cast(static_cast<T*>(data_start) + size);

        if (ndim == 1) {
            #if !defined(CUPY_USE_HIP)
            if constexpr (std::is_same<T, thrust_bfloat16>::value) {
                return bfloat16_radix_sort<Descending>(
                    dp_data_first, dp_data_first, size, stream_, alloc);
            } else if constexpr (Descending && std::is_floating_point<T>::value) {
                auto policy = cuda::par_nosync(alloc).on(stream_);
                transform(policy, dp_data_first, dp_data_last, dp_data_first, flip_sign_bit{});
                stable_sort(policy, dp_data_first, dp_data_last, cupy_thrust_cmp::less<T>{});
                transform(policy, dp_data_first, dp_data_last, dp_data_first, flip_sign_bit{});
            } else
            #endif
            {
                stable_sort(cuda::par_nosync(alloc).on(stream_), dp_data_first, dp_data_last,
                            direct_cmp_t<T, Descending>{});
            }
        } else {
            // Generate key indices.
            dp_keys_first = thrust::device_pointer_cast(keys_start);
            dp_keys_last  = thrust::device_pointer_cast(keys_start + size);
            transform(cuda::par_nosync(alloc).on(stream_),
                      #ifdef __HIP_PLATFORM_HCC__
                      rocprim::make_counting_iterator<size_t>(0),
                      rocprim::make_counting_iterator<size_t>(size),
                      rocprim::make_constant_iterator<ptrdiff_t>(shape[ndim-1]),
                      #else
                      thrust::make_counting_iterator<size_t>(0),
                      thrust::make_counting_iterator<size_t>(size),
                      cuda::make_constant_iterator<ptrdiff_t>(shape[ndim-1]),
                      #endif
                      dp_keys_first,
                      cupy_thrust_cmp::divides<size_t>());

            stable_sort(
                cuda::par_nosync(alloc).on(stream_),
                make_zip_iterator(dp_keys_first, dp_data_first),
                make_zip_iterator(dp_keys_last, dp_data_last),
                segment_cmp_t<T, Descending>{});
        }
    }
};


/*
 * lexsort
 */

template <typename T>
class elem_less {
public:
    elem_less(const T *data):_data(data) {}
    __device__ __forceinline__ bool operator()(size_t i, size_t j) const {
        return typename select_cmp<T, false>::type{}(_data[i], _data[j]);
    }
private:
    const T *_data;
};

struct _lexsort {
    template <typename T>
    __forceinline__ void operator()(size_t *idx_start, void *keys_start, size_t k,
                                    size_t n, intptr_t stream, void *memory) {
        /* idx_start is the beginning of the output array where the indexes that
           would sort the data will be placed. The original contents of idx_start
           will be destroyed. */
        thrust::device_ptr<size_t> dp_first = thrust::device_pointer_cast(idx_start);
        thrust::device_ptr<size_t> dp_last  = thrust::device_pointer_cast(idx_start + n);
        cudaStream_t stream_ = (cudaStream_t)stream;
        cupy_allocator alloc(memory);
        sequence(cuda::par_nosync(alloc).on(stream_), dp_first, dp_last);
        for (size_t i = 0; i < k; ++i) {
            T *key_start = static_cast<T*>(keys_start) + i * n;
            stable_sort(
                cuda::par_nosync(alloc).on(stream_),
                dp_first,
                dp_last,
                elem_less<T>(key_start)
            );
        }
    }
};


/*
 * argsort
 */

template <bool Descending>
struct _argsort {
    template <typename T>
    __forceinline__ void operator()(size_t *idx_start, void *data_start,
                                    void *keys_start,
                                    const std::vector<ptrdiff_t>& shape,
                                    intptr_t stream, void *memory) {
        /* idx_start is the beginning of the output array where the indexes that
           would sort the data will be placed. The original contents of idx_start
           will be destroyed. */

        size_t ndim = shape.size();
        ptrdiff_t size;
        cudaStream_t stream_ = (cudaStream_t)stream;
        cupy_allocator alloc(memory);

        thrust::device_ptr<size_t> dp_idx_first, dp_idx_last;
        thrust::device_ptr<T> dp_data_first, dp_data_last;
        thrust::device_ptr<size_t> dp_keys_first, dp_keys_last;

        // Compute the total size of the data array.
        size = shape[0];
        for (size_t i = 1; i < ndim; ++i) {
            size *= shape[i];
        }

        // Cast device pointers of data.
        dp_data_first = thrust::device_pointer_cast(static_cast<T*>(data_start));
        dp_data_last  = thrust::device_pointer_cast(static_cast<T*>(data_start) + size);

        // Generate an index sequence.
        dp_idx_first = thrust::device_pointer_cast(static_cast<size_t*>(idx_start));
        dp_idx_last  = thrust::device_pointer_cast(static_cast<size_t*>(idx_start) + size);
        transform(cuda::par_nosync(alloc).on(stream_),
                  #ifdef __HIP_PLATFORM_HCC__
                  rocprim::make_counting_iterator<size_t>(0),
                  rocprim::make_counting_iterator<size_t>(size),
                  rocprim::make_constant_iterator<ptrdiff_t>(shape[ndim-1]),
                  #else
                  thrust::make_counting_iterator<size_t>(0),
                  thrust::make_counting_iterator<size_t>(size),
                  cuda::make_constant_iterator<ptrdiff_t>(shape[ndim-1]),
                  #endif
                  dp_idx_first,
                  cupy_thrust_cmp::modulus<size_t>());

        if (ndim == 1) {
            // Sort the index sequence by data.
            #if !defined(CUPY_USE_HIP)
            if constexpr (std::is_same<T, thrust_bfloat16>::value) {
                return bfloat16_radix_sort<Descending>(
                    dp_data_first, dp_idx_first, size, stream_, alloc);
            } else if constexpr (Descending && std::is_floating_point<T>::value) {
                // The data is a scratch copy that the sort reorders anyway: no need to flip back.
                auto policy = cuda::par_nosync(alloc).on(stream_);
                transform(policy, dp_data_first, dp_data_last, dp_data_first, flip_sign_bit{});
                stable_sort_by_key(policy, dp_data_first, dp_data_last, dp_idx_first,
                                   cupy_thrust_cmp::less<T>{});
            } else
            #endif
            {
                stable_sort_by_key(cuda::par_nosync(alloc).on(stream_),
                                   dp_data_first,
                                   dp_data_last,
                                   dp_idx_first,
                                   direct_cmp_t<T, Descending>{});
            }
        } else {
            // Generate key indices.
            dp_keys_first = thrust::device_pointer_cast(static_cast<size_t*>(keys_start));
            dp_keys_last  = thrust::device_pointer_cast(static_cast<size_t*>(keys_start) + size);
            transform(cuda::par_nosync(alloc).on(stream_),
                      #ifdef __HIP_PLATFORM_HCC__
                      rocprim::make_counting_iterator<size_t>(0),
                      rocprim::make_counting_iterator<size_t>(size),
                      rocprim::make_constant_iterator<ptrdiff_t>(shape[ndim-1]),
                      #else
                      thrust::make_counting_iterator<size_t>(0),
                      thrust::make_counting_iterator<size_t>(size),
                      cuda::make_constant_iterator<ptrdiff_t>(shape[ndim-1]),
                      #endif
                      dp_keys_first,
                      cupy_thrust_cmp::divides<size_t>());

            stable_sort_by_key(
                cuda::par_nosync(alloc).on(stream_),
                make_zip_iterator(dp_keys_first, dp_data_first),
                make_zip_iterator(dp_keys_last, dp_data_last),
                dp_idx_first,
                segment_cmp_t<T, Descending>{});
        }
    }
};


//
// APIs exposed to CuPy
//

/* -------- sort -------- */

void thrust_sort(int dtype_id, void *data_start, size_t *keys_start,
    const std::vector<ptrdiff_t>& shape, intptr_t stream, void* memory, bool descending) {

    // Make the direction compile-time, so each sort below is written only once.
    if (descending) {
        return thrust_dtype_dispatcher(dtype_id, _sort<true>{}, data_start, keys_start, shape, stream, memory);
    }
    return thrust_dtype_dispatcher(dtype_id, _sort<false>{}, data_start, keys_start, shape, stream, memory);
}


/* -------- lexsort -------- */
void thrust_lexsort(int dtype_id, size_t *idx_start, void *keys_start, size_t k,
    size_t n, intptr_t stream, void *memory) {

    _lexsort op;
    return thrust_dtype_dispatcher(dtype_id, op, idx_start, keys_start, k, n, stream, memory);
}


/* -------- argsort -------- */
void thrust_argsort(int dtype_id, size_t *idx_start, void *data_start,
    void *keys_start, const std::vector<ptrdiff_t>& shape, intptr_t stream, void *memory, bool descending) {

    if (descending) {
        return thrust_dtype_dispatcher(dtype_id, _argsort<true>{}, idx_start, data_start, keys_start,
                                shape, stream, memory);
    }
    return thrust_dtype_dispatcher(dtype_id, _argsort<false>{}, idx_start, data_start, keys_start,
                            shape, stream, memory);
}
