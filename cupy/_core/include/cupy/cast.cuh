#pragma once

namespace cupy {
// Specializations supply conversions between CuPy's device representations.
template <typename To, typename From>
struct cast_impl {
  __device__ static To apply(const From& value) { return To(value); }
};

template <typename To, typename From>
__device__ To cast(const From& value) {
  return cast_impl<To, From>::apply(value);
}
}  // namespace cupy
