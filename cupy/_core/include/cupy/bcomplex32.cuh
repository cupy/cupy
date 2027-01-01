#pragma once

#include "cupy/carray.cuh"
#include "cupy/bfloat16.cuh"
#include "cupy/narrow_complex.cuh"

// Native CCCL complex representation, matching ml_dtypes.bcomplex32.
using bcomplex32 = cuda::std::complex<__nv_bfloat16>;
