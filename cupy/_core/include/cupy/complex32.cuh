#pragma once

#include "cupy/carray.cuh"
#include "cupy/float16.cuh"
#include "cupy/narrow_complex.cuh"

// Native CCCL complex representation, matching ml_dtypes.complex32.
using complex32 = cuda::std::complex<half>;
