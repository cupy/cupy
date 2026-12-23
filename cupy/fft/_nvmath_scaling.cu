// NVRTC predefines CUDA vector types (float2, double2); no toolkit headers
// are needed. Each LTO-IR compilation emits a single store-callback symbol.
#ifndef CUPY_FFT_CALLBACK_TYPE
#error "CUPY_FFT_CALLBACK_TYPE must select one supported output dtype"
#endif

#if CUPY_FFT_CALLBACK_TYPE == 0
using CallbackOutput = float;
using CallbackReal = float;
#define CUPY_FFT_CALLBACK_NAME cufftJITCallbackStoreReal
#define CUPY_FFT_CALLBACK_COMPLEX 0
#elif CUPY_FFT_CALLBACK_TYPE == 1
using CallbackOutput = double;
using CallbackReal = double;
#define CUPY_FFT_CALLBACK_NAME cufftJITCallbackStoreDoubleReal
#define CUPY_FFT_CALLBACK_COMPLEX 0
#elif CUPY_FFT_CALLBACK_TYPE == 2
using CallbackOutput = float2;
using CallbackReal = float;
#define CUPY_FFT_CALLBACK_NAME cufftJITCallbackStoreComplex
#define CUPY_FFT_CALLBACK_COMPLEX 1
#elif CUPY_FFT_CALLBACK_TYPE == 3
using CallbackOutput = double2;
using CallbackReal = double;
#define CUPY_FFT_CALLBACK_NAME cufftJITCallbackStoreDoubleComplex
#define CUPY_FFT_CALLBACK_COMPLEX 1
#else
#error "Unsupported callback output dtype"
#endif

// cuFFT JIT store callbacks (cufftJITCallbackStore*) take unsigned long long
// offsets (unlike legacy cufftCallbackStore*, which used size_t).
using CallbackOffset = unsigned long long;

// Preserve C++ linkage (no extern "C"): nvmath links against cuFFT's default
// C++-mangled callback symbol.
__device__ void CUPY_FFT_CALLBACK_NAME(
    void* data_out, CallbackOffset offset, CallbackOutput value,
    void* user_info, void* unused)
{
    const CallbackReal scale = *static_cast<const CallbackReal*>(user_info);
#if CUPY_FFT_CALLBACK_COMPLEX
    value.x *= scale;
    value.y *= scale;
#else
    value *= scale;
#endif
    static_cast<CallbackOutput*>(data_out)[offset] = value;
}
