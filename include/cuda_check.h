// Minimal replacements for the helpers this project used from the NVIDIA CUDA
// Samples (helper_cuda.h / helper_functions.h), so it builds with a plain toolkit.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#ifndef EXIT_WAIVED
#define EXIT_WAIVED 2
#endif

#define checkCudaErrors(call)                                                  \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",               \
                         cudaGetErrorName(err_), __FILE__, __LINE__,           \
                         cudaGetErrorString(err_));                            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Selects device 0 (or the one given by the CUDA_DEVICE environment variable).
inline int findCudaDevice(int /*argc*/, const char ** /*argv*/)
{
    int count = 0;
    checkCudaErrors(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::fprintf(stderr, "No CUDA-capable device found\n");
        std::exit(EXIT_FAILURE);
    }
    int dev = 0;
    if (const char *env = std::getenv("CUDA_DEVICE")) dev = std::atoi(env);
    checkCudaErrors(cudaSetDevice(dev));
    cudaDeviceProp p;
    checkCudaErrors(cudaGetDeviceProperties(&p, dev));
    std::printf("GPU Device %d: \"%s\" with compute capability %d.%d\n", dev, p.name, p.major, p.minor);
    return dev;
}
